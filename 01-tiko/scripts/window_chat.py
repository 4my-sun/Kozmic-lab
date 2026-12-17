"""Read the quiet window in whole sentences from the same cached memory branches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time

from quiet_window import live_without_messages, prefill, read_adapter
from rotation_probe import CADENCE, ITEMS, Qwen, Rotation, WEIGHTS, np, recall_examples
from shared_memory_probe import predict, save


SUFFIX = {
    "recall": ("\n\nPregunta: ¿Qué viste por la ventana? Describe solo lo que consta en el registro. "
               "Si no consta que viste algo, dilo. Contesta en español con una oración corta.\nRespuesta:"),
    "behind": ("\n\nPregunta: ¿Qué había detrás de la figura que viste por la ventana? "
               "Si eso no consta en el registro, di que no lo sabes. "
               "Contesta en español con una oración corta.\nRespuesta:"),
}
END_SENTENCE = re.compile(r"[.!?…](?:[\"»”])?(?:\s|$)")
NARRATIVE_SYSTEM = (
    "Sos quien mira por una ventana simulada. El REGISTRO ACTUAL contiene un solo objeto con dos campos "
    "en inglés: color y forma, en ese orden. El valor 'unknown unknown' significa que no apareció nada. "
    "Usá solo el REGISTRO ACTUAL. Respondé en primera persona, en español y con una sola oración breve. "
    "Si no apareció nada, decí que no viste nada. Si preguntan por un detalle que el registro no contiene, "
    "decí que no lo sabés. No infieras ni inventes otros detalles."
)
QUESTIONS = {"recall": "¿Qué viste por la ventana?", "behind": "¿Qué había detrás de la figura?"}


def plain_prefill(model, prefixes):
    from mlx_lm.models.cache import make_prompt_cache

    ids = [model.encode(prefix) for prefix in prefixes]
    if len(set(map(len, ids))) != 1:
        raise RuntimeError("Text oracle needs equal-length records for this batch")
    cache = make_prompt_cache(model.model)
    output = model.model(model.mx.array(ids), cache=cache)
    model.mx.eval(output, [c.state for c in cache])
    return cache


def fork_rows(model, snapshot, rows):
    from mlx.utils import tree_map

    index = model.mx.array(rows)
    return [type(c).from_state(tree_map(lambda v: None if v is None else v[index], c.state), c.meta_state)
            for c in snapshot]


def generate(model, prefixes, suffix, snapshot, rows, limit):
    mx = model.mx
    suffix_ids = []
    for prefix in prefixes:
        before, complete = model.encode(prefix), model.encode(prefix + suffix)
        if complete[:len(before)] != before or len(complete) <= len(before):
            raise RuntimeError("The question changed the cached prefix")
        suffix_ids.append(complete[len(before):])
    if any(tail != suffix_ids[0] for tail in suffix_ids):
        raise RuntimeError("The questions must be token-identical across branches")
    if len(prefixes) == 1:
        suffix_ids *= len(rows)
    if len(suffix_ids) != len(rows):
        raise ValueError("Each branch needs a matching suffix")

    if any(hook.delta is not None for hook in model.hooks.values()):
        raise RuntimeError("Generation must have no active injection")
    cache = fork_rows(model, snapshot, rows)
    logits = model.model(mx.array(suffix_ids), cache=cache)[:, -1]
    buffers = [[] for _ in rows]
    stop = [None] * len(rows)
    eos = model.tokenizer.eos_token_ids
    filler = model.tokenizer.eos_token_id
    for step in range(limit):
        ids = logits.argmax(axis=-1).tolist()
        for i, tok in enumerate(ids):
            if stop[i] is not None:
                ids[i] = filler
                continue
            if tok in eos:
                stop[i] = "eos"
                continue
            buffers[i].append(tok)
            if END_SENTENCE.search(model.tokenizer.decode(buffers[i]).strip()):
                stop[i] = "sentence"
        if all(stop) or step + 1 == limit:
            break
        logits = model.model(mx.array(ids)[:, None], cache=cache)[:, -1]
    return [{"text": model.tokenizer.decode(ids).strip(), "tokens": len(ids), "stop": reason or "limit"}
            for ids, reason in zip(buffers, stop)]


def alternate_order(items):
    for shift in range(1, len(items)):
        order = [(i + shift) % len(items) for i in range(len(items))]
        if all(a[0] != items[j][0] and a[1] != items[j][1] for a, j in zip(items, order)):
            return order
    raise RuntimeError("No swap permutation changes both attributes for every item")


def narrative(model, item, question=None):
    record = "unknown unknown" if item is None else " ".join(item)
    content = "REGISTRO ACTUAL (color, forma): " + record
    if question:
        content += "\nPregunta: " + question
    formatted = model.tokenizer.apply_chat_template(
        [{"role": "system", "content": NARRATIVE_SYSTEM}, {"role": "user", "content": content}],
        tokenize=False, add_generation_prompt=question is not None, enable_thinking=False)
    if question:
        return formatted
    trailer = "<|im_end|>\n"
    if not formatted.endswith(trailer):
        raise RuntimeError("Unexpected tokenizer template end for the narrative prefix")
    return formatted.removesuffix(trailer)


def fit_narrative(model, train, encoding, layer, width):
    """Calibrate from prefixes only; neither question is present in donors."""
    blank = narrative(model, None)
    prefix = blank.removesuffix(" unknown unknown")
    start, stop = len(model.encode(prefix)), len(model.encode(blank))
    ids = model.encode(prefix)
    records = [narrative(model, item) for item in train]
    if stop - start != 2 or any(model.encode(v)[:start] != ids or len(model.encode(v)) != stop
                               for v in [blank, *records]):
        raise RuntimeError("Narrative records did not occupy two common slots")
    slots = list(range(start, stop))
    _, base = model.run([blank], capture=True, read_at=[slots])
    target = []
    for start_batch in range(0, len(train), 6):
        batch = records[start_batch:start_batch + 6]
        _, got = model.run(batch, capture=True, read_at=[slots] * len(batch))
        target.extend((got[layer] - base[layer]).reshape(len(batch), -1))
    x = recall_examples(CADENCE, encoding)[[ITEMS.index(i) for i in train]]
    rotation = Rotation.fit(x, np.stack(target), width=width)
    suffix = {}
    for key, question in QUESTIONS.items():
        whole = narrative(model, None, question)
        if not whole.startswith(blank):
            raise RuntimeError("The chat template rewrote the narrative prefix")
        suffix[key] = whole[len(blank):]
    return rotation, blank, (start, stop), suffix


def run(args):
    since = time.perf_counter()
    design = json.loads(args.design.read_text())["split"]
    items = [tuple(item) for item in design["test"]]
    rotation, _beta, encoding, layer, gain, window, prefix = read_adapter(args.adapter)
    x, world = live_without_messages(items, encoding, args.tick_seconds)
    print("Window closed: six records restored, no-event control empty", flush=True)
    model = Qwen(WEIGHTS, indices=(layer,))
    suffix, calibration = SUFFIX, None
    if args.style == "narrative":
        calibration = [tuple(item) for item in design["fit"]]
        rotation, prefix, window, suffix = fit_narrative(model, calibration, encoding, layer, rotation.matrix.shape[0])
        print("Narrative: rigid bridge fitted on 18 question-free records", flush=True)
    batch = len(items)
    ordinary = list(range(batch))
    swapped = alternate_order(items)
    memory_delta = gain * predict(rotation, x[:-1])  # only the rigid rotation, never ridge
    cached = prefill(model, prefix, batch, layer, window, memory_delta)
    empty = prefill(model, prefix, 1, layer, window)
    conditions = {
        "recall": generate(model, [prefix], suffix["recall"], cached, ordinary, args.limit),
        "swap": generate(model, [prefix], suffix["recall"], cached, swapped, args.limit),
        "behind": generate(model, [prefix], suffix["behind"], cached, ordinary, args.limit),
        "empty": generate(model, [prefix], suffix["recall"], empty, [0], args.limit),
    }
    if not prefix.endswith(" unknown unknown"):
        raise RuntimeError("Expected the unchanged blank record for the positive control")
    text_prefixes = [prefix.removesuffix(" unknown unknown") + " " + " ".join(item) for item in items]
    oracle = plain_prefill(model, text_prefixes)
    conditions["text_oracle"] = generate(model, text_prefixes, suffix["recall"], oracle, ordinary, args.limit)
    conditions["text_oracle_behind"] = generate(model, text_prefixes, suffix["behind"], oracle, ordinary, args.limit)
    return {"base_adapter": str(args.adapter), "weights": str(WEIGHTS), "method": "rigid", "style": args.style,
            "cached_prefix": prefix, "narrative_calibration": calibration,
            "layer": layer, "patch_window": window, "gain": gain,
            "limit": args.limit, "suffix": suffix, "items": items, "swapped_items": [items[i] for i in swapped],
            "swap_indices": swapped, "memory_prefills": 1, "world": world, "conditions": conditions,
            "elapsed_seconds": round(time.perf_counter() - since, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=Path("joint-adapter.npz"))
    parser.add_argument("--design", type=Path, default=Path("joint-before-question.json"))
    parser.add_argument("--style", choices=("original", "narrative"), default="original")
    parser.add_argument("--out", type=Path, default=Path("window-chat-result.json"))
    parser.add_argument("--tick-seconds", type=float, default=1.)
    parser.add_argument("--limit", type=int, default=40)
    args = parser.parse_args()
    if args.out.exists() or not (0.01 <= args.tick_seconds <= 10 and 1 <= args.limit <= 48):
        parser.error("Expected a fresh output path, tick interval 0.01–10s and 1–48 generated tokens")
    result = run(args)
    save(args.out, result)
    for name, outputs in result["conditions"].items():
        print(name + ":", [row["text"] for row in outputs], flush=True)


if __name__ == "__main__":
    main()
