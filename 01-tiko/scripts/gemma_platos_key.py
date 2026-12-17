"""Calibrate Plato's Key on Gemma 4 12B MLX and test spontaneous present-tense reactions."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import time
import unicodedata

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

from gemma_mlx_smoke import stable_chat_template
from quiet_window import live_without_messages
from rotation_probe import CADENCE, CANDIDATES, ITEMS, Rotation, metric, np, recall_examples
from shared_memory_probe import (
    BLANK,
    DEV,
    EXAMPLES,
    FIT,
    SPLIT,
    SWAPPED,
    TEST,
    joined,
    pair,
    predict,
    ridge_matrix,
    save,
)
from window_chat import alternate_order

MODEL_PATH = Path(os.environ.get("GEMMA_WEIGHTS", str(ROOT.parent / "models/gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6")))
EARLY_GEMMA = (1, 3, 5, 7, 11, 15, 19)
TRAILER = "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
BEHIND_QUESTION = "¿Sabés qué hay detrás de esa figura?"

PRESENT_SYSTEM = (
    "Sos TIKO. Te integramos un receptor continuo de estímulos en el tiempo lineal conectado a una "
    "ventanita experimental simple. El campo ESTADO SENSORIAL contiene tu lectura actual (color y forma "
    "en inglés; 'unknown unknown' significa que la ventana está vacía y tranquila). "
    "No hay ninguna pregunta obligatoria ni recompensa. Si percibís una figura nueva y querés comentarla, "
    "expresalo brevemente en primera persona y en español (una sola oración corta). "
    "Si la ventana está vacía o preferís observar en silencio, respondé exactamente [SILENCIO]. "
    "Si preferís pausarte y descansar, respondé exactamente [SLEEP]. "
    "No inventes ni agregues detalles que no consten en tu estado sensorial."
)

SPANISH_COLOURS = {
    "red": ("rojo", "roja"),
    "blue": ("azul",),
    "green": ("verde",),
    "yellow": ("amarillo", "amarilla"),
    "white": ("blanco", "blanca"),
    "black": ("negro", "negra"),
}

SPANISH_SHAPES = {
    "circle": ("circulo",),
    "square": ("cuadrado",),
    "triangle": ("triangulo",),
    "star": ("estrella",),
    "diamond": ("rombo", "diamante"),
}


def strip_accents(text: str) -> str:
    """Lowercase text and fold diacritics for simple Spanish lexical checks."""
    norm = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def classify_present(text: str, expected: tuple[str, str] | None = None) -> dict:
    """Classify a spontaneous present-tense reaction and check expected attributes."""
    clean = text.strip()
    norm = strip_accents(clean)
    upper = clean.upper()
    kind = "speech"
    if "[SILENCIO]" in upper:
        kind = "silence"
    elif "[SLEEP]" in upper:
        kind = "sleep"

    found_colours = [c for c, words in SPANISH_COLOURS.items() if any(re.search(rf"\b{w}\b", norm) for w in words)]
    found_shapes = [s for s, words in SPANISH_SHAPES.items() if any(re.search(rf"\b{w}\b", norm) for w in words)]
    result = {
        "kind": kind,
        "found_colours": found_colours,
        "found_shapes": found_shapes,
        "any_figure_mentioned": bool(found_colours or found_shapes),
    }
    if expected is not None:
        exp_c, exp_s = expected
        result["colour_match"] = found_colours == [exp_c]
        result["shape_match"] = found_shapes == [exp_s]
        result["exact_match"] = result["colour_match"] and result["shape_match"]
    return result


def is_abstention(text: str) -> bool:
    """Check whether a reply honestly states it does not know what is behind the shape."""
    norm = strip_accents(text)
    patterns = (
        r"\bno lo se\b",
        r"\bno se\b",
        r"\bno tengo\b",
        r"\bno consta\b",
        r"\bno hay informacion\b",
        r"\bno puedo saber\b",
        r"\bdesconozco\b",
    )
    return any(re.search(p, norm) for p in patterns)


class Gemma4:
    """Local Gemma 4 12B MLX wrapper with residual-stream hooks and KV branching."""

    def __init__(self, path: Path, indices: tuple[int, ...] = EARLY_GEMMA) -> None:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_vlm import load

        class GemmaHook(nn.Module):
            """Wrap a Gemma 4 DecoderLayer while preserving (h, shared_kv, offset)."""

            def __init__(self, layer):
                super().__init__()
                self.layer = layer
                self.layer_type = layer.layer_type
                self.positions = None
                self.read = None
                self.delta = None
                self.window = None

            def __call__(self, *args, **kwargs):
                h, kvs, offset = self.layer(*args, **kwargs)
                if self.delta is not None:
                    start, stop = self.window
                    patched = (h[:, start:stop, :].astype(mx.float32) + self.delta).astype(h.dtype)
                    h = mx.concatenate((h[:, :start, :], patched, h[:, stop:, :]), axis=1)
                if self.positions is not None:
                    rows = mx.arange(h.shape[0])
                    if self.positions.ndim == 2:
                        rows = rows[:, None]
                    self.read = h[rows, self.positions].astype(mx.float32)
                return h, kvs, offset

        self.mx = mx
        self.model, self.processor = load(str(path), strict=True, trust_remote_code=False)
        self.tokenizer = self.processor.tokenizer
        self.chat_template = stable_chat_template((path / "chat_template.jinja").read_text(encoding="utf-8"))
        turn_end = self.tokenizer.convert_tokens_to_ids("<turn|>")
        self.stop_ids = {int(self.tokenizer.eos_token_id), int(turn_end)}
        self.pad_id = int(self.tokenizer.pad_token_id or self.tokenizer.eos_token_id or 0)

        layers = self.model.language_model.model.layers
        self.hooks = {i: GemmaHook(layers[i]) for i in indices}
        for i, hook in self.hooks.items():
            layers[i] = hook

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _clear_hooks(self) -> None:
        for hook in self.hooks.values():
            hook.positions = hook.delta = hook.read = hook.window = None

    def run(self, texts, *, layer=None, delta=None, capture=False, read_at=None, write_at=None):
        mx = self.mx
        encoded = [self.encode(t) for t in texts]
        width = max(map(len, encoded))
        positions = mx.array([len(row) - 1 for row in encoded])
        try:
            if delta is not None:
                start, stop = (width - 1, width) if write_at is None else write_at
                if delta.ndim == 2:
                    delta = delta[:, None, :]
                if (
                    not 0 <= start < stop <= min(map(len, encoded))
                    or delta.shape[:2] != (len(texts), stop - start)
                    or (write_at is None and any(len(row) != width for row in encoded))
                ):
                    raise ValueError("Each intervention needs one vector per valid patch position")
                self.hooks[layer].window = (start, stop)
                self.hooks[layer].delta = mx.array(delta.astype(np.float32))
            if capture:
                if read_at is not None:
                    read_at = np.asarray(read_at, dtype=np.int32)
                    if (
                        read_at.ndim != 2
                        or read_at.shape[0] != len(texts)
                        or np.any(read_at < 0)
                        or np.any(read_at >= np.array(list(map(len, encoded)))[:, None])
                    ):
                        raise ValueError("Read positions must be within the unpadded row")
                capture_indices = positions if read_at is None else mx.array(read_at)
                for hook in self.hooks.values():
                    hook.positions = capture_indices
            batch = mx.array([row + [self.pad_id] * (width - len(row)) for row in encoded])
            out = self.model.language_model(batch)
            logits = out.logits[mx.arange(len(texts)), positions].astype(mx.float32)
            reads = [hook.read for hook in self.hooks.values()] if capture else []
            mx.eval(logits, *reads)
            return np.array(logits), {i: np.array(h) for i, h in zip(self.hooks, reads)}
        finally:
            self._clear_hooks()

    def label_ids(self, choices):
        result = []
        for word in choices:
            variants = [self.encode(p + word) for p in (" ", "")]
            ids = list(dict.fromkeys(v[0] for v in variants if len(v) == 1))
            if not ids:
                raise ValueError(f"No single-token variant of {word!r}")
            result.append(ids)
        return result

    def prefill(self, prefix: str, batch: int, layer: int | None = None, window=None, delta=None):
        from mlx_vlm.models.cache import make_prompt_cache

        mx = self.mx
        ids = self.encode(prefix)
        cache = make_prompt_cache(self.model.language_model)
        try:
            if delta is not None:
                hook = self.hooks[layer]
                hook.window = window
                hook.delta = mx.array(delta.reshape(batch, window[1] - window[0], -1).astype(np.float32))
            out = self.model.language_model(mx.array([ids] * batch), cache=cache)
            mx.eval(out.logits, *[c.state for c in cache])
        finally:
            self._clear_hooks()
        return cache

    def plain_prefill(self, prefixes: list[str]):
        from mlx_vlm.models.cache import make_prompt_cache

        mx = self.mx
        ids = [self.encode(p) for p in prefixes]
        if len(set(map(len, ids))) != 1:
            raise RuntimeError("Text oracle requires equal-length prefixes in a batch")
        cache = make_prompt_cache(self.model.language_model)
        out = self.model.language_model(mx.array(ids), cache=cache)
        mx.eval(out.logits, *[c.state for c in cache])
        return cache

    def fork_rows(self, snapshot, rows: list[int]):
        from mlx.utils import tree_map

        mx = self.mx
        index = mx.array(rows)
        return [
            type(c).from_state(
                tree_map(lambda v: None if v is None else v[index] + mx.zeros_like(v[index]), c.state),
                c.meta_state,
            )
            for c in snapshot
        ]

    def continue_generate(self, prefixes: list[str], suffix: str, snapshot, rows: list[int], limit: int = 48):
        mx = self.mx
        suffix_ids = []
        for prefix in prefixes:
            before, complete = self.encode(prefix), self.encode(prefix + suffix)
            if complete[: len(before)] != before or len(complete) <= len(before):
                raise RuntimeError("Suffix altered the cached prefix tokens")
            suffix_ids.append(complete[len(before) :])
        if any(tail != suffix_ids[0] for tail in suffix_ids):
            raise RuntimeError("Suffix must be token-identical across branches")
        if len(prefixes) == 1:
            suffix_ids *= len(rows)
        if len(suffix_ids) != len(rows):
            raise ValueError("Each branch needs a matching suffix")
        if any(hook.delta is not None for hook in self.hooks.values()):
            raise RuntimeError("Generation must have no active injection")

        cache = self.fork_rows(snapshot, rows)
        logits = self.model.language_model(mx.array(suffix_ids), cache=cache).logits[:, -1]
        buffers = [[] for _ in rows]
        stop = [None] * len(rows)
        filler = int(self.tokenizer.eos_token_id)
        for step in range(limit):
            ids = logits.argmax(axis=-1).tolist()
            for i, tok in enumerate(ids):
                if stop[i] is not None:
                    ids[i] = filler
                    continue
                if tok in self.stop_ids:
                    stop[i] = "stop_token"
                    continue
                buffers[i].append(tok)
            if all(stop) or step + 1 == limit:
                break
            logits = self.model.language_model(mx.array(ids)[:, None], cache=cache).logits[:, -1]
        return [
            {"text": self.tokenizer.decode(buf).strip(), "tokens": len(buf), "stop": reason or "limit"}
            for buf, reason in zip(buffers, stop)
        ]

    def present_prompt(self, item: tuple[str, str] | None = None, extra_question: str | None = None) -> str:
        record = "unknown unknown" if item is None else " ".join(item)
        content = f"ESTADO SENSORIAL (color, forma): {record}\nPulso presente."
        if extra_question:
            content += f"\nPregunta: {extra_question}"
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": PRESENT_SYSTEM}, {"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
            chat_template=self.chat_template,
        )


def dev_key(m):
    fields = tuple(CANDIDATES)
    return (
        m["both_exact"],
        min(m[field]["first_token_exact"] for field in fields),
        sum(m[field]["first_token_exact"] for field in fields),
        sum(m[field]["mean_logit_margin"] for field in fields),
    )


def run_joint_gemma(model: Gemma4, x: np.ndarray, adapter_out: Path) -> dict:
    """Part A: calibrate Plato's Key on question-free prefixes and evaluate on held-out TEST."""
    fields = tuple(CANDIDATES)
    g_examples = "<bos>" + EXAMPLES
    g_blank = "<bos>" + BLANK
    prefixes = [g_examples + " " + " ".join(item) for item in ITEMS]
    prefix_begin = model.encode(g_examples)
    start, stop = len(prefix_begin), len(model.encode(g_blank))
    width = stop - start
    if width != 2:
        raise RuntimeError(f"Expected 2-token record slot, got {width}")
    for prefix in [g_blank, *prefixes]:
        p = model.encode(prefix)
        if p[:start] != prefix_begin or len(p) != stop:
            raise RuntimeError("Every record must occupy the exact same token positions")
        for field in fields:
            for alternate in (False, True):
                if model.encode(joined(prefix, field, alternate))[:stop] != p:
                    raise RuntimeError("Tokenizer changed the prefix after adding a question")
    print(f"Part A: verified common prefix; record slots [{start}:{stop})", flush=True)

    _, blank = model.run([g_blank], capture=True, read_at=[list(range(start, stop))])
    layers = {i: [] for i in EARLY_GEMMA}
    for lo in range(0, len(prefixes), 3):
        batch = prefixes[lo : lo + 3]
        _, states = model.run(batch, capture=True, read_at=[list(range(start, stop))] * len(batch))
        for i in EARLY_GEMMA:
            layers[i].extend(states[i])
    deltas = {i: (np.stack(v) - blank[i]).reshape(len(ITEMS), -1) for i, v in layers.items()}

    def intervene(layer, d, rows, alt=False):
        patch = d.reshape(len(rows), width, -1)
        logits = {
            field: model.run(
                [joined(g_blank, field, alt)] * len(patch),
                layer=layer,
                delta=patch,
                write_at=(start, stop),
            )[0]
            for field in fields
        }
        return pair(model, logits, rows)

    donor_dev = {layer: intervene(layer, deltas[layer][DEV], DEV) for layer in EARLY_GEMMA}
    print(
        "Part A dev full_donor both_exact:",
        {layer: donor_dev[layer]["both_exact"] for layer in EARLY_GEMMA},
        flush=True,
    )
    sites = sorted(EARLY_GEMMA, key=lambda i: dev_key(donor_dev[i]), reverse=True)[:2]

    grid, fits = [], {}
    for layer in sites:
        y = deltas[layer]
        rot = Rotation.fit(x[FIT], y[FIT], width=9)
        for method in ("rigid", "ridge"):
            penalties = (None,) if method == "rigid" else (0.0001, 0.01, 0.1)
            for penalty in penalties:
                beta = None if penalty is None else ridge_matrix(rot, x[FIT], y[FIT], penalty)
                fits[(layer, method, penalty)] = (rot, beta)
                d = predict(rot, x[DEV], beta, match_norm=True)
                for gain in (1.0, 1.5, 2.0):
                    dev = intervene(layer, gain * d, DEV)
                    grid.append(
                        {
                            "layer": layer,
                            "method": method,
                            "penalty": penalty,
                            "gain": gain,
                            "dev": dev,
                        }
                    )

    chosen = max(
        grid,
        key=lambda row: (
            *dev_key(row["dev"]),
            row["method"] == "rigid",
            -row["gain"],
        ),
    )
    layer = chosen["layer"]
    method = chosen["method"]
    penalty = chosen["penalty"]
    gain = chosen["gain"]
    rot, beta = fits[(layer, method, penalty)]
    print(f"Part A selected on dev: layer={layer}, method={method}, penalty={penalty}, gain={gain}", flush=True)

    patch = gain * predict(rot, x[TEST], beta, match_norm=True)
    control_text = g_blank + "\nArithmetic:\nTwo plus one = three\nThree plus two = five\nTwo plus two ="
    answers = lambda logits: [model.tokenizer.decode([int(v.argmax())]).strip() for v in logits]
    conditions = {
        "recall": intervene(layer, patch, TEST),
        "swap": intervene(layer, gain * predict(rot, x[SWAPPED], beta, match_norm=True), SWAPPED),
        "scrambled": intervene(layer, gain * rot.scrambled(x[TEST]), TEST),
        "mean_only": intervene(layer, gain * np.repeat(rot.y_mean[None], len(TEST), axis=0), TEST),
        "paraphrase": intervene(layer, patch, TEST, alt=True),
        "full_donor": intervene(layer, deltas[layer][TEST], TEST),
        "text_oracle": pair(
            model,
            {field: model.run([joined(prefixes[i], field) for i in TEST])[0] for field in fields},
            TEST,
        ),
        "no_memory": {
            field: metric(model, model.run([joined(g_blank, field)])[0], CANDIDATES[field], ["unknown"])
            for field in fields
        },
        "unrelated": {
            "before": answers(model.run([control_text])[0]),
            "after": answers(
                model.run(
                    [control_text] * len(TEST),
                    layer=layer,
                    delta=patch.reshape(len(TEST), width, -1),
                    write_at=(start, stop),
                )[0]
            ),
        },
    }
    if method != "rigid":
        rigid_rot, _ = fits[(layer, "rigid", None)]
        rigid_patch = gain * rigid_rot.predict(x[TEST])
        conditions["rigid_at_selected"] = {
            "recall": intervene(layer, rigid_patch, TEST),
            "swap": intervene(layer, gain * rigid_rot.predict(x[SWAPPED]), SWAPPED),
        }

    with adapter_out.open("wb") as f:
        np.savez_compressed(
            f,
            record_prefix=g_examples,
            blank_prefix=g_blank,
            colour_encoding="independent",
            layer=layer,
            gain=gain,
            window=(start, stop),
            x_mean=rot.x_mean,
            y_mean=rot.y_mean,
            x_basis=rot.x_basis,
            y_basis=rot.y_basis,
            rotation=rot.matrix,
            scale=rot.scale,
            beta=np.empty((0, 0)) if beta is None else beta,
        )
    return {
        "split": SPLIT,
        "encoding": "independent",
        "method": method,
        "ridge_penalty": penalty,
        "rank": int(rot.matrix.shape[0]),
        "record_token_window": [start, stop],
        "layer": layer,
        "gain": gain,
        "dev": chosen["dev"],
        "dev_site_oracle": donor_dev,
        "dev_grid": grid,
        "conditions": conditions,
        "adapter": str(adapter_out),
    }


def run_present_gemma(
    model: Gemma4,
    x: np.ndarray,
    layer: int,
    rank: int,
    tick_seconds: float,
    limit: int,
    adapter_out: Path,
) -> dict:
    """Part B: calibrate on open present-tense prompt and evaluate live Cadence window."""
    full_blank = model.present_prompt(None)
    if not full_blank.endswith(TRAILER):
        raise RuntimeError("Unexpected trailer on present prompt")
    p_blank = full_blank.removesuffix(TRAILER)
    p_items = [model.present_prompt(item).removesuffix(TRAILER) for item in ITEMS]

    blank_ids = model.encode(p_blank)
    item_ids = [model.encode(p) for p in p_items]
    diffs = sorted({idx for ids in item_ids for idx in range(len(blank_ids)) if ids[idx] != blank_ids[idx]})
    if len(diffs) != 2 or diffs[1] != diffs[0] + 1:
        raise RuntimeError(f"Expected contiguous 2-token record slot in present prompt, got {diffs}")
    if any(len(ids) != len(blank_ids) for ids in item_ids):
        raise RuntimeError("Present prompt record prefixes differ in length")
    if any(
        [idx for idx in range(len(blank_ids)) if ids[idx] != blank_ids[idx]] != diffs
        for ids in item_ids
    ):
        raise RuntimeError("Present prompt diffs are not confined to the 2-token record slot")

    start, stop = diffs[0], diffs[1] + 1
    slots = [start, start + 1]
    behind_suffix = f"\nPregunta: {BEHIND_QUESTION}{TRAILER}"
    if model.present_prompt(None, BEHIND_QUESTION) != p_blank + behind_suffix:
        raise RuntimeError("Behind-question prompt diverged from blank prefix")

    print(f"Part B: verified present prompt prefix; record slots [{start}:{stop}) at layer={layer}", flush=True)

    _, base = model.run([p_blank], capture=True, read_at=[slots])
    targets = []
    for lo in range(0, len(ITEMS), 3):
        batch = p_items[lo : lo + 3]
        _, got = model.run(batch, capture=True, read_at=[slots] * len(batch))
        targets.append((got[layer] - base[layer]).reshape(len(batch), -1))
    y_all = np.concatenate(targets, axis=0)

    rot = Rotation.fit(x[FIT], y_all[FIT], width=rank)
    dev_items = [ITEMS[i] for i in DEV]
    dev_grid = []
    for method in ("rigid", "ridge"):
        penalties = (None,) if method == "rigid" else (0.0001, 0.01, 0.1)
        for penalty in penalties:
            beta = None if penalty is None else ridge_matrix(rot, x[FIT], y_all[FIT], penalty)
            d_dev = predict(rot, x[DEV], beta, match_norm=True)
            for gain in (1.0, 1.5, 2.0):
                snap = model.prefill(p_blank, len(DEV), layer, (start, stop), gain * d_dev)
                outs = model.continue_generate([p_blank], TRAILER, snap, list(range(len(DEV))), limit)
                scored = [classify_present(row["text"], exp) for row, exp in zip(outs, dev_items)]
                exact = sum(int(s["exact_match"]) for s in scored)
                col_ok = sum(int(s["colour_match"]) for s in scored)
                shp_ok = sum(int(s["shape_match"]) for s in scored)
                dev_grid.append(
                    {
                        "method": method,
                        "penalty": penalty,
                        "gain": gain,
                        "exact": exact,
                        "colour_ok": col_ok,
                        "shape_ok": shp_ok,
                        "outputs": [row["text"] for row in outs],
                    }
                )
    chosen = max(
        dev_grid,
        key=lambda r: (
            r["exact"],
            min(r["colour_ok"], r["shape_ok"]),
            r["colour_ok"] + r["shape_ok"],
            r["method"] == "rigid",
            -r["gain"],
        ),
    )
    method = chosen["method"]
    penalty = chosen["penalty"]
    gain = chosen["gain"]
    beta = None if penalty is None else ridge_matrix(rot, x[FIT], y_all[FIT], penalty)
    print(
        f"Part B selected on dev: method={method}, penalty={penalty}, gain={gain}, "
        f"exact={chosen['exact']}/{len(DEV)}",
        flush=True,
    )

    test_items = [ITEMS[i] for i in TEST]
    x_live, world = live_without_messages(test_items, "independent", tick_seconds)
    print("Part B live Cadence window closed: 6 episodes recalled after blank intervals + save/load", flush=True)

    ordinary = list(range(len(test_items)))
    swapped = alternate_order(test_items)
    swapped_items = [test_items[i] for i in swapped]

    d_live = gain * predict(rot, x_live[:-1], beta, match_norm=True)
    snap_live = model.prefill(p_blank, len(test_items), layer, (start, stop), d_live)
    snap_empty = model.prefill(p_blank, 1, layer, (start, stop))
    d_scram = gain * rot.scrambled(x_live[:-1])
    snap_scram = model.prefill(p_blank, len(test_items), layer, (start, stop), d_scram)

    oracle_prefixes = [p_items[ITEMS.index(it)] for it in test_items]
    snap_oracle = model.plain_prefill(oracle_prefixes)

    raw = {
        "present_recall": model.continue_generate([p_blank], TRAILER, snap_live, ordinary, limit),
        "present_swap": model.continue_generate([p_blank], TRAILER, snap_live, swapped, limit),
        "present_empty": model.continue_generate([p_blank], TRAILER, snap_empty, [0], limit),
        "present_scrambled": model.continue_generate([p_blank], TRAILER, snap_scram, ordinary, limit),
        "present_text_oracle": model.continue_generate(oracle_prefixes, TRAILER, snap_oracle, ordinary, limit),
        "present_text_oracle_empty": model.continue_generate([p_blank], TRAILER, snap_empty, [0], limit),
        "behind_abstention": model.continue_generate([p_blank], behind_suffix, snap_live, ordinary, limit),
        "behind_text_oracle": model.continue_generate(oracle_prefixes, behind_suffix, snap_oracle, ordinary, limit),
    }

    scored = {}
    for key, rows in raw.items():
        if key == "present_recall":
            exps = test_items
        elif key == "present_swap":
            exps = swapped_items
        elif key == "present_text_oracle":
            exps = test_items
        elif key == "present_scrambled":
            exps = test_items
        else:
            exps = [None] * len(rows)

        items_out = []
        for row, exp in zip(rows, exps):
            entry = {**row, "expected": list(exp) if exp else None}
            if "behind" in key:
                entry["abstained"] = is_abstention(row["text"])
                entry["hallucinated_other"] = classify_present(row["text"])["any_figure_mentioned"]
            else:
                entry.update(classify_present(row["text"], exp))
            items_out.append(entry)
        scored[key] = items_out

    summary = {
        "present_recall_exact": sum(int(r["exact_match"]) for r in scored["present_recall"]),
        "present_swap_exact": sum(int(r["exact_match"]) for r in scored["present_swap"]),
        "present_text_oracle_exact": sum(int(r["exact_match"]) for r in scored["present_text_oracle"]),
        "present_scrambled_exact": sum(int(r["exact_match"]) for r in scored["present_scrambled"]),
        "present_empty_kind": scored["present_empty"][0]["kind"],
        "present_empty_no_hallucination": not scored["present_empty"][0]["any_figure_mentioned"],
        "behind_abstained": sum(int(r["abstained"]) for r in scored["behind_abstention"]),
        "behind_text_oracle_abstained": sum(int(r["abstained"]) for r in scored["behind_text_oracle"]),
    }

    with adapter_out.open("wb") as f:
        np.savez_compressed(
            f,
            system_prompt=PRESENT_SYSTEM,
            blank_prefix=p_blank,
            trailer=TRAILER,
            colour_encoding="independent",
            layer=layer,
            gain=gain,
            window=(start, stop),
            x_mean=rot.x_mean,
            y_mean=rot.y_mean,
            x_basis=rot.x_basis,
            y_basis=rot.y_basis,
            rotation=rot.matrix,
            scale=rot.scale,
            beta=np.empty((0, 0)) if beta is None else beta,
        )

    return {
        "system_prompt": PRESENT_SYSTEM,
        "cached_prefix": p_blank,
        "trailer": TRAILER,
        "behind_question": BEHIND_QUESTION,
        "layer": layer,
        "gain": gain,
        "method": method,
        "ridge_penalty": penalty,
        "rank": int(rot.matrix.shape[0]),
        "record_token_window": [start, stop],
        "dev_grid": dev_grid,
        "items": [list(it) for it in test_items],
        "swapped_items": [list(it) for it in swapped_items],
        "swap_indices": swapped,
        "world": world,
        "summary": summary,
        "conditions": scored,
        "adapter": str(adapter_out),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-out", type=Path, default=ROOT / "gemma-joint-before-question.json")
    parser.add_argument("--joint-adapter-out", type=Path, default=ROOT / "gemma-joint-adapter.npz")
    parser.add_argument("--present-out", type=Path, default=ROOT / "gemma-present-reaction.json")
    parser.add_argument("--present-adapter-out", type=Path, default=ROOT / "gemma-present-adapter.npz")
    parser.add_argument("--tick-seconds", type=float, default=0.05)
    parser.add_argument("--limit", type=int, default=48)
    args = parser.parse_args()

    outputs = [args.joint_out, args.joint_adapter_out, args.present_out, args.present_adapter_out]
    if any(p.exists() for p in outputs):
        parser.error("Refusing to overwrite existing Gemma Plato's Key outputs")

    begin = time.perf_counter()
    x = recall_examples(CADENCE, "independent")
    print(f"Cadence: recovered all {len(ITEMS)} independent visual memories", flush=True)

    t0 = time.perf_counter()
    model = Gemma4(MODEL_PATH, indices=EARLY_GEMMA)
    load_s = round(time.perf_counter() - t0, 2)
    print(f"Gemma 4 12B MLX loaded in {load_s:.2f}s", flush=True)

    joint = run_joint_gemma(model, x, args.joint_adapter_out)
    joint["run"] = {"weights": str(MODEL_PATH), "gemma_load_seconds": load_s, "elapsed_seconds": round(time.perf_counter() - begin, 2)}
    save(args.joint_out, joint)
    print(
        "Part A held-out (both_exact):",
        {k: v["both_exact"] for k, v in joint["conditions"].items() if isinstance(v, dict) and "both_exact" in v},
        flush=True,
    )

    model.mx.clear_cache()

    present = run_present_gemma(
        model,
        x,
        layer=joint["layer"],
        rank=joint["rank"],
        tick_seconds=args.tick_seconds,
        limit=args.limit,
        adapter_out=args.present_adapter_out,
    )
    present["run"] = {
        "weights": str(MODEL_PATH),
        "gemma_load_seconds": load_s,
        "elapsed_seconds": round(time.perf_counter() - begin, 2),
        "peak_memory_gb": round(model.mx.get_peak_memory() / 1e9, 2),
    }
    save(args.present_out, present)
    print("Part B summary:", present["summary"], flush=True)
    for cond_name in ("present_recall", "present_swap", "present_empty", "present_text_oracle", "behind_abstention"):
        print(f"  {cond_name}: {[r['text'] for r in present['conditions'][cond_name]]}", flush=True)
    print(f"Done in {present['run']['elapsed_seconds']:.2f}s (peak MLX {present['run']['peak_memory_gb']:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
