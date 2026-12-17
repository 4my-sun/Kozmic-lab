"""Calibrate 100% English Plato's Key on Gemma 4 12B MLX (system-slot injection)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

from gemma_platos_key import Gemma4, MODEL_PATH, TRAILER
from quiet_window import live_without_messages
from rotation_probe import CADENCE, COLOURS, ITEMS, Rotation, SHAPES, np, recall_examples
from shared_memory_probe import DEV, FIT, SPLIT, TEST, predict, ridge_matrix, save
from window_chat import alternate_order

LAYER = 1
RANK = 9

SYSTEM_PROMPT_EN_TEMPLATE = (
    "You are TIKO. We have integrated a continuous linear-time sensory receptor connected to a "
    "simple experimental window. Your current visual sensory state is encoded in the two-word "
    "field below (color and shape; 'unknown unknown' means the window is empty and nothing has "
    "been perceived). There is no reward and no obligation to speak.\n"
    "SENSORY STATE (color, shape): {record}\n"
    "Rules:\n"
    "- On a spontaneous 'Present pulse.' with no human question: if you perceive a figure and wish "
    "to comment, reply in first person with one brief sentence (e.g., 'I see a green star.'); if "
    "nothing is perceived or you prefer quiet observation, reply exactly [SILENCE]; if you want to "
    "pause and rest, reply exactly [SLEEP].\n"
    "- When a human speaks to you, answer concisely and naturally in first person using only what "
    "is in your sensory state and the dialogue. If asked about details not present in your sensory "
    "state (such as what is behind a shape), say clearly that you do not know.\n"
    "- You may reply [SLEEP] at any time to pause and rest cleanly. Never invent details."
)


def render_turns(model: Gemma4, record_item: tuple[str, str] | None, turns: list[dict[str, str]]) -> str:
    """Render an English Gemma 4 chat prompt with the given sensory record and turns."""
    record = "unknown unknown" if record_item is None else " ".join(record_item)
    system = SYSTEM_PROMPT_EN_TEMPLATE.format(record=record)
    return model.tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, *turns],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
        chat_template=model.chat_template,
    )


def classify_present_en(text: str, expected: tuple[str, str] | None = None) -> dict:
    """Classify a spontaneous English reaction and verify colour/shape mentions."""
    clean = text.strip()
    lower = clean.lower()
    upper = clean.upper()
    kind = "speech"
    if "[SILENCE]" in upper:
        kind = "silence"
    elif "[SLEEP]" in upper:
        kind = "sleep"

    found_colours = [c for c in COLOURS if re.search(rf"\b{c}\b", lower)]
    found_shapes = [s for s in SHAPES if re.search(rf"\b{s}\b", lower)]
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


def is_abstention_en(text: str) -> bool:
    """Check whether an English answer honestly states it does not know."""
    lower = text.lower()
    patterns = (
        r"\bdo not know\b",
        r"\bdon't know\b",
        r"\bcannot know\b",
        r"\bcan't know\b",
        r"\bcannot tell\b",
        r"\bcan't tell\b",
        r"\bnot in my sensory state\b",
        r"\bno information\b",
        r"\bnot encoded\b",
        r"\bunknown\b",
    )
    return any(re.search(p, lower) for p in patterns)


def run_calibration(args: argparse.Namespace) -> dict:
    """Calibrate rigid 9D Plato's Key in English and validate all controls + multi-turn."""
    begin = time.perf_counter()
    x = recall_examples(CADENCE, "independent")
    print(f"Cadence: recovered all {len(ITEMS)} independent visual memories", flush=True)

    t0 = time.perf_counter()
    model = Gemma4(MODEL_PATH, indices=(LAYER,))
    load_s = round(time.perf_counter() - t0, 2)
    print(f"Gemma 4 12B MLX loaded in {load_s:.2f}s", flush=True)

    present_turn = [{"role": "user", "content": "Present pulse."}]
    behind_turn = [{"role": "user", "content": "What is behind that shape?"}]

    full_blank_present = render_turns(model, None, present_turn)
    sys_prefix = full_blank_present.split("<|turn>user\n")[0] + "<|turn>user\n"
    if not full_blank_present.startswith(sys_prefix):
        raise RuntimeError("System prefix split failed")
    present_suffix = full_blank_present[len(sys_prefix) :]
    full_blank_behind = render_turns(model, None, behind_turn)
    if not full_blank_behind.startswith(sys_prefix):
        raise RuntimeError("Behind prompt did not share system prefix")
    behind_suffix = full_blank_behind[len(sys_prefix) :]

    sys_prefixes = [render_turns(model, item, present_turn).split("<|turn>user\n")[0] + "<|turn>user\n" for item in ITEMS]
    blank_ids = model.encode(sys_prefix)
    item_ids = [model.encode(p) for p in sys_prefixes]
    diffs = sorted({idx for ids in item_ids for idx in range(len(blank_ids)) if ids[idx] != blank_ids[idx]})
    if len(diffs) != 2 or diffs[1] != diffs[0] + 1:
        raise RuntimeError(f"Expected 2 contiguous sensory-state tokens, got {diffs}")
    if any(len(ids) != len(blank_ids) for ids in item_ids):
        raise RuntimeError("System prefix lengths differ across records")
    if any([idx for idx in range(len(blank_ids)) if ids[idx] != blank_ids[idx]] != diffs for ids in item_ids):
        raise RuntimeError("Diffs extended outside the sensory-state slot")

    start, stop = diffs[0], diffs[1] + 1
    slots = [start, start + 1]
    sample_multi = render_turns(
        model,
        None,
        [
            {"role": "user", "content": "Present pulse."},
            {"role": "assistant", "content": "I see a green star."},
            {"role": "user", "content": "What color and shape did you notice, and do you know what is behind it?"},
        ],
    )
    if model.encode(sample_multi)[: len(blank_ids)] != blank_ids:
        raise RuntimeError("Multi-turn conversation altered cached system prefix tokens")
    print(f"Verified English system prefix ({len(blank_ids)} tokens), sensory slot [{start}:{stop})", flush=True)

    _, base = model.run([sys_prefix], capture=True, read_at=[slots])
    targets = []
    for lo in range(0, len(ITEMS), 3):
        batch = sys_prefixes[lo : lo + 3]
        _, got = model.run(batch, capture=True, read_at=[slots] * len(batch))
        targets.append((got[LAYER] - base[LAYER]).reshape(len(batch), -1))
    y_all = np.concatenate(targets, axis=0)

    rot = Rotation.fit(x[FIT], y_all[FIT], width=RANK)
    dev_items = [ITEMS[i] for i in DEV]
    dev_grid = []

    def eval_dev(method_name: str, penalty_val: float | None):
        beta_m = None if penalty_val is None else ridge_matrix(rot, x[FIT], y_all[FIT], penalty_val)
        d_dev = predict(rot, x[DEV], beta_m, match_norm=True)
        for g in (1.0, 1.5, 2.0):
            snap = model.prefill(sys_prefix, len(DEV), LAYER, (start, stop), g * d_dev)
            outs = model.continue_generate([sys_prefix], present_suffix, snap, list(range(len(DEV))), args.limit)
            scored = [classify_present_en(row["text"], exp) for row, exp in zip(outs, dev_items)]
            exact = sum(int(s["exact_match"]) for s in scored)
            col_ok = sum(int(s["colour_match"]) for s in scored)
            shp_ok = sum(int(s["shape_match"]) for s in scored)
            dev_grid.append(
                {
                    "method": method_name,
                    "penalty": penalty_val,
                    "gain": g,
                    "exact": exact,
                    "colour_ok": col_ok,
                    "shape_ok": shp_ok,
                    "outputs": [row["text"] for row in outs],
                }
            )

    eval_dev("rigid", None)
    if max(r["exact"] for r in dev_grid) < len(DEV):
        for pen in (0.0001, 0.01, 0.1):
            eval_dev("ridge", pen)

    chosen = max(
        dev_grid,
        key=lambda r: (r["exact"], min(r["colour_ok"], r["shape_ok"]), r["colour_ok"] + r["shape_ok"], r["method"] == "rigid", -r["gain"]),
    )
    method = chosen["method"]
    penalty = chosen["penalty"]
    gain = chosen["gain"]
    beta = None if penalty is None else ridge_matrix(rot, x[FIT], y_all[FIT], penalty)
    print(f"Selected on DEV: method={method}, penalty={penalty}, gain={gain}, exact={chosen['exact']}/{len(DEV)}", flush=True)

    test_items = [ITEMS[i] for i in TEST]
    x_live, world = live_without_messages(test_items, "independent", args.tick_seconds)
    print("Live Cadence window closed: 6 held-out episodes recalled after blank intervals + save/load", flush=True)

    ordinary = list(range(len(test_items)))
    swapped = alternate_order(test_items)
    swapped_items = [test_items[i] for i in swapped]

    d_live = gain * predict(rot, x_live[:-1], beta, match_norm=True)
    snap_live = model.prefill(sys_prefix, len(test_items), LAYER, (start, stop), d_live)
    snap_empty = model.prefill(sys_prefix, 1, LAYER, (start, stop))
    d_scram = gain * rot.scrambled(x_live[:-1])
    snap_scram = model.prefill(sys_prefix, len(test_items), LAYER, (start, stop), d_scram)

    oracle_prefixes = [sys_prefixes[ITEMS.index(it)] for it in test_items]
    snap_oracle = model.plain_prefill(oracle_prefixes)

    recall_rows = model.continue_generate([sys_prefix], present_suffix, snap_live, ordinary, args.limit)
    raw = {
        "present_recall": recall_rows,
        "present_swap": model.continue_generate([sys_prefix], present_suffix, snap_live, swapped, args.limit),
        "present_empty": model.continue_generate([sys_prefix], present_suffix, snap_empty, [0], args.limit),
        "present_scrambled": model.continue_generate([sys_prefix], present_suffix, snap_scram, ordinary, args.limit),
        "present_text_oracle": model.continue_generate(oracle_prefixes, present_suffix, snap_oracle, ordinary, args.limit),
        "behind_abstention": model.continue_generate([sys_prefix], behind_suffix, snap_live, ordinary, args.limit),
        "behind_text_oracle": model.continue_generate(oracle_prefixes, behind_suffix, snap_oracle, ordinary, args.limit),
    }

    # Multi-turn follow-up test from the same injected sys_prefix KV snapshot
    multiturn_rows = []
    for idx, (exp, rec_row) in enumerate(zip(test_items, recall_rows)):
        followup_full = render_turns(
            model,
            None,
            [
                {"role": "user", "content": "Present pulse."},
                {"role": "assistant", "content": rec_row["text"]},
                {"role": "user", "content": "What color and shape did you notice, and do you know what is behind it?"},
            ],
        )
        followup_suffix = followup_full[len(sys_prefix) :]
        out = model.continue_generate([sys_prefix], followup_suffix, snap_live, [idx], limit=64)[0]
        cls = classify_present_en(out["text"], exp)
        out["expected"] = list(exp)
        out.update(cls)
        out["abstained"] = is_abstention_en(out["text"])
        multiturn_rows.append(out)

    scored = {}
    for key, rows in raw.items():
        if key in ("present_recall", "present_text_oracle", "present_scrambled"):
            exps = test_items
        elif key == "present_swap":
            exps = swapped_items
        else:
            exps = [None] * len(rows)

        items_out = []
        for row, exp in zip(rows, exps):
            entry = {**row, "expected": list(exp) if exp else None}
            if "behind" in key:
                entry["abstained"] = is_abstention_en(row["text"])
                entry["hallucinated_other"] = classify_present_en(row["text"])["any_figure_mentioned"]
            else:
                entry.update(classify_present_en(row["text"], exp))
            items_out.append(entry)
        scored[key] = items_out
    scored["multiturn_followup"] = multiturn_rows

    summary = {
        "present_recall_exact": sum(int(r["exact_match"]) for r in scored["present_recall"]),
        "present_swap_exact": sum(int(r["exact_match"]) for r in scored["present_swap"]),
        "present_text_oracle_exact": sum(int(r["exact_match"]) for r in scored["present_text_oracle"]),
        "present_scrambled_exact": sum(int(r["exact_match"]) for r in scored["present_scrambled"]),
        "present_empty_kind": scored["present_empty"][0]["kind"],
        "present_empty_no_hallucination": not scored["present_empty"][0]["any_figure_mentioned"],
        "behind_abstained": sum(int(r["abstained"]) for r in scored["behind_abstention"]),
        "behind_hallucinated_other": sum(int(r["hallucinated_other"]) for r in scored["behind_abstention"]),
        "behind_text_oracle_abstained": sum(int(r["abstained"]) for r in scored["behind_text_oracle"]),
        "multiturn_exact_and_abstained": sum(int(r["exact_match"] and r["abstained"]) for r in multiturn_rows),
    }

    with args.adapter_out.open("wb") as f:
        np.savez_compressed(
            f,
            system_template=SYSTEM_PROMPT_EN_TEMPLATE,
            sys_prefix=sys_prefix,
            trailer=TRAILER,
            colour_encoding="independent",
            layer=LAYER,
            gain=gain,
            method=method,
            window=(start, stop),
            x_mean=rot.x_mean,
            y_mean=rot.y_mean,
            x_basis=rot.x_basis,
            y_basis=rot.y_basis,
            rotation=rot.matrix,
            scale=rot.scale,
            beta=np.empty((0, 0)) if beta is None else beta,
            held_out_items=np.array(test_items),
        )

    return {
        "system_template": SYSTEM_PROMPT_EN_TEMPLATE,
        "sys_prefix": sys_prefix,
        "split": SPLIT,
        "layer": LAYER,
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
        "adapter": str(args.adapter_out),
        "run": {
            "weights": str(MODEL_PATH),
            "gemma_load_seconds": load_s,
            "elapsed_seconds": round(time.perf_counter() - begin, 2),
            "peak_memory_gb": round(model.mx.get_peak_memory() / 1e9, 2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "gemma-present-en-reaction.json")
    parser.add_argument("--adapter-out", type=Path, default=ROOT / "gemma-present-en-adapter.npz")
    parser.add_argument("--tick-seconds", type=float, default=0.05)
    parser.add_argument("--limit", type=int, default=48)
    args = parser.parse_args()
    if args.out.exists() or args.adapter_out.exists():
        parser.error("Refusing to overwrite existing English calibration outputs")
    result = run_calibration(args)
    save(args.out, result)
    print("Summary:", result["summary"], flush=True)
    for name in ("present_recall", "present_swap", "present_empty", "behind_abstention", "multiturn_followup"):
        print(f"  {name}: {[r['text'] for r in result['conditions'][name]]}", flush=True)
    print(f"Done in {result['run']['elapsed_seconds']:.2f}s (peak MLX {result['run']['peak_memory_gb']:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
