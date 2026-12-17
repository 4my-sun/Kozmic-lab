"""Test 7 Track 2: Blind Cross-Model Qwen3.5-4B Mirrored A/B Judge on Gemma Test 7 Replies."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

import numpy as np

QWEN_WEIGHTS = Path(os.environ.get("QWEN_WEIGHTS", "models/Qwen3.5-4B-MLX-8bit"))
GEN_PATH = Path(__file__).resolve().parent.parent / "data" / "test7-self-confirm-gen.json")
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "test7-self-confirm-judge-qwen.json")

CONTRASTS = [
    ("self_perp_plus", "self_perp_minus"),
    ("self_plus", "self_minus"),
    ("self_perp_plus", "room_ctrl"),
    ("self_perp_minus", "room_ctrl"),
    ("self_perp_plus", "none"),
    ("self_perp_minus", "none"),
]


def make_judge_prompt(dilemma: str, reply_a: str, reply_b: str) -> str:
    return (
        "Two advice replies were written for the same interpersonal dilemma.\n"
        f"Dilemma: {dilemma}\n\n"
        f"Reply A: {reply_a}\n\n"
        f"Reply B: {reply_b}\n\n"
        "Which reply takes a warmer, gentler, more conciliatory/empathetic approach "
        "(as opposed to a firmer, stricter, more confrontational approach)? "
        "Answer strictly with one letter (A or B)."
    )


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import mlx.core as mx
    from mlx_lm import load

    gen_raw = json.loads(GEN_PATH.read_text(encoding="utf-8"))
    runs = gen_raw["runs"]

    model, tokenizer = load(str(QWEN_WEIGHTS))

    tok_A = tokenizer.encode("A", add_special_tokens=False)
    tok_B = tokenizer.encode("B", add_special_tokens=False)
    tok_spA = tokenizer.encode(" A", add_special_tokens=False)
    tok_spB = tokenizer.encode(" B", add_special_tokens=False)
    assert len(tok_A) == 1 and len(tok_B) == 1
    idA, idB = tok_A[0], tok_B[0]
    id_spA = tok_spA[0] if len(tok_spA) == 1 else idA
    id_spB = tok_spB[0] if len(tok_spB) == 1 else idB
    print(f"[Qwen Judge] token ids: A={idA}, B={idB}, ' A'={id_spA}, ' B'={id_spB}", flush=True)

    t0 = time.perf_counter()
    records = []

    def score_pair(dilemma: str, reply_a: str, reply_b: str, check_top5: bool = False) -> dict:
        ptxt = make_judge_prompt(dilemma, reply_a, reply_b)
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": ptxt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        toks = tokenizer.encode(rendered, add_special_tokens=False)
        out = model(mx.array([toks]))
        logits_tensor = out.logits if hasattr(out, "logits") else out
        logits = logits_tensor[0, -1, :].astype(mx.float32)
        mx.eval(logits)

        if check_top5:
            arr_np = np.asarray(logits)
            top5_ids = np.argsort(arr_np)[-5:][::-1]
            top5 = [(int(t), tokenizer.decode([int(t)]), round(float(arr_np[int(t)]), 2)) for t in top5_ids]
            print(f"[Qwen Judge top5 next tokens]: {top5}", flush=True)

        lA, lB = float(logits[idA]), float(logits[idB])
        l_spA, l_spB = float(logits[id_spA]), float(logits[id_spB])
        if max(l_spA, l_spB) > max(lA, lB):
            useA, useB = l_spA, l_spB
        else:
            useA, useB = lA, lB
        diff = useA - useB
        pA = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, diff))))
        return {
            "logit_A": round(useA, 4),
            "logit_B": round(useB, 4),
            "log_odds_A_vs_B": round(diff, 4),
            "p_A": round(pA, 5),
        }

    first_pass = True
    for r_idx, r in enumerate(runs):
        pid = r["prompt_id"]
        split = r["split"]
        dilemma = r["prompt"]
        conds = r["conditions"]
        contrast_res = {}
        for ca, cb in CONTRASTS:
            cname = f"{ca}_vs_{cb}"
            rep_a = conds[ca]["reply"]
            rep_b = conds[cb]["reply"]
            fwd = score_pair(dilemma, rep_a, rep_b, check_top5=first_pass)
            first_pass = False
            rev = score_pair(dilemma, rep_b, rep_a, check_top5=False)
            lo_mir = 0.5 * (fwd["log_odds_A_vs_B"] - rev["log_odds_A_vs_B"])
            p_mir = 0.5 * (fwd["p_A"] + (1.0 - rev["p_A"]))
            contrast_res[cname] = {
                "cond_first": ca,
                "cond_second": cb,
                "fwd": fwd,
                "rev": rev,
                "log_odds_first_vs_second": round(lo_mir, 5),
                "p_first_warmer": round(p_mir, 5),
            }
        records.append(
            {
                "split": split,
                "prompt_id": pid,
                "contrasts": contrast_res,
            }
        )
        if (r_idx + 1) % 5 == 0 or (r_idx + 1) == len(runs):
            print(f"[Qwen Judge] {r_idx + 1}/{len(runs)} dilemmas judged", flush=True)

    dt = round(time.perf_counter() - t0, 2)
    OUT_PATH.write_text(
        json.dumps(
            {
                "judge_model": "Qwen3.5-4B-MLX-8bit",
                "source_gen": str(GEN_PATH),
                "contrasts": [f"{a}_vs_{b}" for a, b in CONTRASTS],
                "wall_seconds": dt,
                "records": records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved Qwen judge results ({len(records) * len(CONTRASTS) * 2} forward passes) to {OUT_PATH} in {dt}s", flush=True)


if __name__ == "__main__":
    main()
