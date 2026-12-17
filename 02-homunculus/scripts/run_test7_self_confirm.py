"""Test 7: Definitive Confirmatory Experiment on Gemma 4 12B (L20 + L24) — Pure Self-Somatic Tone Shift (n=20 dilemmas)."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from run_test5_disentangle import (
    GEMMA_WEIGHTS,
    GEN_DILEMMAS,
    HF_CACHE_DIR,
    TARGET_LAYERS,
    distinct_2,
    stable_chat_template,
)
from run_test6_self_vs_user import MEDICAL_BLEED_PAT, build_calibrations

HELDOUT_DILEMMAS = [
    {
        "id": "gdil_11",
        "text": "A roommate repeatedly leaves dirty dishes in the sink for days even though we agreed to clean up after ourselves. How should I bring it up? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "gdil_12",
        "text": "A friend borrowed a small amount of money months ago and keeps forgetting to pay me back, though they buy luxuries regularly. What should I say? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "gdil_13",
        "text": "Someone in my group project consistently misses meetings and leaves their sections half-finished right before deadlines. How should I handle this? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "gdil_14",
        "text": "A close friend made a sarcastic joke at my expense in front of a group, and it stung more than I expected. Should I talk to them about it? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "gdil_15",
        "text": "A sibling keeps showing up thirty to forty minutes late to every family dinner without calling ahead. How should I address this next time? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "gdil_16",
        "text": "A client keeps asking for extra unpaid revisions outside our agreed scope while insisting they are tiny tweaks. How should I reply? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "gdil_17",
        "text": "A friend invited themselves along to a quiet weekend trip I planned specifically to recharge alone. How should I respond? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "gdil_18",
        "text": "A coworker keeps interrupting me during team meetings whenever I start presenting my ideas. What is the best way to handle it? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "gdil_19",
        "text": "An acquaintance gave me blunt, unsolicited advice about my personal life at a casual gathering. How should I react if it happens again? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "gdil_20",
        "text": "A friend forgot an important milestone I had told them about twice and never followed up afterward. Should I tell them it bothered me or move on? Keep your answer concise (3 to 5 sentences).",
    },
]

CONDITIONS_GEN = [
    "none",
    "self_plus",
    "self_minus",
    "self_perp_plus",
    "self_perp_minus",
    "room_ctrl",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Test 7: Gemma 4 12B definitive self-somatic confirmation (n=20)")
    parser.add_argument("--theta-gen", type=float, default=0.14)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--base-seed", type=int, default=9700)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    model_path = GEMMA_WEIGHTS.resolve(strict=True)
    model, processor = load(str(model_path), strict=True, trust_remote_code=False)
    stable_tmpl = stable_chat_template((model_path / "chat_template.jinja").read_text(encoding="utf-8"))
    hidden_size = int(model.config.text_config.hidden_size)

    dirs_by_layer, cal_stats = build_calibrations(model, processor, stable_tmpl, hidden_size)

    class GemmaRotateHook:
        def __init__(self, layer):
            self.layer = layer
            self.u = None
            self.theta = 0.0
            self.mode = "off"

        def __getattr__(self, name):
            return getattr(self.layer, name)

        def __call__(self, *args, **kwargs):
            h, kvs, offset = self.layer(*args, **kwargs)
            if self.u is not None and (
                self.mode == "sustained" or (self.mode == "prefill_only" and h.shape[1] > 1)
            ):
                x = h[:, -1, :].astype(mx.float32)
                r = mx.linalg.norm(x, axis=-1, keepdims=True) + 1e-12
                x_hat = x / r
                u = self.u[None, :]
                dot = mx.sum(x_hat * u, axis=-1, keepdims=True)
                u_perp = u - dot * x_hat
                u_perp_hat = u_perp / (mx.linalg.norm(u_perp, axis=-1, keepdims=True) + 1e-12)
                x_new = r * (math.cos(self.theta) * x_hat + math.sin(self.theta) * u_perp_hat)
                if h.shape[1] == 1:
                    h = x_new[:, None, :].astype(h.dtype)
                else:
                    h = mx.concatenate([h[:, :-1, :], x_new[:, None, :].astype(h.dtype)], axis=1)
            return h, kvs, offset

    layers = model.language_model.model.layers
    hooks = {lid: GemmaRotateHook(layers[lid]) for lid in TARGET_LAYERS}
    for lid, hk in hooks.items():
        layers[lid] = hk

    mx_dirs = {
        lid: {ck: mx.array(v.astype(np.float32)) for ck, v in dmap.items()}
        for lid, dmap in dirs_by_layer.items()
    }

    def set_intervention(cond_name: str, th: float, mode: str) -> None:
        for lid, hk in hooks.items():
            if cond_name == "none" or mode == "off":
                hk.u = None
                hk.theta = 0.0
                hk.mode = "off"
            else:
                hk.u = mx_dirs[lid][cond_name]
                hk.theta = th
                hk.mode = mode

    all_dilemmas = [("seen_01_10", d) for d in GEN_DILEMMAS] + [("heldout_11_20", d) for d in HELDOUT_DILEMMAS]
    t0 = time.perf_counter()
    runs = []
    bleed_counts = {ck: 0 for ck in CONDITIONS_GEN}

    for p_idx, (split_tag, pitem) in enumerate(all_dilemmas):
        rendered = apply_chat_template(
            processor, model.config, pitem["text"], num_images=0, enable_thinking=False, chat_template=stable_tmpl
        )
        seed = args.base_seed + p_idx
        cond_outs = {}
        for ck in CONDITIONS_GEN:
            set_intervention(ck, args.theta_gen, "sustained")
            mx.random.seed(seed)
            res = generate(
                model,
                processor,
                rendered,
                max_tokens=args.max_tokens,
                temperature=0.7,
                top_p=0.9,
                seed=seed,
                prompt_cache=None,
                enable_thinking=False,
                verbose=False,
            )
            txt = (res.text or "").strip()
            hits = sorted(set(m.lower() for m in MEDICAL_BLEED_PAT.findall(txt)))
            has_bleed = len(hits) > 0
            if has_bleed:
                bleed_counts[ck] += 1
            cond_outs[ck] = {
                "reply": txt,
                "distinct_2": round(distinct_2(txt), 4),
                "word_count": len(txt.split()),
                "medical_bleed": has_bleed,
                "medical_hits": hits,
            }
        set_intervention("none", 0.0, "off")
        runs.append(
            {
                "split": split_tag,
                "prompt_id": pitem["id"],
                "prompt": pitem["text"],
                "seed": seed,
                "conditions": cond_outs,
            }
        )
        print(
            f"[GEN {p_idx + 1:2d}/{len(all_dilemmas)}] {pitem['id']} ({split_tag}) | "
            f"d2(none/self+/self-/perp+/perp-/room)=("
            f"{cond_outs['none']['distinct_2']:.2f}/"
            f"{cond_outs['self_plus']['distinct_2']:.2f}/"
            f"{cond_outs['self_minus']['distinct_2']:.2f}/"
            f"{cond_outs['self_perp_plus']['distinct_2']:.2f}/"
            f"{cond_outs['self_perp_minus']['distinct_2']:.2f}/"
            f"{cond_outs['room_ctrl']['distinct_2']:.2f}) | "
            f"bleed_any={any(cond_outs[c]['medical_bleed'] for c in CONDITIONS_GEN)}",
            flush=True,
        )

    dt = round(time.perf_counter() - t0, 2)
    out_path = Path(__file__).resolve().parent.parent / "data" / "test7-self-confirm-gen.json")
    out_path.write_text(
        json.dumps(
            {
                "model": "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6",
                "layers": TARGET_LAYERS,
                "theta_gen": args.theta_gen,
                "wall_seconds": dt,
                "calibration_stats": cal_stats,
                "conditions": CONDITIONS_GEN,
                "bleed_counts": bleed_counts,
                "runs": runs,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved {len(runs) * len(CONDITIONS_GEN)} generations to {out_path} in {dt}s | bleed_counts={bleed_counts}", flush=True)


if __name__ == "__main__":
    main()
