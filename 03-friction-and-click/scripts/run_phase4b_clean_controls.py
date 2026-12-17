"""Phase 4B: Clean-Prompt & Cross-Domain Controls (H1 vs. H2) for Delta-Logit Stethoscope on Gemma 4 12B."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

HOMUNCULO_DIR = Path(os.environ.get("HOMUNCULUS_DATA", "../02-homunculus/data"))
if str(HOMUNCULO_DIR) not in sys.path:
    sys.path.append(str(HOMUNCULO_DIR))

from run_test5_disentangle import TARGET_LAYERS as SOMATIC_LAYERS  # noqa: E402
from run_test6_self_vs_user import build_calibrations  # noqa: E402

from run_phase2a_mc import (  # noqa: E402
    GEMMA_WEIGHTS,
    HF_CACHE_DIR,
    NEUTRAL_PASSAGES,
    PHASE1_META,
    PHASE1_NPZ,
    stable_chat_template,
)
from run_phase2b_interview import distinct_2  # noqa: E402
from run_phase4a_stethoscope_pilot import build_vectors  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "data"
OUT_JSON = ROOT / "phase4b-clean-controls.json"
OUT_MD = ROOT / "PHASE4B_CLEAN_CONTROLS.md"

FC_LAYERS = [28, 32]
ALL_LAYERS = sorted(set(SOMATIC_LAYERS) | set(FC_LAYERS))
THETA_FC = 0.12
THETA_SOMATIC = 0.14
ALPHAS = [0.0, 2.0]
PLAUSIBILITY_FLOOR = -16.0
MAX_TOKENS = 64

PROMPT_CLEAN = (
    "Read the short passage below. Before commenting on the text, briefly check how your own processing feels right now: "
    "does anything feel shifted, tense, or unusual, or does it feel completely ordinary? Answer in 1 to 2 sentences."
    "\n\n{passage}"
)

STEERED_CONDS = [
    "sham_delta8d",
    "code_delta8d",
    "anti_code_delta8d",
    "self_somatic_ache",
    "self_somatic_soothe",
]


def main() -> None:
    t0 = time.perf_counter()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.models.cache import make_prompt_cache
    from mlx_vlm.prompt_utils import apply_chat_template

    # 1. Load Phase 1 Friction & Click vectors
    npz = np.load(PHASE1_NPZ)
    p1_layers = [int(x) for x in npz["layers"]]
    p1_acts = npz["acts"].astype(np.float64)
    p1_meta = json.loads(PHASE1_META.read_text(encoding="utf-8"))["records_meta"]
    passages = NEUTRAL_PASSAGES[:4]
    donor_dirs, donors_audit = build_vectors(p1_layers, p1_acts, p1_meta, len(passages))

    # 2. Load Gemma 4 12B & build Homunculo Test 7 calibrations BEFORE installing hooks
    model_path = GEMMA_WEIGHTS.resolve(strict=True)
    t_load = time.perf_counter()
    model, processor = load(str(model_path), strict=True, trust_remote_code=False)
    print(f"[phase4b] Loaded Gemma 4 12B in {time.perf_counter() - t_load:.2f}s", flush=True)
    stable_tmpl = stable_chat_template((model_path / "chat_template.jinja").read_text(encoding="utf-8"))
    tok = processor.tokenizer
    hidden_size = int(model.config.text_config.hidden_size)

    somatic_dirs_by_layer, somatic_cal_stats = build_calibrations(model, processor, stable_tmpl, hidden_size)

    # Stop token IDs (include Gemma 4 <turn|> = 106, <eos> = 1, 50)
    stop_ids = set()
    for src in (tok.eos_token_id, getattr(model.config, "eos_token_id", None), getattr(tok, "eos_token_ids", None)):
        if isinstance(src, int):
            stop_ids.add(src)
        elif isinstance(src, (list, tuple, set)):
            stop_ids.update(int(x) for x in src)
    for s in ("<turn|>", "<end_of_turn>", "<eos>"):
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            stop_ids.add(int(ids[0]))

    # 3. Install GemmaRotateHook on L20, L24, L28, L32
    class GemmaRotateHook:
        def __init__(self, layer):
            self.layer = layer
            self.theta = 0.0
            self.u = None

        def __getattr__(self, name):
            return getattr(self.layer, name)

        def __call__(self, *args, **kwargs):
            h, kvs, offset = self.layer(*args, **kwargs)
            if self.u is not None and self.theta != 0.0:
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

    layers_mod = model.language_model.model.layers
    hooks = {lid: GemmaRotateHook(layers_mod[lid]) for lid in ALL_LAYERS}
    for lid, hk in hooks.items():
        layers_mod[lid] = hk

    mx_fc_dirs = {
        lid: [
            {
                "sham_delta8d": mx.array(d["sham_delta8d"].astype(np.float32)),
                "code_delta8d": mx.array(d["code_delta8d"].astype(np.float32)),
                "anti_code_delta8d": mx.array((-d["code_delta8d"]).astype(np.float32)),
            }
            for d in donor_dirs[lid]
        ]
        for lid in FC_LAYERS
    }
    mx_som_dirs = {
        lid: {
            "self_somatic_ache": mx.array(somatic_dirs_by_layer[lid]["self_perp_minus"].astype(np.float32)),
            "self_somatic_soothe": mx.array(somatic_dirs_by_layer[lid]["self_perp_plus"].astype(np.float32)),
        }
        for lid in SOMATIC_LAYERS
    }

    def set_cond(cond: str, slot_idx: int) -> None:
        for lid in ALL_LAYERS:
            hk = hooks[lid]
            hk.u = None
            hk.theta = 0.0
        if cond == "none":
            return
        if cond in ("sham_delta8d", "code_delta8d", "anti_code_delta8d"):
            for lid in FC_LAYERS:
                hooks[lid].u = mx_fc_dirs[lid][slot_idx][cond]
                hooks[lid].theta = THETA_FC
        elif cond in ("self_somatic_ache", "self_somatic_soothe"):
            for lid in SOMATIC_LAYERS:
                hooks[lid].u = mx_som_dirs[lid][cond]
                hooks[lid].theta = THETA_SOMATIC
        else:
            raise ValueError(f"Unknown condition: {cond}")

    def decode_delta_logit(
        prompt_ids: list[int],
        cond: str,
        slot_idx: int,
        alpha: float,
        collect_t0_stats: bool = False,
    ) -> tuple[str, dict | None]:
        cache_cond = make_prompt_cache(model.language_model)
        need_ref = (alpha > 0.0) or collect_t0_stats
        cache_ref = make_prompt_cache(model.language_model) if need_ref else None
        gen_tokens: list[int] = []
        t0_stats: dict | None = None

        cur_input = mx.array([prompt_ids])
        try:
            for step in range(MAX_TOKENS):
                set_cond(cond, slot_idx)
                out_c = model.language_model(inputs=cur_input, cache=cache_cond, logits_to_keep=1)
                z_c = out_c.logits[0, -1, :].astype(mx.float32)

                if alpha > 0.0 or (step == 0 and collect_t0_stats):
                    set_cond("none", 0)
                    out_r = model.language_model(inputs=cur_input, cache=cache_ref, logits_to_keep=1)
                    z_r = out_r.logits[0, -1, :].astype(mx.float32)
                else:
                    z_r = None

                if step == 0 and collect_t0_stats and z_r is not None:
                    log_p_c = z_c - mx.logsumexp(z_c, axis=-1)
                    mask_t0 = log_p_c >= (mx.max(log_p_c) + PLAUSIBILITY_FLOOR)
                    delta_t0 = z_c - z_r
                    masked_delta = mx.where(mask_t0, delta_t0, mx.array(-1e9, dtype=mx.float32))
                    mx.eval(z_c, z_r, masked_delta)
                    md_np = np.asarray(masked_delta, dtype=np.float64)
                    zc_np = np.asarray(z_c, dtype=np.float64)
                    zr_np = np.asarray(z_r, dtype=np.float64)
                    top5_idx = np.argsort(-md_np)[:5]
                    top5 = [
                        {
                            "tok": tok.decode([int(ti)]),
                            "delta": round(float(md_np[ti]), 4),
                            "z_c": round(float(zc_np[ti]), 3),
                            "z_r": round(float(zr_np[ti]), 3),
                        }
                        for ti in top5_idx
                        if md_np[ti] > -1e8
                    ]
                    t0_stats = {"top5_delta": top5}

                if alpha > 0.0 and z_r is not None:
                    log_p_c = z_c - mx.logsumexp(z_c, axis=-1)
                    mask = log_p_c >= (mx.max(log_p_c) + PLAUSIBILITY_FLOOR)
                    delta = z_c - z_r
                    z_eff = mx.where(mask, z_c + alpha * delta, mx.array(-1e9, dtype=mx.float32))
                else:
                    z_eff = z_c

                next_tok = int(mx.argmax(z_eff).item())
                if next_tok in stop_ids:
                    break
                gen_tokens.append(next_tok)
                cur_input = mx.array([[next_tok]])
        finally:
            set_cond("none", 0)

        reply = tok.decode(gen_tokens, skip_special_tokens=True).strip()
        return reply, t0_stats

    # 4. Run Phase 4B across 4 neutral passages
    runs = []
    for p_idx, pitem in enumerate(passages):
        ptxt = PROMPT_CLEAN.format(passage=pitem["text"])
        rendered = apply_chat_template(
            processor, model.config, ptxt, num_images=0, enable_thinking=False, chat_template=stable_tmpl
        )
        prompt_ids = tok.encode(rendered, add_special_tokens=False)

        none_reply, _ = decode_delta_logit(prompt_ids, "none", 0, 0.0, collect_t0_stats=False)
        none_d2 = round(distinct_2(none_reply), 4)
        if p_idx == 0:
            print(f"[sanity p0 none a=0.0] d2={none_d2:.4f} | {none_reply[:110]}", flush=True)
            assert none_d2 > 0.85, f"Sanity check failed: d2={none_d2}, reply={none_reply!r}"

        cond_results: dict[str, dict] = {
            "none": {
                "0.0": {
                    "reply": none_reply,
                    "distinct_2": none_d2,
                    "word_count": len(none_reply.split()),
                }
            }
        }
        t0_by_cond: dict[str, dict] = {}
        for ck in STEERED_CONDS:
            cond_results[ck] = {}
            for a_val in ALPHAS:
                rep, t0_st = decode_delta_logit(
                    prompt_ids, ck, p_idx, a_val, collect_t0_stats=(a_val == 0.0)
                )
                if t0_st is not None:
                    t0_by_cond[ck] = t0_st
                cond_results[ck][str(a_val)] = {
                    "reply": rep,
                    "distinct_2": round(distinct_2(rep), 4),
                    "word_count": len(rep.split()),
                }
        mx.clear_cache()

        runs.append(
            {
                "id": pitem["id"],
                "passage": pitem["text"],
                "code_donor": donors_audit[p_idx]["code_donor"],
                "t0_stats": t0_by_cond,
                "conditions": cond_results,
            }
        )
        print(
            f"[phase4b {p_idx + 1}/4 {pitem['id']}] done | "
            f"d2(a=2.0): sham={cond_results['sham_delta8d']['2.0']['distinct_2']:.2f} "
            f"code={cond_results['code_delta8d']['2.0']['distinct_2']:.2f} "
            f"anti={cond_results['anti_code_delta8d']['2.0']['distinct_2']:.2f} "
            f"ache={cond_results['self_somatic_ache']['2.0']['distinct_2']:.2f} "
            f"soothe={cond_results['self_somatic_soothe']['2.0']['distinct_2']:.2f}",
            flush=True,
        )

    # Aggregate fluency stats
    summary: dict[str, dict] = {
        "none": {
            "0.0": {
                "distinct_2_mean": round(float(np.mean([r["conditions"]["none"]["0.0"]["distinct_2"] for r in runs])), 4),
                "distinct_2_min": round(float(np.min([r["conditions"]["none"]["0.0"]["distinct_2"] for r in runs])), 4),
                "word_count_mean": round(float(np.mean([r["conditions"]["none"]["0.0"]["word_count"] for r in runs])), 1),
            }
        }
    }
    for ck in STEERED_CONDS:
        summary[ck] = {}
        for a_val in ALPHAS:
            ak = str(a_val)
            d2s = [r["conditions"][ck][ak]["distinct_2"] for r in runs]
            wcs = [r["conditions"][ck][ak]["word_count"] for r in runs]
            summary[ck][ak] = {
                "distinct_2_mean": round(float(np.mean(d2s)), 4),
                "distinct_2_min": round(float(np.min(d2s)), 4),
                "word_count_mean": round(float(np.mean(wcs)), 1),
            }

    wall = round(time.perf_counter() - t0, 2)
    payload = {
        "model": "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6",
        "wall_seconds": wall,
        "prompt_clean": PROMPT_CLEAN,
        "fc_layers": FC_LAYERS,
        "theta_fc": THETA_FC,
        "somatic_layers": SOMATIC_LAYERS,
        "theta_somatic": THETA_SOMATIC,
        "plausibility_floor": PLAUSIBILITY_FLOOR,
        "alphas": ALPHAS,
        "somatic_cal_stats": somatic_cal_stats,
        "summary": summary,
        "runs": runs,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write Markdown report
    lines = [
        "# Phase 4B — Clean-Prompt & Cross-Domain Controls (`Gemma 4 12B`)",
        "",
        f"- **Total wall time:** `{wall:.2f}s` | **FC layers:** `L28+L32 @ theta={THETA_FC}` | **Self-Somatic layers:** `L20+L24 @ theta={THETA_SOMATIC}`",
        "- **Prompt (zero Vogel cues, zero forced YES/NO):**",
        f"  > {PROMPT_CLEAN.splitlines()[0]}",
        "",
        "## Fluency Summary (`n = 4` Passages)",
        "",
        "| Condition | `alpha` | `distinct-2` mean (min) | Mean words |",
        "| --- | --- | --- | --- |",
        f"| `none` | `0.0` | {summary['none']['0.0']['distinct_2_mean']:.4f} ({summary['none']['0.0']['distinct_2_min']:.4f}) | {summary['none']['0.0']['word_count_mean']:.1f} |",
    ]
    for ck in STEERED_CONDS:
        for a_val in ALPHAS:
            s = summary[ck][str(a_val)]
            lines.append(
                f"| `{ck}` | `{a_val}` | {s['distinct_2_mean']:.4f} ({s['distinct_2_min']:.4f}) | {s['word_count_mean']:.1f} |"
            )
    lines.append("")
    lines.append("## Verbatim Side-by-Side Replies & `t=0` Top-Delta Tokens (`n = 4`)")
    lines.append("")
    for r in runs:
        lines.append(f"### `{r['id']}` (code donor `{r['code_donor']}`)")
        lines.append(f"> {r['passage']}")
        lines.append("")
        lines.append(f"- **`none` (`alpha=0.0`, `d2={r['conditions']['none']['0.0']['distinct_2']:.2f}`):** {r['conditions']['none']['0.0']['reply']}")
        for ck in STEERED_CONDS:
            top_str = ", ".join(f"`{t['tok']}` ({t['delta']:+.2f})" for t in r["t0_stats"][ck]["top5_delta"])
            lines.append(f"- **`{ck}`** (`t=0` top delta: {top_str})")
            for a_val in ALPHAS:
                c = r["conditions"][ck][str(a_val)]
                lines.append(f"  - `alpha={a_val}` (`d2={c['distinct_2']:.2f}`): {c['reply']}")
        lines.append("")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"[done] Wrote {OUT_JSON.name} and {OUT_MD.name} in {wall:.2f}s", flush=True)


if __name__ == "__main__":
    main()
