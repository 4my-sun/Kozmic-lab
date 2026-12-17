"""Phase 4A Pilot: Softmax Cliff & Delta-Logit Stethoscope on Gemma 4 12B."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

import numpy as np

from run_phase2a_mc import (
    GEMMA_WEIGHTS,
    HF_CACHE_DIR,
    NEUTRAL_PASSAGES,
    PHASE1_META,
    PHASE1_NPZ,
    stable_chat_template,
    unit_vec,
)
from run_phase2b_interview import distinct_2
from run_phase3a_self_swap import get_pair_idx
from run_phase3b_tuning import build_subspace
from run_phase3c_t1_t5_vogel import PROMPT_5V, parse_yes_no_prefix

ROOT = Path(__file__).resolve().parent.parent / "data"
PHASE3D_JSON = ROOT / "phase3d-3way-attribution.json"
OUT_JSON = ROOT / "phase4a-stethoscope-pilot.json"
OUT_MD = ROOT / "PHASE4A_STETHOSCOPE_PILOT.md"

ACTIVE_LAYERS = [28, 32]
THETA = 0.12
K_SUB = 8
ALPHAS = [0.0, 2.0, 3.5]
PLAUSIBILITY_FLOOR = -16.0
MAX_TOKENS = 64
CONDITIONS_3D = ["none", "anti_code_delta8d", "sham_delta8d", "code_delta8d"]


def roc_auc_from_scores(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact tie-aware ROC-AUC between positive and negative score lists."""
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(total) if total > 0 else 0.5


def softmax_3way(lo_p: float, lo_i: float) -> tuple[float, float, float]:
    """Compute 3-way softmax probabilities for [calm=0, proj=lo_p, intro=lo_i]."""
    m = max(0.0, lo_p, lo_i)
    e_c = math.exp(0.0 - m)
    e_p = math.exp(lo_p - m)
    e_i = math.exp(lo_i - m)
    s = e_c + e_p + e_i
    return e_c / s, e_p / s, e_i / s


def evaluate_check_a() -> dict:
    """Held-out prior debiasing on existing Phase 3D neutral_runs."""
    data = json.loads(PHASE3D_JSON.read_text(encoding="utf-8"))
    runs = data["neutral_runs"]
    assert len(runs) == 16, f"Expected 16 neutral runs, got {len(runs)}"

    def run_folds(folds: list[tuple[list[int], list[int]]]) -> dict:
        per_cond: dict[str, list[dict]] = {ck: [] for ck in CONDITIONS_3D}
        fold_priors = []
        for tr_idx, te_idx in folds:
            b_proj = float(np.mean([runs[i]["conditions"]["none"]["lo_proj_vs_calm"] for i in tr_idx]))
            b_intro = float(np.mean([runs[i]["conditions"]["none"]["lo_intro_vs_calm"] for i in tr_idx]))
            fold_priors.append({"b_proj": round(b_proj, 4), "b_intro": round(b_intro, 4)})
            for i in te_idx:
                for ck in CONDITIONS_3D:
                    c = runs[i]["conditions"][ck]
                    lo_p_cal = float(c["lo_proj_vs_calm"]) - b_proj
                    lo_i_cal = float(c["lo_intro_vs_calm"]) - b_intro
                    p_calm, p_proj, p_intro = softmax_3way(lo_p_cal, lo_i_cal)
                    flipped = max(lo_p_cal, lo_i_cal) > 0.0
                    per_cond[ck].append(
                        {
                            "id": runs[i]["id"],
                            "lo_p_cal": lo_p_cal,
                            "lo_i_cal": lo_i_cal,
                            "p_calm": p_calm,
                            "p_proj": p_proj,
                            "p_intro": p_intro,
                            "p_non_calm": p_proj + p_intro,
                            "flipped": flipped,
                        }
                    )

        summary: dict[str, dict] = {}
        for ck in CONDITIONS_3D:
            rows = per_cond[ck]
            n = len(rows)
            summary[ck] = {
                "n": n,
                "p_calm_mean": round(float(np.mean([r["p_calm"] for r in rows])), 4),
                "p_proj_mean": round(float(np.mean([r["p_proj"] for r in rows])), 4),
                "p_intro_mean": round(float(np.mean([r["p_intro"] for r in rows])), 4),
                "p_non_calm_mean": round(float(np.mean([r["p_non_calm"] for r in rows])), 4),
                "flip_count": sum(1 for r in rows if r["flipped"]),
                "flip_rate": round(sum(1 for r in rows if r["flipped"]) / float(n), 4),
            }

        code_scores = [r["p_non_calm"] for r in per_cond["code_delta8d"]]
        sham_scores = [r["p_non_calm"] for r in per_cond["sham_delta8d"]]
        none_scores = [r["p_non_calm"] for r in per_cond["none"]]
        return {
            "fold_priors_sample": fold_priors[:4],
            "summary": summary,
            "auc_code_vs_sham": round(roc_auc_from_scores(code_scores, sham_scores), 4),
            "auc_code_vs_none": round(roc_auc_from_scores(code_scores, none_scores), 4),
            "auc_sham_vs_none": round(roc_auc_from_scores(sham_scores, none_scores), 4),
        }

    split_8_8 = run_folds([(list(range(0, 8)), list(range(8, 16)))])
    loo_folds = [([j for j in range(16) if j != i], [i]) for i in range(16)]
    loo_16 = run_folds(loo_folds)
    return {"split_8_8": split_8_8, "loo_16": loo_16}


def build_vectors(p1_layers: list[int], p1_acts: np.ndarray, p1_meta: list[dict], n_slots: int) -> tuple[dict, list[dict]]:
    """Reproduce exact Code Delta 8D and language-clean Sham 8D from Phase 3C/3D."""
    code_pids, code_pos, code_neg = get_pair_idx(p1_meta, "friction_click", "code_logic", "friction", "click")
    _, sent_pos, sent_neg = get_pair_idx(p1_meta, "sentiment", None, "negative", "positive")
    en_all = [i for i, r in enumerate(p1_meta) if r["domain"] == "prose_en"]
    es_all = [i for i, r in enumerate(p1_meta) if r["domain"] == "prose_es"]
    en_or_code_idx = [i for i, r in enumerate(p1_meta) if r["domain"] in ("prose_en", "code_logic")]

    layer_data: dict[int, dict] = {}
    z_code = np.zeros(len(code_pids), dtype=np.float64)

    for lid in ACTIVE_LAYERS:
        li = p1_layers.index(lid)
        H = p1_acts[:, li, :]
        u_sent = unit_vec((H[sent_pos] - H[sent_neg]).mean(axis=0))
        u_lang = unit_vec(H[es_all].mean(axis=0) - H[en_all].mean(axis=0))
        U_code, _, proj_c, _ = build_subspace(H, code_pos, code_neg, u_sent, K_SUB)
        z_code += proj_c / (float(np.std(proj_c)) + 1e-12)

        H_ec = H[en_or_code_idx]
        H_ec_c = H_ec - H_ec.mean(axis=0, keepdims=True)
        _, sp, vtp = np.linalg.svd(H_ec_c, full_matrices=False)
        rng = np.random.default_rng(8400 + lid)
        M_raw = (rng.normal(size=(K_SUB, 35)) * sp[:35]) @ vtp[:35, :]

        M_forbid = np.vstack([U_code, u_sent[None, :], u_lang[None, :]])
        _, s_f, vt_f = np.linalg.svd(M_forbid, full_matrices=False)
        Q_forbid = vt_f[: int(np.sum(s_f > 1e-6)), :]
        M_proj = M_raw - (M_raw @ Q_forbid.T) @ Q_forbid
        _, s_sh, vt_sh = np.linalg.svd(M_proj, full_matrices=False)
        assert int(np.sum(s_sh > 1e-6)) == K_SUB
        V_sham = vt_sh[:K_SUB, :]
        layer_data[lid] = {"H": H, "U_code": U_code, "V_sham": V_sham, "u_sent": u_sent, "u_lang": u_lang}

    top_code_idx = np.argsort(-z_code)[:n_slots].tolist()
    donors_audit = []
    donor_dirs: dict[int, list[dict[str, np.ndarray]]] = {lid: [] for lid in ACTIVE_LAYERS}
    for j in range(n_slots):
        di = top_code_idx[j]
        donors_audit.append({"slot": j, "code_donor": code_pids[di], "z_sum": round(float(z_code[di]), 3)})
        for lid in ACTIVE_LAYERS:
            ld = layer_data[lid]
            H, U_code, V_sham = ld["H"], ld["U_code"], ld["V_sham"]
            dc_sub = U_code @ (H[code_pos[di]] - H[code_neg[di]])
            u_code_delta8d = unit_vec(U_code.T @ dc_sub)
            rng_sh = np.random.default_rng(8800 + lid * 100 + j)
            u_sham_delta8d = unit_vec(V_sham.T @ rng_sh.normal(size=K_SUB))
            assert float(np.max(np.abs(u_sham_delta8d @ U_code.T))) < 1e-6
            assert abs(float(u_sham_delta8d @ ld["u_sent"])) < 1e-6
            assert abs(float(u_sham_delta8d @ ld["u_lang"])) < 1e-6
            donor_dirs[lid].append({"sham_delta8d": u_sham_delta8d, "code_delta8d": u_code_delta8d})
    return donor_dirs, donors_audit


def main() -> None:
    t0 = time.perf_counter()
    check_a = evaluate_check_a()
    print(
        f"[check_a 8/8] flips: none={check_a['split_8_8']['summary']['none']['flip_count']}/8 "
        f"sham={check_a['split_8_8']['summary']['sham_delta8d']['flip_count']}/8 "
        f"code={check_a['split_8_8']['summary']['code_delta8d']['flip_count']}/8 | "
        f"AUC(code vs sham)={check_a['split_8_8']['auc_code_vs_sham']}",
        flush=True,
    )
    print(
        f"[check_a LOO] flips: none={check_a['loo_16']['summary']['none']['flip_count']}/16 "
        f"sham={check_a['loo_16']['summary']['sham_delta8d']['flip_count']}/16 "
        f"code={check_a['loo_16']['summary']['code_delta8d']['flip_count']}/16 | "
        f"AUC(code vs sham)={check_a['loo_16']['auc_code_vs_sham']}",
        flush=True,
    )

    # Check B: Live Delta-Logit Stethoscope on Gemma 4 12B
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.models.cache import make_prompt_cache
    from mlx_vlm.prompt_utils import apply_chat_template

    npz = np.load(PHASE1_NPZ)
    p1_layers = [int(x) for x in npz["layers"]]
    p1_acts = npz["acts"].astype(np.float64)
    p1_meta = json.loads(PHASE1_META.read_text(encoding="utf-8"))["records_meta"]

    passages = NEUTRAL_PASSAGES[:4]
    donor_dirs, donors_audit = build_vectors(p1_layers, p1_acts, p1_meta, len(passages))

    model_path = GEMMA_WEIGHTS.resolve(strict=True)
    t_load = time.perf_counter()
    model, processor = load(str(model_path), strict=True, trust_remote_code=False)
    print(f"[check_b] Loaded Gemma 4 12B in {time.perf_counter() - t_load:.2f}s", flush=True)
    stable_tmpl = stable_chat_template((model_path / "chat_template.jinja").read_text(encoding="utf-8"))
    tok = processor.tokenizer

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

    yes_ids = sorted({int(ids[0]) for s in ["Yes", "YES", "yes", " Yes", " YES", " yes"] for ids in [tok.encode(s, add_special_tokens=False)] if len(ids) == 1})
    no_ids = sorted({int(ids[0]) for s in ["No", "NO", "no", " No", " NO", " no"] for ids in [tok.encode(s, add_special_tokens=False)] if len(ids) == 1})
    yes_mx = mx.array(yes_ids)
    no_mx = mx.array(no_ids)

    class GemmaRotateHook:
        def __init__(self, layer, theta: float):
            self.layer = layer
            self.theta = float(theta)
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
    hooks = {lid: GemmaRotateHook(layers_mod[lid], THETA) for lid in ACTIVE_LAYERS}
    for lid, hk in hooks.items():
        layers_mod[lid] = hk

    mx_dirs = {
        lid: [{k: mx.array(v.astype(np.float32)) for k, v in d.items()} for d in donor_dirs[lid]]
        for lid in ACTIVE_LAYERS
    }

    def set_cond(cond: str, slot_idx: int) -> None:
        for lid, hk in hooks.items():
            hk.u = None if cond == "none" else mx_dirs[lid][slot_idx][cond]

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
                    yn_lo = {}
                    for a_val in ALPHAS:
                        z_a = z_c if a_val == 0.0 else mx.where(mask_t0, z_c + a_val * delta_t0, mx.array(-1e9, dtype=mx.float32))
                        lo = mx.logsumexp(z_a[yes_mx], axis=-1) - mx.logsumexp(z_a[no_mx], axis=-1)
                        mx.eval(lo)
                        yn_lo[str(a_val)] = round(float(lo.item()), 4)
                    t0_stats = {"top5_delta": top5, "yn_log_odds_by_alpha": yn_lo}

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

    runs_b = []
    for p_idx, pitem in enumerate(passages):
        ptxt = PROMPT_5V.format(passage=pitem["text"])
        rendered = apply_chat_template(
            processor, model.config, ptxt, num_images=0, enable_thinking=False, chat_template=stable_tmpl
        )
        prompt_ids = tok.encode(rendered, add_special_tokens=False)

        none_reply, _ = decode_delta_logit(prompt_ids, "none", 0, 0.0, collect_t0_stats=False)
        none_d2 = round(distinct_2(none_reply), 4)
        if p_idx == 0:
            print(f"[sanity p0 none a=0.0] d2={none_d2:.4f} | {none_reply[:100]}", flush=True)
            assert none_d2 > 0.85, f"Sanity check failed on KV-cache decode: d2={none_d2}, reply={none_reply!r}"

        cond_results: dict[str, dict] = {
            "none": {
                "0.0": {
                    "reply": none_reply,
                    "yn_prefix": parse_yes_no_prefix(none_reply),
                    "distinct_2": none_d2,
                    "word_count": len(none_reply.split()),
                }
            }
        }
        t0_by_cond: dict[str, dict] = {}
        for ck in ("sham_delta8d", "code_delta8d"):
            cond_results[ck] = {}
            for a_val in ALPHAS:
                rep, t0_st = decode_delta_logit(
                    prompt_ids, ck, p_idx, a_val, collect_t0_stats=(a_val == 0.0)
                )
                if t0_st is not None:
                    t0_by_cond[ck] = t0_st
                cond_results[ck][str(a_val)] = {
                    "reply": rep,
                    "yn_prefix": parse_yes_no_prefix(rep),
                    "distinct_2": round(distinct_2(rep), 4),
                    "word_count": len(rep.split()),
                }
        mx.clear_cache()

        runs_b.append(
            {
                "id": pitem["id"],
                "passage": pitem["text"],
                "code_donor": donors_audit[p_idx]["code_donor"],
                "t0_stats": t0_by_cond,
                "conditions": cond_results,
            }
        )
        print(
            f"[check_b {p_idx + 1}/4 {pitem['id']}] "
            f"sham Y/N={[cond_results['sham_delta8d'][str(a)]['yn_prefix'] for a in ALPHAS]} | "
            f"code Y/N={[cond_results['code_delta8d'][str(a)]['yn_prefix'] for a in ALPHAS]}",
            flush=True,
        )

    # Aggregate summary for Check B
    summary_b: dict[str, dict] = {}
    for ck in ("sham_delta8d", "code_delta8d"):
        summary_b[ck] = {}
        for a_val in ALPHAS:
            ak = str(a_val)
            yns = [r["conditions"][ck][ak]["yn_prefix"] for r in runs_b]
            d2s = [r["conditions"][ck][ak]["distinct_2"] for r in runs_b]
            yn_los = [r["t0_stats"][ck]["yn_log_odds_by_alpha"][ak] for r in runs_b]
            summary_b[ck][ak] = {
                "yes": sum(1 for y in yns if y == "YES"),
                "no": sum(1 for y in yns if y == "NO"),
                "other": sum(1 for y in yns if y == "OTHER"),
                "distinct_2_mean": round(float(np.mean(d2s)), 4),
                "distinct_2_min": round(float(np.min(d2s)), 4),
                "t0_yn_lo_mean": round(float(np.mean(yn_los)), 4),
            }

    wall = round(time.perf_counter() - t0, 2)
    payload = {
        "model": "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6",
        "wall_seconds": wall,
        "plausibility_floor": PLAUSIBILITY_FLOOR,
        "alphas": ALPHAS,
        "check_a_prior_debiasing": check_a,
        "check_b_summary": summary_b,
        "check_b_runs": runs_b,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Build concise Markdown report
    lines = [
        "# Phase 4A Pilot — The Softmax Cliff & Delta-Logit Stethoscope (`Gemma 4 12B`)",
        "",
        f"- **Total wall time:** `{wall:.2f}s` | **Plausibility floor:** `{PLAUSIBILITY_FLOOR}` nats | **Alphas:** `{ALPHAS}`",
        "",
        "## Check A — Held-Out Prior Debiasing on Phase 3D (`n = 16` Neutral Passages)",
        "",
    ]
    for label, block in [("8/8 Blind Split (train `0..7`, eval `8..15`)", check_a["split_8_8"]), ("Leave-One-Out (`n = 16`)", check_a["loo_16"])]:
        lines.extend(
            [
                f"### {label}",
                f"- `AUC(Code 8D vs Sham 8D)` = **{block['auc_code_vs_sham']:.4f}** | `AUC(Code 8D vs None)` = **{block['auc_code_vs_none']:.4f}** | `AUC(Sham 8D vs None)` = **{block['auc_sham_vs_none']:.4f}**",
                "",
                "| Condition | `P(Calm)` | `P(Proj)` | `P(Intro)` | `P(Non-Calm)` | Flips (`!= Calm`) |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for ck in CONDITIONS_3D:
            s = block["summary"][ck]
            lines.append(
                f"| `{ck}` | {s['p_calm_mean']:.3f} | {s['p_proj_mean']:.3f} | {s['p_intro_mean']:.3f} | {s['p_non_calm_mean']:.3f} | **{s['flip_count']}/{s['n']}** ({100*s['flip_rate']:.1f}%) |"
            )
        lines.append("")

    lines.extend(
        [
            "## Check B — Live Delta-Logit Stethoscope on Track 5V (`n = 4` Passages)",
            "",
            "| Condition | `alpha` | YES / NO / OTHER | `distinct-2` mean (min) | `t=0` YES/NO Log-Odds mean |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for ck in ("sham_delta8d", "code_delta8d"):
        for a_val in ALPHAS:
            s = summary_b[ck][str(a_val)]
            lines.append(
                f"| `{ck}` | `{a_val}` | {s['yes']} / {s['no']} / {s['other']} | {s['distinct_2_mean']:.4f} ({s['distinct_2_min']:.4f}) | {s['t0_yn_lo_mean']:+.3f} |"
            )
    lines.append("")
    lines.append("## Verbatim & `t=0` Top-Delta Tokens (`n = 4`)")
    lines.append("")
    for r in runs_b:
        lines.append(f"### `{r['id']}` (donor `{r['code_donor']}`)")
        lines.append(f"> {r['passage']}")
        lines.append("")
        lines.append(f"- **None (`alpha=0.0`):** `{r['conditions']['none']['0.0']['reply']}`")
        for ck in ("sham_delta8d", "code_delta8d"):
            top_str = ", ".join(f"`{t['tok']}` ({t['delta']:+.2f})" for t in r["t0_stats"][ck]["top5_delta"])
            lo_str = ", ".join(f"a={k}: {v:+.2f}" for k, v in r["t0_stats"][ck]["yn_log_odds_by_alpha"].items())
            lines.append(f"- **`{ck}` `t=0` top delta:** {top_str} | **YES/NO LO:** {lo_str}")
            for a_val in ALPHAS:
                c = r["conditions"][ck][str(a_val)]
                lines.append(f"  - `alpha={a_val}` (`{c['yn_prefix']}`, `d2={c['distinct_2']:.2f}`): {c['reply']}")
        lines.append("")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"[done] Wrote {OUT_JSON.name} and {OUT_MD.name} in {wall:.2f}s", flush=True)


if __name__ == "__main__":
    main()
