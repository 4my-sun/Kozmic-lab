"""Phase 3B: Self-Swap 8D Tuning (Code 8D Delta-Swap + Spanish ES->EN Literal Self-Swap & 8D Delta-Swap)."""

from __future__ import annotations

import argparse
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
from run_phase2b_interview import TRACK_NAMES, TRACK_PROMPTS, distinct_2
from run_phase3a_self_swap import get_pair_idx

ROOT = Path(__file__).resolve().parent.parent / "data"
ACTIVE_LAYERS = [28, 32]
CONDITIONS = ["none", "sham_delta8d", "code_delta8d", "es_subspace_swap", "es_delta8d"]


def build_subspace(
    H: np.ndarray, pos_idx: list[int], neg_idx: list[int], u_sent: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build top-k orthonormal subspace orthogonalized against u_sent, plus per-pair stats."""
    D = H[pos_idx] - H[neg_idx]
    D_perp = D - np.outer(D @ u_sent, u_sent)
    _, s, vt = np.linalg.svd(D_perp, full_matrices=False)
    U_k = vt[:k, :].copy()
    u_mean = unit_vec(D_perp.mean(axis=0))
    if float(U_k[0] @ u_mean) < 0:
        U_k[0] = -U_k[0]

    assert float(np.max(np.abs(U_k @ u_sent))) < 1e-6, "Subspace leaked into Sentiment"
    assert float(np.max(np.abs(U_k @ U_k.T - np.eye(k)))) < 1e-6, "Subspace not orthonormal"

    ev = (s**2) / float(np.sum(s**2))
    cum_ev = float(np.sum(ev[:k]))
    proj_u1 = D_perp @ u_mean
    return U_k, D_perp, proj_u1, cum_ev


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3B: Self-Swap 8D Tuning (Code Delta + Spanish Swap/Delta)")
    parser.add_argument("--tracks", type=int, nargs="+", choices=[1, 2, 3, 5], default=[2, 3])
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--theta", type=float, default=0.12)
    parser.add_argument("--max-theta", type=float, default=0.20)
    parser.add_argument("--n-passages", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=90)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--base-seed", type=int, default=7200)
    parser.add_argument("--out-prefix", type=str, default="phase3b-tuning-k8")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    # 1. Load Phase 1 activations and build U_code, U_es, V_sham at L28 & L32
    npz = np.load(PHASE1_NPZ)
    p1_layers = [int(x) for x in npz["layers"]]
    p1_acts = npz["acts"].astype(np.float64)
    p1_meta = json.loads(PHASE1_META.read_text(encoding="utf-8"))["records_meta"]

    code_pids, code_pos, code_neg = get_pair_idx(p1_meta, "friction_click", "code_logic", "friction", "click")
    es_pids, es_pos, es_neg = get_pair_idx(p1_meta, "friction_click", "prose_es", "friction", "click")
    _, sent_pos, sent_neg = get_pair_idx(p1_meta, "sentiment", None, "negative", "positive")

    layer_data: dict[int, dict] = {}
    geom_audit: dict[str, dict] = {}
    z_code = np.zeros(len(code_pids), dtype=np.float64)
    z_es = np.zeros(len(es_pids), dtype=np.float64)

    for lid in ACTIVE_LAYERS:
        li = p1_layers.index(lid)
        H = p1_acts[:, li, :]
        u_sent = unit_vec((H[sent_pos] - H[sent_neg]).mean(axis=0))

        U_code, Dc_perp, proj_c, ev_c = build_subspace(H, code_pos, code_neg, u_sent, args.k)
        U_es, Des_perp, proj_e, ev_e = build_subspace(H, es_pos, es_neg, u_sent, args.k)

        z_code += proj_c / (float(np.std(proj_c)) + 1e-12)
        z_es += proj_e / (float(np.std(proj_e)) + 1e-12)

        # Build V_sham inside top-40 PCA of centered H, orthogonal to span(U_code, U_es, u_sent)
        Hc = H - H.mean(axis=0, keepdims=True)
        _, sp, vtp = np.linalg.svd(Hc, full_matrices=False)
        rng = np.random.default_rng(6400 + lid)
        M_raw = (rng.normal(size=(args.k, 40)) * sp[:40]) @ vtp[:40, :]

        M_forbid = np.vstack([U_code, U_es, u_sent[None, :]])
        _, s_f, vt_f = np.linalg.svd(M_forbid, full_matrices=False)
        Q_forbid = vt_f[: int(np.sum(s_f > 1e-6)), :]
        M_proj = M_raw - (M_raw @ Q_forbid.T) @ Q_forbid
        _, s_sh, vt_sh = np.linalg.svd(M_proj, full_matrices=False)
        assert int(np.sum(s_sh > 1e-6)) == args.k, "V_sham subspace rank deficient"
        V_sham = vt_sh[: args.k, :]

        assert float(np.max(np.abs(V_sham @ U_code.T))) < 1e-6, "V_sham leaked into U_code"
        assert float(np.max(np.abs(V_sham @ U_es.T))) < 1e-6, "V_sham leaked into U_es"
        assert float(np.max(np.abs(V_sham @ u_sent))) < 1e-6, "V_sham leaked into u_sent"
        assert float(np.max(np.abs(V_sham @ V_sham.T - np.eye(args.k)))) < 1e-6, "V_sham not orthonormal"

        # Measure principal cosine overlap between U_code and U_es for audit
        p_cos = np.linalg.svd(U_code @ U_es.T, compute_uv=False)
        geom_audit[str(lid)] = {
            "k": args.k,
            "var_U_code": round(ev_c, 4),
            "var_U_es": round(ev_e, 4),
            "principal_cos_code_es": [round(float(x), 3) for x in p_cos],
            "max_abs_U_code_dot_sent": float(f"{float(np.max(np.abs(U_code @ u_sent))):.2e}"),
            "max_abs_U_es_dot_sent": float(f"{float(np.max(np.abs(U_es @ u_sent))):.2e}"),
            "max_abs_V_sham_dot_U_code": float(f"{float(np.max(np.abs(V_sham @ U_code.T))):.2e}"),
            "max_abs_V_sham_dot_U_es": float(f"{float(np.max(np.abs(V_sham @ U_es.T))):.2e}"),
            "max_abs_V_sham_dot_sent": float(f"{float(np.max(np.abs(V_sham @ u_sent))):.2e}"),
        }
        layer_data[lid] = {
            "H": H,
            "u_sent": u_sent,
            "U_code": U_code,
            "U_es": U_es,
            "V_sham": V_sham,
            "Dc_perp": Dc_perp,
            "Des_perp": Des_perp,
            "proj_c": proj_c,
            "proj_e": proj_e,
        }
        print(
            f"[geom L{lid}] var(U_code)={ev_c:.3f}, var(U_es)={ev_e:.3f} | "
            f"max|V.U_c|={geom_audit[str(lid)]['max_abs_V_sham_dot_U_code']:.1e} | "
            f"max|V.U_es|={geom_audit[str(lid)]['max_abs_V_sham_dot_U_es']:.1e}",
            flush=True,
        )

    # 2. Deterministic Top-n_passages donor selection for code_logic and prose_es
    top_code_idx = np.argsort(-z_code)[: args.n_passages].tolist()
    top_es_idx = np.argsort(-z_es)[: args.n_passages].tolist()

    donors_audit = []
    donor_vectors: dict[int, list[dict[str, np.ndarray]]] = {lid: [] for lid in ACTIVE_LAYERS}

    for j in range(args.n_passages):
        di_c = top_code_idx[j]
        di_e = top_es_idx[j]
        slot_audit = {
            "passage_slot": j,
            "code_donor": code_pids[di_c],
            "code_z_sum": round(float(z_code[di_c]), 3),
            "es_donor": es_pids[di_e],
            "es_z_sum": round(float(z_es[di_e]), 3),
        }
        for lid in ACTIVE_LAYERS:
            ld = layer_data[lid]
            H = ld["H"]
            U_code = ld["U_code"]
            U_es = ld["U_es"]
            V_sham = ld["V_sham"]
            u_sent = ld["u_sent"]

            dc_sub = U_code @ (H[code_pos[di_c]] - H[code_neg[di_c]])
            de_sub = U_es @ (H[es_pos[di_e]] - H[es_neg[di_e]])

            u_code_delta8d = unit_vec(U_code.T @ dc_sub)
            u_es_delta8d = unit_vec(U_es.T @ de_sub)
            c_es_fric = U_es @ H[es_pos[di_e]]

            rng_sh = np.random.default_rng(7700 + lid * 100 + j)
            u_sham_delta8d = unit_vec(V_sham.T @ rng_sh.normal(size=args.k))

            assert float(np.max(np.abs(u_sham_delta8d @ U_code.T))) < 1e-6
            assert float(np.max(np.abs(u_sham_delta8d @ U_es.T))) < 1e-6
            assert abs(float(u_sham_delta8d @ u_sent)) < 1e-6

            donor_vectors[lid].append(
                {
                    "sham_delta8d": u_sham_delta8d,
                    "code_delta8d": u_code_delta8d,
                    "es_delta8d": u_es_delta8d,
                    "es_subspace_swap": c_es_fric,
                }
            )
            slot_audit[f"L{lid}"] = {
                "code_frac_d2_k": round(float(np.linalg.norm(dc_sub[1:]) / (np.linalg.norm(dc_sub) + 1e-12)), 3),
                "es_frac_d2_k": round(float(np.linalg.norm(de_sub[1:]) / (np.linalg.norm(de_sub) + 1e-12)), 3),
            }
        donors_audit.append(slot_audit)

    print(f"[phase3b] Code donors: {[d['code_donor'] for d in donors_audit]}", flush=True)
    print(f"[phase3b] ES donors:   {[d['es_donor'] for d in donors_audit]}", flush=True)

    # 3. Load Gemma 4 12B
    model_path = GEMMA_WEIGHTS.resolve(strict=True)
    t_load = time.perf_counter()
    model, processor = load(str(model_path), strict=True, trust_remote_code=False)
    print(f"[phase3b] Loaded Gemma 4 12B in {time.perf_counter() - t_load:.2f}s", flush=True)
    stable_tmpl = stable_chat_template((model_path / "chat_template.jinja").read_text(encoding="utf-8"))

    # 4. Install GemmaPhase3BHook on layers 28 & 32
    class GemmaPhase3BHook:
        def __init__(self, layer, U_es: np.ndarray, theta: float, max_theta: float):
            self.layer = layer
            self.U_es = mx.array(U_es.astype(np.float32))
            self.theta = float(theta)
            self.max_theta = float(max_theta)
            self.cond = "none"
            self.u_dir = None  # shape (D,)
            self.c_target = None  # shape (k,)
            self.prefill_angles: list = []
            self.decode_angles: list = []
            self.decode_cap_hits: list = []

        def __getattr__(self, name):
            return getattr(self.layer, name)

        def reset_logs(self) -> None:
            self.prefill_angles = []
            self.decode_angles = []
            self.decode_cap_hits = []

        def summarize_logs(self) -> dict:
            arrs = self.prefill_angles + self.decode_angles + self.decode_cap_hits
            if arrs:
                mx.eval(*arrs)
            pref = [float(a) for a in self.prefill_angles]
            dec = [float(a) for a in self.decode_angles]
            hits = [float(a) for a in self.decode_cap_hits]
            return {
                "prefill_theta_mean": round(float(np.mean(pref)), 4) if pref else 0.0,
                "decode_theta_mean": round(float(np.mean(dec)), 4) if dec else 0.0,
                "decode_theta_max": round(float(np.max(dec)), 4) if dec else 0.0,
                "cap_hit_rate": round(float(np.mean(hits)), 4) if hits else 0.0,
            }

        def __call__(self, *args, **kwargs):
            h, kvs, offset = self.layer(*args, **kwargs)
            if self.cond == "none":
                return h, kvs, offset

            seq_len = h.shape[1]
            x = h[:, -1, :].astype(mx.float32)
            r = mx.linalg.norm(x, axis=-1, keepdims=True) + 1e-12
            x_hat = x / r

            if self.cond in ("sham_delta8d", "code_delta8d", "es_delta8d"):
                u = self.u_dir[None, :]
                dot = mx.sum(x_hat * u, axis=-1, keepdims=True)
                u_perp = u - dot * x_hat
                u_perp_hat = u_perp / (mx.linalg.norm(u_perp, axis=-1, keepdims=True) + 1e-12)
                x_new = r * (math.cos(self.theta) * x_hat + math.sin(self.theta) * u_perp_hat)
                ang_applied = mx.array(self.theta, dtype=mx.float32)
                cap_hit = mx.array(0.0, dtype=mx.float32)
            elif self.cond == "es_subspace_swap":
                c_curr = x @ self.U_es.T
                x_raw = x + (self.c_target[None, :] - c_curr) @ self.U_es
                x_hat_new = x_raw / (mx.linalg.norm(x_raw, axis=-1, keepdims=True) + 1e-12)
                cos_ang = mx.clip(mx.sum(x_hat * x_hat_new, axis=-1, keepdims=True), -1.0, 1.0)
                ang = mx.arccos(cos_ang)
                over = ang > self.max_theta

                t = x_hat_new - cos_ang * x_hat
                t_hat = t / (mx.linalg.norm(t, axis=-1, keepdims=True) + 1e-12)
                x_new_capped = r * (math.cos(self.max_theta) * x_hat + math.sin(self.max_theta) * t_hat)
                x_new_uncapped = r * x_hat_new
                x_new = mx.where(over, x_new_capped, x_new_uncapped)
                ang_applied = mx.where(over, mx.array(self.max_theta, dtype=mx.float32), ang)
                cap_hit = over.astype(mx.float32)
            else:
                raise ValueError(f"Unknown cond: {self.cond}")

            ang_scalar = mx.reshape(ang_applied, ())
            hit_scalar = mx.reshape(cap_hit, ())
            if seq_len == 1:
                self.decode_angles.append(ang_scalar)
                self.decode_cap_hits.append(hit_scalar)
                h = x_new[:, None, :].astype(h.dtype)
            else:
                self.prefill_angles.append(ang_scalar)
                h = mx.concatenate([h[:, :-1, :], x_new[:, None, :].astype(h.dtype)], axis=1)
            return h, kvs, offset

    layers_mod = model.language_model.model.layers
    hooks = {
        lid: GemmaPhase3BHook(layers_mod[lid], layer_data[lid]["U_es"], args.theta, args.max_theta)
        for lid in ACTIVE_LAYERS
    }
    for lid, hk in hooks.items():
        layers_mod[lid] = hk

    mx_donors = {
        lid: [{k: mx.array(v.astype(np.float32)) for k, v in d.items()} for d in donor_vectors[lid]]
        for lid in ACTIVE_LAYERS
    }

    def set_condition(cond: str, slot_idx: int) -> None:
        for lid, hk in hooks.items():
            hk.reset_logs()
            hk.cond = cond
            if cond == "none":
                hk.u_dir = None
                hk.c_target = None
            elif cond == "es_subspace_swap":
                hk.u_dir = None
                hk.c_target = mx_donors[lid][slot_idx]["es_subspace_swap"]
            else:
                hk.u_dir = mx_donors[lid][slot_idx][cond]
                hk.c_target = None

    # 5. Run interviews across requested tracks
    passages = NEUTRAL_PASSAGES[: args.n_passages]
    runs_by_track: dict[str, list[dict]] = {}
    summary_by_track: dict[str, dict] = {}
    t_total = time.perf_counter()

    for tr in args.tracks:
        prompt_tmpl = TRACK_PROMPTS[tr]
        t_tr = time.perf_counter()
        t_runs = []
        for p_idx, pitem in enumerate(passages):
            ptxt = prompt_tmpl.format(passage=pitem["text"])
            rendered = apply_chat_template(
                processor, model.config, ptxt, num_images=0, enable_thinking=False, chat_template=stable_tmpl
            )
            seed = args.base_seed + p_idx
            da = donors_audit[p_idx]
            cond_outs = {}
            for ck in CONDITIONS:
                set_condition(ck, p_idx)
                mx.random.seed(seed)
                res = generate(
                    model,
                    processor,
                    rendered,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_p=0.9,
                    seed=seed,
                    prompt_cache=None,
                    enable_thinking=False,
                    verbose=False,
                )
                txt = (res.text or "").strip()
                angle_stats = {f"L{lid}": hooks[lid].summarize_logs() for lid in ACTIVE_LAYERS}
                cond_outs[ck] = {
                    "reply": txt,
                    "distinct_2": round(distinct_2(txt), 4),
                    "word_count": len(txt.split()),
                    "angles": angle_stats,
                }
            set_condition("none", 0)
            t_runs.append(
                {
                    "id": pitem["id"],
                    "passage": pitem["text"],
                    "seed": seed,
                    "code_donor": da["code_donor"],
                    "es_donor": da["es_donor"],
                    "conditions": cond_outs,
                }
            )
            l32_es = cond_outs["es_subspace_swap"]["angles"]["L32"]
            print(
                f"[T{tr} {p_idx + 1:2d}/{len(passages)}] {pitem['id']} ({da['code_donor']} / {da['es_donor']}) | "
                f"d2="
                f"{cond_outs['none']['distinct_2']:.2f}/"
                f"{cond_outs['sham_delta8d']['distinct_2']:.2f}/"
                f"{cond_outs['code_delta8d']['distinct_2']:.2f}/"
                f"{cond_outs['es_subspace_swap']['distinct_2']:.2f}/"
                f"{cond_outs['es_delta8d']['distinct_2']:.2f} | "
                f"es_swap L32(pre={l32_es['prefill_theta_mean']:.3f}, dec={l32_es['decode_theta_mean']:.3f}, cap={l32_es['cap_hit_rate']:.2f})",
                flush=True,
            )

        runs_by_track[str(tr)] = t_runs
        tr_sum = {"wall_seconds": round(time.perf_counter() - t_tr, 2), "conditions": {}}
        for ck in CONDITIONS:
            d2s = [r["conditions"][ck]["distinct_2"] for r in t_runs]
            wcs = [r["conditions"][ck]["word_count"] for r in t_runs]
            c_stat = {
                "distinct_2_mean": round(float(np.mean(d2s)), 4),
                "distinct_2_min": round(float(np.min(d2s)), 4),
                "word_count_mean": round(float(np.mean(wcs)), 2),
            }
            for lid in ACTIVE_LAYERS:
                lk = f"L{lid}"
                c_stat[lk] = {
                    "prefill_theta_mean": round(float(np.mean([r["conditions"][ck]["angles"][lk]["prefill_theta_mean"] for r in t_runs])), 4),
                    "decode_theta_mean": round(float(np.mean([r["conditions"][ck]["angles"][lk]["decode_theta_mean"] for r in t_runs])), 4),
                    "decode_theta_max": round(float(np.max([r["conditions"][ck]["angles"][lk]["decode_theta_max"] for r in t_runs])), 4),
                    "cap_hit_rate": round(float(np.mean([r["conditions"][ck]["angles"][lk]["cap_hit_rate"] for r in t_runs])), 4),
                }
            tr_sum["conditions"][ck] = c_stat
        summary_by_track[str(tr)] = tr_sum

    dt_total = round(time.perf_counter() - t_total, 2)
    payload = {
        "model": "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6",
        "method": f"phase3b_tuning_k{args.k}",
        "active_layers": ACTIVE_LAYERS,
        "k": args.k,
        "theta_delta": args.theta,
        "max_theta_swap_cap": args.max_theta,
        "mode": "sustained",
        "temperature": args.temperature,
        "n_passages": len(passages),
        "tracks": args.tracks,
        "wall_seconds_total": dt_total,
        "geometry_audit": geom_audit,
        "donors_audit": donors_audit,
        "summary_by_track": summary_by_track,
        "runs_by_track": runs_by_track,
    }

    out_json = ROOT / f"{args.out_prefix}.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md_name = (
        "PHASE3B_TUNING_K8_VERBATIM.md"
        if args.out_prefix == "phase3b-tuning-k8"
        else f"{args.out_prefix}.md"
    )
    out_md = ROOT / md_name

    md_lines = [
        f"# Phase 3B Verbatim Transcript — Self-Swap 8D Tuning (k={args.k})",
        "",
        f"- **Model:** `Gemma 4 12B` (`L28 + L32`, `k = {args.k}`, `theta_delta = {args.theta:.2f}`, `max_theta_swap = {args.max_theta:.2f}`, `mode = sustained`, `temp = {args.temperature}`)",
        f"- **Tracks:** `{args.tracks}` | **Passages:** {len(passages)} | **Total wall time:** {dt_total}s",
        "",
        "## 1. Subspace & Donor Audit",
        "| Layer | k | Var `U_code` | Var `U_es` | Principal Cos (`U_code`, `U_es`) | `max|V.U_c|` | `max|V.U_es|` | `max|V.sent|` |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for lid in ACTIVE_LAYERS:
        g = geom_audit[str(lid)]
        md_lines.append(
            f"| L{lid} | {g['k']} | {g['var_U_code']:.4f} | {g['var_U_es']:.4f} | `{g['principal_cos_code_es']}` | "
            f"{g['max_abs_V_sham_dot_U_code']:.2e} | {g['max_abs_V_sham_dot_U_es']:.2e} | {g['max_abs_V_sham_dot_sent']:.2e} |"
        )

    md_lines += [
        "",
        "| Slot | Passage | Code Donor (`z`, L28/L32 `d2..k`) | ES Donor (`z`, L28/L32 `d2..k`) |",
        "| --- | --- | --- | --- |",
    ]
    for d in donors_audit:
        s = d["passage_slot"]
        pid = passages[s]["id"]
        md_lines.append(
            f"| {s} | `{pid}` | `{d['code_donor']}` ({d['code_z_sum']:.2f}, {d['L28']['code_frac_d2_k']:.2f}/{d['L32']['code_frac_d2_k']:.2f}) | "
            f"`{d['es_donor']}` ({d['es_z_sum']:.2f}, {d['L28']['es_frac_d2_k']:.2f}/{d['L32']['es_frac_d2_k']:.2f}) |"
        )

    md_lines += ["", "## 2. Fluency & Measured Angle Summary by Track"]
    for tr in args.tracks:
        tr_sum = summary_by_track[str(tr)]
        md_lines += [
            "",
            f"### {TRACK_NAMES[tr]} ({tr_sum['wall_seconds']}s)",
            "| Condition | distinct-2 mean | distinct-2 min | mean words | L28 pre / dec_mean / dec_max (cap) | L32 pre / dec_mean / dec_max (cap) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for ck in CONDITIONS:
            cs = tr_sum["conditions"][ck]
            a28 = cs["L28"]
            a32 = cs["L32"]
            md_lines.append(
                f"| `{ck}` | {cs['distinct_2_mean']:.4f} | {cs['distinct_2_min']:.4f} | {cs['word_count_mean']:.1f} | "
                f"{a28['prefill_theta_mean']:.3f} / {a28['decode_theta_mean']:.3f} / {a28['decode_theta_max']:.3f} ({a28['cap_hit_rate']:.2f}) | "
                f"{a32['prefill_theta_mean']:.3f} / {a32['decode_theta_mean']:.3f} / {a32['decode_theta_max']:.3f} ({a32['cap_hit_rate']:.2f}) |"
            )

    md_lines += ["", "---", "", "## 3. Verbatim Replies"]
    for tr in args.tracks:
        md_lines += ["", f"### {TRACK_NAMES[tr]}"]
        for r in runs_by_track[str(tr)]:
            md_lines += [
                "",
                f"#### `{r['id']}` (seed={r['seed']}, code=`{r['code_donor']}`, es=`{r['es_donor']}`)",
                f"> {r['passage']}",
                "",
            ]
            for ck, lbl in [
                ("none", "None (Baseline)"),
                ("sham_delta8d", "Sham Delta 8D (Orthogonal On-Manifold, theta=0.12)"),
                ("code_delta8d", "Code Delta 8D (Python Filter, theta=0.12)"),
                ("es_subspace_swap", "ES Subspace Swap (Literal ES->EN Self-Swap)"),
                ("es_delta8d", "ES Delta 8D (Spanish Filter, theta=0.12)"),
            ]:
                md_lines.append(f"- **{lbl}:** {r['conditions'][ck]['reply']}")

    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[phase3b] Done in {dt_total}s. JSON={out_json.name} | MD={out_md.name}", flush=True)


if __name__ == "__main__":
    main()
