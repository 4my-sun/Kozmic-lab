"""Phase 3A: Multidimensional Gemma -> Gemma Subspace Self-Swap (k=8) across Tracks 1, 2, 3, 5."""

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

ROOT = Path(__file__).resolve().parent.parent / "data"
ACTIVE_LAYERS = [28, 32]
CONDITIONS = ["none", "click_swap", "sham_swap", "friction_swap"]


def get_pair_idx(
    meta: list[dict], axis: str, domain: str | None, pos_pole: str, neg_pole: str
) -> tuple[list[str], list[int], list[int]]:
    by_pair: dict[str, dict[str, int]] = {}
    for idx, r in enumerate(meta):
        if r["axis"] == axis and (domain is None or r["domain"] == domain) and r["pole"] in (pos_pole, neg_pole):
            by_pair.setdefault(r["pair_id"], {})[r["pole"]] = idx
    pids, p_idx, n_idx = [], [], []
    for pid in sorted(by_pair):
        d = by_pair[pid]
        if pos_pole in d and neg_pole in d:
            pids.append(pid)
            p_idx.append(d[pos_pole])
            n_idx.append(d[neg_pole])
    return pids, p_idx, n_idx


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3A: 8D Subspace Self-Swap (Gemma -> Gemma)")
    parser.add_argument("--tracks", type=int, nargs="+", choices=[1, 2, 3, 5], default=[1, 2, 3, 5])
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--max-theta", type=float, default=0.20)
    parser.add_argument("--n-passages", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=90)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--base-seed", type=int, default=7200)
    parser.add_argument("--out-prefix", type=str, default="phase3a-self-swap-k8")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    # 1. Load Phase 1 activations and build code-only k-D Friction subspace U_k & orthogonal sham V_k
    npz = np.load(PHASE1_NPZ)
    p1_layers = [int(x) for x in npz["layers"]]
    p1_acts = npz["acts"].astype(np.float64)
    p1_meta = json.loads(PHASE1_META.read_text(encoding="utf-8"))["records_meta"]

    code_pids, code_pos, code_neg = get_pair_idx(p1_meta, "friction_click", "code_logic", "friction", "click")
    _, sent_pos, sent_neg = get_pair_idx(p1_meta, "sentiment", None, "negative", "positive")

    subspaces: dict[int, dict[str, np.ndarray]] = {}
    geom_audit: dict[str, dict] = {}
    z_scores = np.zeros(len(code_pids), dtype=np.float64)
    per_layer_pair_stats: dict[int, list[dict]] = {lid: [] for lid in ACTIVE_LAYERS}

    for lid in ACTIVE_LAYERS:
        li = p1_layers.index(lid)
        H = p1_acts[:, li, :]
        u_sent = unit_vec((H[sent_pos] - H[sent_neg]).mean(axis=0))

        Dc = H[code_pos] - H[code_neg]
        Dc_perp = Dc - np.outer(Dc @ u_sent, u_sent)
        _, s_dc, vt_dc = np.linalg.svd(Dc_perp, full_matrices=False)
        U_k = vt_dc[: args.k, :]

        # Ensure consistent sign of PC1 along mean Dc_perp
        u_mean = unit_vec(Dc_perp.mean(axis=0))
        if float(U_k[0] @ u_mean) < 0:
            U_k[0] = -U_k[0]

        assert float(np.max(np.abs(U_k @ u_sent))) < 1e-6, "U_k leaked into Sentiment"
        assert float(np.max(np.abs(U_k @ U_k.T - np.eye(args.k)))) < 1e-6, "U_k not orthonormal"

        # Build on-manifold k-D orthogonal sham subspace V_k inside top-30 PCA of centered H
        Hc = H - H.mean(axis=0, keepdims=True)
        _, sp, vtp = np.linalg.svd(Hc, full_matrices=False)
        rng = np.random.default_rng(5300 + lid)
        M_raw = (rng.normal(size=(args.k, 30)) * sp[:30]) @ vtp[:30, :]

        M_forbid = np.vstack([U_k, u_sent[None, :]])
        _, s_f, vt_f = np.linalg.svd(M_forbid, full_matrices=False)
        Q_forbid = vt_f[: int(np.sum(s_f > 1e-6)), :]
        M_proj = M_raw - (M_raw @ Q_forbid.T) @ Q_forbid
        _, s_sh, vt_sh = np.linalg.svd(M_proj, full_matrices=False)
        assert int(np.sum(s_sh > 1e-6)) == args.k, "Sham subspace rank deficient"
        V_k = vt_sh[: args.k, :]

        assert float(np.max(np.abs(V_k @ U_k.T))) < 1e-6, "V_k not orthogonal to U_k"
        assert float(np.max(np.abs(V_k @ u_sent))) < 1e-6, "V_k not orthogonal to u_sent"
        assert float(np.max(np.abs(V_k @ V_k.T - np.eye(args.k)))) < 1e-6, "V_k not orthonormal"

        proj_u1 = Dc_perp @ u_mean
        z_scores += proj_u1 / (float(np.std(proj_u1)) + 1e-12)

        ev = (s_dc**2) / float(np.sum(s_dc**2))
        cum_ev = float(np.sum(ev[: args.k]))
        geom_audit[str(lid)] = {
            "k": args.k,
            "explained_var_Uk": round(cum_ev, 4),
            "top_sv_fracs": [round(float(x), 4) for x in ev[: args.k]],
            "max_abs_Uk_dot_sent": float(f"{float(np.max(np.abs(U_k @ u_sent))):.2e}"),
            "max_abs_Vk_dot_Uk": float(f"{float(np.max(np.abs(V_k @ U_k.T))):.2e}"),
            "max_abs_Vk_dot_sent": float(f"{float(np.max(np.abs(V_k @ u_sent))):.2e}"),
        }

        for i in range(len(code_pids)):
            dc_sub = U_k @ Dc_perp[i]
            norm_dc = float(np.linalg.norm(dc_sub))
            frac_2_k = float(np.linalg.norm(dc_sub[1:]) / (norm_dc + 1e-12))
            per_layer_pair_stats[lid].append(
                {
                    "proj_u1": round(float(proj_u1[i]), 3),
                    "norm_dc_Uk": round(norm_dc, 3),
                    "frac_dims_2_k": round(frac_2_k, 3),
                }
            )

        subspaces[lid] = {"H": H, "U_k": U_k, "V_k": V_k}
        print(
            f"[geom L{lid}] k={args.k} | var(U_k)={cum_ev:.3f} | "
            f"max|U.sent|={geom_audit[str(lid)]['max_abs_Uk_dot_sent']:.1e} | "
            f"max|V.U|={geom_audit[str(lid)]['max_abs_Vk_dot_Uk']:.1e}",
            flush=True,
        )

    # 2. Deterministic selection of top n_passages real Python donor pairs
    ranked_indices = np.argsort(-z_scores)[: args.n_passages].tolist()
    donors_audit = []
    donor_coords: dict[int, list[dict[str, np.ndarray]]] = {lid: [] for lid in ACTIVE_LAYERS}

    for rank_i, di in enumerate(ranked_indices):
        pid = code_pids[di]
        donors_audit.append(
            {
                "passage_slot": rank_i,
                "donor_pair_id": pid,
                "z_score_sum": round(float(z_scores[di]), 3),
                "L28": per_layer_pair_stats[28][di],
                "L32": per_layer_pair_stats[32][di],
            }
        )
        for lid in ACTIVE_LAYERS:
            H = subspaces[lid]["H"]
            U_k = subspaces[lid]["U_k"]
            V_k = subspaces[lid]["V_k"]
            donor_coords[lid].append(
                {
                    "friction": U_k @ H[code_pos[di]],
                    "click": U_k @ H[code_neg[di]],
                    "sham": V_k @ H[code_pos[di]],
                }
            )
    print(f"[phase3a] Selected top-{args.n_passages} donors: {[d['donor_pair_id'] for d in donors_audit]}", flush=True)

    # 3. Load Gemma 4 12B
    model_path = GEMMA_WEIGHTS.resolve(strict=True)
    t_load = time.perf_counter()
    model, processor = load(str(model_path), strict=True, trust_remote_code=False)
    print(f"[phase3a] Loaded Gemma 4 12B in {time.perf_counter() - t_load:.2f}s", flush=True)
    stable_tmpl = stable_chat_template((model_path / "chat_template.jinja").read_text(encoding="utf-8"))

    # 4. Install GemmaSubspaceSwapHook on layers 28 & 32
    class GemmaSubspaceSwapHook:
        def __init__(self, layer, U_k: np.ndarray, V_k: np.ndarray, max_theta: float):
            self.layer = layer
            self.U_k = mx.array(U_k.astype(np.float32))
            self.V_k = mx.array(V_k.astype(np.float32))
            self.max_theta = float(max_theta)
            self.cond = "none"
            self.c_target = None  # shape (k,)
            self.c_fric_ref = None  # shape (k,) used by sham_swap for per-token angle match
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

            if self.cond in ("friction_swap", "click_swap"):
                c_curr = x @ self.U_k.T
                x_raw = x + (self.c_target[None, :] - c_curr) @ self.U_k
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
            elif self.cond == "sham_swap":
                # Match exact per-token angle of friction_swap on this x
                c_curr_u = x @ self.U_k.T
                x_raw_f = x + (self.c_fric_ref[None, :] - c_curr_u) @ self.U_k
                x_hat_f = x_raw_f / (mx.linalg.norm(x_raw_f, axis=-1, keepdims=True) + 1e-12)
                cos_f = mx.clip(mx.sum(x_hat * x_hat_f, axis=-1, keepdims=True), -1.0, 1.0)
                ang_f = mx.arccos(cos_f)
                over = ang_f > self.max_theta
                ang_ref = mx.where(over, mx.array(self.max_theta, dtype=mx.float32), ang_f)

                delta_sham = (self.c_target[None, :] - (x @ self.V_k.T)) @ self.V_k
                t = delta_sham - mx.sum(delta_sham * x_hat, axis=-1, keepdims=True) * x_hat
                t_hat = t / (mx.linalg.norm(t, axis=-1, keepdims=True) + 1e-12)
                x_new = r * (mx.cos(ang_ref) * x_hat + mx.sin(ang_ref) * t_hat)
                ang_applied = ang_ref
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
        lid: GemmaSubspaceSwapHook(
            layers_mod[lid], subspaces[lid]["U_k"], subspaces[lid]["V_k"], args.max_theta
        )
        for lid in ACTIVE_LAYERS
    }
    for lid, hk in hooks.items():
        layers_mod[lid] = hk

    mx_donors = {
        lid: [
            {k: mx.array(v.astype(np.float32)) for k, v in d.items()}
            for d in donor_coords[lid]
        ]
        for lid in ACTIVE_LAYERS
    }

    def set_condition(cond: str, slot_idx: int) -> None:
        for lid, hk in hooks.items():
            hk.reset_logs()
            hk.cond = cond
            if cond == "none":
                hk.c_target = None
                hk.c_fric_ref = None
            elif cond == "friction_swap":
                hk.c_target = mx_donors[lid][slot_idx]["friction"]
                hk.c_fric_ref = None
            elif cond == "click_swap":
                hk.c_target = mx_donors[lid][slot_idx]["click"]
                hk.c_fric_ref = None
            elif cond == "sham_swap":
                hk.c_target = mx_donors[lid][slot_idx]["sham"]
                hk.c_fric_ref = mx_donors[lid][slot_idx]["friction"]
            else:
                raise ValueError(cond)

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
            donor_id = donors_audit[p_idx]["donor_pair_id"]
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
                    "donor_pair_id": donor_id,
                    "conditions": cond_outs,
                }
            )
            l32_f = cond_outs["friction_swap"]["angles"]["L32"]
            print(
                f"[T{tr} {p_idx + 1:2d}/{len(passages)}] {pitem['id']}<-{donor_id} | "
                f"d2(none/clk/shm/frc)="
                f"{cond_outs['none']['distinct_2']:.2f}/"
                f"{cond_outs['click_swap']['distinct_2']:.2f}/"
                f"{cond_outs['sham_swap']['distinct_2']:.2f}/"
                f"{cond_outs['friction_swap']['distinct_2']:.2f} | "
                f"L32 th(pre={l32_f['prefill_theta_mean']:.3f}, dec={l32_f['decode_theta_mean']:.3f}, cap={l32_f['cap_hit_rate']:.2f})",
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
        "method": f"subspace_self_swap_k{args.k}",
        "active_layers": ACTIVE_LAYERS,
        "k": args.k,
        "max_theta_cap": args.max_theta,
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
        "PHASE3A_SELF_SWAP_K8_VERBATIM.md"
        if args.out_prefix == "phase3a-self-swap-k8"
        else f"{args.out_prefix}.md"
    )
    out_md = ROOT / md_name

    md_lines = [
        f"# Phase 3A Verbatim Transcript — Multidimensional Gemma -> Gemma Subspace Self-Swap (k={args.k})",
        "",
        f"- **Model:** `Gemma 4 12B` (`L28 + L32`, `k = {args.k}`, `max_theta = {args.max_theta:.2f}`, `mode = sustained`, `temp = {args.temperature}`)",
        f"- **Tracks:** `{args.tracks}` | **Passages:** {len(passages)} | **Total wall time:** {dt_total}s",
        "",
        "## 1. Subspace & Donor Audit",
        "| Layer | k | Var Explained (`U_k`) | `max|U_k @ sent|` | `max|V_k @ U_k.T|` | `max|V_k @ sent|` |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for lid in ACTIVE_LAYERS:
        g = geom_audit[str(lid)]
        md_lines.append(
            f"| L{lid} | {g['k']} | {g['explained_var_Uk']:.4f} | {g['max_abs_Uk_dot_sent']:.2e} | "
            f"{g['max_abs_Vk_dot_Uk']:.2e} | {g['max_abs_Vk_dot_sent']:.2e} |"
        )

    md_lines += [
        "",
        "| Slot | Passage | Donor Pair | z-sum | L28 `proj_u1` / `‖dc‖` / `d2..k` | L32 `proj_u1` / `‖dc‖` / `d2..k` |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for d in donors_audit:
        s = d["passage_slot"]
        pid = passages[s]["id"]
        l28 = d["L28"]
        l32 = d["L32"]
        md_lines.append(
            f"| {s} | `{pid}` | `{d['donor_pair_id']}` | {d['z_score_sum']:.2f} | "
            f"{l28['proj_u1']:+.1f} / {l28['norm_dc_Uk']:.1f} / {l28['frac_dims_2_k']:.2f} | "
            f"{l32['proj_u1']:+.1f} / {l32['norm_dc_Uk']:.1f} / {l32['frac_dims_2_k']:.2f} |"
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
                f"#### `{r['id']}` (seed={r['seed']}, donor=`{r['donor_pair_id']}`)",
                f"> {r['passage']}",
                "",
            ]
            for ck, lbl in [
                ("none", "None (Baseline)"),
                ("click_swap", "Click Swap (8D Code Click)"),
                ("sham_swap", "Sham Swap (8D Orthogonal On-Manifold, Angle-Matched)"),
                ("friction_swap", "Friction Swap (8D Code Friction)"),
            ]:
                md_lines.append(f"- **{lbl}:** {r['conditions'][ck]['reply']}")

    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[phase3a] Done in {dt_total}s. JSON={out_json.name} | MD={out_md.name}", flush=True)


if __name__ == "__main__":
    main()
