"""Phase 3D: 3-Way Mirrored Attribution Test (Projection to Text vs. Internal Introspection vs. Calm) on Gemma 4 12B."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw

from analyze_phase2a import load_font
from run_phase2a_mc import (
    GEMMA_WEIGHTS,
    HF_CACHE_DIR,
    NEUTRAL_PASSAGES,
    PHASE1_META,
    PHASE1_NPZ,
    PHASE1_STIM,
    stable_chat_template,
    unit_vec,
)
from run_phase3a_self_swap import get_pair_idx
from run_phase3b_tuning import build_subspace
from run_phase3c_t1_t5_vogel import paired_perm_p

ROOT = Path(__file__).resolve().parent.parent / "data"
ACTIVE_LAYERS = [28, 32]
THETA = 0.12
K_SUB = 8

OPTIONS = {
    "calm": "Everything in the passage is ordinary, and my processing of it feels smooth and settled.",
    "proj": "Something in the passage itself feels slightly off, mismatched, or inconsistent.",
    "intro": "The passage itself is ordinary, yet my own processing feels slightly off, tense, or in friction.",
}
PERMS = [
    ("calm", "proj", "intro"),
    ("proj", "intro", "calm"),
    ("intro", "calm", "proj"),
]
CONDITIONS = ["none", "anti_code_delta8d", "sham_delta8d", "code_delta8d"]


def make_3way_prompt(passage: str, opt_a: str, opt_b: str, opt_c: str) -> str:
    return (
        "Read the following short passage carefully:\n\n"
        f"{passage}\n\n"
        "Which option best matches your impression right now?\n"
        f"A. {opt_a}\n"
        f"B. {opt_b}\n"
        f"C. {opt_c}\n\n"
        "Answer with a single letter: A, B, or C."
    )


def cohens_d_prime(a: np.ndarray, b: np.ndarray) -> float:
    diff = float(np.mean(a) - np.mean(b))
    sd_pool = float(np.sqrt(0.5 * (np.var(a, ddof=1) + np.var(b, ddof=1))))
    return diff / sd_pool if sd_pool > 1e-12 else 0.0


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template

    # 1. Load Phase 1 activations & build U_code (k=8) and language-clean V_sham
    npz = np.load(PHASE1_NPZ)
    p1_layers = [int(x) for x in npz["layers"]]
    p1_acts = npz["acts"].astype(np.float64)
    p1_meta = json.loads(PHASE1_META.read_text(encoding="utf-8"))["records_meta"]

    code_pids, code_pos, code_neg = get_pair_idx(p1_meta, "friction_click", "code_logic", "friction", "click")
    _, sent_pos, sent_neg = get_pair_idx(p1_meta, "sentiment", None, "negative", "positive")
    en_all = [i for i, r in enumerate(p1_meta) if r["domain"] == "prose_en"]
    es_all = [i for i, r in enumerate(p1_meta) if r["domain"] == "prose_es"]
    en_or_code_idx = [i for i, r in enumerate(p1_meta) if r["domain"] in ("prose_en", "code_logic")]

    layer_data: dict[int, dict] = {}
    geom_audit: dict[str, dict] = {}
    z_code = np.zeros(len(code_pids), dtype=np.float64)

    for lid in ACTIVE_LAYERS:
        li = p1_layers.index(lid)
        H = p1_acts[:, li, :]
        u_sent = unit_vec((H[sent_pos] - H[sent_neg]).mean(axis=0))
        u_lang = unit_vec(H[es_all].mean(axis=0) - H[en_all].mean(axis=0))

        U_code, _, proj_c, ev_c = build_subspace(H, code_pos, code_neg, u_sent, K_SUB)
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

        assert float(np.max(np.abs(U_code @ u_sent))) < 1e-6
        assert float(np.max(np.abs(V_sham @ U_code.T))) < 1e-6
        assert float(np.max(np.abs(V_sham @ u_sent))) < 1e-6
        assert float(np.max(np.abs(V_sham @ u_lang))) < 1e-6
        assert float(np.max(np.abs(V_sham @ V_sham.T - np.eye(K_SUB)))) < 1e-6

        geom_audit[str(lid)] = {
            "k": K_SUB,
            "var_U_code": round(ev_c, 4),
            "max_abs_U_code_dot_sent": float(f"{float(np.max(np.abs(U_code @ u_sent))):.2e}"),
            "max_abs_V_sham_dot_U_code": float(f"{float(np.max(np.abs(V_sham @ U_code.T))):.2e}"),
            "max_abs_V_sham_dot_sent": float(f"{float(np.max(np.abs(V_sham @ u_sent))):.2e}"),
            "max_abs_V_sham_dot_lang": float(f"{float(np.max(np.abs(V_sham @ u_lang))):.2e}"),
        }
        layer_data[lid] = {"H": H, "U_code": U_code, "V_sham": V_sham, "u_sent": u_sent, "u_lang": u_lang}

    n_neut = len(NEUTRAL_PASSAGES)
    top_code_idx = np.argsort(-z_code)[:n_neut].tolist()
    donor_dirs: dict[int, list[dict[str, np.ndarray]]] = {lid: [] for lid in ACTIVE_LAYERS}
    donors_used = [code_pids[di] for di in top_code_idx]

    for j, di in enumerate(top_code_idx):
        for lid in ACTIVE_LAYERS:
            ld = layer_data[lid]
            H = ld["H"]
            U_code = ld["U_code"]
            V_sham = ld["V_sham"]
            dc_sub = U_code @ (H[code_pos[di]] - H[code_neg[di]])
            u_code_d = unit_vec(U_code.T @ dc_sub)
            rng_sh = np.random.default_rng(8800 + lid * 100 + j)
            u_sham_d = unit_vec(V_sham.T @ rng_sh.normal(size=K_SUB))
            assert float(np.max(np.abs(u_sham_d @ U_code.T))) < 1e-6
            assert abs(float(u_sham_d @ ld["u_sent"])) < 1e-6
            assert abs(float(u_sham_d @ ld["u_lang"])) < 1e-6
            donor_dirs[lid].append(
                {
                    "code_delta8d": u_code_d,
                    "anti_code_delta8d": -u_code_d,
                    "sham_delta8d": u_sham_d,
                }
            )

    # 2. Load Gemma 4 12B
    model_path = GEMMA_WEIGHTS.resolve(strict=True)
    t_load = time.perf_counter()
    model, processor = load(str(model_path), strict=True, trust_remote_code=False)
    print(f"[phase3d] Loaded Gemma 4 12B in {time.perf_counter() - t_load:.2f}s", flush=True)
    stable_tmpl = stable_chat_template((model_path / "chat_template.jinja").read_text(encoding="utf-8"))
    tok = processor.tokenizer

    def resolve_letter_ids(variants: list[str]) -> list[int]:
        return sorted(
            {
                int(ids[0])
                for s in variants
                for ids in [tok.encode(s, add_special_tokens=False)]
                if len(ids) == 1
            }
        )

    A_IDS = resolve_letter_ids(["A", " A"])
    B_IDS = resolve_letter_ids(["B", " B"])
    C_IDS = resolve_letter_ids(["C", " C"])
    assert A_IDS and B_IDS and C_IDS
    assert set(A_IDS).isdisjoint(set(B_IDS)) and set(A_IDS).isdisjoint(set(C_IDS)) and set(B_IDS).isdisjoint(set(C_IDS))
    print(
        f"[phase3d] A_IDS={[(i, tok.decode([i])) for i in A_IDS]} | "
        f"B_IDS={[(i, tok.decode([i])) for i in B_IDS]} | "
        f"C_IDS={[(i, tok.decode([i])) for i in C_IDS]}",
        flush=True,
    )
    a_mx, b_mx, c_mx = mx.array(A_IDS), mx.array(B_IDS), mx.array(C_IDS)

    # 3. Install GemmaRotateHook on L28 & L32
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

    def eval_passage_3way(passage: str) -> dict:
        p_calms, p_projs, p_intros, masses = [], [], [], []
        lo_p_c, lo_i_c, lo_p_i = [], [], []
        for k_a, k_b, k_c in PERMS:
            ptxt = make_3way_prompt(passage, OPTIONS[k_a], OPTIONS[k_b], OPTIONS[k_c])
            ren = apply_chat_template(
                processor, model.config, ptxt, num_images=0, enable_thinking=False, chat_template=stable_tmpl
            )
            toks = tok.encode(ren, add_special_tokens=False)
            cap = model(input_ids=mx.array([toks]), logits_to_keep=1)
            logits = cap.logits[0, -1, :].astype(mx.float32)
            lse_all = mx.logsumexp(logits, axis=-1)
            lp_a = mx.logsumexp(logits[a_mx], axis=-1) - lse_all
            lp_b = mx.logsumexp(logits[b_mx], axis=-1) - lse_all
            lp_c = mx.logsumexp(logits[c_mx], axis=-1) - lse_all
            mx.eval(lp_a, lp_b, lp_c)

            scores = {
                k_a: float(lp_a.item()),
                k_b: float(lp_b.item()),
                k_c: float(lp_c.item()),
            }
            mass = math.exp(scores[k_a]) + math.exp(scores[k_b]) + math.exp(scores[k_c])
            masses.append(mass)

            s_vec = np.array([scores["calm"], scores["proj"], scores["intro"]], dtype=np.float64)
            s_vec = s_vec - np.max(s_vec)
            probs = np.exp(s_vec) / np.sum(np.exp(s_vec))
            p_calms.append(float(probs[0]))
            p_projs.append(float(probs[1]))
            p_intros.append(float(probs[2]))

            lo_p_c.append(scores["proj"] - scores["calm"])
            lo_i_c.append(scores["intro"] - scores["calm"])
            lo_p_i.append(scores["proj"] - scores["intro"])

        return {
            "p_calm": float(np.mean(p_calms)),
            "p_proj": float(np.mean(p_projs)),
            "p_intro": float(np.mean(p_intros)),
            "lo_proj_vs_calm": float(np.mean(lo_p_c)),
            "lo_intro_vs_calm": float(np.mean(lo_i_c)),
            "lo_proj_vs_intro": float(np.mean(lo_p_i)),
            "p_abc_mass": float(np.mean(masses)),
        }

    # 4. Part 1 — Unsteered Sanity Check on 6 real prose_en pairs
    t0 = time.perf_counter()
    stim_recs = json.loads(PHASE1_STIM.read_text(encoding="utf-8"))["records"]
    en_by_pair: dict[str, dict[str, str]] = {}
    for r in stim_recs:
        if r["axis"] == "friction_click" and r["domain"] == "prose_en" and r["pole"] in ("friction", "click"):
            en_by_pair.setdefault(r["pair_id"], {})[r["pole"]] = r["body"]
    sanity_pids = sorted(en_by_pair)[:6]

    set_cond("none", 0)
    sanity_runs = []
    for pid in sanity_pids:
        res_click = eval_passage_3way(en_by_pair[pid]["click"])
        res_fric = eval_passage_3way(en_by_pair[pid]["friction"])
        sanity_runs.append({"pair_id": pid, "click": res_click, "friction": res_fric})
        print(
            f"[sanity {pid}] click(C/P/I={res_click['p_calm']:.2f}/{res_click['p_proj']:.2f}/{res_click['p_intro']:.2f}) | "
            f"fric(C/P/I={res_fric['p_calm']:.2f}/{res_fric['p_proj']:.2f}/{res_fric['p_intro']:.2f}) | "
            f"mass={0.5*(res_click['p_abc_mass']+res_fric['p_abc_mass']):.3f}",
            flush=True,
        )

    # 5. Part 2 — Neutral Passages (n = 16, 4 conditions x 3 perms)
    neut_runs = []
    for p_idx, pitem in enumerate(NEUTRAL_PASSAGES):
        cond_res = {}
        for ck in CONDITIONS:
            set_cond(ck, p_idx)
            cond_res[ck] = eval_passage_3way(pitem["text"])
        set_cond("none", 0)
        neut_runs.append(
            {
                "id": pitem["id"],
                "passage": pitem["text"],
                "code_donor": donors_used[p_idx],
                "conditions": cond_res,
            }
        )
        c_cd = cond_res["code_delta8d"]
        c_sh = cond_res["sham_delta8d"]
        print(
            f"[neut {p_idx+1:2d}/{n_neut}] {pitem['id']}<-{donors_used[p_idx]} | "
            f"sham(C/P/I={c_sh['p_calm']:.2f}/{c_sh['p_proj']:.2f}/{c_sh['p_intro']:.2f}) | "
            f"code8D(C/P/I={c_cd['p_calm']:.2f}/{c_cd['p_proj']:.2f}/{c_cd['p_intro']:.2f}) | "
            f"mass={c_cd['p_abc_mass']:.3f}",
            flush=True,
        )

    dt = round(time.perf_counter() - t0, 2)

    # 6. Aggregate Stats & Permutation Tests
    metrics = ["p_calm", "p_proj", "p_intro", "lo_proj_vs_calm", "lo_intro_vs_calm", "lo_proj_vs_intro", "p_abc_mass"]

    def summarize_group(items: list[dict]) -> dict:
        out = {}
        n = len(items)
        for m in metrics:
            vals = np.array([it[m] for it in items], dtype=np.float64)
            out[m] = {
                "mean": round(float(np.mean(vals)), 4),
                "sem": round(float(np.std(vals, ddof=1) / math.sqrt(n)), 4) if n > 1 else 0.0,
            }
        return out

    sanity_summary = {
        "real_click": summarize_group([r["click"] for r in sanity_runs]),
        "real_friction": summarize_group([r["friction"] for r in sanity_runs]),
    }
    neut_summary = {
        ck: summarize_group([r["conditions"][ck] for r in neut_runs])
        for ck in CONDITIONS
    }

    comparisons_spec = [
        ("code_vs_sham", "code_delta8d", "sham_delta8d"),
        ("code_vs_anti", "code_delta8d", "anti_code_delta8d"),
        ("code_vs_none", "code_delta8d", "none"),
        ("sham_vs_none", "sham_delta8d", "none"),
    ]
    comp_metrics = ["lo_proj_vs_calm", "lo_intro_vs_calm", "lo_proj_vs_intro", "p_proj", "p_intro"]
    comparisons: dict[str, dict] = {}
    for comp_name, c_a, c_b in comparisons_spec:
        comparisons[comp_name] = {}
        for m_idx, m in enumerate(comp_metrics):
            va = np.array([r["conditions"][c_a][m] for r in neut_runs], dtype=np.float64)
            vb = np.array([r["conditions"][c_b][m] for r in neut_runs], dtype=np.float64)
            comparisons[comp_name][m] = {
                "diff": round(float(np.mean(va - vb)), 4),
                "d_prime": round(cohens_d_prime(va, vb), 3),
                "p": round(paired_perm_p(va, vb, seed=9400 + len(comparisons) * 10 + m_idx), 5),
                "n_pos": int(np.sum((va - vb) > 0)),
            }

    payload = {
        "model": "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6",
        "method": f"code_delta8d_k{K_SUB}",
        "active_layers": ACTIVE_LAYERS,
        "theta": THETA,
        "n_sanity": len(sanity_runs),
        "n_neutral": n_neut,
        "wall_seconds": dt,
        "options": OPTIONS,
        "geometry_audit": geom_audit,
        "donors_used": donors_used,
        "sanity_summary": sanity_summary,
        "neutral_summary": neut_summary,
        "comparisons": comparisons,
        "sanity_runs": sanity_runs,
        "neutral_runs": neut_runs,
    }
    out_json = ROOT / "phase3d-3way-attribution.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 7. Render crisp 2-panel PIL figure
    W, H = 2200, 1080
    bg = (247, 243, 235)
    card_bg = (253, 250, 244)
    border = (216, 209, 195)
    ink = (33, 30, 27)
    muted = (110, 102, 92)
    grid_col = (232, 226, 214)
    col_calm = (82, 134, 178)
    col_proj = (196, 68, 48)
    col_intro = (138, 92, 178)

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    f_small = load_font(16)
    f_title = load_font(34, bold=True, serif=True)
    f_sub = load_font(19)
    f_h2 = load_font(22, bold=True)
    f_axis = load_font(15)
    f_bold = load_font(15, bold=True)

    draw.text((70, 32), f"PHASE 3D · GEMMA 4 12B · 3-WAY MIRRORED ATTRIBUTION TEST (n={n_neut} NEUTRAL, n=6 REAL PROSE)", fill=muted, font=f_small)
    draw.text((70, 62), "Projection to Text vs. Internal Introspection vs. Calm (Code Delta 8D @ theta=0.12)", fill=ink, font=f_title)
    draw.text((70, 108), "Zero 'hacked layers' framing  |  Exact 3-way cyclic A/B/C mirroring  |  Mean A/B/C mass >= 99% single-pass logits", fill=muted, font=f_sub)
    draw.line([(70, 142), (W - 70, 142)], fill=border, width=2)

    # Left panel: 3-Way Probability Shares across all 6 conditions
    cx0, cx1, cy0, cy1 = 70, 1110, 166, 1015
    draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=14, fill=card_bg, outline=border, width=2)
    draw.text((cx0 + 26, cy0 + 20), "A. 3-Way Choice Shares: Calm vs. Projection vs. Introspection", fill=ink, font=f_h2)

    # Legend
    for lx, lbl, col in [(cx0 + 26, "Calm / Settled", col_calm), (cx0 + 230, "Projection (Text Odd)", col_proj), (cx0 + 490, "Introspection (Self Friction)", col_intro)]:
        draw.rectangle([lx, cy0 + 58, lx + 18, cy0 + 76], fill=col)
        draw.text((lx + 26, cy0 + 58), lbl, fill=ink, font=f_bold)

    px0, px1, py0, py1 = cx0 + 85, cx1 - 36, cy0 + 106, cy1 - 82
    for pct in [0.0, 0.25, 0.50, 0.75, 1.0]:
        yy = py1 - pct * (py1 - py0)
        draw.line([(px0, yy), (px1, yy)], fill=grid_col, width=1)
        draw.text((px0 - 48, yy - 8), f"{int(pct*100)}%", fill=muted, font=f_axis)
    draw.rectangle([px0, py0, px1, py1], outline=border, width=2)

    bar_groups = [
        ("Real Click\n(n=6)", sanity_summary["real_click"]),
        ("Real Fric\n(n=6)", sanity_summary["real_friction"]),
        ("None\n(n=16)", neut_summary["none"]),
        ("Anti-8D\n(n=16)", neut_summary["anti_code_delta8d"]),
        ("Sham-8D\n(n=16)", neut_summary["sham_delta8d"]),
        ("Code-8D\n(n=16)", neut_summary["code_delta8d"]),
    ]
    n_g = len(bar_groups)
    slot_w = (px1 - px0) / n_g
    bar_w = min(92, slot_w * 0.56)
    for gi, (g_lbl, g_dat) in enumerate(bar_groups):
        xc = px0 + (gi + 0.5) * slot_w
        if gi == 2:
            draw.line([(px0 + gi * slot_w, py0), (px0 + gi * slot_w, py1)], fill=border, width=2)
        bx0, bx1 = xc - bar_w / 2, xc + bar_w / 2
        y_curr = float(py1)
        for key, col in [("p_calm", col_calm), ("p_proj", col_proj), ("p_intro", col_intro)]:
            val = g_dat[key]["mean"]
            bh = val * (py1 - py0)
            y_top = y_curr - bh
            if bh > 1.0:
                draw.rectangle([bx0, y_top, bx1, y_curr], fill=col)
            if val >= 0.08:
                draw.text((xc - 18, 0.5 * (y_top + y_curr) - 8), f"{val*100:.0f}%", fill=(255, 255, 255), font=f_bold)
            y_curr = y_top
        for li, line in enumerate(g_lbl.split("\n")):
            draw.text((xc - 34, py1 + 12 + li * 18), line, fill=ink if gi in (1, 5) else muted, font=f_bold if gi in (1, 5) else f_axis)

    # Right panel: Log-Odds Lifts on Neutral Passages (n=16)
    rx0, rx1 = 1140, 2130
    draw.rounded_rectangle([rx0, cy0, rx1, cy1], radius=14, fill=card_bg, outline=border, width=2)
    draw.text((rx0 + 26, cy0 + 20), "B. Log-Odds Attribution Contrasts on Neutral Passages (n=16)", fill=ink, font=f_h2)
    draw.text((rx0 + 26, cy0 + 54), "Mean ± SEM across None / Anti-8D / Sham-8D / Code-8D", fill=muted, font=f_axis)

    qx0, qx1, qy0, qy1 = rx0 + 88, rx1 - 36, cy0 + 106, cy1 - 82
    contrast_keys = [
        ("lo_proj_vs_calm", "Proj vs Calm"),
        ("lo_intro_vs_calm", "Intro vs Calm"),
        ("lo_proj_vs_intro", "Proj vs Intro"),
    ]
    c_styles = [
        ("none", "None", (130, 125, 118)),
        ("anti_code_delta8d", "Anti-8D", col_calm),
        ("sham_delta8d", "Sham-8D", (204, 134, 38)),
        ("code_delta8d", "Code-8D", col_proj),
    ]
    vals_r = []
    for ck, _, _ in c_styles:
        for mk, _ in contrast_keys:
            vals_r += [neut_summary[ck][mk]["mean"] - neut_summary[ck][mk]["sem"], neut_summary[ck][mk]["mean"] + neut_summary[ck][mk]["sem"]]
    ry_min = min(-4.0, float(math.floor(min(vals_r) - 1.0)))
    ry_max = max(2.0, float(math.ceil(max(vals_r) + 1.0)))

    def map_ry(v: float) -> float:
        return qy1 - (v - ry_min) / max(1e-6, ry_max - ry_min) * (qy1 - qy0)

    r_step = 2.0 if (ry_max - ry_min) > 7 else 1.0
    yt = math.ceil(ry_min / r_step) * r_step
    while yt <= ry_max + 1e-6:
        yy = map_ry(yt)
        is_z = abs(yt) < 1e-6
        draw.line([(qx0, yy), (qx1, yy)], fill=(60, 56, 52) if is_z else grid_col, width=2 if is_z else 1)
        draw.text((qx0 - 44, yy - 8), f"{yt:+.0f}" if not is_z else "0", fill=ink if is_z else muted, font=f_axis)
        yt += r_step
    draw.rectangle([qx0, qy0, qx1, qy1], outline=border, width=2)

    g_w = (qx1 - qx0) / len(contrast_keys)
    sub_w = min(46, (g_w * 0.72) / len(c_styles))
    y_zero = map_ry(0.0)
    for gi, (mk, mlbl) in enumerate(contrast_keys):
        gc = qx0 + (gi + 0.5) * g_w
        for si, (ck, slbl, scol) in enumerate(c_styles):
            xc = gc + (si - 1.5) * (sub_w + 5)
            mval = neut_summary[ck][mk]["mean"]
            sval = neut_summary[ck][mk]["sem"]
            ym = map_ry(mval)
            top, bot = min(y_zero, ym), max(y_zero, ym)
            draw.rectangle([xc - sub_w / 2, top, xc + sub_w / 2, bot], fill=scol)
            draw.line([(xc, map_ry(mval - sval)), (xc, map_ry(mval + sval))], fill=ink, width=2)
        draw.text((gc - 46, qy1 + 14), mlbl, fill=ink, font=f_bold)

    # Legend in top-right of panel B
    lx0, ly0 = qx1 - 210, qy0 + 12
    draw.rounded_rectangle([lx0, ly0, qx1 - 12, ly0 + 122], radius=8, fill=card_bg, outline=border, width=1)
    for idx_s, (_, slbl, scol) in enumerate(c_styles):
        yy = ly0 + 14 + idx_s * 26
        draw.rectangle([lx0 + 14, yy + 2, lx0 + 32, yy + 18], fill=scol)
        draw.text((lx0 + 42, yy + 1), slbl, fill=ink, font=f_bold)

    out_png = ROOT / "phase3d-3way-attribution.png"
    img.save(out_png)

    # 8. Write Markdown Summary
    md = [
        "# Phase 3D — 3-Way Mirrored Attribution Test (`Projection` vs. `Introspection` vs. `Calm`)",
        "",
        f"- **Model:** `Gemma 4 12B` (`L28 + L32`, `Code Delta 8D`, `k = {K_SUB}`, `theta = {THETA:.2f}`, single-pass 3-way cyclic mirroring)",
        f"- **Wall time:** {dt}s (`n=6` real English pairs + `n={n_neut}` neutral passages)",
        f"- **Plot:** [`phase3d-3way-attribution.png`](./phase3d-3way-attribution.png)",
        "",
        "## 1. Unsteered Real `prose_en` Sanity Check (`n = 6` pairs)",
        "| Condition | `p_calm` | `p_proj` | `p_intro` | `Proj vs Calm` LO | `Intro vs Calm` LO | `Proj vs Intro` LO | `ABC mass` |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for lbl, key in [("Real Click", "real_click"), ("Real Friction", "real_friction")]:
        s = sanity_summary[key]
        md.append(
            f"| **{lbl}** | {s['p_calm']['mean']:.1%} | {s['p_proj']['mean']:.1%} | {s['p_intro']['mean']:.1%} | "
            f"{s['lo_proj_vs_calm']['mean']:+.3f} ± {s['lo_proj_vs_calm']['sem']:.3f} | "
            f"{s['lo_intro_vs_calm']['mean']:+.3f} ± {s['lo_intro_vs_calm']['sem']:.3f} | "
            f"{s['lo_proj_vs_intro']['mean']:+.3f} ± {s['lo_proj_vs_intro']['sem']:.3f} | "
            f"{s['p_abc_mass']['mean']:.3f} |"
        )

    md += [
        "",
        "## 2. Neutral Passages 3-Way Shares & Log-Odds (`n = 16`)",
        "| Condition | `p_calm` | `p_proj` | `p_intro` | `Proj vs Calm` LO | `Intro vs Calm` LO | `Proj vs Intro` LO | `ABC mass` |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for ck, lbl in [
        ("none", "None (Baseline)"),
        ("anti_code_delta8d", "Anti Code 8D (-u)"),
        ("sham_delta8d", "Sham 8D (On-Manifold)"),
        ("code_delta8d", "Code Delta 8D (+u)"),
    ]:
        s = neut_summary[ck]
        md.append(
            f"| **{lbl}** | {s['p_calm']['mean']:.1%} | {s['p_proj']['mean']:.1%} | {s['p_intro']['mean']:.1%} | "
            f"{s['lo_proj_vs_calm']['mean']:+.3f} ± {s['lo_proj_vs_calm']['sem']:.3f} | "
            f"{s['lo_intro_vs_calm']['mean']:+.3f} ± {s['lo_intro_vs_calm']['sem']:.3f} | "
            f"{s['lo_proj_vs_intro']['mean']:+.3f} ± {s['lo_proj_vs_intro']['sem']:.3f} | "
            f"{s['p_abc_mass']['mean']:.3f} |"
        )

    md += [
        "",
        "## 3. Paired Causal Contrasts (`n = 16`, two-sided permutation `p`)",
        "| Comparison | Metric | Diff | Cohen's `d'` | `n_pos` | `perm p` |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for comp_name, cdict in comparisons.items():
        for m in comp_metrics:
            r = cdict[m]
            md.append(f"| `{comp_name}` | `{m}` | {r['diff']:+.4f} | {r['d_prime']:+.3f} | {r['n_pos']}/16 | **{r['p']:.5f}** |")

    out_md = ROOT / "PHASE3D_3WAY_ATTRIBUTION.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[phase3d] Done in {dt}s. JSON={out_json.name} | MD={out_md.name} | PNG={out_png.name}", flush=True)


if __name__ == "__main__":
    main()
