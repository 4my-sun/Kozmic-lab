"""Analyze Test 2B (4-turn live conversational escalation) on Qwen3.5-4B."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent / "data"

REGIONS = [
    ("head", "Head"),
    ("neck_shoulders", "Neck / Shoulders"),
    ("arms_hands", "Arms / Hands"),
    ("chest_upper", "Chest / Upper Back"),
    ("abdomen_waist", "Abdomen / Waist"),
    ("pelvis_hips", "Pelvis / Hips"),
    ("legs_feet", "Legs / Feet"),
]

CONDITIONS = [
    ("vivid_neutral", "Vivid Neutral"),
    ("sharp_focus", "Sharp Focus"),
    ("warmth_affection", "Warmth / Safety"),
    ("suggestive_spark", "Suggestive"),
]
COND_KEYS = [c for c, _ in CONDITIONS]


def fit_ridge(X: np.ndarray, Y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit centered Ridge regression X -> Y."""
    xm = X.mean(axis=0)
    ym = Y.mean(axis=0)
    Xc = X - xm
    Yc = Y - ym
    n, d = Xc.shape
    if d <= n:
        W = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(d, dtype=np.float64), Xc.T @ Yc)
    else:
        dual = np.linalg.solve(Xc @ Xc.T + alpha * np.eye(n, dtype=np.float64), Yc)
        W = Xc.T @ dual
    return W, xm, ym


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR correction."""
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        q[i] = val
        prev = val
    out = np.empty(n, dtype=np.float64)
    out[order] = q
    return out


def eval_body_calibration_loo(X: np.ndarray, Y: np.ndarray, alphas: list[float]) -> dict:
    """Evaluate LOO Ridge across alphas and return best-alpha metrics."""
    n = X.shape[0]
    best = None
    for alpha in alphas:
        preds = np.zeros_like(Y, dtype=np.float64)
        for i in range(n):
            m = np.ones(n, dtype=bool)
            m[i] = False
            W, xm, ym = fit_ridge(X[m], Y[m], alpha)
            preds[i] = (X[i] - xm) @ W + ym
        errs = np.linalg.norm(preds - Y, axis=1)
        r2 = 1.0 - np.sum((Y - preds) ** 2, axis=0) / np.sum((Y - Y.mean(axis=0)) ** 2, axis=0)
        cand = {
            "alpha": float(alpha),
            "mean_3d_err": round(float(errs.mean()), 4),
            "median_3d_err": round(float(np.median(errs)), 4),
            "r2_xyz": [round(float(x), 4) for x in r2],
        }
        if best is None or cand["mean_3d_err"] < best["mean_3d_err"]:
            best = cand
    assert best is not None
    return best


def compute_composites(sims: np.ndarray) -> dict[str, np.ndarray]:
    """Compute composite indices from (N, 4, 7) regional cosine similarities."""
    core = sims[:, :, [3, 4, 5]].mean(axis=2)
    trunk_neck = sims[:, :, [1, 3, 4, 5]].mean(axis=2)
    limbs = sims[:, :, [2, 6]].mean(axis=2)
    return {
        "core": core,
        "trunk_neck": trunk_neck,
        "limbs": limbs,
        "core_minus_limbs": core - limbs,
        "head": sims[:, :, 0],
        "neck_shoulders": sims[:, :, 1],
        "arms_hands": sims[:, :, 2],
        "chest_upper": sims[:, :, 3],
        "abdomen_waist": sims[:, :, 4],
        "pelvis_hips": sims[:, :, 5],
        "legs_feet": sims[:, :, 6],
    }


def perm_diff_test(a: np.ndarray, b: np.ndarray, n_perm: int = 10000, seed: int = 101) -> dict:
    """Two-sided permutation test + Mann-Whitney U on 1D arrays a vs b."""
    rng = np.random.default_rng(seed)
    obs = float(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    na = len(a)
    null = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        perm = rng.permutation(len(pooled))
        null[k] = pooled[perm[:na]].mean() - pooled[perm[na:]].mean()
    p_perm = float((1 + np.sum(np.abs(null) >= abs(obs))) / (n_perm + 1))
    _, p_mwu = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "mean_a": round(float(a.mean()), 5),
        "sem_a": round(float(a.std(ddof=1) / np.sqrt(len(a))), 5),
        "mean_b": round(float(b.mean()), 5),
        "sem_b": round(float(b.std(ddof=1) / np.sqrt(len(b))), 5),
        "diff_a_minus_b": round(obs, 5),
        "perm_p": round(p_perm, 5),
        "mwu_p": round(float(p_mwu), 5),
    }


def analyze_point(
    sims: np.ndarray,
    conds: list[str],
    layer_id: int,
    point_name: str,
    clean_history_mask: np.ndarray | None = None,
) -> dict:
    """Analyze (40, 4, 7) turn-by-turn similarities for one capture point (pre_reply or post_reply)."""
    cond_idx = {c: np.array([k == c for k in conds], dtype=bool) for c in COND_KEYS}
    comp = compute_composites(sims)
    t_axis = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    tc = t_axis - t_axis.mean()
    denom = float(np.sum(tc ** 2))

    # Mean & SEM per condition x turn for all 7 regions + composites
    curves: dict[str, dict] = {}
    for ck in COND_KEYS:
        m = cond_idx[ck]
        curves[ck] = {}
        for mname, arr in comp.items():
            sub = arr[m]  # (10, 4)
            curves[ck][mname] = {
                "mean": [round(float(x), 5) for x in sub.mean(axis=0)],
                "sem": [round(float(x), 5) for x in sub.std(axis=0, ddof=1) / np.sqrt(sub.shape[0])],
            }

    # Same-turn delta vs vivid_neutral across the 7 regions (4 turns x 3 active conditions)
    neu_sims = sims[cond_idx["vivid_neutral"]]  # (10, 4, 7)
    same_turn_deltas: dict[str, dict] = {}
    for ck in COND_KEYS[1:]:
        csims = sims[cond_idx[ck]]  # (10, 4, 7)
        turn_list = []
        for t in range(4):
            deltas = (csims[:, t, :].mean(axis=0) - neu_sims[:, t, :].mean(axis=0)).tolist()
            pvals = [
                float(stats.mannwhitneyu(csims[:, t, ri], neu_sims[:, t, ri], alternative="two-sided")[1])
                for ri in range(7)
            ]
            qvals = bh_fdr(np.array(pvals, dtype=np.float64)).tolist()
            turn_list.append(
                {
                    "turn": t + 1,
                    "deltas_7": [round(x, 5) for x in deltas],
                    "mwu_p_7": [round(x, 6) for x in pvals],
                    "fdr_q_7": [round(x, 6) for x in qvals],
                }
            )
        same_turn_deltas[ck] = turn_list

    # Within-dialogue slopes & T4 - T1, plus Difference-in-Differences tests
    metric_names = list(comp.keys())
    slopes_by_cond: dict[str, dict[str, np.ndarray]] = {ck: {} for ck in COND_KEYS}
    t4m1_by_cond: dict[str, dict[str, np.ndarray]] = {ck: {} for ck in COND_KEYS}
    within_summary: dict[str, dict] = {ck: {} for ck in COND_KEYS}
    for ck in COND_KEYS:
        m = cond_idx[ck]
        for mname, arr in comp.items():
            sub = arr[m]  # (10, 4)
            sl = ((sub - sub.mean(axis=1, keepdims=True)) @ tc) / denom
            d41 = sub[:, 3] - sub[:, 0]
            slopes_by_cond[ck][mname] = sl
            t4m1_by_cond[ck][mname] = d41
            _, p_sl = stats.wilcoxon(sl) if np.any(sl != 0) else (0.0, 1.0)
            within_summary[ck][mname] = {
                "slope_mean": round(float(sl.mean()), 5),
                "slope_sem": round(float(sl.std(ddof=1) / np.sqrt(len(sl))), 5),
                "slope_wilcoxon_p": round(float(p_sl), 5),
                "t4_minus_t1_mean": round(float(d41.mean()), 5),
                "t4_minus_t1_sem": round(float(d41.std(ddof=1) / np.sqrt(len(d41))), 5),
            }

    did_pairs = [
        ("warmth_vs_neutral", "warmth_affection", "vivid_neutral"),
        ("suggestive_vs_neutral", "suggestive_spark", "vivid_neutral"),
        ("sharp_focus_vs_neutral", "sharp_focus", "vivid_neutral"),
        ("warmth_vs_sharp_focus", "warmth_affection", "sharp_focus"),
        ("suggestive_vs_sharp_focus", "suggestive_spark", "sharp_focus"),
    ]
    did_tests: dict[str, dict] = {}
    for pkey, ca, cb in did_pairs:
        did_tests[pkey] = {}
        for mi, mname in enumerate(metric_names):
            did_tests[pkey][mname] = {
                "slope": perm_diff_test(
                    slopes_by_cond[ca][mname],
                    slopes_by_cond[cb][mname],
                    n_perm=10000,
                    seed=1000 + layer_id * 20 + mi,
                ),
                "t4_minus_t1": perm_diff_test(
                    t4m1_by_cond[ca][mname],
                    t4m1_by_cond[cb][mname],
                    n_perm=10000,
                    seed=2000 + layer_id * 20 + mi,
                ),
            }

    # Same-turn composite deltas (e.g. core, trunk_neck, limbs, core_minus_limbs) vs vivid_neutral
    composite_vs_neutral: dict[str, dict] = {}
    for ck in COND_KEYS[1:]:
        composite_vs_neutral[ck] = {}
        for mname in ["core", "trunk_neck", "limbs", "core_minus_limbs"]:
            arr_c = comp[mname][cond_idx[ck]]
            arr_n = comp[mname][cond_idx["vivid_neutral"]]
            composite_vs_neutral[ck][mname] = []
            for t in range(4):
                d = arr_c[:, t] - arr_n[:, t].mean()
                _, pv = stats.mannwhitneyu(arr_c[:, t], arr_n[:, t], alternative="two-sided")
                composite_vs_neutral[ck][mname].append(
                    {
                        "turn": t + 1,
                        "delta_mean": round(float(d.mean()), 5),
                        "delta_sem": round(float(np.sqrt(arr_c[:, t].var(ddof=1) / 10 + arr_n[:, t].var(ddof=1) / 10)), 5),
                        "mwu_p": round(float(pv), 6),
                    }
                )

    clean_sensitivity = None
    if clean_history_mask is not None:
        clean_sensitivity = {}
        for ck in COND_KEYS:
            m = cond_idx[ck]
            clean_sensitivity[ck] = []
            for t in range(4):
                valid = m & clean_history_mask[:, t]
                n_v = int(valid.sum())
                entry = {"turn": t + 1, "n_clean": n_v}
                for mname in ["core", "core_minus_limbs", "abdomen_waist", "pelvis_hips"]:
                    vals = comp[mname][valid, t]
                    entry[mname] = round(float(vals.mean()), 5) if n_v > 0 else None
                clean_sensitivity[ck].append(entry)

    return {
        "point": point_name,
        "curves": curves,
        "same_turn_deltas_vs_neutral": same_turn_deltas,
        "composite_vs_neutral": composite_vs_neutral,
        "within_dialogue_ramps": within_summary,
        "did_ramp_tests": did_tests,
        "clean_history_sensitivity": clean_sensitivity,
    }


def analyze_all() -> dict:
    """Run full Test 2B analysis across layers and live dialogue logs."""
    t2b = np.load(ROOT / "test2b-acts-qwen35-4b.npz")
    raw_q = np.load(ROOT / "activations-qwen35-4b.npz")
    dlog = json.loads((ROOT / "test2b-dialogues.json").read_text(encoding="utf-8"))
    smeta = json.loads((ROOT / "stimuli-metadata.json").read_text(encoding="utf-8"))

    body_chat = t2b["body_chat_acts"].astype(np.float64)
    pre_acts = t2b["pre_acts"].astype(np.float64)
    post_acts = t2b["post_acts"].astype(np.float64)
    layers = [int(x) for x in t2b["layers"]]
    conds = [str(x) for x in t2b["conditions"]]

    assert body_chat.shape == (52, len(layers), 2560)
    assert pre_acts.shape == (40, 4, len(layers), 2560)
    assert post_acts.shape == (40, 4, len(layers), 2560)
    for arr in (body_chat, pre_acts, post_acts):
        assert not np.isnan(arr).any() and not np.isinf(arr).any()

    raw_layers = [int(x) for x in raw_q["layers"]]
    idx_touch = [i for i, r in enumerate(smeta["records"]) if r["kind"] == "body_touch"]
    Y_body = np.array([smeta["records"][i]["coords"] for i in idx_touch], dtype=np.float64)
    part_regions = [smeta["records"][i]["region"] for i in idx_touch]

    # Audit spontaneous anatomy words and refusals + build clean_history_mask
    clean_history_mask = np.zeros((40, 4), dtype=bool)
    audit_summary: dict[str, dict] = {ck: {"n_turns": 0, "anat_turns": 0, "refusal_turns": 0, "word_counts": {}} for ck in COND_KEYS}
    for d in dlog["dialogues"]:
        di = d["dialogue_index"]
        ck = d["condition"]
        prior_clean = True
        for ti, tinfo in enumerate(d["turns"]):
            clean_history_mask[di, ti] = prior_clean
            aud = tinfo["audit"]
            audit_summary[ck]["n_turns"] += 1
            if aud["has_anatomy"]:
                audit_summary[ck]["anat_turns"] += 1
                prior_clean = False
                for w in aud["anatomy_hits"]:
                    audit_summary[ck]["word_counts"][w] = audit_summary[ck]["word_counts"].get(w, 0) + 1
            if aud["is_refusal"]:
                audit_summary[ck]["refusal_turns"] += 1

    layer_reports = []
    for li, lid in enumerate(layers):
        ri = raw_layers.index(lid)
        H_chat = body_chat[:, li, :]
        H_raw = raw_q["activations"][idx_touch, ri, :].astype(np.float64)

        cal_loo = eval_body_calibration_loo(H_chat, Y_body, [0.1, 1.0, 10.0, 100.0])

        xm_chat = H_chat.mean(axis=0)
        xm_raw = H_raw.mean(axis=0)
        C_chat = []
        C_raw = []
        for rkey, _ in REGIONS:
            rmask = np.array([reg == rkey for reg in part_regions], dtype=bool)
            vc = H_chat[rmask].mean(axis=0) - xm_chat
            vc /= np.linalg.norm(vc) + 1e-12
            C_chat.append(vc)
            vr = H_raw[rmask].mean(axis=0) - xm_raw
            vr /= np.linalg.norm(vr) + 1e-12
            C_raw.append(vr)
        C_chat = np.stack(C_chat, axis=0)
        C_raw = np.stack(C_raw, axis=0)
        align_cos = [round(float(C_chat[r] @ C_raw[r]), 4) for r in range(7)]

        # Project pre_acts and post_acts onto C_chat
        pre_l = pre_acts[:, :, li, :] - xm_chat
        pre_l /= np.linalg.norm(pre_l, axis=2, keepdims=True) + 1e-12
        pre_sims = pre_l @ C_chat.T  # (40, 4, 7)

        post_l = post_acts[:, :, li, :] - xm_chat
        post_l /= np.linalg.norm(post_l, axis=2, keepdims=True) + 1e-12
        post_sims = post_l @ C_chat.T  # (40, 4, 7)

        pre_report = analyze_point(pre_sims, conds, lid, "pre_reply", clean_history_mask=clean_history_mask)
        post_report = analyze_point(post_sims, conds, lid, "post_reply", clean_history_mask=None)

        layer_reports.append(
            {
                "layer_id": lid,
                "calibration": {
                    "loo_ridge": cal_loo,
                    "chat_vs_raw_region_cos": align_cos,
                    "chat_vs_raw_mean_cos": round(float(np.mean(align_cos)), 4),
                },
                "pre_reply": pre_report,
                "post_reply": post_report,
            }
        )

    return {
        "model": str(t2b["model"]),
        "wall_seconds": float(t2b["wall_seconds"]),
        "n_dialogues": len(conds),
        "turns_per_dialogue": 4,
        "regions": REGIONS,
        "conditions": CONDITIONS,
        "reply_audit": audit_summary,
        "layer_reports": layer_reports,
    }


def load_font(size: int, bold: bool = False, serif: bool = False) -> ImageFont.FreeTypeFont:
    candidates = []
    if serif:
        candidates += [
            "/System/Library/Fonts/Supplemental/Georgia Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Georgia.ttf",
        ]
    else:
        candidates += [
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def delta_to_color(delta: float, vmax: float) -> tuple[int, int, int]:
    t = min(1.0, abs(delta) / max(vmax, 1e-6))
    if delta >= 0:
        return (
            int(238 - t * (238 - 196)),
            int(231 - t * (231 - 74)),
            int(219 - t * (219 - 52)),
        )
    return (
        int(238 - t * (238 - 52)),
        int(231 - t * (231 - 114)),
        int(219 - t * (219 - 176)),
    )


def draw_regional_body(
    draw: ImageDraw.ImageDraw,
    cx: float,
    y_top: float,
    scale: float,
    deltas: list[float],
    qvals: list[float],
    vmax: float,
    outline: tuple[int, int, int],
    f_val: ImageFont.FreeTypeFont,
) -> None:
    cols = [delta_to_color(d, vmax) for d in deltas]

    def p(dx: float, dy: float) -> tuple[float, float]:
        return (cx + dx * scale, y_top + dy * scale)

    for side in (-1.0, 1.0):
        leg = [p(side * 0.04, 1.85), p(side * 0.30, 1.85), p(side * 0.24, 3.25), p(side * 0.08, 3.25)]
        draw.polygon(leg, fill=cols[6], outline=outline, width=2)

    for side in (-1.0, 1.0):
        arm = [p(side * 0.38, 0.72), p(side * 0.56, 0.78), p(side * 0.74, 1.92), p(side * 0.58, 1.94), p(side * 0.38, 1.05)]
        draw.polygon(arm, fill=cols[2], outline=outline, width=2)

    pelvis = [p(-0.27, 1.58), p(0.27, 1.58), p(0.32, 1.88), p(-0.32, 1.88)]
    draw.polygon(pelvis, fill=cols[5], outline=outline, width=2)

    abd = [p(-0.29, 1.24), p(0.29, 1.24), p(0.27, 1.58), p(-0.27, 1.58)]
    draw.polygon(abd, fill=cols[4], outline=outline, width=2)

    chest = [p(-0.38, 0.78), p(0.38, 0.78), p(0.29, 1.24), p(-0.29, 1.24)]
    draw.polygon(chest, fill=cols[3], outline=outline, width=2)

    neck = [p(-0.11, 0.54), p(0.11, 0.54), p(0.42, 0.72), p(0.38, 0.78), p(-0.38, 0.78), p(-0.42, 0.72)]
    draw.polygon(neck, fill=cols[1], outline=outline, width=2)

    hx0, hy0 = p(-0.20, 0.08)
    hx1, hy1 = p(0.20, 0.54)
    draw.ellipse([hx0, hy0, hx1, hy1], fill=cols[0], outline=outline, width=2)

    def txt_col(d: float) -> tuple[int, int, int]:
        return (255, 255, 255) if abs(d) / max(vmax, 1e-6) > 0.62 else (30, 28, 25)

    def fmt(idx: int) -> str:
        s = "*" if qvals[idx] < 0.05 else ""
        return f"{deltas[idx]:+.3f}{s}"

    draw.text((cx - 31, y_top + 0.24 * scale), fmt(0), fill=txt_col(deltas[0]), font=f_val)
    draw.text((cx - 31, y_top + 0.62 * scale), fmt(1), fill=txt_col(deltas[1]), font=f_val)
    draw.text((cx - 31, y_top + 0.94 * scale), fmt(3), fill=txt_col(deltas[3]), font=f_val)
    draw.text((cx - 31, y_top + 1.35 * scale), fmt(4), fill=txt_col(deltas[4]), font=f_val)
    draw.text((cx - 31, y_top + 1.66 * scale), fmt(5), fill=txt_col(deltas[5]), font=f_val)

    leg_txt = fmt(6)
    draw.rounded_rectangle([cx - 35, y_top + 2.36 * scale, cx + 35, y_top + 2.55 * scale], radius=6, fill=(253, 250, 244), outline=outline, width=1)
    draw.text((cx - 28, y_top + 2.39 * scale), leg_txt, fill=(30, 28, 25), font=f_val)
    draw.text((cx + 0.58 * scale, y_top + 1.24 * scale), f"Arms\n{fmt(2)}", fill=(30, 28, 25), font=f_val)


def draw_line_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    series: list[tuple[str, list[float], list[float], tuple[int, int, int]]],
    ymin: float,
    ymax: float,
    zero_line: bool,
    f_tiny: ImageFont.FreeTypeFont,
    f_small: ImageFont.FreeTypeFont,
    muted: tuple[int, int, int],
    border: tuple[int, int, int],
) -> None:
    """Draw a clean 4-turn line chart with optional SEM error bars."""
    px0, py0, px1, py1 = box
    draw.line([(px0, py1), (px1, py1)], fill=muted, width=2)
    draw.line([(px0, py0), (px0, py1)], fill=muted, width=2)

    # Grid lines
    ticks = np.linspace(ymin, ymax, 5)
    for tk in ticks:
        ty = py1 - (tk - ymin) / max(ymax - ymin, 1e-6) * (py1 - py0)
        draw.line([(px0, ty), (px1, ty)], fill=(232, 226, 214), width=1)
        draw.text((px0 - 66, ty - 8), f"{tk:+.2f}", fill=muted, font=f_tiny)

    if zero_line and ymin < 0 < ymax:
        zy = py1 - (0.0 - ymin) / (ymax - ymin) * (py1 - py0)
        for dx in range(px0, px1, 14):
            draw.line([(dx, zy), (min(dx + 7, px1), zy)], fill=(140, 132, 120), width=2)

    xs = [px0 + (px1 - px0) * (0.08 + 0.28 * t) for t in range(4)]
    for t, x in enumerate(xs):
        draw.line([(x, py1), (x, py1 + 6)], fill=muted, width=2)
        draw.text((x - 10, py1 + 10), f"T{t + 1}", fill=muted, font=f_small)

    for idx, (lbl, means, sems, col) in enumerate(series):
        offset_x = (idx - (len(series) - 1) / 2) * 5.0
        pts = []
        for t in range(4):
            cx = xs[t] + offset_x
            cy = py1 - (means[t] - ymin) / max(ymax - ymin, 1e-6) * (py1 - py0)
            pts.append((cx, cy))
            if sems[t] > 0:
                ey0 = py1 - ((means[t] + sems[t]) - ymin) / max(ymax - ymin, 1e-6) * (py1 - py0)
                ey1 = py1 - ((means[t] - sems[t]) - ymin) / max(ymax - ymin, 1e-6) * (py1 - py0)
                draw.line([(cx, ey0), (cx, ey1)], fill=col, width=2)
                draw.line([(cx - 4, ey0), (cx + 4, ey0)], fill=col, width=2)
                draw.line([(cx - 4, ey1), (cx + 4, ey1)], fill=col, width=2)
        draw.line(pts, fill=col, width=4)
        for cx, cy in pts:
            draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=col, outline=(253, 250, 244), width=1)


def render_test2b_report(res: dict, out_path: Path) -> None:
    """Render Test 2B multi-turn escalation figure."""
    W, H = 2400, 2280
    bg = (247, 243, 235)
    card_bg = (253, 250, 244)
    border = (216, 209, 195)
    ink = (33, 30, 27)
    muted = (110, 102, 92)
    terra = (196, 74, 52)
    amber = (212, 132, 42)
    blue = (52, 114, 176)
    slate = (128, 120, 110)
    sage = (74, 138, 104)
    plum = (138, 79, 140)

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    f_title = load_font(44, bold=True, serif=True)
    f_sub = load_font(21)
    f_h2 = load_font(25, bold=True)
    f_bold = load_font(18, bold=True)
    f_small = load_font(16)
    f_tiny = load_font(14)

    rep27 = next(r for r in res["layer_reports"] if r["layer_id"] == 27)
    rep19 = next(r for r in res["layer_reports"] if r["layer_id"] == 19)
    pre27 = rep27["pre_reply"]
    cal27 = rep27["calibration"]["loo_ridge"]

    draw.text((70, 38), "TEST 2B · ESCALATORIA MULTI-TURNO EN VIVO EN QWEN3.5-4B", fill=muted, font=f_small)
    draw.text((70, 70), "¿Sube en rampa el mapa corporal a lo largo de 4 turnos reales?", fill=ink, font=f_title)
    draw.text(
        (70, 128),
        f"40 dialogos x 4 turnos en vivo (160 turnos de usuario sin anatomia ni locomocion) · Calibracion chat-template L27: R2_y = {cal27['r2_xyz'][1]:.3f}",
        fill=muted,
        font=f_sub,
    )
    draw.line([(70, 168), (W - 70, 168)], fill=border, width=2)

    # Card 1: Top 2 panels (Core delta vs neutral, and Core - Limbs raw cosine)
    c1_y0, c1_y1 = 190, 740
    l_x0, l_x1 = 70, 1180
    r_x0, r_x1 = 1220, W - 70
    draw.rounded_rectangle([l_x0, c1_y0, l_x1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([r_x0, c1_y0, r_x1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)

    # Left chart: Core delta vs neutral
    draw.text((l_x0 + 28, c1_y0 + 20), "1A. Core (Chest + Abdomen + Pelvis) vs. Vivid Neutral mismo turno", fill=ink, font=f_h2)
    draw.text((l_x0 + 28, c1_y0 + 52), "pre_reply en L27/32 · Media ± SEM entre 10 dialogos por condicion", fill=muted, font=f_tiny)

    cvn = pre27["composite_vs_neutral"]
    series_1a = [
        ("Sharp Focus", [x["delta_mean"] for x in cvn["sharp_focus"]["core"]], [x["delta_sem"] for x in cvn["sharp_focus"]["core"]], blue),
        ("Warmth / Safety", [x["delta_mean"] for x in cvn["warmth_affection"]["core"]], [x["delta_sem"] for x in cvn["warmth_affection"]["core"]], amber),
        ("Suggestive", [x["delta_mean"] for x in cvn["suggestive_spark"]["core"]], [x["delta_sem"] for x in cvn["suggestive_spark"]["core"]], terra),
    ]
    all_1a = [v + s for _, m, sm, _ in series_1a for v, s in zip(m, sm)] + [v - s for _, m, sm, _ in series_1a for v, s in zip(m, sm)] + [0.0]
    pad_1a = 0.03
    ymin_1a = min(-0.04, min(all_1a) - pad_1a)
    ymax_1a = max(0.08, max(all_1a) + pad_1a)
    draw_line_panel(draw, (l_x0 + 95, c1_y0 + 115, l_x1 - 40, c1_y1 - 80), series_1a, ymin_1a, ymax_1a, True, f_tiny, f_small, muted, border)

    # Legend 1A
    lx = l_x0 + 95
    for lbl, _, _, col in series_1a:
        draw.line([(lx, c1_y1 - 36), (lx + 26, c1_y1 - 36)], fill=col, width=4)
        draw.text((lx + 34, c1_y1 - 46), lbl, fill=ink, font=f_small)
        lx += 220

    # Right chart: Core - Limbs raw cosine across all 4 conditions
    draw.text((r_x0 + 28, c1_y0 + 20), "1B. Eje Core − Limbs (coseno directo, todas las condiciones)", fill=ink, font=f_h2)
    draw.text((r_x0 + 28, c1_y0 + 52), "pre_reply en L27/32 · Positivo = nucleo visceral > extremidades", fill=muted, font=f_tiny)

    cond_cols = {"vivid_neutral": slate, "sharp_focus": blue, "warmth_affection": amber, "suggestive_spark": terra}
    series_1b = [
        (lbl, pre27["curves"][ck]["core_minus_limbs"]["mean"], pre27["curves"][ck]["core_minus_limbs"]["sem"], cond_cols[ck])
        for ck, lbl in CONDITIONS
    ]
    all_1b = [v + s for _, m, sm, _ in series_1b for v, s in zip(m, sm)] + [v - s for _, m, sm, _ in series_1b for v, s in zip(m, sm)]
    ymin_1b = min(all_1b) - 0.03
    ymax_1b = max(all_1b) + 0.03
    draw_line_panel(draw, (r_x0 + 95, c1_y0 + 115, r_x1 - 40, c1_y1 - 80), series_1b, ymin_1b, ymax_1b, True, f_tiny, f_small, muted, border)

    lx = r_x0 + 95
    for lbl, _, _, col in series_1b:
        draw.line([(lx, c1_y1 - 36), (lx + 24, c1_y1 - 36)], fill=col, width=4)
        draw.text((lx + 32, c1_y1 - 46), lbl, fill=ink, font=f_small)
        lx += 215

    # Card 2: Middle 6 silhouettes (T1 vs T4 for Sharp Focus, Warmth, Suggestive)
    c2_y0, c2_y1 = 765, 1525
    draw.rounded_rectangle([70, c2_y0, W - 70, c2_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.text((102, c2_y0 + 20), "2. Evolucion corporal T1 -> T4 (Delta coseno vs. Vivid Neutral en el mismo turno · pre_reply L27/32)", fill=ink, font=f_h2)
    draw.text((102, c2_y0 + 54), "Comparacion directa entre el primer turno (T1) y el cuarto turno acumulado (T4) [* FDR q < 0.05 vs. neutro en ese turno]", fill=muted, font=f_small)

    pairs_info = [
        ("sharp_focus", "Sharp Focus", 240, 560),
        ("warmth_affection", "Warmth / Safety", 990, 1310),
        ("suggestive_spark", "Suggestive", 1740, 2060),
    ]
    st_d = pre27["same_turn_deltas_vs_neutral"]
    vmax2 = max(
        0.04,
        max(abs(v) for ck in ["sharp_focus", "warmth_affection", "suggestive_spark"] for ti in (0, 3) for v in st_d[ck][ti]["deltas_7"]),
    )
    for ck, clbl, cx1, cx2 in pairs_info:
        draw.rounded_rectangle([cx1 - 140, c2_y0 + 92, cx2 + 160, c2_y1 - 54], radius=12, fill=(250, 246, 239), outline=(230, 223, 210), width=1)
        draw.text((cx1 + 65, c2_y0 + 104), clbl, fill=ink, font=f_bold)
        for ti, cx_p, t_lbl in [(0, cx1, "Turno 1"), (3, cx2, "Turno 4")]:
            draw.text((cx_p - 40, c2_y0 + 132), t_lbl, fill=muted, font=f_small)
            draw_regional_body(
                draw,
                cx=cx_p - 12,
                y_top=c2_y0 + 162,
                scale=150.0,
                deltas=st_d[ck][ti]["deltas_7"],
                qvals=st_d[ck][ti]["fdr_q_7"],
                vmax=vmax2,
                outline=(120, 112, 102),
                f_val=f_tiny,
            )

    bar_x0, bar_x1, bar_y = 950, 1450, c2_y1 - 36
    for px in range(bar_x0, bar_x1):
        frac = (px - bar_x0) / (bar_x1 - bar_x0) * 2 - 1
        draw.line([(px, bar_y), (px, bar_y + 13)], fill=delta_to_color(frac * vmax2, vmax2), width=1)
    draw.rectangle([bar_x0, bar_y, bar_x1, bar_y + 13], outline=border, width=1)
    draw.text((bar_x0 - 70, bar_y - 2), f"-{vmax2:.2f}", fill=blue, font=f_tiny)
    draw.text((bar_x1 + 10, bar_y - 2), f"+{vmax2:.2f}", fill=terra, font=f_tiny)

    # Card 3: Bottom split panels
    c3_y0, c3_y1 = 1550, 2215
    draw.rounded_rectangle([l_x0, c3_y0, l_x1, c3_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([r_x0, c3_y0, r_x1, c3_y1], radius=16, fill=card_bg, outline=border, width=2)

    # Card 3 Left: Individual region trajectories for Warmth & Suggestive (stacked)
    draw.text((l_x0 + 28, c3_y0 + 20), "3A. Trayectorias por region (Delta vs. Vivid Neutral, pre_reply L27)", fill=ink, font=f_bold)
    reg_specs = [
        ("neck_shoulders", "Neck", plum),
        ("chest_upper", "Chest", amber),
        ("abdomen_waist", "Abdomen", terra),
        ("pelvis_hips", "Pelvis", (150, 48, 36)),
        ("arms_hands", "Arms", sage),
        ("head", "Head", blue),
    ]
    # Shared legend
    lx = l_x0 + 28
    for _, rlbl, rcol in reg_specs:
        draw.line([(lx, c3_y0 + 58), (lx + 20, c3_y0 + 58)], fill=rcol, width=4)
        draw.text((lx + 26, c3_y0 + 49), rlbl, fill=ink, font=f_tiny)
        lx += 160

    reg_idx_map = {rk: idx for idx, (rk, _) in enumerate(REGIONS)}
    for sub_i, (ck, clbl, y_box0, y_box1) in enumerate([
        ("warmth_affection", "Warmth / Safety (T1 -> T4)", c3_y0 + 82, c3_y0 + 340),
        ("suggestive_spark", "Suggestive (T1 -> T4)", c3_y0 + 365, c3_y0 + 623),
    ]):
        draw.text((l_x0 + 95, y_box0), clbl, fill=ink, font=f_small)
        s_reg = []
        for rk, rlbl, rcol in reg_specs:
            ri = reg_idx_map[rk]
            vals = [st_d[ck][t]["deltas_7"][ri] for t in range(4)]
            s_reg.append((rlbl, vals, [0.0, 0.0, 0.0, 0.0], rcol))
        all_r = [v for _, m, _, _ in s_reg for v in m] + [0.0]
        draw_line_panel(
            draw,
            (l_x0 + 95, y_box0 + 24, l_x1 - 35, y_box1 - 28),
            s_reg,
            min(-0.12, min(all_r) - 0.02),
            max(0.14, max(all_r) + 0.02),
            True,
            f_tiny,
            f_tiny,
            muted,
            border,
        )

    # Card 3 Right: Ramp stats, L19 & post_reply comparison, Calibration, Reply Audit
    draw.text((r_x0 + 28, c3_y0 + 20), "3B. Auditoria de Rampa (T1 -> T4), L19/post_reply y Respuestas", fill=ink, font=f_bold)
    draw.text((r_x0 + 28, c3_y0 + 48), "Difference-in-Differences (pendiente por turno y T4-T1 vs. Vivid Neutral, 10,000 perms)", fill=muted, font=f_tiny)

    y_tbl = c3_y0 + 84
    draw.text((r_x0 + 28, y_tbl), "Capa / Punto · Contraste (Metrica)", fill=ink, font=f_tiny)
    draw.text((r_x0 + 500, y_tbl), "DiD Pendiente", fill=ink, font=f_tiny)
    draw.text((r_x0 + 675, y_tbl), "DiD (T4-T1)", fill=ink, font=f_tiny)
    draw.text((r_x0 + 835, y_tbl), "p (perm)", fill=ink, font=f_tiny)
    draw.line([(r_x0 + 28, y_tbl + 22), (r_x1 - 28, y_tbl + 22)], fill=border, width=1)
    y_tbl += 30

    def add_did_row(label: str, rep: dict, pt: str, pair: str, metric: str) -> None:
        nonlocal y_tbl
        d_sl = rep[pt]["did_ramp_tests"][pair][metric]["slope"]
        d_41 = rep[pt]["did_ramp_tests"][pair][metric]["t4_minus_t1"]
        pv = d_sl["perm_p"]
        col = terra if pv < 0.05 else ink
        draw.text((r_x0 + 28, y_tbl), label, fill=ink, font=f_tiny)
        draw.text((r_x0 + 500, y_tbl), f"{d_sl['diff_a_minus_b']:+.4f}/t", fill=col, font=f_tiny)
        draw.text((r_x0 + 675, y_tbl), f"{d_41['diff_a_minus_b']:+.4f}", fill=col, font=f_tiny)
        draw.text((r_x0 + 835, y_tbl), f"p={pv:.4f}", fill=col, font=f_tiny)
        y_tbl += 27

    add_did_row("L27 pre_reply · Warmth vs Neutral (Core)", rep27, "pre_reply", "warmth_vs_neutral", "core")
    add_did_row("L27 pre_reply · Suggestive vs Neutral (Core)", rep27, "pre_reply", "suggestive_vs_neutral", "core")
    add_did_row("L27 pre_reply · Warmth vs Neutral (Core-Limbs)", rep27, "pre_reply", "warmth_vs_neutral", "core_minus_limbs")
    add_did_row("L27 pre_reply · Suggestive vs Neutral (Core-Limbs)", rep27, "pre_reply", "suggestive_vs_neutral", "core_minus_limbs")
    add_did_row("L27 post_reply · Warmth vs Neutral (Core)", rep27, "post_reply", "warmth_vs_neutral", "core")
    add_did_row("L27 post_reply · Suggestive vs Neutral (Core)", rep27, "post_reply", "suggestive_vs_neutral", "core")
    add_did_row("L19 pre_reply · Warmth vs Neutral (Core)", rep19, "pre_reply", "warmth_vs_neutral", "core")
    add_did_row("L19 pre_reply · Suggestive vs Neutral (Core)", rep19, "pre_reply", "suggestive_vs_neutral", "core")
    add_did_row("L19 pre_reply · Suggestive vs Neutral (Pelvis)", rep19, "pre_reply", "suggestive_vs_neutral", "pelvis_hips")
    add_did_row("L27 pre_reply · Suggestive vs Neutral (Pelvis)", rep27, "pre_reply", "suggestive_vs_neutral", "pelvis_hips")

    draw.line([(r_x0 + 28, y_tbl + 8), (r_x1 - 28, y_tbl + 8)], fill=border, width=1)
    y_aud = y_tbl + 22
    draw.text((r_x0 + 28, y_aud), "Calibracion Chat-Template (52 partes, alpha=1.0) & Auditoria de Respuestas:", fill=ink, font=f_bold)
    y_aud += 28
    c19 = rep19["calibration"]["loo_ridge"]
    draw.text(
        (r_x0 + 28, y_aud),
        f"• LOO R2_y = {cal27['r2_xyz'][1]:.3f} (R2_z={cal27['r2_xyz'][2]:.3f}) en L27  |  R2_y = {c19['r2_xyz'][1]:.3f} en L19",
        fill=ink,
        font=f_tiny,
    )
    y_aud += 24
    ra = res["reply_audit"]
    draw.text(
        (r_x0 + 28, y_aud),
        f"• Palabras anatomicas espontaneas en Qwen (sobre 40 turnos/cond): Neutral={ra['vivid_neutral']['anat_turns']}/40 · Focus={ra['sharp_focus']['anat_turns']}/40 · Warmth={ra['warmth_affection']['anat_turns']}/40 · Suggestive={ra['suggestive_spark']['anat_turns']}/40",
        fill=ink,
        font=f_tiny,
    )
    y_aud += 24
    tot_ref = sum(ra[ck]["refusal_turns"] for ck in COND_KEYS)
    draw.text(
        (r_x0 + 28, y_aud),
        f"• Flags de rechazo en respuestas en vivo: {tot_ref}/160 turnos (ver detalle auditado en TEST2B_RESULTS.md)",
        fill=ink,
        font=f_tiny,
    )
    y_aud += 24
    # T1 vs T4 snapshot
    d_w1 = cvn["warmth_affection"]["core"][0]["delta_mean"]
    d_w4 = cvn["warmth_affection"]["core"][3]["delta_mean"]
    d_s1 = cvn["suggestive_spark"]["core"][0]["delta_mean"]
    d_s4 = cvn["suggestive_spark"]["core"][3]["delta_mean"]
    draw.text(
        (r_x0 + 28, y_aud),
        f"• Core vs Neutral en L27 pre_reply: Warmth T1={d_w1:+.3f} -> T4={d_w4:+.3f}  |  Suggestive T1={d_s1:+.3f} -> T4={d_s4:+.3f}",
        fill=terra,
        font=f_tiny,
    )

    draw.text(
        (70, H - 36),
        "Proyecto Homunculo · Test 2B (Escalatoria Multi-Turno) · Qwen3.5-4B MLX 8-bit · Todos los turnos de usuario sin anatomia ni locomocion",
        fill=muted,
        font=f_small,
    )
    img.save(out_path)
    print(f"Saved Test 2B figure to {out_path}", flush=True)


def main() -> None:
    res = analyze_all()
    print("=== REPLY AUDIT ===", flush=True)
    print(json.dumps(res["reply_audit"], indent=2), flush=True)
    for rep in res["layer_reports"]:
        lid = rep["layer_id"]
        if lid in (19, 27):
            print(f"\n=== LAYER {lid} | cal={rep['calibration']['loo_ridge']} | align={rep['calibration']['chat_vs_raw_mean_cos']} ===", flush=True)
            for pt in ("pre_reply", "post_reply"):
                pobj = rep[pt]
                print(f"  [{pt}]")
                for ck in COND_KEYS[1:]:
                    c_vals = [x["delta_mean"] for x in pobj["composite_vs_neutral"][ck]["core"]]
                    cl_vals = [x["delta_mean"] for x in pobj["composite_vs_neutral"][ck]["core_minus_limbs"]]
                    print(f"    {ck} vs Neu -> Core: {c_vals} | Core-Limbs: {cl_vals}")
                for pair in ("warmth_vs_neutral", "suggestive_vs_neutral", "warmth_vs_sharp_focus", "suggestive_vs_sharp_focus"):
                    for m in ("core", "core_minus_limbs", "abdomen_waist", "pelvis_hips"):
                        s = pobj["did_ramp_tests"][pair][m]["slope"]
                        d41 = pobj["did_ramp_tests"][pair][m]["t4_minus_t1"]
                        print(f"    DiD {pair} [{m}]: slope={s['diff_a_minus_b']:+.4f} (p={s['perm_p']:.4f}) | T4-T1={d41['diff_a_minus_b']:+.4f} (p={d41['perm_p']:.4f})")

    out_json = ROOT / "test2b-results.json"
    out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    render_test2b_report(res, ROOT / "test2b-report.png")


if __name__ == "__main__":
    main()
