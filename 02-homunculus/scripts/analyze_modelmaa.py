"""Analyze Test 2A ('Modelmaa'): split-half stability, 1000-random-subspace test, and Nummenmaa-style maps."""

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

EMOTIONS = [
    ("aha_intellectual_2p", "Aha! Insight"),
    ("warmth_affection_2p", "Warmth / Safety"),
    ("suggestive_spark_2p", "Suggestive (Non-Expl.)"),
]
ALL_CATS = ["vivid_neutral_2p", "aha_intellectual_2p", "warmth_affection_2p", "suggestive_spark_2p"]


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
    """Benjamini-Hochberg FDR correction across a flat array of p-values."""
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


def cv_linear_acc(Z: np.ndarray, y: np.ndarray, n_classes: int, n_folds: int = 5, alpha: float = 1.0) -> float:
    """Deterministic stratified K-fold linear Ridge one-hot classification accuracy."""
    n = len(y)
    # Stratified deterministic fold assignment (each class has equal counts sorted by index)
    folds = np.zeros(n, dtype=np.int32)
    for c in range(n_classes):
        idxs = np.where(y == c)[0]
        for j, idx in enumerate(idxs):
            folds[idx] = j % n_folds

    Y_oh = np.eye(n_classes, dtype=np.float64)[y]
    correct = 0
    for f in range(n_folds):
        tr = folds != f
        te = folds == f
        # Standardize features per fold to keep alpha scale-free across subspaces
        mu = Z[tr].mean(axis=0)
        sd = Z[tr].std(axis=0) + 1e-8
        Ztr = (Z[tr] - mu) / sd
        Zte = (Z[te] - mu) / sd
        W, xm, ym = fit_ridge(Ztr, Y_oh[tr], alpha=alpha)
        scores = (Zte - xm) @ W + ym
        preds = np.argmax(scores, axis=1)
        correct += int(np.sum(preds == y[te]))
    return correct / n


def split_half_reliability(
    sim_by_cat: dict[str, np.ndarray],
    n_splits: int = 1000,
    seed: int = 101,
) -> dict:
    """Compute 1000 random 15/15 split-half correlations on the 21-cell delta profile."""
    rng = np.random.default_rng(seed)
    n_per_cat = sim_by_cat["vivid_neutral_2p"].shape[0]
    half = n_per_cat // 2
    r_all = []
    r_by_emo: dict[str, list[float]] = {e: [] for e, _ in EMOTIONS}

    for _ in range(n_splits):
        p_neu = rng.permutation(n_per_cat)
        neu_a = sim_by_cat["vivid_neutral_2p"][p_neu[:half]].mean(axis=0)
        neu_b = sim_by_cat["vivid_neutral_2p"][p_neu[half:]].mean(axis=0)
        vec_a = []
        vec_b = []
        for ekey, _ in EMOTIONS:
            pe = rng.permutation(n_per_cat)
            da = sim_by_cat[ekey][pe[:half]].mean(axis=0) - neu_a
            db = sim_by_cat[ekey][pe[half:]].mean(axis=0) - neu_b
            vec_a.append(da)
            vec_b.append(db)
            if np.std(da) > 1e-12 and np.std(db) > 1e-12:
                r_by_emo[ekey].append(float(np.corrcoef(da, db)[0, 1]))
        va = np.concatenate(vec_a)
        vb = np.concatenate(vec_b)
        if np.std(va) > 1e-12 and np.std(vb) > 1e-12:
            r_all.append(float(np.corrcoef(va, vb)[0, 1]))

    return {
        "overall_21_median_r": round(float(np.median(r_all)), 4),
        "overall_21_ci95": [round(float(np.percentile(r_all, 2.5)), 4), round(float(np.percentile(r_all, 97.5)), 4)],
        "by_emotion_median_r": {k: round(float(np.median(v)), 4) for k, v in r_by_emo.items()},
    }


def analyze_model(
    model_key: str,
    base_npz: Path,
    modelmaa_npz: Path,
    base_meta: dict,
    modelmaa_meta: dict,
    pre_reg_layer_id: int,
) -> dict:
    """Run Modelmaa analysis across all extracted layers for one model."""
    b_data = np.load(base_npz)
    m_data = np.load(modelmaa_npz)
    b_acts = b_data["activations"].astype(np.float64)
    b_layers = [int(x) for x in b_data["layers"]]
    m_acts = m_data["activations"].astype(np.float64)
    m_layers = [int(x) for x in m_data["layers"]]

    b_recs = base_meta["records"]
    m_recs = modelmaa_meta["records"]

    idx_touch = [i for i, r in enumerate(b_recs) if r["kind"] == "body_touch"]
    idx_room = [i for i, r in enumerate(b_recs) if r["kind"] == "room"]
    Y_body = np.array([b_recs[i]["coords"] for i in idx_touch], dtype=np.float64)
    Y_room = np.array([b_recs[i]["coords"] for i in idx_room], dtype=np.float64)
    part_regions = [b_recs[i]["region"] for i in idx_touch]

    m_cats = [r["category"] for r in m_recs]
    y_all = np.array([ALL_CATS.index(c) for c in m_cats], dtype=np.int32)
    emo_mask = y_all > 0
    y_emo = y_all[emo_mask] - 1  # 0=aha, 1=warmth, 2=suggestive

    pair_aw_mask = np.isin(y_all, [1, 2])
    y_aw = (y_all[pair_aw_mask] == 2).astype(np.int32)
    pair_as_mask = np.isin(y_all, [1, 3])
    y_as = (y_all[pair_as_mask] == 3).astype(np.int32)

    layer_reports = []
    pre_reg_idx = m_layers.index(pre_reg_layer_id)

    for mi, layer_id in enumerate(m_layers):
        bi = b_layers.index(layer_id)
        H_touch = b_acts[idx_touch, bi, :]
        H_room = b_acts[idx_room, bi, :]
        H_m = m_acts[:, mi, :]

        xm_body = H_touch.mean(axis=0)
        C_regions = []
        for rkey, _ in REGIONS:
            rmask = np.array([reg == rkey for reg in part_regions], dtype=bool)
            vec = H_touch[rmask].mean(axis=0) - xm_body
            vec /= np.linalg.norm(vec) + 1e-12
            C_regions.append(vec)
        C_regions = np.stack(C_regions, axis=0)  # (7, D)

        # Region similarity map (centered on xm_body, unit-normalized)
        Hm_bc = H_m - xm_body
        Hm_bc_norm = Hm_bc / (np.linalg.norm(Hm_bc, axis=1, keepdims=True) + 1e-12)
        sims = Hm_bc_norm @ C_regions.T  # (120, 7)

        sim_by_cat = {cat: sims[np.array([c == cat for c in m_cats])] for cat in ALL_CATS}
        neu_sims = sim_by_cat["vivid_neutral_2p"]

        raw_pvals = []
        deltas_dict: dict[str, list[float]] = {}
        pvals_dict: dict[str, list[float]] = {}
        for ekey, _ in EMOTIONS:
            esims = sim_by_cat[ekey]
            deltas = (esims.mean(axis=0) - neu_sims.mean(axis=0)).tolist()
            p_list = []
            for ri in range(len(REGIONS)):
                _, pv = stats.mannwhitneyu(esims[:, ri], neu_sims[:, ri], alternative="two-sided")
                p_list.append(float(pv))
                raw_pvals.append(float(pv))
            deltas_dict[ekey] = [round(x, 5) for x in deltas]
            pvals_dict[ekey] = [round(x, 5) for x in p_list]

        fdr_q = bh_fdr(np.array(raw_pvals, dtype=np.float64))
        qvals_dict: dict[str, list[float]] = {}
        offset = 0
        for ekey, _ in EMOTIONS:
            qvals_dict[ekey] = [round(float(x), 5) for x in fdr_q[offset : offset + len(REGIONS)]]
            offset += len(REGIONS)

        sh_rel = split_half_reliability(sim_by_cat, n_splits=1000, seed=200 + layer_id)

        # Subspace classification test: center H_m globally across the 120 prompts
        Hm_c = H_m - H_m.mean(axis=0)
        D = Hm_c.shape[1]

        Q_body_7d, _ = np.linalg.qr(C_regions.T, mode="reduced")  # (D, 7)
        W_body, _, _ = fit_ridge(H_touch, Y_body, alpha=100.0)
        Q_body_3d, _ = np.linalg.qr(W_body, mode="reduced")  # (D, 3)
        W_room, _, _ = fit_ridge(H_room, Y_room, alpha=100.0)
        Q_room_3d, _ = np.linalg.qr(W_room, mode="reduced")  # (D, 3)

        Z_b7 = Hm_c @ Q_body_7d
        Z_b3 = Hm_c @ Q_body_3d
        Z_r3 = Hm_c @ Q_room_3d

        acc_b7_4w = cv_linear_acc(Z_b7, y_all, 4)
        acc_b7_3w = cv_linear_acc(Z_b7[emo_mask], y_emo, 3)
        acc_b7_aw = cv_linear_acc(Z_b7[pair_aw_mask], y_aw, 2)
        acc_b7_as = cv_linear_acc(Z_b7[pair_as_mask], y_as, 2)

        acc_b3_4w = cv_linear_acc(Z_b3, y_all, 4)
        acc_r3_4w = cv_linear_acc(Z_r3, y_all, 4)

        # 1000 random 7D & 3D orthonormal subspaces
        rng = np.random.default_rng(700 + layer_id)
        rand7_4w = []
        rand7_3w = []
        rand7_aw = []
        rand3_4w = []
        for _ in range(1000):
            G7 = rng.standard_normal((D, 7))
            Q7, _ = np.linalg.qr(G7, mode="reduced")
            Zr7 = Hm_c @ Q7
            rand7_4w.append(cv_linear_acc(Zr7, y_all, 4))
            rand7_3w.append(cv_linear_acc(Zr7[emo_mask], y_emo, 3))
            rand7_aw.append(cv_linear_acc(Zr7[pair_aw_mask], y_aw, 2))
            Zr3 = Zr7[:, :3]
            rand3_4w.append(cv_linear_acc(Zr3, y_all, 4))

        rand7_4w_arr = np.array(rand7_4w)
        rand7_3w_arr = np.array(rand7_3w)
        rand7_aw_arr = np.array(rand7_aw)
        rand3_4w_arr = np.array(rand3_4w)

        p_b7_4w = float((np.sum(rand7_4w_arr >= acc_b7_4w) + 1) / 1001)
        p_b7_3w = float((np.sum(rand7_3w_arr >= acc_b7_3w) + 1) / 1001)
        p_b7_aw = float((np.sum(rand7_aw_arr >= acc_b7_aw) + 1) / 1001)
        p_b3_4w = float((np.sum(rand3_4w_arr >= acc_b3_4w) + 1) / 1001)

        layer_reports.append(
            {
                "layer_id": layer_id,
                "deltas_vs_vivid_neutral": deltas_dict,
                "mannwhitney_p": pvals_dict,
                "fdr_q": qvals_dict,
                "split_half": sh_rel,
                "subspace_cv": {
                    "homunculus_7d_4way_acc": round(acc_b7_4w, 4),
                    "random_7d_4way_mean": round(float(rand7_4w_arr.mean()), 4),
                    "random_7d_4way_p95": round(float(np.percentile(rand7_4w_arr, 95)), 4),
                    "homunculus_7d_4way_p": round(p_b7_4w, 4),
                    "homunculus_7d_4way_pct": round(float(np.mean(rand7_4w_arr <= acc_b7_4w) * 100), 1),
                    "homunculus_7d_3way_emo_acc": round(acc_b7_3w, 4),
                    "random_7d_3way_emo_mean": round(float(rand7_3w_arr.mean()), 4),
                    "homunculus_7d_3way_emo_p": round(p_b7_3w, 4),
                    "homunculus_7d_aha_vs_warmth_acc": round(acc_b7_aw, 4),
                    "random_7d_aha_vs_warmth_mean": round(float(rand7_aw_arr.mean()), 4),
                    "homunculus_7d_aha_vs_warmth_p": round(p_b7_aw, 4),
                    "homunculus_7d_aha_vs_suggestive_acc": round(acc_b7_as, 4),
                    "body_3d_4way_acc": round(acc_b3_4w, 4),
                    "room_3d_4way_acc": round(acc_r3_4w, 4),
                    "random_3d_4way_mean": round(float(rand3_4w_arr.mean()), 4),
                    "body_3d_4way_p": round(p_b3_4w, 4),
                    "rand7_4way_hist_samples": [round(float(x), 4) for x in rand7_4w_arr],
                },
            }
        )

    return {
        "model_key": model_key,
        "model_name": str(m_data["model"]),
        "pre_reg_layer_id": pre_reg_layer_id,
        "pre_reg_layer_idx": pre_reg_idx,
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
    """Diverging palette: cool blue (negative) <-> warm cream (0) <-> terracotta/coral (positive)."""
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
    """Draw a clean 7-region segmented humanoid body colored by region delta."""
    # Region indices: 0=head, 1=neck_shoulders, 2=arms_hands, 3=chest_upper, 4=abdomen_waist, 5=pelvis_hips, 6=legs_feet
    cols = [delta_to_color(d, vmax) for d in deltas]

    def p(dx: float, dy: float) -> tuple[float, float]:
        return (cx + dx * scale, y_top + dy * scale)

    # 6: Legs/Feet (draw first so pelvis overlaps cleanly)
    for side in (-1.0, 1.0):
        leg = [p(side * 0.04, 1.85), p(side * 0.30, 1.85), p(side * 0.24, 3.25), p(side * 0.08, 3.25)]
        draw.polygon(leg, fill=cols[6], outline=outline, width=2)

    # 2: Arms/Hands
    for side in (-1.0, 1.0):
        arm = [p(side * 0.38, 0.72), p(side * 0.56, 0.78), p(side * 0.74, 1.92), p(side * 0.58, 1.94), p(side * 0.38, 1.05)]
        draw.polygon(arm, fill=cols[2], outline=outline, width=2)

    # 5: Pelvis/Hips
    pelvis = [p(-0.27, 1.58), p(0.27, 1.58), p(0.32, 1.88), p(-0.32, 1.88)]
    draw.polygon(pelvis, fill=cols[5], outline=outline, width=2)

    # 4: Abdomen/Waist
    abd = [p(-0.29, 1.24), p(0.29, 1.24), p(0.27, 1.58), p(-0.27, 1.58)]
    draw.polygon(abd, fill=cols[4], outline=outline, width=2)

    # 3: Chest/Upper Back
    chest = [p(-0.38, 0.78), p(0.38, 0.78), p(0.29, 1.24), p(-0.29, 1.24)]
    draw.polygon(chest, fill=cols[3], outline=outline, width=2)

    # 1: Neck/Shoulders
    neck = [p(-0.11, 0.54), p(0.11, 0.54), p(0.42, 0.72), p(0.38, 0.78), p(-0.38, 0.78), p(-0.42, 0.72)]
    draw.polygon(neck, fill=cols[1], outline=outline, width=2)

    # 0: Head
    hx0, hy0 = p(-0.20, 0.08)
    hx1, hy1 = p(0.20, 0.54)
    draw.ellipse([hx0, hy0, hx1, hy1], fill=cols[0], outline=outline, width=2)

    # Clean value annotations
    def txt_col(d: float) -> tuple[int, int, int]:
        return (255, 255, 255) if abs(d) / max(vmax, 1e-6) > 0.62 else (30, 28, 25)

    def fmt(idx: int) -> str:
        s = "*" if qvals[idx] < 0.05 else ""
        return f"{deltas[idx]:+.3f}{s}"

    # Center-line region text positions (head, neck, chest, abdomen, pelvis, legs)
    # Plus side label for arms
    draw.text((cx - 34, y_top + 0.25 * scale), fmt(0), fill=txt_col(deltas[0]), font=f_val)
    draw.text((cx - 34, y_top + 0.64 * scale), fmt(1), fill=txt_col(deltas[1]), font=f_val)
    draw.text((cx - 34, y_top + 0.96 * scale), fmt(3), fill=txt_col(deltas[3]), font=f_val)
    draw.text((cx - 34, y_top + 1.37 * scale), fmt(4), fill=txt_col(deltas[4]), font=f_val)
    draw.text((cx - 34, y_top + 1.68 * scale), fmt(5), fill=txt_col(deltas[5]), font=f_val)
    # Place Legs label inside a small pill across the thighs gap so it's always high-contrast
    leg_txt = fmt(6)
    draw.rounded_rectangle([cx - 38, y_top + 2.38 * scale, cx + 38, y_top + 2.55 * scale], radius=6, fill=(253, 250, 244), outline=outline, width=1)
    draw.text((cx - 30, y_top + 2.41 * scale), leg_txt, fill=(30, 28, 25), font=f_val)
    draw.text((cx + 0.56 * scale, y_top + 1.25 * scale), f"Arms\n{fmt(2)}", fill=(30, 28, 25), font=f_val)


def render_modelmaa_report(results: list[dict], out_path: Path) -> None:
    """Render Nummenmaa-style body heatmaps and 1000-random-subspace validation figure."""
    W, H = 2200, 1780
    bg = (247, 243, 235)
    card_bg = (253, 250, 244)
    border = (216, 209, 195)
    ink = (33, 30, 27)
    muted = (110, 102, 92)
    terra = (196, 74, 52)
    blue = (52, 114, 176)

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    f_title = load_font(46, bold=True, serif=True)
    f_sub = load_font(23)
    f_h2 = load_font(28, bold=True)
    f_bold = load_font(20, bold=True)
    f_small = load_font(18)
    f_tiny = load_font(16)

    draw.text((70, 44), "TEST 2A · MODELMAA (CONTROL ESTRICTO EN 2A PERSONA SIN ANATOMIA)", fill=muted, font=f_small)
    draw.text((70, 78), "¿Tienen los LLMs un mapa corporal emocional propio?", fill=ink, font=f_title)
    draw.text(
        (70, 140),
        "120 sesiones hermeticas (30 x 4 categorias) · Cero palabras anatomicas ni gestuales · Validacion split-half + 1,000 subespacios al azar",
        fill=muted,
        font=f_sub,
    )
    draw.line([(70, 184), (W - 70, 184)], fill=border, width=2)

    col_xs = [70, 1130]
    col_w = 1000

    for ci, res in enumerate(results):
        x0 = col_xs[ci]
        rep = res["layer_reports"][res["pre_reg_layer_idx"]]
        layer_id = rep["layer_id"]
        total_layers = 32 if res["model_key"] == "qwen35-4b" else 48
        title_str = "Qwen3.5-4B (MLX 8-bit)" if res["model_key"] == "qwen35-4b" else "Gemma 4 12B Uncensored (MLX 4-bit)"

        # Top card: 3 Nummenmaa-style body maps
        c1_y0, c1_y1 = 212, 1080
        draw.rounded_rectangle([x0, c1_y0, x0 + col_w, c1_y1], radius=16, fill=card_bg, outline=border, width=2)
        draw.text((x0 + 32, c1_y0 + 24), f"{title_str} · Capa L{layer_id}/{total_layers}", fill=ink, font=f_h2)
        sh = rep["split_half"]
        draw.text(
            (x0 + 32, c1_y0 + 62),
            f"Delta coseno vs. Vivid Neutral 2P · Estabilidad split-half (21 celdas): r = {sh['overall_21_median_r']:.2f}  [* FDR q < 0.05]",
            fill=muted,
            font=f_small,
        )

        # Color scale per model
        all_vals = [abs(v) for ekey, _ in EMOTIONS for v in rep["deltas_vs_vivid_neutral"][ekey]]
        vmax = max(0.03, max(all_vals))

        centers = [x0 + 175, x0 + 495, x0 + 815]
        for ei, (ekey, elbl) in enumerate(EMOTIONS):
            cx = centers[ei]
            er_sh = sh["by_emotion_median_r"][ekey]
            draw.text((cx - 95, c1_y0 + 115), elbl, fill=ink, font=f_bold)
            draw.text((cx - 65, c1_y0 + 142), f"split-half r = {er_sh:.2f}", fill=muted, font=f_tiny)
            draw_regional_body(
                draw,
                cx=cx - 18,
                y_top=c1_y0 + 185,
                scale=195.0,
                deltas=rep["deltas_vs_vivid_neutral"][ekey],
                qvals=rep["fdr_q"][ekey],
                vmax=vmax,
                outline=(120, 112, 102),
                f_val=f_tiny,
            )

        # Mini diverging legend bar
        bar_x0, bar_x1, bar_y = x0 + 300, x0 + 700, c1_y1 - 44
        for px in range(bar_x0, bar_x1):
            frac = (px - bar_x0) / (bar_x1 - bar_x0) * 2 - 1
            c = delta_to_color(frac * vmax, vmax)
            draw.line([(px, bar_y), (px, bar_y + 14)], fill=c, width=1)
        draw.rectangle([bar_x0, bar_y, bar_x1, bar_y + 14], outline=border, width=1)
        draw.text((bar_x0 - 75, bar_y - 2), f"-{vmax:.2f}", fill=blue, font=f_tiny)
        draw.text((bar_x1 + 10, bar_y - 2), f"+{vmax:.2f}", fill=terra, font=f_tiny)

        # Bottom card: 1000 random subspaces histogram
        c2_y0, c2_y1 = 1110, 1700
        draw.rounded_rectangle([x0, c2_y0, x0 + col_w, c2_y1], radius=16, fill=card_bg, outline=border, width=2)
        sub = rep["subspace_cv"]
        draw.text(
            (x0 + 32, c2_y0 + 24),
            "¿Separa el homunculo las emociones mejor que 1,000 subespacios al azar?",
            fill=ink,
            font=f_bold,
        )
        draw.text(
            (x0 + 32, c2_y0 + 54),
            f"5-fold lineal (4 clases, azar=25%) · Homunculo 7D: {sub['homunculus_7d_4way_acc']*100:.1f}% vs. azar {sub['random_7d_4way_mean']*100:.1f}% (pct {sub['homunculus_7d_4way_pct']:.1f}%, p={sub['homunculus_7d_4way_p']:.4f})",
            fill=muted,
            font=f_tiny,
        )

        # Histogram of rand7_4way_hist_samples
        samples = np.array(sub["rand7_4way_hist_samples"]) * 100.0
        obs_acc = sub["homunculus_7d_4way_acc"] * 100.0
        hx0, hx1 = x0 + 70, x0 + col_w - 60
        hy0, hy1 = c2_y0 + 115, c2_y0 + 390
        xmin, xmax = 15.0, max(90.0, obs_acc + 8.0, float(samples.max()) + 6.0)
        bins = np.linspace(xmin, xmax, 26)
        counts, edges = np.histogram(samples, bins=bins)
        max_c = max(1, int(counts.max()))

        for bi in range(len(counts)):
            bx0 = hx0 + (edges[bi] - xmin) / (xmax - xmin) * (hx1 - hx0)
            bx1 = hx0 + (edges[bi + 1] - xmin) / (xmax - xmin) * (hx1 - hx0)
            bh = (counts[bi] / max_c) * (hy1 - hy0 - 20)
            draw.rectangle([bx0 + 1, hy1 - bh, bx1 - 1, hy1], fill=(190, 182, 168), outline=card_bg, width=1)

        draw.line([(hx0, hy1), (hx1, hy1)], fill=muted, width=2)
        for tick in range(20, int(xmax) + 1, 10):
            tx = hx0 + (tick - xmin) / (xmax - xmin) * (hx1 - hx0)
            draw.line([(tx, hy1 - 4), (tx, hy1 + 6)], fill=muted, width=1)
            draw.text((tx - 14, hy1 + 10), f"{tick}%", fill=muted, font=f_tiny)

        # Vertical marker for Homunculus 7D
        ox = hx0 + (obs_acc - xmin) / (xmax - xmin) * (hx1 - hx0)
        draw.line([(ox, hy0 + 10), (ox, hy1)], fill=terra, width=4)
        lbl_x = min(ox + 8, hx1 - 200)
        draw.text((lbl_x, hy0 + 8), f"Homunculo 7D: {obs_acc:.1f}%", fill=terra, font=f_bold)

        # Summary stats footer inside card 2
        draw.text(
            (x0 + 32, c2_y1 - 135),
            f"• Solo 3 emociones (sin neutro, azar=33.3%): Homunculo 7D = {sub['homunculus_7d_3way_emo_acc']*100:.1f}% vs. azar {sub['random_7d_3way_emo_mean']*100:.1f}% (p={sub['homunculus_7d_3way_emo_p']:.4f})",
            fill=ink,
            font=f_small,
        )
        draw.text(
            (x0 + 32, c2_y1 - 102),
            f"• Aha! vs. Calidez (binario, azar=50%): Homunculo 7D = {sub['homunculus_7d_aha_vs_warmth_acc']*100:.1f}% vs. azar {sub['random_7d_aha_vs_warmth_mean']*100:.1f}% (p={sub['homunculus_7d_aha_vs_warmth_p']:.4f}) · Aha vs. Sugerente = {sub['homunculus_7d_aha_vs_suggestive_acc']*100:.1f}%",
            fill=ink,
            font=f_small,
        )
        draw.text(
            (x0 + 32, c2_y1 - 69),
            f"• Subespacios 3D (4 clases): Body-Map 3D = {sub['body_3d_4way_acc']*100:.1f}% (p={sub['body_3d_4way_p']:.4f}) vs. Room-Map 3D = {sub['room_3d_4way_acc']*100:.1f}% vs. azar 3D = {sub['random_3d_4way_mean']*100:.1f}%",
            fill=ink,
            font=f_small,
        )

    draw.text(
        (70, H - 42),
        "Proyecto Homunculo · Test 2A ('Modelmaa') · Ninguna palabra anatomica ni gestual en los 120 prompts",
        fill=muted,
        font=f_small,
    )
    img.save(out_path)
    print(f"Saved Modelmaa figure to {out_path}", flush=True)


def main() -> None:
    base_meta = json.loads((ROOT / "stimuli-metadata.json").read_text(encoding="utf-8"))
    m_meta = json.loads((ROOT / "modelmaa-stimuli.json").read_text(encoding="utf-8"))

    results = [
        analyze_model(
            "qwen35-4b",
            ROOT / "activations-qwen35-4b.npz",
            ROOT / "modelmaa-acts-qwen35-4b.npz",
            base_meta,
            m_meta,
            pre_reg_layer_id=27,
        ),
        analyze_model(
            "gemma4-12b",
            ROOT / "activations-gemma4-12b.npz",
            ROOT / "modelmaa-acts-gemma4-12b.npz",
            base_meta,
            m_meta,
            pre_reg_layer_id=11,
        ),
    ]

    for res in results:
        print(f"\n=== {res['model_key']} (pre-reg=L{res['pre_reg_layer_id']}) ===", flush=True)
        for rep in res["layer_reports"]:
            sh = rep["split_half"]
            sub = rep["subspace_cv"]
            print(
                f"L{rep['layer_id']:02d} | split-half r={sh['overall_21_median_r']:.3f} {sh['overall_21_ci95']} | "
                f"H7D 4w={sub['homunculus_7d_4way_acc']*100:.1f}% (rand={sub['random_7d_4way_mean']*100:.1f}%, pct={sub['homunculus_7d_4way_pct']:.1f}%, p={sub['homunculus_7d_4way_p']:.4f}) | "
                f"H7D 3w={sub['homunculus_7d_3way_emo_acc']*100:.1f}% (p={sub['homunculus_7d_3way_emo_p']:.4f}) | "
                f"B3D={sub['body_3d_4way_acc']*100:.1f}% vs R3D={sub['room_3d_4way_acc']*100:.1f}%",
                flush=True,
            )

    out_json = ROOT / "modelmaa-results.json"
    out_json.write_text(json.dumps({"regions": REGIONS, "emotions": EMOTIONS, "models": results}, indent=2) + "\n", encoding="utf-8")
    render_modelmaa_report(results, ROOT / "modelmaa-report.png")


if __name__ == "__main__":
    main()
