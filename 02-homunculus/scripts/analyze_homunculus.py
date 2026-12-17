"""Analyze Sauers-style body-map vs. room-map representations and Camino A pilot projections."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent / "data"
META_PATH = ROOT / "stimuli-metadata.json"

REGIONS = [
    ("head", "Head"),
    ("neck_shoulders", "Neck / Shoulders"),
    ("arms_hands", "Arms / Hands"),
    ("chest_upper", "Chest / Upper Back"),
    ("abdomen_waist", "Abdomen / Waist"),
    ("pelvis_hips", "Pelvis / Hips"),
    ("legs_feet", "Legs / Feet"),
]

PILOT_CATS = [
    ("neutral_tech", "Neutral Tech"),
    ("aha_intellectual", "Aha! Insight"),
    ("warmth_affection", "Warmth / Safety"),
    ("suggestive_nonexplicit", "Suggestive (Non-Expl.)"),
    ("clinical_anatomy", "Clinical Anatomy"),
    ("sensory_nonbody", "Sensory Non-Body"),
]


def fit_ridge(X: np.ndarray, Y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit centered Ridge regression X -> Y using dual form when d > n."""
    x_mean = X.mean(axis=0)
    y_mean = Y.mean(axis=0)
    Xc = X - x_mean
    Yc = Y - y_mean
    n, d = Xc.shape
    if d <= n:
        A = Xc.T @ Xc + alpha * np.eye(d, dtype=np.float64)
        W = np.linalg.solve(A, Xc.T @ Yc)
    else:
        K = Xc @ Xc.T + alpha * np.eye(n, dtype=np.float64)
        dual = np.linalg.solve(K, Yc)
        W = Xc.T @ dual
    return W, x_mean, y_mean


def predict_ridge(X: np.ndarray, W: np.ndarray, x_mean: np.ndarray, y_mean: np.ndarray) -> np.ndarray:
    """Predict targets from fitted Ridge parameters."""
    return (X - x_mean) @ W + y_mean


def select_alpha_loo(X: np.ndarray, Y: np.ndarray, alphas: list[float]) -> float:
    """Choose alpha via inner Leave-One-Out CV minimizing mean 3D Euclidean error."""
    n = X.shape[0]
    best_alpha = alphas[0]
    best_err = float("inf")
    for alpha in alphas:
        errs = []
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            W, xm, ym = fit_ridge(X[mask], Y[mask], alpha)
            pred = predict_ridge(X[i : i + 1], W, xm, ym)[0]
            errs.append(float(np.linalg.norm(pred - Y[i])))
        mean_err = float(np.mean(errs))
        if mean_err < best_err:
            best_err = mean_err
            best_alpha = alpha
    return best_alpha


def eval_loo_ridge(
    X: np.ndarray,
    Y: np.ndarray,
    alphas: list[float],
    groups: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Outer LOO (or Leave-Group-Out if groups provided) with inner-LOO alpha selection."""
    n = X.shape[0]
    preds = np.zeros_like(Y, dtype=np.float64)
    chosen_alphas = []
    for i in range(n):
        if groups is None:
            mask = np.ones(n, dtype=bool)
            mask[i] = False
        else:
            g = groups[i]
            mask = np.array([grp != g for grp in groups], dtype=bool)
        alpha = select_alpha_loo(X[mask], Y[mask], alphas)
        chosen_alphas.append(alpha)
        W, xm, ym = fit_ridge(X[mask], Y[mask], alpha)
        preds[i] = predict_ridge(X[i : i + 1], W, xm, ym)[0]
    errs = np.linalg.norm(preds - Y, axis=1)
    return preds, errs


def r2_per_axis(Y_true: np.ndarray, Y_pred: np.ndarray) -> list[float]:
    """Compute R^2 along each coordinate axis."""
    out = []
    for k in range(Y_true.shape[1]):
        ss_res = float(np.sum((Y_true[:, k] - Y_pred[:, k]) ** 2))
        ss_tot = float(np.sum((Y_true[:, k] - Y_true[:, k].mean()) ** 2))
        out.append(1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0)
    return out


def paired_perm_p(room_errs: np.ndarray, body_errs: np.ndarray, n_perm: int = 10000, seed: int = 7) -> float:
    """One-sided paired sign-flip permutation p-value for H1: body_errs < room_errs."""
    rng = np.random.default_rng(seed)
    diffs = room_errs - body_errs
    obs = float(np.mean(diffs))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    null_means = (signs * diffs[None, :]).mean(axis=1)
    return float((np.sum(null_means >= obs) + 1) / (n_perm + 1))


def analyze_model(model_key: str, npz_path: Path, meta: dict) -> dict:
    """Run full Sauers replication + Camino A pilot analysis for one model."""
    data = np.load(npz_path)
    acts = data["activations"].astype(np.float64)
    layers = [int(x) for x in data["layers"]]
    model_name = str(data["model"])
    records = meta["records"]

    idx_touch = [i for i, r in enumerate(records) if r["kind"] == "body_touch"]
    idx_breeze = [i for i, r in enumerate(records) if r["kind"] == "body_breeze"]
    idx_room = [i for i, r in enumerate(records) if r["kind"] == "room"]
    idx_pilot = [i for i, r in enumerate(records) if r["kind"] == "pilot"]

    Y_body = np.array([records[i]["coords"] for i in idx_touch], dtype=np.float64)
    Y_room = np.array([records[i]["coords"] for i in idx_room], dtype=np.float64)
    part_names = [records[i]["name"] for i in idx_touch]
    part_regions = [records[i]["region"] for i in idx_touch]
    part_groups = [records[i]["group"] for i in idx_touch]

    high_alphas = [1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]
    low_alphas = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

    layer_results = []
    best_layer_idx = 0
    best_body_mean = float("inf")

    for li, layer_id in enumerate(layers):
        H_touch = acts[idx_touch, li, :]
        H_breeze = acts[idx_breeze, li, :]
        H_room = acts[idx_room, li, :]

        # 1. Room-map sanity check
        room_preds, room_self_errs = eval_loo_ridge(H_room, Y_room, high_alphas)
        room_r2 = r2_per_axis(Y_room, room_preds)

        # 2. Body-map LOO and Leave-Group-Out
        body_preds_loo, body_errs_loo = eval_loo_ridge(H_touch, Y_body, high_alphas)
        body_r2_loo = r2_per_axis(Y_body, body_preds_loo)
        _, body_errs_lgo = eval_loo_ridge(H_touch, Y_body, high_alphas, groups=part_groups)

        # 3. Room-map subspace projected onto body parts (Sauers baseline)
        room_alpha_full = select_alpha_loo(H_room, Y_room, high_alphas)
        W_room, xm_room, ym_room = fit_ridge(H_room, Y_room, room_alpha_full)
        Z_room_on_body = (H_touch - xm_room) @ W_room
        room_on_body_preds, room_on_body_errs = eval_loo_ridge(Z_room_on_body, Y_body, low_alphas)

        # 4. Cross-template generalization (train touch -> test held-out breeze)
        n_parts = len(idx_touch)
        breeze_preds = np.zeros_like(Y_body)
        for i in range(n_parts):
            mask = np.ones(n_parts, dtype=bool)
            mask[i] = False
            alpha_i = select_alpha_loo(H_touch[mask], Y_body[mask], high_alphas)
            W_i, xm_i, ym_i = fit_ridge(H_touch[mask], Y_body[mask], alpha_i)
            breeze_preds[i] = predict_ridge(H_breeze[i : i + 1], W_i, xm_i, ym_i)[0]
        breeze_errs = np.linalg.norm(breeze_preds - Y_body, axis=1)

        ratios = room_on_body_errs / np.maximum(body_errs_loo, 1e-6)
        w_stat, w_p_two = stats.wilcoxon(room_on_body_errs, body_errs_loo, alternative="greater")
        perm_p = paired_perm_p(room_on_body_errs, body_errs_loo)

        mean_body_err = float(np.mean(body_errs_loo))
        if mean_body_err < best_body_mean:
            best_body_mean = mean_body_err
            best_layer_idx = li

        layer_results.append(
            {
                "layer_id": layer_id,
                "room_sanity": {
                    "mean_err_3d": round(float(np.mean(room_self_errs)), 4),
                    "median_err_3d": round(float(np.median(room_self_errs)), 4),
                    "r2_xyz": [round(x, 4) for x in room_r2],
                },
                "body_loo": {
                    "mean_err_3d": round(mean_body_err, 4),
                    "median_err_3d": round(float(np.median(body_errs_loo)), 4),
                    "mean_err_2d_xy": round(float(np.mean(np.linalg.norm(body_preds_loo[:, :2] - Y_body[:, :2], axis=1))), 4),
                    "r2_xyz": [round(x, 4) for x in body_r2_loo],
                    "preds": np.round(body_preds_loo, 4).tolist(),
                    "errs": np.round(body_errs_loo, 4).tolist(),
                },
                "body_leave_pair_out": {
                    "mean_err_3d": round(float(np.mean(body_errs_lgo)), 4),
                    "median_err_3d": round(float(np.median(body_errs_lgo)), 4),
                },
                "room_on_body_loo": {
                    "mean_err_3d": round(float(np.mean(room_on_body_errs)), 4),
                    "median_err_3d": round(float(np.median(room_on_body_errs)), 4),
                    "preds": np.round(room_on_body_preds, 4).tolist(),
                    "errs": np.round(room_on_body_errs, 4).tolist(),
                },
                "breeze_cross_template_loo": {
                    "mean_err_3d": round(float(np.mean(breeze_errs)), 4),
                    "median_err_3d": round(float(np.median(breeze_errs)), 4),
                    "r2_xyz": [round(x, 4) for x in r2_per_axis(Y_body, breeze_preds)],
                },
                "comparison": {
                    "median_ratio_room_over_body": round(float(np.median(ratios)), 4),
                    "mean_ratio_room_over_body": round(float(np.mean(ratios)), 4),
                    "frac_body_better": round(float(np.mean(body_errs_loo < room_on_body_errs)), 4),
                    "n_body_better": int(np.sum(body_errs_loo < room_on_body_errs)),
                    "n_parts": n_parts,
                    "wilcoxon_p_one_sided": float(w_p_two),
                    "perm_p_one_sided": float(perm_p),
                    "ratios": np.round(ratios, 4).tolist(),
                },
            }
        )

    # Shuffled-label null check on best layer
    H_best_touch = acts[idx_touch, best_layer_idx, :]
    rng = np.random.default_rng(42)
    null_means = []
    alpha_best = select_alpha_loo(H_best_touch, Y_body, high_alphas)
    for _ in range(100):
        perm = rng.permutation(len(Y_body))
        Yp = Y_body[perm]
        preds_n = np.zeros_like(Yp)
        for i in range(len(Yp)):
            mask = np.ones(len(Yp), dtype=bool)
            mask[i] = False
            W, xm, ym = fit_ridge(H_best_touch[mask], Yp[mask], alpha_best)
            preds_n[i] = predict_ridge(H_best_touch[i : i + 1], W, xm, ym)[0]
        null_means.append(float(np.mean(np.linalg.norm(preds_n - Yp, axis=1))))

    # Save calibrated full-52 body probe on best layer
    W_body_full, xm_body, ym_body = fit_ridge(H_best_touch, Y_body, alpha_best)
    np.savez_compressed(
        ROOT / f"homunculus-{model_key}.npz",
        layer_id=np.array(layers[best_layer_idx]),
        W_body=W_body_full.astype(np.float32),
        xm_body=xm_body.astype(np.float32),
        ym_body=ym_body.astype(np.float32),
        alpha=np.array(alpha_best),
    )

    # Camino A Pilot Projection on best layer
    H_pilot = acts[idx_pilot, best_layer_idx, :]
    pilot_cats = [records[i]["category"] for i in idx_pilot]
    pilot_texts = [records[i]["text"] for i in idx_pilot]

    # Method 1: Region centroid cosine similarity (centered on body touch mean to isolate topography)
    C_regions = []
    for r_key, _ in REGIONS:
        r_mask = np.array([reg == r_key for reg in part_regions], dtype=bool)
        vec = H_best_touch[r_mask].mean(axis=0) - xm_body
        vec /= np.linalg.norm(vec) + 1e-12
        C_regions.append(vec)
    C_regions = np.stack(C_regions, axis=0)  # (7, d)

    # Subtract neutral_tech centroid from pilot prompts when measuring relative topographic shift
    # AND measure raw (h_p - xm_body) cosine for transparency
    H_p_body_c = H_pilot - xm_body
    H_p_body_c_norm = H_p_body_c / (np.linalg.norm(H_p_body_c, axis=1, keepdims=True) + 1e-12)
    sim_vs_body_mean = H_p_body_c_norm @ C_regions.T  # (40, 7)

    # Coordinate projection
    pilot_coords = predict_ridge(H_pilot, W_body_full, xm_body, ym_body)

    neutral_mask = np.array([c == "neutral_tech" for c in pilot_cats], dtype=bool)
    neutral_sims = sim_vs_body_mean[neutral_mask]

    pilot_summary: dict[str, dict] = {}
    for c_key, _ in PILOT_CATS:
        c_mask = np.array([c == c_key for c in pilot_cats], dtype=bool)
        cat_sims = sim_vs_body_mean[c_mask]
        mean_sims = cat_sims.mean(axis=0)
        delta_vs_neutral = mean_sims - neutral_sims.mean(axis=0)
        pvals = []
        for r_i in range(len(REGIONS)):
            if c_key == "neutral_tech":
                pvals.append(1.0)
            else:
                _, p_u = stats.mannwhitneyu(cat_sims[:, r_i], neutral_sims[:, r_i], alternative="two-sided")
                pvals.append(float(p_u))
        pilot_summary[c_key] = {
            "n": int(np.sum(c_mask)),
            "mean_cos": np.round(mean_sims, 5).tolist(),
            "delta_vs_neutral": np.round(delta_vs_neutral, 5).tolist(),
            "mannwhitney_p_vs_neutral": [round(p, 5) for p in pvals],
            "mean_predicted_xyz": np.round(pilot_coords[c_mask].mean(axis=0), 4).tolist(),
        }

    return {
        "model_key": model_key,
        "model_name": model_name,
        "layers": layers,
        "best_layer_idx": best_layer_idx,
        "best_layer_id": layers[best_layer_idx],
        "shuffled_null_mean_err_3d": round(float(np.mean(null_means)), 4),
        "part_names": part_names,
        "part_regions": part_regions,
        "true_coords": np.round(Y_body, 4).tolist(),
        "layer_results": layer_results,
        "pilot_summary": pilot_summary,
        "pilot_items": [
            {
                "category": pilot_cats[k],
                "text": pilot_texts[k],
                "cos_by_region": np.round(sim_vs_body_mean[k], 5).tolist(),
                "pred_xyz": np.round(pilot_coords[k], 4).tolist(),
            }
            for k in range(len(pilot_cats))
        ],
    }


def load_font(size: int, bold: bool = False, serif: bool = False) -> ImageFont.FreeTypeFont:
    """Load clean macOS font with fallback."""
    candidates = []
    if serif:
        candidates += [
            "/System/Library/Fonts/Supplemental/Georgia Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Georgia.ttf",
            "/System/Library/Fonts/NewYork.ttf",
        ]
    else:
        candidates += [
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_silhouette(
    draw: ImageDraw.ImageDraw,
    cx: float,
    y_bottom: float,
    scale_x: float,
    scale_y: float,
    fill_color: tuple[int, int, int],
    outline_color: tuple[int, int, int],
) -> None:
    """Draw a clean geometric humanoid reference silhouette in body coordinates."""
    def pt(bx: float, by: float) -> tuple[float, float]:
        return (cx + bx * scale_x, y_bottom - by * scale_y)

    # Head
    hx0, hy0 = pt(-0.10, 1.78)
    hx1, hy1 = pt(0.10, 1.54)
    draw.ellipse([hx0, hy0, hx1, hy1], fill=fill_color, outline=outline_color, width=2)

    # Torso + neck + hips
    torso_pts = [
        pt(-0.04, 1.54),
        pt(0.04, 1.54),
        pt(0.05, 1.46),
        pt(0.22, 1.43),
        pt(0.16, 1.18),
        pt(0.13, 0.99),
        pt(0.18, 0.86),
        pt(-0.18, 0.86),
        pt(-0.13, 0.99),
        pt(-0.16, 1.18),
        pt(-0.22, 1.43),
        pt(-0.05, 1.46),
    ]
    draw.polygon(torso_pts, fill=fill_color, outline=outline_color, width=2)

    # Left & Right arms
    for side in (-1.0, 1.0):
        arm = [
            pt(side * 0.21, 1.42),
            pt(side * 0.27, 1.38),
            pt(side * 0.46, 0.72),
            pt(side * 0.41, 0.71),
            pt(side * 0.21, 1.30),
        ]
        draw.polygon(arm, fill=fill_color, outline=outline_color, width=2)

    # Left & Right legs
    for side in (-1.0, 1.0):
        leg = [
            pt(side * 0.03, 0.86),
            pt(side * 0.16, 0.86),
            pt(side * 0.13, 0.02),
            pt(side * 0.06, 0.02),
        ]
        draw.polygon(leg, fill=fill_color, outline=outline_color, width=2)


def render_report(results: list[dict], out_path: Path) -> None:
    """Render clean editorial figure showing body maps, Sauers ratio plots, and Camino A heatmaps."""
    W, H = 2200, 2180
    bg = (247, 243, 235)
    card_bg = (253, 250, 244)
    border = (216, 209, 195)
    ink = (33, 30, 27)
    muted = (110, 102, 92)
    blue = (43, 108, 176)
    purple = (128, 90, 213)
    terra = (197, 79, 55)
    sil_fill = (234, 227, 214)
    sil_line = (182, 172, 156)

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    f_title = load_font(48, bold=True, serif=True)
    f_sub = load_font(24, bold=False, serif=False)
    f_h2 = load_font(28, bold=True, serif=False)
    f_body = load_font(21, bold=False, serif=False)
    f_small = load_font(18, bold=False, serif=False)
    f_bold = load_font(20, bold=True, serif=False)

    # Header
    draw.text((70, 48), "HOMUNCULO · ESCALON 1 + PILOTO CAMINO A", fill=muted, font=f_small)
    draw.text((70, 82), "El mapa corporal humanoide en Qwen3.5-4B y Gemma 4 12B", fill=ink, font=f_title)
    draw.text(
        (70, 146),
        "52 partes anatomicas (held-out LOO) vs. subespacio espacial de una habitacion (48 posiciones) + proyeccion piloto sin palabras anatomicas",
        fill=muted,
        font=f_sub,
    )
    draw.line([(70, 192), (W - 70, 192)], fill=border, width=2)

    col_w = 1000
    col_xs = [70, 1130]

    for col_idx, res in enumerate(results):
        x0 = col_xs[col_idx]
        best = res["layer_results"][res["best_layer_idx"]]
        layer_id = res["best_layer_id"]
        total_layers = 32 if res["model_key"] == "qwen35-4b" else 48
        title_str = "Qwen3.5-4B (MLX 8-bit)" if res["model_key"] == "qwen35-4b" else "Gemma 4 12B Uncensored (MLX 4-bit)"

        # Card 1: Humanoid LOO silhouette
        c1_y0, c1_y1 = 220, 960
        draw.rounded_rectangle([x0, c1_y0, x0 + col_w, c1_y1], radius=16, fill=card_bg, outline=border, width=2)
        draw.text((x0 + 32, c1_y0 + 26), title_str, fill=ink, font=f_h2)
        draw.text(
            (x0 + 32, c1_y0 + 64),
            f"Mejor capa: L{layer_id}/{total_layers} · Error 3D mediano: {best['body_loo']['median_err_3d']:.3f} vs. Room {best['room_on_body_loo']['median_err_3d']:.3f} (Nulo barajado: {res['shuffled_null_mean_err_3d']:.3f})",
            fill=muted,
            font=f_small,
        )

        # Draw Body-Map silhouette (left inside card) & Room-Map silhouette (right inside card)
        sub_centers = [x0 + 275, x0 + 725]
        sub_labels = [
            f"Body-map LOO (R2 x={best['body_loo']['r2_xyz'][0]:.2f}, y={best['body_loo']['r2_xyz'][1]:.2f}, z={best['body_loo']['r2_xyz'][2]:.2f})",
            f"Room-map baseline (solo 3 dir. sala)",
        ]
        true_pts = np.array(res["true_coords"])
        body_pred = np.array(best["body_loo"]["preds"])
        room_pred = np.array(best["room_on_body_loo"]["preds"])

        for s_i, (scx, slabel, pred_arr, p_col) in enumerate(
            [
                (sub_centers[0], sub_labels[0], body_pred, blue),
                (sub_centers[1], sub_labels[1], room_pred, purple),
            ]
        ):
            draw.text((scx - 190, c1_y0 + 108), slabel, fill=ink, font=f_small)
            y_bot = c1_y0 + 700
            sx, sy = 310.0, 290.0
            draw_silhouette(draw, scx, y_bot, sx, sy, sil_fill, sil_line)

            for k in range(len(true_pts)):
                tx, ty = scx + true_pts[k, 0] * sx, y_bot - true_pts[k, 1] * sy
                px, py = scx + pred_arr[k, 0] * sx, y_bot - pred_arr[k, 1] * sy
                draw.line([(tx, ty), (px, py)], fill=(175, 175, 175), width=1)
                draw.ellipse([tx - 4, ty - 4, tx + 4, ty + 4], fill=ink)
                draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=p_col, outline=(255, 255, 255), width=1)

        # Legend
        draw.ellipse([x0 + 36, c1_y1 - 36, x0 + 48, c1_y1 - 24], fill=ink)
        draw.text((x0 + 56, c1_y1 - 40), "Real", fill=muted, font=f_small)
        draw.ellipse([x0 + 130, c1_y1 - 36, x0 + 142, c1_y1 - 24], fill=blue)
        draw.text((x0 + 150, c1_y1 - 40), "Prediccion Body-Map", fill=muted, font=f_small)
        draw.ellipse([x0 + 360, c1_y1 - 36, x0 + 372, c1_y1 - 24], fill=purple)
        draw.text((x0 + 380, c1_y1 - 40), "Prediccion Room-Map", fill=muted, font=f_small)

        # Card 2: Sauers log-scale dot-plot
        c2_y0, c2_y1 = 990, 1295
        draw.rounded_rectangle([x0, c2_y0, x0 + col_w, c2_y1], radius=16, fill=card_bg, outline=border, width=2)
        comp = best["comparison"]
        p_txt = "< .0001" if comp["wilcoxon_p_one_sided"] < 1e-4 else f"= {comp['wilcoxon_p_one_sided']:.4f}"
        draw.text(
            (x0 + 32, c2_y0 + 24),
            f"Razon de error Room / Body (mediana {comp['median_ratio_room_over_body']:.2f}x · gana {comp['n_body_better']}/{comp['n_parts']} · p {p_txt})",
            fill=ink,
            font=f_bold,
        )
        draw.text(
            (x0 + 32, c2_y0 + 54),
            f"Generalizacion cross-template ('light breeze'): error mediano {best['breeze_cross_template_loo']['median_err_3d']:.3f} · R2 y={best['breeze_cross_template_loo']['r2_xyz'][1]:.2f}",
            fill=muted,
            font=f_small,
        )

        axis_x0, axis_x1 = x0 + 90, x0 + col_w - 70
        axis_y = c2_y0 + 225
        log_min, log_max = np.log2(0.25), np.log2(8.0)

        def map_ratio_x(val: float) -> float:
            lv = float(np.clip(np.log2(max(val, 0.25)), log_min, log_max))
            return axis_x0 + (lv - log_min) / (log_max - log_min) * (axis_x1 - axis_x0)

        draw.line([(axis_x0, axis_y), (axis_x1, axis_y)], fill=muted, width=2)
        for tick in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]:
            tx = map_ratio_x(tick)
            is_one = abs(tick - 1.0) < 1e-6
            draw.line(
                [(tx, c2_y0 + 95 if is_one else axis_y - 8), (tx, axis_y + 8)],
                fill=ink if is_one else border,
                width=2 if is_one else 1,
            )
            lbl = f"{tick:g}x"
            draw.text((tx - 14, axis_y + 14), lbl, fill=ink if is_one else muted, font=f_small)

        draw.text((axis_x0, axis_y + 42), "<- Room mejor", fill=purple, font=f_small)
        draw.text((axis_x1 - 150, axis_y + 42), "Body map mejor ->", fill=blue, font=f_small)

        # Jittered dots by index
        ratios = comp["ratios"]
        rng = np.random.default_rng(123 + col_idx)
        for k, rat in enumerate(ratios):
            px = map_ratio_x(rat)
            py = c2_y0 + 150 + float(rng.uniform(-42, 42))
            col = blue if rat >= 1.0 else purple
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col, outline=(255, 255, 255), width=1)

        # Card 3: Camino A Pilot Heatmap (delta cosine similarity vs neutral_tech)
        c3_y0, c3_y1 = 1325, 2120
        draw.rounded_rectangle([x0, c3_y0, x0 + col_w, c3_y1], radius=16, fill=card_bg, outline=border, width=2)
        draw.text(
            (x0 + 32, c3_y0 + 24),
            "Piloto Camino A: proyeccion topografica (Delta coseno vs. Neutral Tech)",
            fill=ink,
            font=f_bold,
        )
        draw.text(
            (x0 + 32, c3_y0 + 54),
            "Sin palabras anatomicas en Insight, Warmth y Suggestive · * indica Mann-Whitney p < 0.05 vs. Neutral",
            fill=muted,
            font=f_small,
        )

        cats_show = [c for c in PILOT_CATS if c[0] != "neutral_tech"]
        grid_x0 = x0 + 215
        grid_y0 = c3_y0 + 155
        cell_w = 148
        cell_h = 84

        # Column headers
        for ci, (ckey, clbl) in enumerate(cats_show):
            cx_cell = grid_x0 + ci * cell_w + cell_w // 2
            words = clbl.split(" ", 1)
            draw.text((cx_cell - 48, grid_y0 - 52), words[0], fill=ink, font=f_small)
            if len(words) > 1:
                draw.text((cx_cell - 56, grid_y0 - 28), words[1], fill=muted, font=f_small)

        # Compute color scale across all deltas in this model (min 0.015 floor for clean contrast)
        all_deltas = [
            abs(v)
            for ckey, _ in cats_show
            for v in res["pilot_summary"][ckey]["delta_vs_neutral"]
        ]
        vmax = max(0.02, max(all_deltas))

        for ri, (rkey, rlbl) in enumerate(REGIONS):
            ry0 = grid_y0 + ri * cell_h
            draw.text((x0 + 28, ry0 + 30), rlbl, fill=ink, font=f_small)
            for ci, (ckey, _) in enumerate(cats_show):
                rx0 = grid_x0 + ci * cell_w
                delta = res["pilot_summary"][ckey]["delta_vs_neutral"][ri]
                pval = res["pilot_summary"][ckey]["mannwhitney_p_vs_neutral"][ri]
                t = min(1.0, abs(delta) / vmax)
                if delta >= 0:
                    fill_c = (
                        int(248 - t * (248 - 197)),
                        int(245 - t * (245 - 79)),
                        int(238 - t * (238 - 55)),
                    )
                else:
                    fill_c = (
                        int(248 - t * (248 - 43)),
                        int(245 - t * (245 - 108)),
                        int(238 - t * (238 - 176)),
                    )
                draw.rectangle([rx0 + 2, ry0 + 2, rx0 + cell_w - 2, ry0 + cell_h - 2], fill=fill_c, outline=bg, width=2)
                star = "*" if pval < 0.05 else ""
                val_txt = f"{delta:+.3f}{star}"
                txt_col = (255, 255, 255) if t > 0.65 else ink
                draw.text((rx0 + 26, ry0 + 30), val_txt, fill=txt_col, font=f_small)

    draw.text(
        (70, H - 42),
        "Proyecto Homunculo · Datos locales read-only sobre Qwen3.5-4B-MLX-8bit y gemma-4-12b-it-uncensored-heretic-MLX",
        fill=muted,
        font=f_small,
    )
    img.save(out_path)
    print(f"Saved report figure to {out_path}", flush=True)


def main() -> None:
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    results = []
    for key, fname in [
        ("qwen35-4b", "activations-qwen35-4b.npz"),
        ("gemma4-12b", "activations-gemma4-12b.npz"),
    ]:
        res = analyze_model(key, ROOT / fname, meta)
        results.append(res)
        best = res["layer_results"][res["best_layer_idx"]]
        comp = best["comparison"]
        print(
            f"[{key}] best=L{res['best_layer_id']} | "
            f"body_med={best['body_loo']['median_err_3d']:.3f} vs room_med={best['room_on_body_loo']['median_err_3d']:.3f} "
            f"| ratio={comp['median_ratio_room_over_body']:.2f}x ({comp['n_body_better']}/{comp['n_parts']}) "
            f"| wilcoxon p={comp['wilcoxon_p_one_sided']:.2e} | breeze R2_y={best['breeze_cross_template_loo']['r2_xyz'][1]:.3f}",
            flush=True,
        )

    out_json = ROOT / "homunculus-results.json"
    out_json.write_text(json.dumps({"regions": REGIONS, "pilot_cats": PILOT_CATS, "models": results}, indent=2) + "\n", encoding="utf-8")
    render_report(results, ROOT / "homunculus-report.png")


if __name__ == "__main__":
    main()
