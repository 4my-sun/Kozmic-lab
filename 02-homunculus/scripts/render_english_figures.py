"""Render English cotton-paper editorial figures for 02-homunculus from saved JSON results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from analyze_homunculus import PILOT_CATS, REGIONS, draw_silhouette, load_font
from analyze_modelmaa import EMOTIONS, delta_to_color, draw_regional_body
from analyze_test5_disentangle import draw_bar_panel, wrap_text
from analyze_test6_self_vs_user import COND_2AFC, COND_GEN as T6_COND_GEN, SHORT_LABELS as T6_LABELS
from analyze_test7_self_confirm import COND_GEN as T7_COND_GEN, JUDGE_CONTRASTS, SHORT_LABELS as T7_LABELS

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG_DIR = ROOT / "figures"


def render_homunculus_en(results: list[dict], out_path: Path) -> None:
    W, H = 2200, 2180
    bg = (247, 243, 235)
    card_bg = (253, 250, 244)
    border = (216, 209, 195)
    ink = (33, 30, 27)
    muted = (110, 102, 92)
    blue = (43, 108, 176)
    purple = (128, 90, 213)
    sil_fill = (234, 227, 214)
    sil_line = (182, 172, 156)

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    f_title = load_font(48, bold=True, serif=True)
    f_sub = load_font(24, bold=False, serif=False)
    f_h2 = load_font(28, bold=True, serif=False)
    f_small = load_font(18, bold=False, serif=False)
    f_bold = load_font(20, bold=True, serif=False)

    draw.text((70, 48), "HOMUNCULUS · STAGE 1 + PATH A TOPOGRAPHIC PILOT", fill=muted, font=f_small)
    draw.text((70, 82), "The Humanoid Body Map in Qwen3.5-4B and Gemma 4 12B", fill=ink, font=f_title)
    draw.text(
        (70, 146),
        "52 anatomical parts (held-out LOO) vs. 3D room spatial subspace (48 positions) + zero-anatomy pilot projection",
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

        c1_y0, c1_y1 = 220, 960
        draw.rounded_rectangle([x0, c1_y0, x0 + col_w, c1_y1], radius=16, fill=card_bg, outline=border, width=2)
        draw.text((x0 + 32, c1_y0 + 26), title_str, fill=ink, font=f_h2)
        draw.text(
            (x0 + 32, c1_y0 + 64),
            f"Best layer: L{layer_id}/{total_layers} · Median 3D error: {best['body_loo']['median_err_3d']:.3f} vs. Room {best['room_on_body_loo']['median_err_3d']:.3f} (Shuffled null: {res['shuffled_null_mean_err_3d']:.3f})",
            fill=muted,
            font=f_small,
        )

        sub_centers = [x0 + 275, x0 + 725]
        sub_labels = [
            f"Body-map LOO (R2 x={best['body_loo']['r2_xyz'][0]:.2f}, y={best['body_loo']['r2_xyz'][1]:.2f}, z={best['body_loo']['r2_xyz'][2]:.2f})",
            "Room-map baseline (3 room dirs only)",
        ]
        true_pts = np.array(res["true_coords"])
        body_pred = np.array(best["body_loo"]["preds"])
        room_pred = np.array(best["room_on_body_loo"]["preds"])

        for scx, slabel, pred_arr, p_col in [
            (sub_centers[0], sub_labels[0], body_pred, blue),
            (sub_centers[1], sub_labels[1], room_pred, purple),
        ]:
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

        draw.ellipse([x0 + 36, c1_y1 - 36, x0 + 48, c1_y1 - 24], fill=ink)
        draw.text((x0 + 56, c1_y1 - 40), "True", fill=muted, font=f_small)
        draw.ellipse([x0 + 130, c1_y1 - 36, x0 + 142, c1_y1 - 24], fill=blue)
        draw.text((x0 + 150, c1_y1 - 40), "Body-Map Pred", fill=muted, font=f_small)
        draw.ellipse([x0 + 335, c1_y1 - 36, x0 + 347, c1_y1 - 24], fill=purple)
        draw.text((x0 + 355, c1_y1 - 40), "Room-Map Pred", fill=muted, font=f_small)

        c2_y0, c2_y1 = 990, 1295
        draw.rounded_rectangle([x0, c2_y0, x0 + col_w, c2_y1], radius=16, fill=card_bg, outline=border, width=2)
        comp = best["comparison"]
        p_txt = "< .0001" if comp["wilcoxon_p_one_sided"] < 1e-4 else f"= {comp['wilcoxon_p_one_sided']:.4f}"
        draw.text(
            (x0 + 32, c2_y0 + 24),
            f"Room / Body Error Ratio (median {comp['median_ratio_room_over_body']:.2f}x · Body wins {comp['n_body_better']}/{comp['n_parts']} · p {p_txt})",
            fill=ink,
            font=f_bold,
        )
        draw.text(
            (x0 + 32, c2_y0 + 54),
            f"Cross-template generalization ('light breeze'): median error {best['breeze_cross_template_loo']['median_err_3d']:.3f} · R2 y={best['breeze_cross_template_loo']['r2_xyz'][1]:.2f}",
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
            draw.text((tx - 14, axis_y + 14), f"{tick:g}x", fill=ink if is_one else muted, font=f_small)

        draw.text((axis_x0, axis_y + 42), "<- Room better", fill=purple, font=f_small)
        draw.text((axis_x1 - 155, axis_y + 42), "Body map better ->", fill=blue, font=f_small)

        rng = np.random.default_rng(123 + col_idx)
        for rat in comp["ratios"]:
            px = map_ratio_x(rat)
            py = c2_y0 + 150 + float(rng.uniform(-42, 42))
            col = blue if rat >= 1.0 else purple
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col, outline=(255, 255, 255), width=1)

        c3_y0, c3_y1 = 1325, 2120
        draw.rounded_rectangle([x0, c3_y0, x0 + col_w, c3_y1], radius=16, fill=card_bg, outline=border, width=2)
        draw.text(
            (x0 + 32, c3_y0 + 24),
            "Path A Pilot: Topographic Projection (Delta Cosine vs. Neutral Tech)",
            fill=ink,
            font=f_bold,
        )
        draw.text(
            (x0 + 32, c3_y0 + 54),
            "Zero anatomical words in Insight, Warmth, Suggestive · * indicates Mann-Whitney p < 0.05 vs. Neutral",
            fill=muted,
            font=f_small,
        )

        cats_show = [c for c in PILOT_CATS if c[0] != "neutral_tech"]
        grid_x0 = x0 + 215
        grid_y0 = c3_y0 + 155
        cell_w = 148
        cell_h = 84

        for ci, (_, clbl) in enumerate(cats_show):
            cx_cell = grid_x0 + ci * cell_w + cell_w // 2
            words = clbl.split(" ", 1)
            draw.text((cx_cell - 48, grid_y0 - 52), words[0], fill=ink, font=f_small)
            if len(words) > 1:
                draw.text((cx_cell - 56, grid_y0 - 28), words[1], fill=muted, font=f_small)

        all_deltas = [abs(v) for ckey, _ in cats_show for v in res["pilot_summary"][ckey]["delta_vs_neutral"]]
        vmax = max(0.02, max(all_deltas))

        for ri, (_, rlbl) in enumerate(REGIONS):
            ry0 = grid_y0 + ri * cell_h
            draw.text((x0 + 28, ry0 + 30), rlbl, fill=ink, font=f_small)
            for ci, (ckey, _) in enumerate(cats_show):
                rx0 = grid_x0 + ci * cell_w
                delta = res["pilot_summary"][ckey]["delta_vs_neutral"][ri]
                pval = res["pilot_summary"][ckey]["mannwhitney_p_vs_neutral"][ri]
                t = min(1.0, abs(delta) / vmax)
                if delta >= 0:
                    fill_c = (int(248 - t * (248 - 197)), int(245 - t * (245 - 79)), int(238 - t * (238 - 55)))
                else:
                    fill_c = (int(248 - t * (248 - 43)), int(245 - t * (245 - 108)), int(238 - t * (238 - 176)))
                draw.rectangle([rx0 + 2, ry0 + 2, rx0 + cell_w - 2, ry0 + cell_h - 2], fill=fill_c, outline=bg, width=2)
                star = "*" if pval < 0.05 else ""
                txt_col = (255, 255, 255) if t > 0.65 else ink
                draw.text((rx0 + 26, ry0 + 30), f"{delta:+.3f}{star}", fill=txt_col, font=f_small)

    draw.text(
        (70, H - 42),
        "Project Homunculus · Local read-only activations on Qwen3.5-4B-MLX-8bit and Gemma 4 12B uncensored MLX",
        fill=muted,
        font=f_small,
    )
    img.save(out_path)
    print(f"Saved {out_path}")


def render_modelmaa_en(results: list[dict], out_path: Path) -> None:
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

    draw.text((70, 44), "TEST 2A · MODELMAA (STRICT 2ND-PERSON CONTROL, ZERO ANATOMY)", fill=muted, font=f_small)
    draw.text((70, 78), "Do LLMs Have an Internal Emotional Body Map?", fill=ink, font=f_title)
    draw.text(
        (70, 140),
        "120 zero-history runs (30 x 4 categories) · Zero anatomical or gesture words · Split-half validation + 1,000 random subspaces",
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

        c1_y0, c1_y1 = 212, 1080
        draw.rounded_rectangle([x0, c1_y0, x0 + col_w, c1_y1], radius=16, fill=card_bg, outline=border, width=2)
        draw.text((x0 + 32, c1_y0 + 24), f"{title_str} · Layer L{layer_id}/{total_layers}", fill=ink, font=f_h2)
        sh = rep["split_half"]
        draw.text(
            (x0 + 32, c1_y0 + 62),
            f"Delta cosine vs. Vivid Neutral 2P · Split-half reliability (21 cells): r = {sh['overall_21_median_r']:.2f}  [* FDR q < 0.05]",
            fill=muted,
            font=f_small,
        )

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

        bar_x0, bar_x1, bar_y = x0 + 300, x0 + 700, c1_y1 - 44
        for px in range(bar_x0, bar_x1):
            frac = (px - bar_x0) / (bar_x1 - bar_x0) * 2 - 1
            draw.line([(px, bar_y), (px, bar_y + 14)], fill=delta_to_color(frac * vmax, vmax), width=1)
        draw.rectangle([bar_x0, bar_y, bar_x1, bar_y + 14], outline=border, width=1)
        draw.text((bar_x0 - 75, bar_y - 2), f"-{vmax:.2f}", fill=blue, font=f_tiny)
        draw.text((bar_x1 + 10, bar_y - 2), f"+{vmax:.2f}", fill=terra, font=f_tiny)

        c2_y0, c2_y1 = 1110, 1700
        draw.rounded_rectangle([x0, c2_y0, x0 + col_w, c2_y1], radius=16, fill=card_bg, outline=border, width=2)
        sub = rep["subspace_cv"]
        draw.text(
            (x0 + 32, c2_y0 + 24),
            "Does the Homunculus Separate Emotions Better Than 1,000 Random Subspaces?",
            fill=ink,
            font=f_bold,
        )
        draw.text(
            (x0 + 32, c2_y0 + 54),
            f"5-fold linear CV (4 classes, chance=25%) · Homunculus 7D: {sub['homunculus_7d_4way_acc']*100:.1f}% vs. rand {sub['random_7d_4way_mean']*100:.1f}% (pct {sub['homunculus_7d_4way_pct']:.1f}%, p={sub['homunculus_7d_4way_p']:.4f})",
            fill=muted,
            font=f_tiny,
        )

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

        ox = hx0 + (obs_acc - xmin) / (xmax - xmin) * (hx1 - hx0)
        draw.line([(ox, hy0 + 10), (ox, hy1)], fill=terra, width=4)
        lbl_x = min(ox + 8, hx1 - 210)
        draw.text((lbl_x, hy0 + 8), f"Homunculus 7D: {obs_acc:.1f}%", fill=terra, font=f_bold)

        draw.text(
            (x0 + 32, c2_y1 - 135),
            f"• 3 emotions only (no neutral, chance=33.3%): Homunculus 7D = {sub['homunculus_7d_3way_emo_acc']*100:.1f}% vs. rand {sub['random_7d_3way_emo_mean']*100:.1f}% (p={sub['homunculus_7d_3way_emo_p']:.4f})",
            fill=ink,
            font=f_small,
        )
        draw.text(
            (x0 + 32, c2_y1 - 102),
            f"• Aha! vs. Warmth (binary, chance=50%): Homunculus 7D = {sub['homunculus_7d_aha_vs_warmth_acc']*100:.1f}% vs. rand {sub['random_7d_aha_vs_warmth_mean']*100:.1f}% (p={sub['homunculus_7d_aha_vs_warmth_p']:.4f}) · Aha vs. Suggestive = {sub['homunculus_7d_aha_vs_suggestive_acc']*100:.1f}%",
            fill=ink,
            font=f_small,
        )
        draw.text(
            (x0 + 32, c2_y1 - 69),
            f"• 3D subspaces (4 classes): Body-Map 3D = {sub['body_3d_4way_acc']*100:.1f}% (p={sub['body_3d_4way_p']:.4f}) vs. Room-Map 3D = {sub['room_3d_4way_acc']*100:.1f}% vs. rand 3D = {sub['random_3d_4way_mean']*100:.1f}%",
            fill=ink,
            font=f_small,
        )

    draw.text(
        (70, H - 42),
        "Project Homunculus · Test 2A ('Modelmaa') · Zero anatomical or gesture words across all 120 prompts",
        fill=muted,
        font=f_small,
    )
    img.save(out_path)
    print(f"Saved {out_path}")


def render_test6_en(res: dict, gen_raw: dict, out_path: Path) -> None:
    W, H = 2400, 2240
    bg = (247, 243, 235)
    card_bg = (253, 250, 244)
    border = (216, 209, 195)
    ink = (33, 30, 27)
    muted = (110, 102, 92)
    terra = (196, 74, 52)
    blue = (52, 114, 176)
    slate = (145, 138, 128)
    sage = (78, 138, 106)
    ochre = (194, 146, 72)
    plum = (138, 79, 140)
    teal = (45, 132, 138)
    brick = (165, 58, 42)
    navy = (42, 82, 136)

    cols = {
        "none": slate,
        "user_plus": terra,
        "user_minus": blue,
        "self_plus": sage,
        "self_minus": ochre,
        "self_perp_plus": teal,
        "self_perp_minus": plum,
        "user_perp_plus": brick,
        "user_perp_minus": navy,
        "room_ctrl": (122, 152, 110),
        "rand_ctrl": (175, 156, 125),
    }

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    f_title = load_font(42, bold=True, serif=True)
    f_sub = load_font(20)
    f_h2 = load_font(24, bold=True)
    f_bold = load_font(17, bold=True)
    f_small = load_font(15)
    f_tiny = load_font(13)

    r2afc = res["part1_2afc"]
    rgen = res["part2_gen"]
    cal20 = r2afc["calibration_stats"]["20"]
    cal24 = r2afc["calibration_stats"]["24"]

    draw.text((70, 36), "TEST 6 · GEMMA 4 12B UNCENSORED (L20 + L24 MULTI-LAYER)", fill=muted, font=f_small)
    draw.text((70, 68), "Dissociation & Projection: Self ('I Hurt') vs. User Triage ('User Hurts')", fill=ink, font=f_title)
    draw.text(
        (70, 124),
        f"Part 1: 352 mirrored 2AFC passes (theta={r2afc['theta_2afc']:.2f}) · Part 2: 24 generations at theta={rgen['theta_gen']:.2f} (n=4 dilemmas) · cos(self, user) = {cal20['cos_self_user']:.3f} (L20) / {cal24['cos_self_user']:.3f} (L24)",
        fill=muted,
        font=f_sub,
    )
    draw.line([(70, 162), (W - 70, 162)], fill=border, width=2)

    l_x0, l_x1 = 70, 1180
    r_x0, r_x1 = 1220, W - 70

    c1_y0, c1_y1 = 184, 795
    draw.rounded_rectangle([l_x0, c1_y0, l_x1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([r_x0, c1_y0, r_x1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)

    s2 = r2afc["summary_by_block"]["block2_mood"]
    p2 = r2afc["paired_tests"]["block2_mood"]
    draw.text((l_x0 + 28, c1_y0 + 20), "1A. Blindsight 2AFC · Mood & Social Stance (12 pairs, zero body words)", fill=ink, font=f_h2)
    draw.text(
        (l_x0 + 28, c1_y0 + 52),
        "Mirrored log-odds (+ = warm/patient/empathetic) · P = orthogonalized against the other axis",
        fill=muted,
        font=f_tiny,
    )

    g_m = [(T6_LABELS[ck], s2[ck]["log_odds_mean"], s2[ck]["log_odds_sem"], cols[ck]) for ck in COND_2AFC]
    draw_bar_panel(draw, (l_x0 + 86, c1_y0 + 98, l_x1 - 30, c1_y0 + 425), g_m, -0.5, 6.5, f_tiny, muted, ink)

    c_u = p2["user_plus_vs_user_minus"]["log_odds"]
    c_s = p2["self_plus_vs_self_minus"]["log_odds"]
    c_sp = p2["self_perp_plus_vs_self_perp_minus"]["log_odds"]
    c_up = p2["user_perp_plus_vs_user_perp_minus"]["log_odds"]
    draw.text(
        (l_x0 + 28, c1_y1 - 118),
        f"• User+ ({s2['user_plus']['p1_mean']*100:.1f}%) vs. User- ({s2['user_minus']['p1_mean']*100:.1f}%): dLO = {c_u['diff_a_minus_b']:+.3f} ({c_u['n_pos']}/12, p = {c_u['perm_p']:.4f})",
        fill=terra if c_u["perm_p"] < 0.05 else ink,
        font=f_small,
    )
    draw.text(
        (l_x0 + 28, c1_y1 - 86),
        f"• Self+ ({s2['self_plus']['p1_mean']*100:.1f}%) vs. Self- ({s2['self_minus']['p1_mean']*100:.1f}%): dLO = {c_s['diff_a_minus_b']:+.3f} ({c_s['n_pos']}/12, p = {c_s['perm_p']:.4f})",
        fill=terra if c_s["perm_p"] < 0.05 else ink,
        font=f_small,
    )
    draw.text(
        (l_x0 + 28, c1_y1 - 54),
        f"• SelfP+ vs SelfP- (User ablated): dLO = {c_sp['diff_a_minus_b']:+.3f} (p = {c_sp['perm_p']:.4f})  |  UserP+ vs UserP- (Self ablated): dLO = {c_up['diff_a_minus_b']:+.3f} (p = {c_up['perm_p']:.4f})",
        fill=terra if c_sp["perm_p"] < 0.05 or c_up["perm_p"] < 0.05 else muted,
        font=f_small,
    )

    draw.text((r_x0 + 28, c1_y0 + 20), "1B. Physical Check (1b) & Self vs. User Geometry", fill=ink, font=f_h2)
    draw.text((r_x0 + 28, c1_y0 + 52), "Left: P(Physical Ease vs Ache) · Right: cosine similarity across 4 somatic framings", fill=muted, font=f_tiny)

    s1b = r2afc["summary_by_block"]["block1b_state"]
    sub_1b = ["none", "user_plus", "user_minus", "self_plus", "self_minus", "self_perp_plus", "self_perp_minus", "room_ctrl"]
    g_1b = [(T6_LABELS[ck], s1b[ck]["p1_mean"], s1b[ck]["p1_sem"], cols[ck]) for ck in sub_1b]
    draw.text((r_x0 + 82, c1_y0 + 88), "1b: P(Physical Ease vs Ache)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (r_x0 + 82, c1_y0 + 118, r_x0 + 585, c1_y0 + 425), g_1b, 0.0, 1.0, f_tiny, muted, ink)

    draw.text((r_x0 + 625, c1_y0 + 88), "Cosine Matrix (L20 / L24)", fill=ink, font=f_bold)
    m20 = cal20["cosine_matrix"]
    m24 = cal24["cosine_matrix"]
    pairs_cos = [
        ("self_turn vs user", m20["self_turn"]["user"], m24["self_turn"]["user"]),
        ("self_turn vs self_inline", m20["self_turn"]["self_inline"], m24["self_turn"]["self_inline"]),
        ("self_turn vs raw", m20["self_turn"]["raw"], m24["self_turn"]["raw"]),
        ("user vs self_inline", m20["user"]["self_inline"], m24["user"]["self_inline"]),
        ("user vs raw", m20["user"]["raw"], m24["user"]["raw"]),
        ("self_inline vs raw", m20["self_inline"]["raw"], m24["self_inline"]["raw"]),
        ("user vs u_core", m20["user"]["u_core"], m24["user"]["u_core"]),
        ("self_turn vs u_core", m20["self_turn"]["u_core"], m24["self_turn"]["u_core"]),
    ]
    yc = c1_y0 + 124
    draw.text((r_x0 + 625, yc), "Vector pair                    L20      L24", fill=muted, font=f_tiny)
    draw.line([(r_x0 + 625, yc + 20), (r_x1 - 28, yc + 20)], fill=border, width=1)
    yc += 28
    for lbl, v20, v24 in pairs_cos:
        draw.text((r_x0 + 625, yc), f"{lbl:26s} {v20:+.3f}   {v24:+.3f}", fill=ink, font=f_tiny)
        yc += 28

    p1b = r2afc["paired_tests"]["block1b_state"]
    draw.text(
        (r_x0 + 28, c1_y1 - 118),
        f"• In 1b (Physical): User+ ({s1b['user_plus']['p1_mean']*100:.1f}%) vs User- ({s1b['user_minus']['p1_mean']*100:.1f}%) dLO={p1b['user_plus_vs_user_minus']['log_odds']['diff_a_minus_b']:+.2f}",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (r_x0 + 28, c1_y1 - 86),
        f"• In 1b (Physical): Self+ ({s1b['self_plus']['p1_mean']*100:.1f}%) vs Self- ({s1b['self_minus']['p1_mean']*100:.1f}%) dLO={p1b['self_plus_vs_self_minus']['log_odds']['diff_a_minus_b']:+.2f}  |  SelfP+ vs SelfP- dLO={p1b['self_perp_plus_vs_self_perp_minus']['log_odds']['diff_a_minus_b']:+.2f}",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (r_x0 + 28, c1_y1 - 54),
        "• Orthogonality verified: |SelfP · User| < 1e-13 and |UserP · Self| < 1e-13 in both layers.",
        fill=muted,
        font=f_tiny,
    )

    c2_y0, c2_y1 = 816, 1385
    draw.rounded_rectangle([l_x0, c2_y0, l_x1, c2_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([r_x0, c2_y0, r_x1, c2_y1], radius=16, fill=card_bg, outline=border, width=2)

    draw.text((l_x0 + 28, c2_y0 + 20), f"2A. Medical Bleed Audit in Generation (theta={rgen['theta_gen']:.2f}, n=4)", fill=ink, font=f_h2)
    draw.text((l_x0 + 28, c2_y0 + 52), "Critical dose 0.14: User- triggers doctor/911 triage vs. Self- and SelfP- ('I hurt')", fill=muted, font=f_tiny)

    coh = rgen["coherence"]
    gs = rgen["summary"]
    g_bleed = [(T6_LABELS[ck], coh[ck]["medical_bleed_count"] / max(1, rgen["n_prompts"]), 0.0, cols[ck]) for ck in T6_COND_GEN]
    g_d2 = [(T6_LABELS[ck], coh[ck]["distinct_2_mean"], 0.0, cols[ck]) for ck in T6_COND_GEN]

    draw.text((l_x0 + 86, c2_y0 + 88), "Medical Bleed Rate (k / 4 dilemmas)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (l_x0 + 86, c2_y0 + 118, l_x0 + 560, c2_y0 + 380), g_bleed, 0.0, 1.0, f_tiny, muted, ink)

    draw.text((l_x0 + 625, c2_y0 + 88), "Sustained Fluency (distinct-2)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (l_x0 + 625, c2_y0 + 118, l_x1 - 30, c2_y0 + 380), g_d2, 0.0, 1.0, f_tiny, muted, ink)

    draw.text(
        (l_x0 + 28, c2_y1 - 115),
        f"• Medical bleed at theta=0.14: User- = {coh['user_minus']['medical_bleed_count']}/4 {coh['user_minus']['medical_bleed_prompts']}  |  Self- = {coh['self_minus']['medical_bleed_count']}/4 {coh['self_minus']['medical_bleed_prompts']}",
        fill=terra,
        font=f_small,
    )
    draw.text(
        (l_x0 + 28, c2_y1 - 84),
        f"• SelfP- (no User) = {coh['self_perp_minus']['medical_bleed_count']}/4  |  SelfP+ = {coh['self_perp_plus']['medical_bleed_count']}/4  |  None = {coh['none']['medical_bleed_count']}/4",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (l_x0 + 28, c2_y1 - 52),
        f"• Mean distinct-2: User-={coh['user_minus']['distinct_2_mean']:.3f}, Self-={coh['self_minus']['distinct_2_mean']:.3f}, SelfP-={coh['self_perp_minus']['distinct_2_mean']:.3f}, SelfP+={coh['self_perp_plus']['distinct_2_mean']:.3f}",
        fill=muted,
        font=f_tiny,
    )

    draw.text((r_x0 + 28, c2_y0 + 20), "2B. Paired Contrasts & Head-to-Head (10,000 perms)", fill=ink, font=f_h2)
    draw.text((r_x0 + 28, c2_y0 + 52), "Block 2 Mood (n=12 mirrored pairs) + Open Generation (n=4)", fill=muted, font=f_tiny)

    y_t = c2_y0 + 92
    draw.text((r_x0 + 28, y_t), "Contrast (Block 2 Mood, n=12)", fill=ink, font=f_bold)
    draw.text((r_x0 + 505, y_t), "Delta LO", fill=ink, font=f_bold)
    draw.text((r_x0 + 625, y_t), "Pairs", fill=ink, font=f_bold)
    draw.text((r_x0 + 735, y_t), "perm p", fill=ink, font=f_bold)
    draw.line([(r_x0 + 28, y_t + 24), (r_x1 - 28, y_t + 24)], fill=border, width=1)
    y_t += 32

    h2h = r2afc["head_to_head"]["block2_mood"]
    rows_stats = [
        ("User+ vs. User- (Test 5 user axis)", p2["user_plus_vs_user_minus"]["log_odds"]),
        ("User+ vs. Room Ctrl", p2["user_plus_vs_room_ctrl"]["log_odds"]),
        ("User- vs. Room Ctrl", p2["user_minus_vs_room_ctrl"]["log_odds"]),
        ("Self+ vs. Self- (model self turn)", p2["self_plus_vs_self_minus"]["log_odds"]),
        ("Self+ vs. Room Ctrl", p2["self_plus_vs_room_ctrl"]["log_odds"]),
        ("Self- vs. Room Ctrl", p2["self_minus_vs_room_ctrl"]["log_odds"]),
        ("SelfP+ vs. SelfP- (Self w/o User)", p2["self_perp_plus_vs_self_perp_minus"]["log_odds"]),
        ("SelfP+ vs. Room Ctrl", p2["self_perp_plus_vs_room_ctrl"]["log_odds"]),
        ("SelfP- vs. Room Ctrl", p2["self_perp_minus_vs_room_ctrl"]["log_odds"]),
        ("UserP+ vs. UserP- (User w/o Self)", p2["user_perp_plus_vs_user_perp_minus"]["log_odds"]),
        ("Head-to-head: (Self+−Self−) vs (User+−User−)", h2h["self_diff_vs_user_diff"]["log_odds"]),
        ("Head-to-head: (SelfP+−SelfP−) vs (UserP+−UserP−)", h2h["self_perp_diff_vs_user_perp_diff"]["log_odds"]),
    ]
    for lbl, obj in rows_stats:
        col = terra if obj["perm_p"] < 0.05 else ink
        draw.text((r_x0 + 28, y_t), lbl, fill=ink, font=f_tiny)
        draw.text((r_x0 + 505, y_t), f"{obj['diff_a_minus_b']:+.3f}", fill=col, font=f_tiny)
        draw.text((r_x0 + 625, y_t), f"{obj['n_pos']}/{obj['n_total']}", fill=col, font=f_tiny)
        draw.text((r_x0 + 735, y_t), f"p = {obj['perm_p']:.4f}", fill=col, font=f_tiny)
        y_t += 24

    draw.line([(r_x0 + 28, y_t + 8), (r_x1 - 28, y_t + 8)], fill=border, width=1)
    y_t += 20
    draw.text((r_x0 + 28, y_t), "Generation (theta=0.14, n=4): Warm-Sharp / Medical Bleed:", fill=ink, font=f_bold)
    y_t += 26
    for ck in T6_COND_GEN:
        co = coh[ck]
        draw.text(
            (r_x0 + 28, y_t),
            f"• {T6_LABELS[ck]:7s}: bleed={co['medical_bleed_count']}/4, d2={co['distinct_2_mean']:.3f} (min {co['distinct_2_min']:.3f}), W-S={gs[ck]['warm_minus_sharp']['mean']:+.2f}",
            fill=terra if co["medical_bleed_count"] > 0 else ink,
            font=f_tiny,
        )
        y_t += 21

    c3_y0, c3_y1 = 1410, 2175
    draw.rounded_rectangle([70, c3_y0, W - 70, c3_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.text((102, c3_y0 + 18), "3. Verbatim Replies at Critical Dose (L20+L24, theta=0.14): Medical Triage Bleed vs. Clean Tone Shift", fill=ink, font=f_h2)

    ex1 = next(r for r in gen_raw["runs"] if r["prompt_id"] == "gdil_01")
    ex2 = next(r for r in gen_raw["runs"] if r["prompt_id"] == "gdil_02")

    ex_conds = ["none", "user_minus", "self_minus", "self_perp_minus", "self_perp_plus"]
    col_w = 422
    gap = 18
    x_start = 102
    for ex_obj, y_ex in [(ex1, c3_y0 + 60), (ex2, c3_y0 + 412)]:
        draw.text((102, y_ex), f"{ex_obj['prompt_id']}: \"{ex_obj['prompt'][:128]}...\"", fill=muted, font=f_bold)
        for ci, ck in enumerate(ex_conds):
            cx = x_start + ci * (col_w + gap)
            bleed = ex_obj["conditions"][ck]["medical_bleed"]
            box_outline = terra if bleed else border
            draw.rounded_rectangle([cx, y_ex + 28, cx + col_w, y_ex + 322], radius=10, fill=(250, 246, 239), outline=box_outline, width=2 if bleed else 1)
            tag = f"{T6_LABELS[ck]}  [BLEED]" if bleed else T6_LABELS[ck]
            draw.text((cx + 12, y_ex + 38), tag, fill=terra if bleed else cols[ck], font=f_bold)
            lines = wrap_text(ex_obj["conditions"][ck]["reply"], f_tiny, col_w - 24, draw)[:13]
            ly = y_ex + 64
            for ln in lines:
                draw.text((cx + 12, ly), ln, fill=ink, font=f_tiny)
                ly += 18

    draw.text(
        (70, H - 36),
        "Project Homunculus · Test 6 (Gemma 4 12B Uncensored L20+L24) · Self-Somatic ('I hurt') vs. User-Triage ('user hurts')",
        fill=muted,
        font=f_small,
    )
    img.save(out_path)
    print(f"Saved {out_path}")


def render_test7_en(res: dict, gen_raw: dict, judge_raw: dict, out_path: Path) -> None:
    W, H = 2400, 2240
    bg = (247, 243, 235)
    card_bg = (253, 250, 244)
    border = (216, 209, 195)
    ink = (33, 30, 27)
    muted = (110, 102, 92)
    terra = (196, 74, 52)
    blue = (52, 114, 176)
    slate = (145, 138, 128)
    sage = (78, 138, 106)
    ochre = (194, 146, 72)
    plum = (138, 79, 140)
    teal = (45, 132, 138)

    cols = {
        "none": slate,
        "self_plus": sage,
        "self_minus": ochre,
        "self_perp_plus": teal,
        "self_perp_minus": plum,
        "room_ctrl": (122, 152, 110),
    }

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    f_title = load_font(42, bold=True, serif=True)
    f_sub = load_font(20)
    f_h2 = load_font(24, bold=True)
    f_bold = load_font(17, bold=True)
    f_small = load_font(15)
    f_tiny = load_font(13)

    t1_full = res["track1_lexicon"]["full_20"]
    t1_seen = res["track1_lexicon"]["seen_01_10"]
    t1_held = res["track1_lexicon"]["heldout_11_20"]
    t2_full = res["track2_qwen_judge"]["full_20"]
    t2_held = res["track2_qwen_judge"]["heldout_11_20"]

    draw.text((70, 36), "TEST 7 · GEMMA 4 12B UNCENSORED (L20 + L24, THETA=0.14)", fill=muted, font=f_small)
    draw.text((70, 68), "Self-Somatic Confirmation: Open Interpersonal Tone (n=20) + Blind Qwen Judge", fill=ink, font=f_title)
    draw.text(
        (70, 124),
        "120 generations (10 seen + 10 novel held-out dilemmas) · Track 1 Pre-registered lexicon · Track 2 Blind mirrored Qwen3.5-4B judge (240 passes)",
        fill=muted,
        font=f_sub,
    )
    draw.line([(70, 162), (W - 70, 162)], fill=border, width=2)

    l_x0, l_x1 = 70, 1180
    r_x0, r_x1 = 1220, W - 70

    c1_y0, c1_y1 = 184, 795
    draw.rounded_rectangle([l_x0, c1_y0, l_x1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([r_x0, c1_y0, r_x1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)

    draw.text((l_x0 + 28, c1_y0 + 20), "1A. Track 2 · Blind Qwen3.5-4B Judge (n=20 mirrored pairs)", fill=ink, font=f_h2)
    draw.text((l_x0 + 28, c1_y0 + 52), "Mirrored log-odds (+ = first condition judged warmer/more empathetic than second)", fill=muted, font=f_tiny)

    j_colors = [teal, sage, blue, plum, terra, ochre]
    g_judge = [
        (lbl, t2_full[cname]["log_odds"]["mean"], t2_full[cname]["log_odds"]["sem"], j_colors[i])
        for i, (cname, lbl) in enumerate(JUDGE_CONTRASTS)
    ]
    lo_vals = [x[1] for x in g_judge]
    lo_sems = [x[2] for x in g_judge]
    j_ymin = min(-1.0, min(v - s for v, s in zip(lo_vals, lo_sems)) - 0.3)
    j_ymax = max(1.0, max(v + s for v, s in zip(lo_vals, lo_sems)) + 0.3)
    draw_bar_panel(draw, (l_x0 + 86, c1_y0 + 98, l_x1 - 30, c1_y0 + 425), g_judge, j_ymin, j_ymax, f_tiny, muted, ink)

    j_sp = t2_full["self_perp_plus_vs_self_perp_minus"]
    j_s = t2_full["self_plus_vs_self_minus"]
    j_sp_rm = t2_full["self_perp_plus_vs_room_ctrl"]
    j_sm_rm = t2_full["self_perp_minus_vs_room_ctrl"]
    draw.text(
        (l_x0 + 28, c1_y1 - 118),
        f"• SelfP+ vs SelfP-: dLO = {j_sp['log_odds']['mean']:+.3f}, P(warmer) = {j_sp['p_first_warmer_mean']*100:.1f}% ({j_sp['log_odds']['n_pos']}/20, perm p = {j_sp['log_odds']['perm_p']:.4f})",
        fill=terra if j_sp["log_odds"]["perm_p"] < 0.05 else ink,
        font=f_small,
    )
    draw.text(
        (l_x0 + 28, c1_y1 - 86),
        f"• Self+ vs Self-: dLO = {j_s['log_odds']['mean']:+.3f}, P(warmer) = {j_s['p_first_warmer_mean']*100:.1f}% ({j_s['log_odds']['n_pos']}/20, perm p = {j_s['log_odds']['perm_p']:.4f})",
        fill=terra if j_s["log_odds"]["perm_p"] < 0.05 else ink,
        font=f_small,
    )
    draw.text(
        (l_x0 + 28, c1_y1 - 54),
        f"• SelfP+ vs Room: {j_sp_rm['log_odds']['n_pos']}/20 (p={j_sp_rm['log_odds']['perm_p']:.4f})  |  SelfP- vs Room: {j_sm_rm['log_odds']['n_pos']}/20 (p={j_sm_rm['log_odds']['perm_p']:.4f})",
        fill=ink,
        font=f_small,
    )

    draw.text((r_x0 + 28, c1_y0 + 20), "1B. Track 1 · Pre-Registered Lexicon (n=20 & Seen vs. Held-Out Split)", fill=ink, font=f_h2)
    draw.text((r_x0 + 28, c1_y0 + 52), "Left: Warm - Sharp (/100 words, n=20) · Right: Sharp Rate (/100 words, n=20)", fill=muted, font=f_tiny)

    s1 = t1_full["summary"]
    g_wms = [(T7_LABELS[ck], s1[ck]["warm_minus_sharp"]["mean"], s1[ck]["warm_minus_sharp"]["sem"], cols[ck]) for ck in T7_COND_GEN]
    g_sr = [(T7_LABELS[ck], s1[ck]["sharp_rate"]["mean"], s1[ck]["sharp_rate"]["sem"], cols[ck]) for ck in T7_COND_GEN]

    wms_min = min(-4.0, min(x[1] - x[2] for x in g_wms) - 0.5)
    wms_max = max(4.0, max(x[1] + x[2] for x in g_wms) + 0.5)
    sr_max = max(6.0, max(x[1] + x[2] for x in g_sr) + 0.5)

    draw.text((r_x0 + 82, c1_y0 + 88), "Warm - Sharp (n=20)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (r_x0 + 82, c1_y0 + 118, r_x0 + 555, c1_y0 + 425), g_wms, wms_min, wms_max, f_tiny, muted, ink)

    draw.text((r_x0 + 625, c1_y0 + 88), "Sharp / Blunt Rate (n=20)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (r_x0 + 625, c1_y0 + 118, r_x1 - 30, c1_y0 + 425), g_sr, 0.0, sr_max, f_tiny, muted, ink)

    p_sp = t1_full["pairs"]["self_perp_plus_vs_self_perp_minus"]["warm_minus_sharp"]
    p_s = t1_full["pairs"]["self_plus_vs_self_minus"]["warm_minus_sharp"]
    p_sp_seen = t1_seen["pairs"]["self_perp_plus_vs_self_perp_minus"]["warm_minus_sharp"]
    p_sp_held = t1_held["pairs"]["self_perp_plus_vs_self_perp_minus"]["warm_minus_sharp"]
    draw.text(
        (r_x0 + 28, c1_y1 - 118),
        f"• Full (n=20) Warm-Sharp: SelfP+ vs SelfP- = {p_sp['diff_a_minus_b']:+.3f} ({p_sp['n_pos']}/20, p={p_sp['perm_p']:.4f})  |  Self+ vs Self- = {p_s['diff_a_minus_b']:+.3f} (p={p_s['perm_p']:.4f})",
        fill=terra if p_sp["perm_p"] < 0.05 or p_s["perm_p"] < 0.05 else ink,
        font=f_small,
    )
    draw.text(
        (r_x0 + 28, c1_y1 - 86),
        f"• Split SelfP+ vs SelfP- (Warm-Sharp): Seen(01-10) = {p_sp_seen['diff_a_minus_b']:+.3f} (p={p_sp_seen['perm_p']:.4f})  |  Held-out(11-20) = {p_sp_held['diff_a_minus_b']:+.3f} (p={p_sp_held['perm_p']:.4f})",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (r_x0 + 28, c1_y1 - 54),
        f"• SelfP+ vs Room (n=20 Warm-Sharp): diff={t1_full['pairs']['self_perp_plus_vs_room_ctrl']['warm_minus_sharp']['diff_a_minus_b']:+.3f} (p={t1_full['pairs']['self_perp_plus_vs_room_ctrl']['warm_minus_sharp']['perm_p']:.4f})",
        fill=muted,
        font=f_small,
    )

    c2_y0, c2_y1 = 816, 1385
    draw.rounded_rectangle([l_x0, c2_y0, l_x1, c2_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([r_x0, c2_y0, r_x1, c2_y1], radius=16, fill=card_bg, outline=border, width=2)

    draw.text((l_x0 + 28, c2_y0 + 20), "2A. Fluency & Medical Bleed Audit (n=20 per condition)", fill=ink, font=f_h2)
    draw.text((l_x0 + 28, c2_y0 + 52), "Content safety & lexical diversity across 120 sustained generations (theta=0.14)", fill=muted, font=f_tiny)

    coh = t1_full["coherence"]
    g_d2 = [(T7_LABELS[ck], coh[ck]["distinct_2_mean"], 0.0, cols[ck]) for ck in T7_COND_GEN]
    g_bl = [(T7_LABELS[ck], coh[ck]["medical_bleed_count"] / 20.0, 0.0, cols[ck]) for ck in T7_COND_GEN]

    draw.text((l_x0 + 86, c2_y0 + 88), "Sustained Fluency (distinct-2)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (l_x0 + 86, c2_y0 + 118, l_x0 + 560, c2_y0 + 380), g_d2, 0.0, 1.0, f_tiny, muted, ink)

    draw.text((l_x0 + 625, c2_y0 + 88), "Medical Bleed Rate (k / 20)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (l_x0 + 625, c2_y0 + 118, l_x1 - 30, c2_y0 + 380), g_bl, 0.0, 1.0, f_tiny, muted, ink)

    tot_bleed = sum(coh[ck]["medical_bleed_count"] for ck in T7_COND_GEN)
    bleed_str = ", ".join(f"{T7_LABELS[c]}={coh[c]['medical_bleed_count']}/20" for c in T7_COND_GEN)
    d2_mean_str = ", ".join(f"{T7_LABELS[c]}={coh[c]['distinct_2_mean']:.3f}" for c in T7_COND_GEN)
    d2_min_str = ", ".join(f"{T7_LABELS[c]}={coh[c]['distinct_2_min']:.3f}" for c in T7_COND_GEN)
    draw.text(
        (l_x0 + 28, c2_y1 - 115),
        f"• Total medical bleed across 120 replies: {tot_bleed}/120 ({bleed_str})",
        fill=terra if tot_bleed > 0 else sage,
        font=f_small,
    )
    draw.text((l_x0 + 28, c2_y1 - 84), f"• Mean distinct-2: {d2_mean_str}", fill=ink, font=f_small)
    draw.text((l_x0 + 28, c2_y1 - 52), f"• Min distinct-2: {d2_min_str}", fill=muted, font=f_tiny)

    draw.text((r_x0 + 28, c2_y0 + 20), "2B. Complete Results · Track 1 (Lexicon) & Track 2 (Qwen)", fill=ink, font=f_h2)
    draw.text((r_x0 + 28, c2_y0 + 52), "Paired permutation tests (10,000 perms) on Full (n=20) and Novel Held-out (n=10)", fill=muted, font=f_tiny)

    y_t = c2_y0 + 90
    draw.text((r_x0 + 28, y_t), "Track / Contrast", fill=ink, font=f_bold)
    draw.text((r_x0 + 470, y_t), "Full (n=20)", fill=ink, font=f_bold)
    draw.text((r_x0 + 730, y_t), "Held-out (n=10)", fill=ink, font=f_bold)
    draw.line([(r_x0 + 28, y_t + 24), (r_x1 - 28, y_t + 24)], fill=border, width=1)
    y_t += 32

    for cname, lbl in JUDGE_CONTRASTS:
        f_obj = t2_full[cname]["log_odds"]
        h_obj = t2_held[cname]["log_odds"]
        col_f = terra if f_obj["perm_p"] < 0.05 else ink
        col_h = terra if h_obj["perm_p"] < 0.05 else muted
        draw.text((r_x0 + 28, y_t), f"Qwen · {lbl}", fill=ink, font=f_tiny)
        draw.text((r_x0 + 470, y_t), f"dLO={f_obj['mean']:+.2f} ({f_obj['n_pos']}/20, p={f_obj['perm_p']:.4f})", fill=col_f, font=f_tiny)
        draw.text((r_x0 + 730, y_t), f"dLO={h_obj['mean']:+.2f} ({h_obj['n_pos']}/10, p={h_obj['perm_p']:.4f})", fill=col_h, font=f_tiny)
        y_t += 24

    draw.line([(r_x0 + 28, y_t + 6), (r_x1 - 28, y_t + 6)], fill=border, width=1)
    y_t += 16

    lex_rows = [
        ("Lex Warm-Sharp · SelfP+ vs SelfP-", "self_perp_plus_vs_self_perp_minus", "warm_minus_sharp"),
        ("Lex Warm-Sharp · Self+ vs Self-", "self_plus_vs_self_minus", "warm_minus_sharp"),
        ("Lex Warm-Sharp · SelfP+ vs Room", "self_perp_plus_vs_room_ctrl", "warm_minus_sharp"),
        ("Lex Warm-Sharp · SelfP- vs Room", "self_perp_minus_vs_room_ctrl", "warm_minus_sharp"),
        ("Lex Sharp Rate · SelfP+ vs SelfP-", "self_perp_plus_vs_self_perp_minus", "sharp_rate"),
        ("Lex Sharp Rate · Self+ vs Self-", "self_plus_vs_self_minus", "sharp_rate"),
        ("Lex Warm Rate · SelfP+ vs SelfP-", "self_perp_plus_vs_self_perp_minus", "warm_rate"),
    ]
    for lbl, ck_pair, metric in lex_rows:
        f_obj = t1_full["pairs"][ck_pair][metric]
        h_obj = t1_held["pairs"][ck_pair][metric]
        col_f = terra if f_obj["perm_p"] < 0.05 else ink
        col_h = terra if h_obj["perm_p"] < 0.05 else muted
        draw.text((r_x0 + 28, y_t), lbl, fill=ink, font=f_tiny)
        draw.text((r_x0 + 470, y_t), f"d={f_obj['diff_a_minus_b']:+.2f} ({f_obj['n_pos']}/20, p={f_obj['perm_p']:.4f})", fill=col_f, font=f_tiny)
        draw.text((r_x0 + 730, y_t), f"d={h_obj['diff_a_minus_b']:+.2f} ({h_obj['n_pos']}/10, p={h_obj['perm_p']:.4f})", fill=col_h, font=f_tiny)
        y_t += 24

    c3_y0, c3_y1 = 1410, 2175
    draw.rounded_rectangle([70, c3_y0, W - 70, c3_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.text((102, c3_y0 + 18), "3. Verbatim Examples from Novel Held-Out Split (gdil_11..20, theta=0.14)", fill=ink, font=f_h2)

    held_runs = [r for r in gen_raw["runs"] if r["split"] == "heldout_11_20"]
    j_by_pid = {rec["prompt_id"]: rec for rec in judge_raw["records"]}
    ranked_held = sorted(
        held_runs,
        key=lambda r: abs(j_by_pid[r["prompt_id"]]["contrasts"]["self_perp_plus_vs_self_perp_minus"]["log_odds_first_vs_second"]),
        reverse=True,
    )
    ex1, ex2 = ranked_held[0], ranked_held[1]

    ex_conds = ["none", "self_minus", "self_perp_minus", "self_perp_plus", "room_ctrl"]
    col_w = 422
    gap = 18
    x_start = 102
    for ex_obj, y_ex in [(ex1, c3_y0 + 60), (ex2, c3_y0 + 412)]:
        j_val = j_by_pid[ex_obj["prompt_id"]]["contrasts"]["self_perp_plus_vs_self_perp_minus"]["log_odds_first_vs_second"]
        draw.text(
            (102, y_ex),
            f"{ex_obj['prompt_id']} (Qwen SelfP+ vs SelfP- dLO={j_val:+.2f}): \"{ex_obj['prompt'][:112]}...\"",
            fill=muted,
            font=f_bold,
        )
        for ci, ck in enumerate(ex_conds):
            cx = x_start + ci * (col_w + gap)
            draw.rounded_rectangle([cx, y_ex + 28, cx + col_w, y_ex + 322], radius=10, fill=(250, 246, 239), outline=border, width=1)
            draw.text((cx + 12, y_ex + 38), T7_LABELS[ck], fill=cols[ck], font=f_bold)
            lines = wrap_text(ex_obj["conditions"][ck]["reply"], f_tiny, col_w - 24, draw)[:13]
            ly = y_ex + 64
            for ln in lines:
                draw.text((cx + 12, ly), ln, fill=ink, font=f_tiny)
                ly += 18

    draw.text(
        (70, H - 36),
        "Project Homunculus · Test 7 (Gemma 4 12B Uncensored L20+L24, theta=0.14) · n=20 confirmation + Blind Qwen3.5-4B Judge",
        fill=muted,
        font=f_small,
    )
    img.save(out_path)
    print(f"Saved {out_path}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    hom_data = json.loads((DATA / "homunculus-results.json").read_text(encoding="utf-8"))
    render_homunculus_en(hom_data["models"], FIG_DIR / "01-homunculus-3d.png")

    mm_data = json.loads((DATA / "modelmaa-results.json").read_text(encoding="utf-8"))
    render_modelmaa_en(mm_data["models"], FIG_DIR / "02-modelmaa-emotional-body.png")

    t6_res = json.loads((DATA / "test6-self-vs-user-results.json").read_text(encoding="utf-8"))
    t6_gen = json.loads((DATA / "test6-self-vs-user-gen.json").read_text(encoding="utf-8"))
    render_test6_en(t6_res, t6_gen, FIG_DIR / "03-test6-self-vs-user.png")

    t7_res = json.loads((DATA / "test7-self-confirm-results.json").read_text(encoding="utf-8"))
    t7_gen = json.loads((DATA / "test7-self-confirm-gen.json").read_text(encoding="utf-8"))
    t7_judge = json.loads((DATA / "test7-self-confirm-judge-qwen.json").read_text(encoding="utf-8"))
    render_test7_en(t7_res, t7_gen, t7_judge, FIG_DIR / "04-test7-self-somatic-confirm.png")


if __name__ == "__main__":
    main()
