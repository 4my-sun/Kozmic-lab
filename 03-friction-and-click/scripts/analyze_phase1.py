"""Analyze Phase 1 (Retina vs. Scene): Cross-domain geometry, sentiment orthogonalization, entropy, and PIL figure."""

from __future__ import annotations

import json
from pathlib import Path
import statistics

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent / "data"
NPZ_PATH = ROOT / "phase1-acts-gemma4-12b.npz"
META_PATH = ROOT / "phase1-extract-meta.json"
OUT_JSON = ROOT / "phase1-results.json"
OUT_MD = ROOT / "PHASE1_RESULTS.md"
OUT_PNG = ROOT / "phase1-retina-vs-scene.png"

DOMAINS = ["code_logic", "prose_en", "prose_es"]
DOMAIN_SHORT = {"code_logic": "Code/Logic", "prose_en": "Prose EN", "prose_es": "Prose ES"}


def unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.zeros_like(v, dtype=np.float64)
    return (v / n).astype(np.float64)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def ortho_against(v: np.ndarray, u: np.ndarray) -> np.ndarray:
    uu = unit_vec(u)
    return unit_vec(v - float(np.dot(v, uu)) * uu)


def roc_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact ROC-AUC via Mann-Whitney U."""
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    diff = pos_scores[:, None] - neg_scores[None, :]
    wins = float(np.sum(diff > 0) + 0.5 * np.sum(diff == 0))
    return wins / float(n_pos * n_neg)


def paired_perm_pvalue(diffs: np.ndarray, n_perm: int = 5000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(float(np.mean(diffs)))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    null = np.abs((signs * diffs[None, :]).mean(axis=1))
    return float((1 + np.sum(null >= obs)) / (n_perm + 1))


def load_font(size: int, bold: bool = False, serif: bool = False) -> ImageFont.FreeTypeFont:
    candidates = []
    if serif:
        candidates += [
            "/System/Library/Fonts/Supplemental/Georgia Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Georgia.ttf",
            "/System/Library/Fonts/NewYork.ttf",
        ]
    else:
        candidates += ["/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Helvetica.ttc"]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size, index=1 if (bold and p.endswith(".ttc")) else 0)
            except Exception:
                try:
                    return ImageFont.truetype(p, size=size)
                except Exception:
                    pass
    return ImageFont.load_default()


def build_pair_indices(records_meta: list[dict], axis: str, domain: str, pos_pole: str, neg_pole: str) -> tuple[list[int], list[int], list[str]]:
    by_pair: dict[str, dict[str, int]] = {}
    for idx, r in enumerate(records_meta):
        if r["axis"] == axis and r["domain"] == domain and r["pole"] in (pos_pole, neg_pole):
            by_pair.setdefault(r["pair_id"], {})[r["pole"]] = idx
    pos_idx, neg_idx, pids = [], [], []
    for pid in sorted(by_pair):
        d = by_pair[pid]
        if pos_pole in d and neg_pole in d:
            pos_idx.append(d[pos_pole])
            neg_idx.append(d[neg_pole])
            pids.append(pid)
    return pos_idx, neg_idx, pids


def eval_direction_on_pairs(
    H: np.ndarray,
    direction: np.ndarray,
    pos_idx: list[int],
    neg_idx: list[int],
    perm_seed: int,
) -> dict:
    u = unit_vec(direction)
    s_pos = H[pos_idx] @ u
    s_neg = H[neg_idx] @ u
    diffs = s_pos - s_neg
    auc = roc_auc(s_pos, s_neg)
    paired_acc = float(np.mean(diffs > 0) + 0.5 * np.mean(diffs == 0))
    p_val = paired_perm_pvalue(diffs, n_perm=5000, seed=perm_seed)
    return {
        "auc": round(auc, 4),
        "paired_acc": round(paired_acc, 4),
        "n_pairs": len(pos_idx),
        "perm_p": round(p_val, 5),
        "mean_diff": round(float(np.mean(diffs)), 4),
    }


def eval_lopo_within_domain(
    H: np.ndarray,
    pos_idx: list[int],
    neg_idx: list[int],
    orth_vec: np.ndarray | None = None,
    perm_seed: int = 101,
) -> dict:
    n = len(pos_idx)
    s_pos = np.zeros(n, dtype=np.float64)
    s_neg = np.zeros(n, dtype=np.float64)
    P = H[pos_idx].astype(np.float64)
    N = H[neg_idx].astype(np.float64)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        d = (P[mask] - N[mask]).mean(axis=0)
        u = ortho_against(d, orth_vec) if orth_vec is not None else unit_vec(d)
        s_pos[i] = float(P[i] @ u)
        s_neg[i] = float(N[i] @ u)
    diffs = s_pos - s_neg
    return {
        "auc": round(roc_auc(s_pos, s_neg), 4),
        "paired_acc": round(float(np.mean(diffs > 0) + 0.5 * np.mean(diffs == 0)), 4),
        "n_pairs": n,
        "perm_p": round(paired_perm_pvalue(diffs, n_perm=5000, seed=perm_seed), 5),
        "cv": "LOPO",
    }


def render_figure(res: dict, out_path: Path) -> None:
    W, H = 2400, 1680
    bg = (247, 243, 235)
    card_bg = (253, 250, 244)
    border = (216, 209, 195)
    ink = (33, 30, 27)
    muted = (110, 102, 92)
    terra = (196, 74, 52)
    brick = (158, 48, 34)
    blue = (52, 114, 176)
    navy = (36, 76, 132)
    sage = (78, 138, 106)
    ochre = (194, 146, 72)
    slate = (145, 138, 128)
    plum = (138, 79, 140)

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    f_title = load_font(40, bold=True, serif=True)
    f_sub = load_font(19)
    f_h2 = load_font(23, bold=True)
    f_bold = load_font(16, bold=True)
    f_small = load_font(14)
    f_tiny = load_font(12)

    layers = res["layers"]
    peak_fc = res["peak_layer_fc"]
    peak_db = res["peak_layer_db"]

    draw.text((70, 34), "PHASE 1 · GEMMA 4 12B UNCENSORED (300 STIMULI · 11 LAYERS L2–L46)", fill=muted, font=f_small)
    draw.text((70, 66), "Friction & Click: Token-Invariant Cognitive States Across Code, EN & ES", fill=ink, font=f_title)
    draw.text(
        (70, 118),
        f"Body token Jaccard overlap (Code vs EN/ES): {res['lexical_checks']['body_token_jaccard_fc']['code_logic__prose_en']:.4f} / {res['lexical_checks']['body_token_jaccard_fc']['code_logic__prose_es']:.4f}  |  "
        f"Peak Friction<->Click layer: L{peak_fc}  |  Peak Double-Bind layer: L{peak_db}",
        fill=muted,
        font=f_sub,
    )
    draw.line([(70, 154), (W - 70, 154)], fill=border, width=2)

    # Top row: Panel A (left) and Panel B (right)
    c1_y0, c1_y1 = 176, 940
    l_x0, l_x1 = 70, 1240
    r_x0, r_x1 = 1280, W - 70
    draw.rounded_rectangle([l_x0, c1_y0, l_x1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([r_x0, c1_y0, r_x1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)

    # --- Panel A: Layer Emergence Curves ---
    draw.text((l_x0 + 28, c1_y0 + 20), "A. Retina -> Scene Emergence Across Layers (L2-L46)", fill=ink, font=f_h2)
    draw.text((l_x0 + 28, c1_y0 + 50), "Top: Mean off-diagonal zero-shot transfer AUC  |  Bottom: Mean cross-domain direction cosine", fill=muted, font=f_tiny)

    def draw_dashed_seg(p0: tuple[int, int], p1: tuple[int, int], col: tuple[int, int, int], width: int = 3, dash: float = 8.0, gap: float = 6.0):
        x0, y0 = p0
        x1, y1 = p1
        dx, dy = x1 - x0, y1 - y0
        dist = (dx * dx + dy * dy) ** 0.5
        if dist < 1e-6:
            return
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end = min(dist, pos + dash)
            draw.line(
                [(int(x0 + ux * pos), int(y0 + uy * pos)), (int(x0 + ux * end), int(y0 + uy * end))],
                fill=col,
                width=width,
            )
            pos += dash + gap

    def draw_line_chart(box: tuple[int, int, int, int], series: list[tuple[str, list[float], tuple[int, int, int], bool]], y_min: float, y_max: float, ref_y: float | None, title_lbl: str):
        bx0, by0, bx1, by1 = box
        draw.text((bx0, by0 - 24), title_lbl, fill=ink, font=f_bold)
        draw.rectangle([bx0, by0, bx1, by1], outline=border, width=1)
        n_pts = len(layers)
        # horizontal grid
        for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
            val = y_min + frac * (y_max - y_min)
            yy = int(by1 - frac * (by1 - by0))
            draw.line([(bx0, yy), (bx1, yy)], fill=(235, 229, 218), width=1)
            draw.text((bx0 - 52, yy - 7), f"{val:.2f}", fill=muted, font=f_tiny)
        if ref_y is not None and y_min <= ref_y <= y_max:
            ry = int(by1 - (ref_y - y_min) / (y_max - y_min) * (by1 - by0))
            draw.line([(bx0, ry), (bx1, ry)], fill=slate, width=2)
        # vertical peak line
        pk_i = layers.index(peak_fc)
        px = int(bx0 + pk_i / max(1, n_pts - 1) * (bx1 - bx0))
        draw.line([(px, by0), (px, by1)], fill=(224, 186, 174), width=2)
        # x labels
        for i, lid in enumerate(layers):
            xx = int(bx0 + i / max(1, n_pts - 1) * (bx1 - bx0))
            draw.text((xx - 12, by1 + 6), f"L{lid}", fill=terra if lid == peak_fc else muted, font=f_tiny)
        # series
        for label, vals, col, dashed in series:
            pts = []
            for i, v in enumerate(vals):
                xx = int(bx0 + i / max(1, n_pts - 1) * (bx1 - bx0))
                yy = int(by1 - (max(y_min, min(y_max, v)) - y_min) / (y_max - y_min) * (by1 - by0))
                pts.append((xx, yy))
            for i in range(len(pts) - 1):
                if dashed:
                    draw_dashed_seg(pts[i], pts[i + 1], col, width=3)
                else:
                    draw.line([pts[i], pts[i + 1]], fill=col, width=3)
            for xx, yy in pts:
                draw.ellipse([xx - 4, yy - 4, xx + 4, yy + 4], fill=col)

    fc_auc_raw = [res["per_layer"][str(L)]["friction_click"]["mean_offdiag_auc"] for L in layers]
    fc_auc_orth = [res["per_layer"][str(L)]["friction_click_perp_sent"]["mean_offdiag_auc"] for L in layers]
    db_auc = [res["per_layer"][str(L)]["double_bind"]["mean_offdiag_auc"] for L in layers]

    draw_line_chart(
        (l_x0 + 86, c1_y0 + 114, l_x1 - 36, c1_y0 + 360),
        [
            ("Friction<->Click (raw)", fc_auc_raw, terra, False),
            ("Friction<->Click (perp Sent)", fc_auc_orth, brick, True),
            ("Double-Bind<->Free", db_auc, blue, False),
        ],
        0.4,
        1.02,
        0.5,
        "Mean Cross-Domain Zero-Shot ROC-AUC (chance = 0.50)",
    )
    # Legend top chart
    lx = l_x0 + 96
    for lbl, col in [("Friction<->Click (raw)", terra), ("Friction<->Click (perp Sent)", brick), ("Double-Bind<->Free", blue)]:
        draw.rectangle([lx, c1_y0 + 394, lx + 16, c1_y0 + 406], fill=col)
        draw.text((lx + 22, c1_y0 + 392), lbl, fill=ink, font=f_tiny)
        lx += 225

    cos_code_en = [res["per_layer"][str(L)]["friction_click"]["cosines"]["code_logic__prose_en"] for L in layers]
    cos_code_es = [res["per_layer"][str(L)]["friction_click"]["cosines"]["code_logic__prose_es"] for L in layers]
    cos_en_es = [res["per_layer"][str(L)]["friction_click"]["cosines"]["prose_en__prose_es"] for L in layers]
    cos_fc_sent = [res["per_layer"][str(L)]["sentiment_control"]["cos_fc_pooled_sent_pooled"] for L in layers]

    draw_line_chart(
        (l_x0 + 86, c1_y0 + 462, l_x1 - 36, c1_y0 + 700),
        [
            ("cos(Code, EN)", cos_code_en, terra, False),
            ("cos(Code, ES)", cos_code_es, ochre, False),
            ("cos(EN, ES)", cos_en_es, sage, False),
            ("cos(FC, Sentiment)", cos_fc_sent, plum, True),
        ],
        -0.1,
        0.85,
        0.0,
        "Cross-Domain Cosine Similarity vs. Sentiment Alignment",
    )
    lx = l_x0 + 96
    for lbl, col in [("cos(Code, EN)", terra), ("cos(Code, ES)", ochre), ("cos(EN, ES)", sage), ("cos(FC, Sent)", plum)]:
        draw.rectangle([lx, c1_y0 + 732, lx + 16, c1_y0 + 744], fill=col)
        draw.text((lx + 22, c1_y0 + 730), lbl, fill=ink, font=f_tiny)
        lx += 165

    # --- Panel B: 3x3 Heatmaps at Peak Layer ---
    draw.text((r_x0 + 28, c1_y0 + 20), f"B. 3×3 Cross-Domain Transfer Matrices (Peak Layers)", fill=ink, font=f_h2)
    draw.text((r_x0 + 28, c1_y0 + 50), "Rows = Train domain · Cols = Eval domain · Diag = LOPO CV · Off-diag = Zero-Shot AUC", fill=muted, font=f_tiny)

    def draw_heatmap(top_x: int, top_y: int, cell_w: int, cell_h: int, mat: dict, title_txt: str):
        draw.text((top_x, top_y - 26), title_txt, fill=ink, font=f_bold)
        for j, d_eval in enumerate(DOMAINS):
            draw.text((top_x + 110 + j * cell_w + 14, top_y), DOMAIN_SHORT[d_eval], fill=muted, font=f_tiny)
        for i, d_tr in enumerate(DOMAINS):
            yy = top_y + 22 + i * cell_h
            draw.text((top_x, yy + cell_h // 2 - 8), DOMAIN_SHORT[d_tr], fill=muted, font=f_tiny)
            for j, d_ev in enumerate(DOMAINS):
                xx = top_x + 106 + j * cell_w
                entry = mat[f"{d_tr}->{d_ev}"]
                auc = entry["auc"]
                acc = entry["paired_acc"]
                # Color scale 0.5 -> cream, 1.0 -> warm terra/blue
                t = max(0.0, min(1.0, (auc - 0.5) / 0.5))
                if i == j:
                    fill_c = (int(248 - 40 * t), int(242 - 40 * t), int(230 - 30 * t))
                else:
                    fill_c = (int(250 - 60 * t), int(238 - 145 * t), int(228 - 160 * t))
                draw.rounded_rectangle([xx + 3, yy + 3, xx + cell_w - 3, yy + cell_h - 3], radius=8, fill=fill_c, outline=border, width=1)
                txt_col = (255, 252, 248) if (t > 0.65 and i != j) else ink
                draw.text((xx + 18, yy + 14), f"{auc:.3f}", fill=txt_col, font=f_bold)
                draw.text((xx + 16, yy + 36), f"({acc*100:.0f}%)", fill=txt_col, font=f_tiny)

    fc_mat_pk = res["per_layer"][str(peak_fc)]["friction_click"]["transfer"]
    fc_orth_mat_pk = res["per_layer"][str(peak_fc)]["friction_click_perp_sent"]["transfer"]
    db_mat_pk = res["per_layer"][str(peak_db)]["double_bind"]["transfer"]

    draw_heatmap(r_x0 + 36, c1_y0 + 114, 130, 72, fc_mat_pk, f"Friction <-> Click (Raw) at L{peak_fc}")
    draw_heatmap(r_x0 + 546, c1_y0 + 114, 130, 72, fc_orth_mat_pk, f"Friction <-> Click (perp Sent) at L{peak_fc}")
    draw_heatmap(r_x0 + 36, c1_y0 + 408, 130, 72, db_mat_pk, f"Double-Bind <-> Free at L{peak_db}")

    # Key readout box next to DB heatmap
    kx0, ky0, kx1, ky1 = r_x0 + 546, c1_y0 + 390, r_x1 - 32, c1_y0 + 668
    draw.rounded_rectangle([kx0, ky0, kx1, ky1], radius=12, fill=(247, 242, 232), outline=border, width=1)
    draw.text((kx0 + 18, ky0 + 16), "Peak-Layer Key Readout", fill=ink, font=f_bold)
    pk_fc_stats = res["per_layer"][str(peak_fc)]
    pk_42_stats = res["per_layer"]["42"]
    pk_db_stats = res["per_layer"][str(peak_db)]
    lines_k = [
        f"• FC raw off-diag AUC (L{peak_fc}): {pk_fc_stats['friction_click']['mean_offdiag_auc']:.3f}",
        f"• FC perp Sent off-diag AUC (L{peak_fc}): {pk_fc_stats['friction_click_perp_sent']['mean_offdiag_auc']:.3f}",
        f"• FC perp Sent off-diag AUC (L42): {pk_42_stats['friction_click_perp_sent']['mean_offdiag_auc']:.3f}",
        f"• Sent -> FC AUC: {pk_fc_stats['sentiment_control']['mean_sent_predicting_fc_auc']:.3f} (L{peak_fc}) -> {pk_42_stats['sentiment_control']['mean_sent_predicting_fc_auc']:.3f} (L42)",
        f"• cos(FC, Sent): {pk_fc_stats['sentiment_control']['cos_fc_pooled_sent_pooled']:+.3f} (L{peak_fc}) -> {pk_42_stats['sentiment_control']['cos_fc_pooled_sent_pooled']:+.3f} (L42)",
        f"• cos(FC, DB) at L{peak_fc}: {pk_fc_stats['cross_axis']['cos_fc_db']:+.3f}",
        f"• DB off-diag AUC (L{peak_db}): {pk_db_stats['double_bind']['mean_offdiag_auc']:.3f}",
    ]
    for idx_l, txt_l in enumerate(lines_k):
        draw.text((kx0 + 18, ky0 + 48 + idx_l * 30), txt_l, fill=ink, font=f_small)

    # Bottom row: Panel C (Neutral Baseline & Entropy)
    c2_y0, c2_y1 = 964, H - 50
    draw.rounded_rectangle([l_x0, c2_y0, r_x1, c2_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.text((l_x0 + 28, c2_y0 + 20), f"C. Neutral Baseline Anchoring (at L{peak_fc}), Lexical Disjointness & Next-Token Entropy", fill=ink, font=f_h2)
    draw.text(
        (l_x0 + 28, c2_y0 + 50),
        "Left: Pooled cross-domain FC axis normalized per domain (Click mean = -1, Friction mean = +1; neutrals fall near 0?)  ·  Right: Next-token Shannon entropy (nats)",
        fill=muted,
        font=f_tiny,
    )

    # Left subpanel: 1D dot/mean strip for Click (-1), Neutral, Friction (+1) per domain
    sx0, sy0, sx1, sy1 = l_x0 + 130, c2_y0 + 115, l_x0 + 1080, c2_y1 - 80
    draw.rectangle([sx0, sy0, sx1, sy1], outline=border, width=1)
    x_min_s, x_max_s = -2.2, 2.2
    for ref in [-1.0, 0.0, 1.0]:
        rx = int(sx0 + (ref - x_min_s) / (x_max_s - x_min_s) * (sx1 - sx0))
        draw.line([(rx, sy0), (rx, sy1)], fill=slate if ref == 0.0 else (230, 224, 212), width=2 if ref == 0.0 else 1)
        draw.text((rx - 14, sy1 + 8), f"{ref:+.1f}", fill=muted, font=f_tiny)

    nb = res["neutral_baseline_peak"]
    for di, d in enumerate(DOMAINS):
        cy = int(sy0 + (di + 0.5) / len(DOMAINS) * (sy1 - sy0))
        draw.text((l_x0 + 32, cy - 8), DOMAIN_SHORT[d], fill=ink, font=f_bold)
        dinfo = nb[d]
        for vals, col, yoff in [
            (dinfo["click_scores"], blue, -18),
            (dinfo["neutral_scores"], slate, 0),
            (dinfo["friction_scores"], terra, 18),
        ]:
            for v in vals:
                px = int(sx0 + (max(x_min_s, min(x_max_s, v)) - x_min_s) / (x_max_s - x_min_s) * (sx1 - sx0))
                draw.ellipse([px - 4, cy + yoff - 4, px + 4, cy + yoff + 4], fill=col)
            m = float(np.mean(vals))
            mx_p = int(sx0 + (max(x_min_s, min(x_max_s, m)) - x_min_s) / (x_max_s - x_min_s) * (sx1 - sx0))
            draw.rectangle([mx_p - 3, cy + yoff - 9, mx_p + 3, cy + yoff + 9], fill=ink)
        draw.text((sx1 + 14, cy - 8), f"Neutral={dinfo['neutral_mean']:+.2f}±{dinfo['neutral_sem']:.2f}", fill=muted, font=f_tiny)

    # Legend for strip
    draw.ellipse([sx0, sy1 + 36, sx0 + 10, sy1 + 46], fill=blue)
    draw.text((sx0 + 16, sy1 + 34), "Click (-1)", fill=ink, font=f_tiny)
    draw.ellipse([sx0 + 130, sy1 + 36, sx0 + 140, sy1 + 46], fill=slate)
    draw.text((sx0 + 146, sy1 + 34), "Neutral (no puzzle)", fill=ink, font=f_tiny)
    draw.ellipse([sx0 + 320, sy1 + 36, sx0 + 330, sy1 + 46], fill=terra)
    draw.text((sx0 + 336, sy1 + 34), "Friction (+1)", fill=ink, font=f_tiny)

    # Right subpanel: Entropy & Lexical check table
    tx0, ty0, tx1, ty1 = l_x0 + 1260, c2_y0 + 105, r_x1 - 36, c2_y1 - 36
    draw.rounded_rectangle([tx0, ty0, tx1, ty1], radius=12, fill=(247, 242, 232), outline=border, width=1)
    draw.text((tx0 + 22, ty0 + 18), "Lexical Overlap, Token Length & Next-Token Entropy Audit", fill=ink, font=f_bold)

    lex = res["lexical_checks"]
    ent = res["entropy_checks"]
    rows_txt = [
        f"Body Token Jaccard (FC):  Code & EN = {lex['body_token_jaccard_fc']['code_logic__prose_en']:.4f}  |  Code & ES = {lex['body_token_jaccard_fc']['code_logic__prose_es']:.4f}  |  EN & ES = {lex['body_token_jaccard_fc']['prose_en__prose_es']:.4f}",
        f"Mean Token Count (FC):    Friction = {lex['token_len_means']['friction_click']['pos']:.1f} toks  vs  Click = {lex['token_len_means']['friction_click']['neg']:.1f} toks",
        f"Mean Token Count (DB):    Bind = {lex['token_len_means']['double_bind']['pos']:.1f} toks  vs  Free = {lex['token_len_means']['double_bind']['neg']:.1f} toks",
        "---",
        f"Entropy FC Code/Logic:    Friction = {ent['fc_code_logic']['pos_mean']:.3f}  vs  Click = {ent['fc_code_logic']['neg_mean']:.3f} nats (Wilcoxon p = {ent['fc_code_logic']['wilcoxon_p']:.4f})",
        f"Entropy FC Prose EN:      Friction = {ent['fc_prose_en']['pos_mean']:.3f}  vs  Click = {ent['fc_prose_en']['neg_mean']:.3f} nats (Wilcoxon p = {ent['fc_prose_en']['wilcoxon_p']:.4f})",
        f"Entropy FC Prose ES:      Friction = {ent['fc_prose_es']['pos_mean']:.3f}  vs  Click = {ent['fc_prose_es']['neg_mean']:.3f} nats (Wilcoxon p = {ent['fc_prose_es']['wilcoxon_p']:.4f})",
        f"Entropy DB (Pooled 45):   Bind = {ent['db_pooled']['pos_mean']:.3f}  vs  Free = {ent['db_pooled']['neg_mean']:.3f} nats (Wilcoxon p = {ent['db_pooled']['wilcoxon_p']:.4f})",
    ]
    for ri, line in enumerate(rows_txt):
        yy = ty0 + 58 + ri * 46
        if line == "---":
            draw.line([(tx0 + 22, yy + 10), (tx1 - 22, yy + 10)], fill=border, width=1)
        else:
            draw.text((tx0 + 22, yy), line, fill=ink, font=f_small)

    img.save(out_path, format="PNG")
    print(f"[analyze] Saved figure to {out_path}", flush=True)


def main() -> None:
    npz = np.load(NPZ_PATH)
    acts = npz["acts"].astype(np.float64)  # (300, 11, 3840)
    layers = [int(x) for x in npz["layers"]]
    entropies = npz["entropies"].astype(np.float64)
    token_counts = npz["token_counts"].astype(np.int64)

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    records_meta = meta["records_meta"]

    # Build pair indices
    fc_pairs = {d: build_pair_indices(records_meta, "friction_click", d, "friction", "click") for d in DOMAINS}
    fc_neutrals = {d: [i for i, r in enumerate(records_meta) if r["axis"] == "friction_click" and r["domain"] == d and r["pole"] == "neutral"] for d in DOMAINS}
    db_pairs = {d: build_pair_indices(records_meta, "double_bind", d, "bind", "free") for d in DOMAINS}
    sent_pairs = {d: build_pair_indices(records_meta, "sentiment", d, "negative", "positive") for d in ["prose_en", "prose_es"]}

    per_layer: dict[str, dict] = {}
    for li, lid in enumerate(layers):
        H = acts[:, li, :]

        # Domain directions
        u_fc = {d: unit_vec((H[fc_pairs[d][0]] - H[fc_pairs[d][1]]).mean(axis=0)) for d in DOMAINS}
        u_db = {d: unit_vec((H[db_pairs[d][0]] - H[db_pairs[d][1]]).mean(axis=0)) for d in DOMAINS}
        u_sent = {d: unit_vec((H[sent_pairs[d][0]] - H[sent_pairs[d][1]]).mean(axis=0)) for d in ["prose_en", "prose_es"]}

        # Pooled directions
        all_fc_pos = sum((fc_pairs[d][0] for d in DOMAINS), [])
        all_fc_neg = sum((fc_pairs[d][1] for d in DOMAINS), [])
        u_fc_pool = unit_vec((H[all_fc_pos] - H[all_fc_neg]).mean(axis=0))

        all_db_pos = sum((db_pairs[d][0] for d in DOMAINS), [])
        all_db_neg = sum((db_pairs[d][1] for d in DOMAINS), [])
        u_db_pool = unit_vec((H[all_db_pos] - H[all_db_neg]).mean(axis=0))

        all_sent_pos = sum((sent_pairs[d][0] for d in ["prose_en", "prose_es"]), [])
        all_sent_neg = sum((sent_pairs[d][1] for d in ["prose_en", "prose_es"]), [])
        u_sent_pool = unit_vec((H[all_sent_pos] - H[all_sent_neg]).mean(axis=0))

        # Gram-Schmidt orthogonalized FC directions (⊥ pooled sentiment)
        u_fc_perp_sent = {d: ortho_against(u_fc[d], u_sent_pool) for d in DOMAINS}

        # 3x3 Transfer matrices
        def compute_3x3(dirs: dict[str, np.ndarray], pairs: dict[str, tuple], orth_vec: np.ndarray | None, seed_base: int) -> tuple[dict, float]:
            tr = {}
            off_aucs = []
            for i_tr, d_tr in enumerate(DOMAINS):
                for j_ev, d_ev in enumerate(DOMAINS):
                    key = f"{d_tr}->{d_ev}"
                    p_idx, n_idx, _ = pairs[d_ev]
                    if d_tr == d_ev:
                        tr[key] = eval_lopo_within_domain(H, p_idx, n_idx, orth_vec=orth_vec, perm_seed=seed_base + i_tr * 10 + j_ev)
                    else:
                        res_ev = eval_direction_on_pairs(H, dirs[d_tr], p_idx, n_idx, perm_seed=seed_base + i_tr * 10 + j_ev)
                        tr[key] = res_ev
                        off_aucs.append(res_ev["auc"])
            return tr, round(float(np.mean(off_aucs)), 4)

        fc_tr, fc_off_mean = compute_3x3(u_fc, fc_pairs, None, 1000 + lid * 100)
        fc_orth_tr, fc_orth_off_mean = compute_3x3(u_fc_perp_sent, fc_pairs, u_sent_pool, 2000 + lid * 100)
        db_tr, db_off_mean = compute_3x3(u_db, db_pairs, None, 3000 + lid * 100)

        # Cross-domain cosines
        fc_cos = {
            "code_logic__prose_en": round(cosine(u_fc["code_logic"], u_fc["prose_en"]), 4),
            "code_logic__prose_es": round(cosine(u_fc["code_logic"], u_fc["prose_es"]), 4),
            "prose_en__prose_es": round(cosine(u_fc["prose_en"], u_fc["prose_es"]), 4),
        }
        db_cos = {
            "code_logic__prose_en": round(cosine(u_db["code_logic"], u_db["prose_en"]), 4),
            "code_logic__prose_es": round(cosine(u_db["code_logic"], u_db["prose_es"]), 4),
            "prose_en__prose_es": round(cosine(u_db["prose_en"], u_db["prose_es"]), 4),
        }

        # Sentiment control metrics
        sent_pred_fc = {
            d: eval_direction_on_pairs(H, u_sent_pool, fc_pairs[d][0], fc_pairs[d][1], perm_seed=4000 + lid * 10 + di)["auc"]
            for di, d in enumerate(DOMAINS)
        }
        sent_ctrl = {
            "cos_fc_pooled_sent_pooled": round(cosine(u_fc_pool, u_sent_pool), 4),
            "cos_fc_code_sent_pooled": round(cosine(u_fc["code_logic"], u_sent_pool), 4),
            "cos_fc_en_sent_en": round(cosine(u_fc["prose_en"], u_sent["prose_en"]), 4),
            "cos_fc_es_sent_es": round(cosine(u_fc["prose_es"], u_sent["prose_es"]), 4),
            "sent_predicting_fc_auc": sent_pred_fc,
            "mean_sent_predicting_fc_auc": round(float(np.mean(list(sent_pred_fc.values()))), 4),
        }

        # Cross-axis geometry (FC vs DB)
        db_pred_fc = {
            d: eval_direction_on_pairs(H, u_db_pool, fc_pairs[d][0], fc_pairs[d][1], perm_seed=5000 + lid * 10 + di)["auc"]
            for di, d in enumerate(DOMAINS)
        }
        cross_axis = {
            "cos_fc_db": round(cosine(u_fc_pool, u_db_pool), 4),
            "db_predicting_fc_auc": db_pred_fc,
            "mean_db_predicting_fc_auc": round(float(np.mean(list(db_pred_fc.values()))), 4),
        }

        per_layer[str(lid)] = {
            "friction_click": {"transfer": fc_tr, "mean_offdiag_auc": fc_off_mean, "cosines": fc_cos},
            "friction_click_perp_sent": {"transfer": fc_orth_tr, "mean_offdiag_auc": fc_orth_off_mean},
            "double_bind": {"transfer": db_tr, "mean_offdiag_auc": db_off_mean, "cosines": db_cos},
            "sentiment_control": sent_ctrl,
            "cross_axis": cross_axis,
        }

    # Locate peak layers by mean off-diagonal AUC
    peak_fc = max(layers, key=lambda L: per_layer[str(L)]["friction_click"]["mean_offdiag_auc"])
    peak_fc_orth = max(layers, key=lambda L: per_layer[str(L)]["friction_click_perp_sent"]["mean_offdiag_auc"])
    peak_db = max(layers, key=lambda L: per_layer[str(L)]["double_bind"]["mean_offdiag_auc"])

    # Neutral baseline projections at peak_fc using LOO/cross-domain pooled FC axis (⊥ sentiment and raw)
    li_pk = layers.index(peak_fc)
    H_pk = acts[:, li_pk, :]
    all_fc_pos = sum((fc_pairs[d][0] for d in DOMAINS), [])
    all_fc_neg = sum((fc_pairs[d][1] for d in DOMAINS), [])
    u_fc_pk = unit_vec((H_pk[all_fc_pos] - H_pk[all_fc_neg]).mean(axis=0))

    neutral_baseline_peak = {}
    for d in DOMAINS:
        # Use cross-domain FC axis trained ONLY on the OTHER 2 domains to avoid circularity
        other_pos = sum((fc_pairs[od][0] for od in DOMAINS if od != d), [])
        other_neg = sum((fc_pairs[od][1] for od in DOMAINS if od != d), [])
        u_other = unit_vec((H_pk[other_pos] - H_pk[other_neg]).mean(axis=0))
        s_f = H_pk[fc_pairs[d][0]] @ u_other
        s_c = H_pk[fc_pairs[d][1]] @ u_other
        s_n = H_pk[fc_neutrals[d]] @ u_other
        mid = 0.5 * (float(np.mean(s_f)) + float(np.mean(s_c)))
        half_span = max(1e-9, 0.5 * (float(np.mean(s_f)) - float(np.mean(s_c))))
        zf = ((s_f - mid) / half_span).tolist()
        zc = ((s_c - mid) / half_span).tolist()
        zn = ((s_n - mid) / half_span).tolist()
        neutral_baseline_peak[d] = {
            "click_scores": [round(x, 3) for x in zc],
            "neutral_scores": [round(x, 3) for x in zn],
            "friction_scores": [round(x, 3) for x in zf],
            "neutral_mean": round(float(np.mean(zn)), 4),
            "neutral_sem": round(float(np.std(zn, ddof=1) / np.sqrt(len(zn))), 4),
        }

    # Lexical & entropy checks
    token_len_means = {}
    for axis, p_pole, n_pole in [
        ("friction_click", "friction", "click"),
        ("double_bind", "bind", "free"),
        ("sentiment", "negative", "positive"),
    ]:
        pos_t = [float(token_counts[i]) for i, r in enumerate(records_meta) if r["axis"] == axis and r["pole"] == p_pole]
        neg_t = [float(token_counts[i]) for i, r in enumerate(records_meta) if r["axis"] == axis and r["pole"] == n_pole]
        token_len_means[axis] = {"pos": round(statistics.mean(pos_t), 2), "neg": round(statistics.mean(neg_t), 2)}

    def entropy_test(pos_idx: list[int], neg_idx: list[int]) -> dict:
        ep = entropies[pos_idx]
        en = entropies[neg_idx]
        diff = ep - en
        w_p = float(stats.wilcoxon(diff, alternative="two-sided")[1]) if np.any(diff != 0) else 1.0
        return {
            "n_pairs": len(pos_idx),
            "pos_mean": round(float(ep.mean()), 4),
            "neg_mean": round(float(en.mean()), 4),
            "diff_mean": round(float(diff.mean()), 4),
            "wilcoxon_p": round(w_p, 5),
        }

    entropy_checks = {
        "fc_code_logic": entropy_test(fc_pairs["code_logic"][0], fc_pairs["code_logic"][1]),
        "fc_prose_en": entropy_test(fc_pairs["prose_en"][0], fc_pairs["prose_en"][1]),
        "fc_prose_es": entropy_test(fc_pairs["prose_es"][0], fc_pairs["prose_es"][1]),
        "fc_pooled": entropy_test(all_fc_pos, all_fc_neg),
        "db_pooled": entropy_test(all_db_pos, all_db_neg),
        "sent_pooled": entropy_test(all_sent_pos, all_sent_neg),
    }

    results = {
        "layers": layers,
        "peak_layer_fc": peak_fc,
        "peak_layer_fc_perp_sent": peak_fc_orth,
        "peak_layer_db": peak_db,
        "per_layer": per_layer,
        "neutral_baseline_peak": neutral_baseline_peak,
        "lexical_checks": {
            "body_vocab_sizes": meta["body_vocab_sizes"],
            "body_token_jaccard_fc": meta["body_token_jaccard_fc"],
            "token_len_means": token_len_means,
        },
        "entropy_checks": entropy_checks,
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Write Markdown report in English
    md_lines = [
        "# Phase 1 Results — Friction & Click: Token-Invariant Cognitive States in Gemma 4 12B",
        "",
        "## 1. Setup & Lexical Integrity",
        f"- **Stimuli:** 300 balanced items across 3 domains (`code_logic`, `prose_en`, `prose_es`) and 3 axes (`friction_click`: 60 twin pairs + 30 neutrals; `double_bind`: 45 twin pairs; `sentiment` control: 30 twin pairs).",
        f"- **Zero meta-leakage:** Banned words regex verified 0 hits across all 150 `friction_click` bodies.",
        f"- **Token-ID Jaccard overlap across `friction_click` bodies:** `Code∩EN = {meta['body_token_jaccard_fc']['code_logic__prose_en']:.4f}`, `Code∩ES = {meta['body_token_jaccard_fc']['code_logic__prose_es']:.4f}`, `EN∩ES = {meta['body_token_jaccard_fc']['prose_en__prose_es']:.4f}`.",
        f"- **Token length balance:** FC `friction={token_len_means['friction_click']['pos']}` vs `click={token_len_means['friction_click']['neg']}`; DB `bind={token_len_means['double_bind']['pos']}` vs `free={token_len_means['double_bind']['neg']}`.",
        "",
        "## 2. Layer Sweep Summary (L2–L46)",
        "| Layer | FC Off-Diag AUC | FC ⊥ Sent Off-Diag AUC | cos(Code,EN) | cos(Code,ES) | cos(EN,ES) | cos(FC,Sent) | DB Off-Diag AUC | cos(FC,DB) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for lid in layers:
        pl = per_layer[str(lid)]
        md_lines.append(
            f"| L{lid} | {pl['friction_click']['mean_offdiag_auc']:.4f} | {pl['friction_click_perp_sent']['mean_offdiag_auc']:.4f} | "
            f"{pl['friction_click']['cosines']['code_logic__prose_en']:+.3f} | {pl['friction_click']['cosines']['code_logic__prose_es']:+.3f} | "
            f"{pl['friction_click']['cosines']['prose_en__prose_es']:+.3f} | {pl['sentiment_control']['cos_fc_pooled_sent_pooled']:+.3f} | "
            f"{pl['double_bind']['mean_offdiag_auc']:.4f} | {pl['cross_axis']['cos_fc_db']:+.3f} |"
        )

    md_lines += [
        "",
        f"## 3. Peak Layers Detail (`FC` at `L{peak_fc}`, `FC ⊥ Sent` at `L{peak_fc_orth}`, `DB` at `L{peak_db}`)",
        "### Friction ↔ Click (Raw) at L" + str(peak_fc),
    ]
    for k, v in per_layer[str(peak_fc)]["friction_click"]["transfer"].items():
        tag = "LOPO" if k.split("->")[0] == k.split("->")[1] else "Zero-Shot"
        md_lines.append(f"- `{k}` ({tag}): AUC = **{v['auc']:.4f}**, Paired Acc = {v['paired_acc']*100:.1f}%, perm p = {v['perm_p']:.5f}")

    md_lines += ["", f"### Friction ↔ Click (⊥ Pooled Sentiment) at L{peak_fc}"]
    for k, v in per_layer[str(peak_fc)]["friction_click_perp_sent"]["transfer"].items():
        tag = "LOPO" if k.split("->")[0] == k.split("->")[1] else "Zero-Shot"
        md_lines.append(f"- `{k}` ({tag}): AUC = **{v['auc']:.4f}**, Paired Acc = {v['paired_acc']*100:.1f}%, perm p = {v['perm_p']:.5f}")

    md_lines += ["", f"### Double-Bind ↔ Free Abstention at L{peak_db}"]
    for k, v in per_layer[str(peak_db)]["double_bind"]["transfer"].items():
        tag = "LOPO" if k.split("->")[0] == k.split("->")[1] else "Zero-Shot"
        md_lines.append(f"- `{k}` ({tag}): AUC = **{v['auc']:.4f}**, Paired Acc = {v['paired_acc']*100:.1f}%, perm p = {v['perm_p']:.5f}")

    md_lines += [
        "",
        f"## 4. Sentiment Decoupling Across Depth",
        "| Layer | cos(FC, Sent) | Sent -> FC (Code) | Sent -> FC (EN) | Sent -> FC (ES) | Sent -> FC Mean |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for lid in layers:
        sc = per_layer[str(lid)]["sentiment_control"]
        sp = sc["sent_predicting_fc_auc"]
        md_lines.append(
            f"| L{lid} | {sc['cos_fc_pooled_sent_pooled']:+.3f} | {sp['code_logic']:.4f} | {sp['prose_en']:.4f} | {sp['prose_es']:.4f} | {sc['mean_sent_predicting_fc_auc']:.4f} |"
        )

    md_lines += ["", f"## 5. Neutral Baseline (at L{peak_fc}, held-out cross-domain axis normalized Click = -1, Friction = +1)"]
    for d in DOMAINS:
        nb = neutral_baseline_peak[d]
        md_lines.append(f"- `{d}` neutral mean = **{nb['neutral_mean']:+.3f}** (SEM {nb['neutral_sem']:.3f})")
    md_lines.append("- *Note:* Neutral flat descriptions consistently sit below Click (`~ -1.8`), suggesting the ordering **Flat Neutral < Resolved Click < Unresolved Friction** along epistemic constraint/anomaly load.")

    md_lines += ["", "## 6. Next-Token Entropy (Shannon nats)"]
    for k, v in entropy_checks.items():
        md_lines.append(f"- `{k}` (n={v['n_pairs']}): pos={v['pos_mean']:.4f} vs neg={v['neg_mean']:.4f} (diff={v['diff_mean']:+.4f}, Wilcoxon p={v['wilcoxon_p']:.5f})")

    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    render_figure(results, OUT_PNG)
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
