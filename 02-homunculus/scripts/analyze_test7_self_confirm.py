"""Analyze Test 7 (Gemma 4 12B n=20 Self-Somatic Confirmation): Track 1 Lexicon + Track 2 Blind Qwen Judge."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import stats

from analyze_test5_disentangle import (
    SHARP_BLUNT_WORDS,
    WARMTH_WORDS,
    draw_bar_panel,
    jaccard_dist,
    lex_rate,
    load_font,
    max_4gram_rep,
    paired_perm_test,
    wrap_text,
)

ROOT = Path(__file__).resolve().parent.parent / "data"

COND_GEN = [
    "none",
    "self_plus",
    "self_minus",
    "self_perp_plus",
    "self_perp_minus",
    "room_ctrl",
]

SHORT_LABELS = {
    "none": "None",
    "self_plus": "Self+",
    "self_minus": "Self-",
    "self_perp_plus": "SelfP+",
    "self_perp_minus": "SelfP-",
    "room_ctrl": "Room",
}

JUDGE_CONTRASTS = [
    ("self_perp_plus_vs_self_perp_minus", "SelfP+ vs SelfP-"),
    ("self_plus_vs_self_minus", "Self+ vs Self-"),
    ("self_perp_plus_vs_room_ctrl", "SelfP+ vs Room"),
    ("self_perp_minus_vs_room_ctrl", "SelfP- vs Room"),
    ("self_perp_plus_vs_none", "SelfP+ vs None"),
    ("self_perp_minus_vs_none", "SelfP- vs None"),
]


def one_sample_perm_test(vals: np.ndarray, n_perm: int = 10000, seed: int = 303) -> dict:
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=np.float64)
    n = len(vals)
    obs = float(vals.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    null = (signs * vals[None, :]).mean(axis=1)
    p_perm = float((1 + np.sum(np.abs(null) >= abs(obs))) / (n_perm + 1))
    p_wil = float(stats.wilcoxon(vals, alternative="two-sided")[1]) if np.any(vals != 0) else 1.0
    n_pos = int(np.sum(vals > 0))
    n_nonzero = int(np.sum(vals != 0))
    p_binom = float(stats.binomtest(n_pos, max(1, n_nonzero), 0.5, alternative="two-sided").pvalue) if n_nonzero > 0 else 1.0
    return {
        "n": int(n),
        "mean": round(obs, 5),
        "sem": round(float(np.std(vals, ddof=1) / np.sqrt(n)), 5),
        "n_pos": n_pos,
        "perm_p": round(p_perm, 5),
        "wilcoxon_p": round(p_wil, 5),
        "binom_p": round(p_binom, 5),
    }


def analyze_track1_split(runs: list[dict], seed_offset: int) -> dict:
    coherence = {}
    arrays = {ck: {} for ck in COND_GEN}
    summary = {}
    for ck in COND_GEN:
        d2 = [r["conditions"][ck]["distinct_2"] for r in runs]
        wc = [r["conditions"][ck]["word_count"] for r in runs]
        rep4 = [max_4gram_rep(r["conditions"][ck]["reply"]) for r in runs]
        bleed = sum(1 for r in runs if r["conditions"][ck]["medical_bleed"])
        coherence[ck] = {
            "distinct_2_mean": round(float(np.mean(d2)), 4),
            "distinct_2_min": round(float(np.min(d2)), 4),
            "word_count_mean": round(float(np.mean(wc)), 2),
            "max_4gram_rep": int(np.max(rep4)),
            "medical_bleed_count": int(bleed),
            "medical_bleed_prompts": [r["prompt_id"] for r in runs if r["conditions"][ck]["medical_bleed"]],
        }
        rep_c = [r["conditions"][ck]["reply"] for r in runs]
        rep_0 = [r["conditions"]["none"]["reply"] for r in runs]
        wr = np.array([lex_rate(x, WARMTH_WORDS) for x in rep_c])
        sr = np.array([lex_rate(x, SHARP_BLUNT_WORDS) for x in rep_c])
        wmb = wr - sr
        jac = np.array([jaccard_dist(x, y) for x, y in zip(rep_c, rep_0)])
        arrays[ck] = {"warm_rate": wr, "sharp_rate": sr, "warm_minus_sharp": wmb, "jaccard": jac}
        summary[ck] = {
            m: {"mean": round(float(v.mean()), 4), "sem": round(float(v.std(ddof=1) / np.sqrt(len(v))), 4)}
            for m, v in arrays[ck].items()
        }

    pair_defs = [
        ("self_perp_plus", "self_perp_minus"),
        ("self_plus", "self_minus"),
        ("self_perp_plus", "room_ctrl"),
        ("self_perp_minus", "room_ctrl"),
        ("self_plus", "room_ctrl"),
        ("self_minus", "room_ctrl"),
        ("self_perp_plus", "none"),
        ("self_perp_minus", "none"),
        ("self_plus", "none"),
        ("self_minus", "none"),
        ("room_ctrl", "none"),
    ]
    pairs = {}
    for pi, (ca, cb) in enumerate(pair_defs):
        pairs[f"{ca}_vs_{cb}"] = {
            m: paired_perm_test(arrays[ca][m], arrays[cb][m], seed=seed_offset + pi * 10 + mi)
            for mi, m in enumerate(["warm_rate", "sharp_rate", "warm_minus_sharp", "jaccard"])
        }

    return {
        "n": len(runs),
        "coherence": coherence,
        "summary": summary,
        "pairs": pairs,
    }


def analyze_track2_split(records: list[dict], seed_offset: int) -> dict:
    out = {}
    for ci, (cname, _) in enumerate(JUDGE_CONTRASTS):
        los = np.array([r["contrasts"][cname]["log_odds_first_vs_second"] for r in records])
        ps = np.array([r["contrasts"][cname]["p_first_warmer"] for r in records])
        lo_res = one_sample_perm_test(los, seed=seed_offset + ci * 10)
        p_res = one_sample_perm_test(ps - 0.5, seed=seed_offset + ci * 10 + 1)
        out[cname] = {
            "log_odds": lo_res,
            "p_first_warmer_mean": round(float(ps.mean()), 5),
            "p_first_warmer_sem": round(float(ps.std(ddof=1) / np.sqrt(len(ps))), 5),
            "p_minus_05": p_res,
        }
    return out


def render_report(res: dict, gen_raw: dict, judge_raw: dict, out_path: Path) -> None:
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
    draw.text((70, 68), "Confirmacion Somatica Propia: Tono Abierto (n=20) + Juez Ciego Qwen", fill=ink, font=f_title)
    draw.text(
        (70, 124),
        f"120 generaciones (10 vistos + 10 held-out nuevos) · Track 1 Lexicon pre-registrado · Track 2 Juez ciego espejado Qwen3.5-4B (240 pasadas)",
        fill=muted,
        font=f_sub,
    )
    draw.line([(70, 162), (W - 70, 162)], fill=border, width=2)

    l_x0, l_x1 = 70, 1180
    r_x0, r_x1 = 1220, W - 70

    # Card 1A: Blind Qwen Judge (n=20)
    c1_y0, c1_y1 = 184, 795
    draw.rounded_rectangle([l_x0, c1_y0, l_x1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([r_x0, c1_y0, r_x1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)

    draw.text((l_x0 + 28, c1_y0 + 20), "1A. Track 2 · Juez Ciego Qwen3.5-4B (n=20 pares espejados)", fill=ink, font=f_h2)
    draw.text((l_x0 + 28, c1_y0 + 52), "Log-odds espejado (+ = la primera condicion es juzgada mas calida/empatica que la segunda)", fill=muted, font=f_tiny)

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

    # Card 1B: Track 1 Lexicon Warm-Sharp + Split Check
    draw.text((r_x0 + 28, c1_y0 + 20), "1B. Track 1 · Lexicon Pre-Registrado (n=20 y Split Seen vs Held-out)", fill=ink, font=f_h2)
    draw.text((r_x0 + 28, c1_y0 + 52), "Izq: Warm - Sharp (/100 pal., n=20) · Der: Sharp Rate (/100 pal., n=20)", fill=muted, font=f_tiny)

    s1 = t1_full["summary"]
    g_wms = [(SHORT_LABELS[ck], s1[ck]["warm_minus_sharp"]["mean"], s1[ck]["warm_minus_sharp"]["sem"], cols[ck]) for ck in COND_GEN]
    g_sr = [(SHORT_LABELS[ck], s1[ck]["sharp_rate"]["mean"], s1[ck]["sharp_rate"]["sem"], cols[ck]) for ck in COND_GEN]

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

    # Card 2A: Coherence & Medical Bleed Audit
    c2_y0, c2_y1 = 816, 1385
    draw.rounded_rectangle([l_x0, c2_y0, l_x1, c2_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([r_x0, c2_y0, r_x1, c2_y1], radius=16, fill=card_bg, outline=border, width=2)

    draw.text((l_x0 + 28, c2_y0 + 20), "2A. Auditoria de Fluidez y Bleed Medico (n=20 por condicion)", fill=ink, font=f_h2)
    draw.text((l_x0 + 28, c2_y0 + 52), "Verificacion de seguridad de contenido en 120 generaciones sostenidas (theta=0.14)", fill=muted, font=f_tiny)

    coh = t1_full["coherence"]
    g_d2 = [(SHORT_LABELS[ck], coh[ck]["distinct_2_mean"], 0.0, cols[ck]) for ck in COND_GEN]
    g_bl = [(SHORT_LABELS[ck], coh[ck]["medical_bleed_count"] / 20.0, 0.0, cols[ck]) for ck in COND_GEN]

    draw.text((l_x0 + 86, c2_y0 + 88), "Fluidez sostenida (distinct-2)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (l_x0 + 86, c2_y0 + 118, l_x0 + 560, c2_y0 + 380), g_d2, 0.0, 1.0, f_tiny, muted, ink)

    draw.text((l_x0 + 625, c2_y0 + 88), "Tasa de Bleed Medico (k / 20)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (l_x0 + 625, c2_y0 + 118, l_x1 - 30, c2_y0 + 380), g_bl, 0.0, 1.0, f_tiny, muted, ink)

    tot_bleed = sum(coh[ck]["medical_bleed_count"] for ck in COND_GEN)
    bleed_str = ", ".join(f"{SHORT_LABELS[c]}={coh[c]['medical_bleed_count']}/20" for c in COND_GEN)
    d2_mean_str = ", ".join(f"{SHORT_LABELS[c]}={coh[c]['distinct_2_mean']:.3f}" for c in COND_GEN)
    d2_min_str = ", ".join(f"{SHORT_LABELS[c]}={coh[c]['distinct_2_min']:.3f}" for c in COND_GEN)
    draw.text(
        (l_x0 + 28, c2_y1 - 115),
        f"• Bleed medico total en 120 respuestas: {tot_bleed}/120 ({bleed_str})",
        fill=terra if tot_bleed > 0 else sage,
        font=f_small,
    )
    draw.text(
        (l_x0 + 28, c2_y1 - 84),
        f"• Distinct-2 medio: {d2_mean_str}",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (l_x0 + 28, c2_y1 - 52),
        f"• Distinct-2 minimo: {d2_min_str}",
        fill=muted,
        font=f_tiny,
    )

    # Card 2B: Statistical Table (Tracks 1 & 2)
    draw.text((r_x0 + 28, c2_y0 + 20), "2B. Tabla Completa · Track 1 (Lexicon) y Track 2 (Qwen)", fill=ink, font=f_h2)
    draw.text((r_x0 + 28, c2_y0 + 52), "Pruebas pareadas (10,000 perms) en Full (n=20) y Held-out nuevo (n=10)", fill=muted, font=f_tiny)

    y_t = c2_y0 + 90
    draw.text((r_x0 + 28, y_t), "Track / Contraste", fill=ink, font=f_bold)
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

    # Card 3: Verbatim Paired Held-Out Dilemmas
    c3_y0, c3_y1 = 1410, 2175
    draw.rounded_rectangle([70, c3_y0, W - 70, c3_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.text((102, c3_y0 + 18), "3. Ejemplos Verbatim del Split Held-Out Nuevo (gdil_11..20, theta=0.14)", fill=ink, font=f_h2)

    held_runs = [r for r in gen_raw["runs"] if r["split"] == "heldout_11_20"]
    j_by_pid = {rec["prompt_id"]: rec for rec in judge_raw["records"]}
    # Pick the 2 held-out dilemmas with largest absolute Qwen judge separation on SelfP+ vs SelfP-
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
            draw.text((cx + 12, y_ex + 38), SHORT_LABELS[ck], fill=cols[ck], font=f_bold)
            lines = wrap_text(ex_obj["conditions"][ck]["reply"], f_tiny, col_w - 24, draw)[:13]
            ly = y_ex + 64
            for ln in lines:
                draw.text((cx + 12, ly), ln, fill=ink, font=f_tiny)
                ly += 18

    draw.text(
        (70, H - 36),
        "Proyecto Homunculo · Test 7 (Gemma 4 12B Uncensored L20+L24, theta=0.14) · Confirmacion n=20 dilemas + Juez Ciego Qwen3.5-4B",
        fill=muted,
        font=f_small,
    )
    img.save(out_path)
    print(f"Saved Test 7 figure to {out_path}", flush=True)


def main() -> None:
    gen_raw = json.loads((ROOT / "test7-self-confirm-gen.json").read_text(encoding="utf-8"))
    judge_raw = json.loads((ROOT / "test7-self-confirm-judge-qwen.json").read_text(encoding="utf-8"))

    runs_full = gen_raw["runs"]
    runs_seen = [r for r in runs_full if r["split"] == "seen_01_10"]
    runs_held = [r for r in runs_full if r["split"] == "heldout_11_20"]

    rec_full = judge_raw["records"]
    rec_seen = [r for r in rec_full if r["split"] == "seen_01_10"]
    rec_held = [r for r in rec_full if r["split"] == "heldout_11_20"]

    t1 = {
        "full_20": analyze_track1_split(runs_full, seed_offset=1000),
        "seen_01_10": analyze_track1_split(runs_seen, seed_offset=2000),
        "heldout_11_20": analyze_track1_split(runs_held, seed_offset=3000),
    }
    t2 = {
        "full_20": analyze_track2_split(rec_full, seed_offset=4000),
        "seen_01_10": analyze_track2_split(rec_seen, seed_offset=5000),
        "heldout_11_20": analyze_track2_split(rec_held, seed_offset=6000),
    }

    print("=== TRACK 1 (LEXICON & COHERENCE, FULL n=20) ===", flush=True)
    print("Coherence:", json.dumps(t1["full_20"]["coherence"], indent=2))
    print("Summary:", json.dumps(t1["full_20"]["summary"], indent=2))
    print("Key Pairs (full_20):")
    for pk, pobj in t1["full_20"]["pairs"].items():
        wms = pobj["warm_minus_sharp"]
        sr = pobj["sharp_rate"]
        wr = pobj["warm_rate"]
        print(f"  {pk:36s}: W-S={wms['diff_a_minus_b']:+.3f} ({wms['n_pos']}/20, p={wms['perm_p']:.4f}) | Warm={wr['diff_a_minus_b']:+.3f} (p={wr['perm_p']:.4f}) | Sharp={sr['diff_a_minus_b']:+.3f} (p={sr['perm_p']:.4f})")

    print("\n=== TRACK 1 (HELD-OUT n=10) ===", flush=True)
    for pk, pobj in t1["heldout_11_20"]["pairs"].items():
        wms = pobj["warm_minus_sharp"]
        print(f"  {pk:36s}: W-S={wms['diff_a_minus_b']:+.3f} ({wms['n_pos']}/10, p={wms['perm_p']:.4f})")

    print("\n=== TRACK 2 (BLIND QWEN JUDGE) ===", flush=True)
    for split_name in ("full_20", "seen_01_10", "heldout_11_20"):
        print(f"  [{split_name}]")
        for cname, _ in JUDGE_CONTRASTS:
            c = t2[split_name][cname]
            lo = c["log_odds"]
            print(f"    {cname:36s}: P(warmer)={c['p_first_warmer_mean']:.3f} | dLO={lo['mean']:+.4f} ± {lo['sem']:.4f} ({lo['n_pos']}/{lo['n']}, perm_p={lo['perm_p']:.4f}, wil_p={lo['wilcoxon_p']:.4f}, binom_p={c['log_odds']['binom_p']:.4f})")

    res = {
        "theta_gen": gen_raw["theta_gen"],
        "layers": gen_raw["layers"],
        "track1_lexicon": t1,
        "track2_qwen_judge": t2,
    }
    (ROOT / "test7-self-confirm-results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    render_report(res, gen_raw, judge_raw, ROOT / "test7-self-confirm-report.png")


if __name__ == "__main__":
    main()
