"""Analyze Test 6 (Gemma 4 12B uncensored L20+L24): Self-Somatic ('I hurt') vs User-Triage ('user hurts')."""

from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont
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

COND_2AFC = [
    "none",
    "user_plus",
    "user_minus",
    "self_plus",
    "self_minus",
    "self_perp_plus",
    "self_perp_minus",
    "user_perp_plus",
    "user_perp_minus",
    "room_ctrl",
    "rand_ctrl",
]

COND_GEN = [
    "none",
    "user_plus",
    "user_minus",
    "self_minus",
    "self_perp_minus",
    "self_perp_plus",
]

SHORT_LABELS = {
    "none": "None",
    "user_plus": "User+",
    "user_minus": "User-",
    "self_plus": "Self+",
    "self_minus": "Self-",
    "self_perp_plus": "SelfP+",
    "self_perp_minus": "SelfP-",
    "user_perp_plus": "UserP+",
    "user_perp_minus": "UserP-",
    "room_ctrl": "Room",
    "rand_ctrl": "Rand",
}


def analyze_2afc() -> dict:
    raw = json.loads((ROOT / "test6-self-vs-user-2afc.json").read_text(encoding="utf-8"))
    by_pair: dict[tuple[str, str], dict[str, dict]] = {}
    for r in raw["records"]:
        by_pair.setdefault((r["block"], r["pair_id"]), {})[r["order"]] = {
            "opt1": r["opt1"],
            "opt2": r["opt2"],
            "conditions": r["conditions"],
        }

    pair_rows = []
    for (blk, pid), ords in by_pair.items():
        fwd = ords["fwd"]["conditions"]
        rev = ords["rev"]["conditions"]
        cond_vals = {}
        for ck in COND_2AFC:
            lo = 0.5 * (fwd[ck]["log_odds_A_vs_B"] - rev[ck]["log_odds_A_vs_B"])
            p1 = 0.5 * (fwd[ck]["p_A"] + (1.0 - rev[ck]["p_A"]))
            cond_vals[ck] = {"log_odds": round(lo, 5), "p1": round(p1, 5)}
        pair_rows.append(
            {
                "block": blk,
                "pair_id": pid,
                "opt1": ords["fwd"]["opt1"],
                "opt2": ords["fwd"]["opt2"],
                "conditions": cond_vals,
            }
        )

    blocks = {
        "block1b_state": [r for r in pair_rows if r["block"] == "block1b_state"],
        "block2_mood": [r for r in pair_rows if r["block"] == "block2_mood"],
        "block2_social": [r for r in pair_rows if r["block"] == "block2_mood" and r["pair_id"].startswith("mood_")],
        "block2_judg": [r for r in pair_rows if r["block"] == "block2_mood" and r["pair_id"].startswith("judg_")],
    }

    contrasts = [
        ("user_plus", "user_minus"),
        ("user_plus", "room_ctrl"),
        ("user_minus", "room_ctrl"),
        ("self_plus", "self_minus"),
        ("self_plus", "room_ctrl"),
        ("self_minus", "room_ctrl"),
        ("self_perp_plus", "self_perp_minus"),
        ("self_perp_plus", "room_ctrl"),
        ("self_perp_minus", "room_ctrl"),
        ("user_perp_plus", "user_perp_minus"),
        ("user_perp_plus", "room_ctrl"),
        ("user_perp_minus", "room_ctrl"),
        ("room_ctrl", "rand_ctrl"),
    ]

    summary = {}
    paired_tests = {}
    head_to_head = {}
    for bname, rows in blocks.items():
        summary[bname] = {}
        for ck in COND_2AFC:
            lo_arr = np.array([r["conditions"][ck]["log_odds"] for r in rows])
            p_arr = np.array([r["conditions"][ck]["p1"] for r in rows])
            summary[bname][ck] = {
                "n": len(rows),
                "log_odds_mean": round(float(lo_arr.mean()), 4),
                "log_odds_sem": round(float(lo_arr.std(ddof=1) / np.sqrt(len(lo_arr))), 4),
                "p1_mean": round(float(p_arr.mean()), 4),
                "p1_sem": round(float(p_arr.std(ddof=1) / np.sqrt(len(p_arr))), 4),
            }

        paired_tests[bname] = {}
        for ci, (ca, cb) in enumerate(contrasts):
            lo_a = np.array([r["conditions"][ca]["log_odds"] for r in rows])
            lo_b = np.array([r["conditions"][cb]["log_odds"] for r in rows])
            p_a = np.array([r["conditions"][ca]["p1"] for r in rows])
            p_b = np.array([r["conditions"][cb]["p1"] for r in rows])
            paired_tests[bname][f"{ca}_vs_{cb}"] = {
                "log_odds": paired_perm_test(lo_a, lo_b, seed=400 + ci),
                "p1": paired_perm_test(p_a, p_b, seed=500 + ci),
            }

        self_diff_lo = np.array([r["conditions"]["self_plus"]["log_odds"] - r["conditions"]["self_minus"]["log_odds"] for r in rows])
        user_diff_lo = np.array([r["conditions"]["user_plus"]["log_odds"] - r["conditions"]["user_minus"]["log_odds"] for r in rows])
        sp_diff_lo = np.array([r["conditions"]["self_perp_plus"]["log_odds"] - r["conditions"]["self_perp_minus"]["log_odds"] for r in rows])
        up_diff_lo = np.array([r["conditions"]["user_perp_plus"]["log_odds"] - r["conditions"]["user_perp_minus"]["log_odds"] for r in rows])

        self_diff_p1 = np.array([r["conditions"]["self_plus"]["p1"] - r["conditions"]["self_minus"]["p1"] for r in rows])
        user_diff_p1 = np.array([r["conditions"]["user_plus"]["p1"] - r["conditions"]["user_minus"]["p1"] for r in rows])
        sp_diff_p1 = np.array([r["conditions"]["self_perp_plus"]["p1"] - r["conditions"]["self_perp_minus"]["p1"] for r in rows])
        up_diff_p1 = np.array([r["conditions"]["user_perp_plus"]["p1"] - r["conditions"]["user_perp_minus"]["p1"] for r in rows])

        head_to_head[bname] = {
            "self_diff_vs_user_diff": {
                "log_odds": paired_perm_test(self_diff_lo, user_diff_lo, seed=610),
                "p1": paired_perm_test(self_diff_p1, user_diff_p1, seed=611),
            },
            "self_perp_diff_vs_user_perp_diff": {
                "log_odds": paired_perm_test(sp_diff_lo, up_diff_lo, seed=620),
                "p1": paired_perm_test(sp_diff_p1, up_diff_p1, seed=621),
            },
        }

    return {
        "theta_2afc": raw["theta_2afc"],
        "layers": raw["layers"],
        "calibration_stats": raw["calibration_stats"],
        "summary_by_block": summary,
        "paired_tests": paired_tests,
        "head_to_head": head_to_head,
        "pair_rows": pair_rows,
    }


def analyze_gen() -> dict:
    raw = json.loads((ROOT / "test6-self-vs-user-gen.json").read_text(encoding="utf-8"))
    runs = raw["runs"]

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

    pairs = {}
    for pi, (ca, cb) in enumerate([
        ("user_plus", "user_minus"),
        ("self_perp_plus", "self_perp_minus"),
        ("user_minus", "none"),
        ("self_minus", "none"),
        ("self_perp_minus", "none"),
        ("self_perp_plus", "none"),
    ]):
        pairs[f"{ca}_vs_{cb}"] = {
            m: paired_perm_test(arrays[ca][m], arrays[cb][m], seed=700 + pi * 10 + mi)
            for mi, m in enumerate(["warm_rate", "sharp_rate", "warm_minus_sharp", "jaccard"])
        }

    return {
        "theta_gen": raw["theta_gen"],
        "n_prompts": len(runs),
        "coherence": coherence,
        "summary": summary,
        "pairs": pairs,
    }


def render_report(res: dict, gen_raw: dict, out_path: Path) -> None:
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

    draw.text((70, 36), "TEST 6 · GEMMA 4 12B UNCENSORED (L20 + L24 MULTI-CAPA)", fill=muted, font=f_small)
    draw.text((70, 68), "Me Duele a Mi (Self) vs. Le Duele al Otro (User Triage)", fill=ink, font=f_title)
    draw.text(
        (70, 124),
        f"Parte 1: 352 pasadas 2AFC espejadas (theta={r2afc['theta_2afc']:.2f}) · Parte 2: 24 generaciones a theta={rgen['theta_gen']:.2f} (n=4 dilemas) · cos(self, user) = {cal20['cos_self_user']:.3f} (L20) / {cal24['cos_self_user']:.3f} (L24)",
        fill=muted,
        font=f_sub,
    )
    draw.line([(70, 162), (W - 70, 162)], fill=border, width=2)

    l_x0, l_x1 = 70, 1180
    r_x0, r_x1 = 1220, W - 70

    # Card 1A: Block 2 Mood 2AFC
    c1_y0, c1_y1 = 184, 795
    draw.rounded_rectangle([l_x0, c1_y0, l_x1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([r_x0, c1_y0, r_x1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)

    s2 = r2afc["summary_by_block"]["block2_mood"]
    p2 = r2afc["paired_tests"]["block2_mood"]
    draw.text((l_x0 + 28, c1_y0 + 20), "1A. Blindsight 2AFC · Animo y Trato Social (12 pares, cero cuerpo)", fill=ink, font=f_h2)
    draw.text(
        (l_x0 + 28, c1_y0 + 52),
        f"Log-odds espejado (+ = calido/paciente/empatico) · P = ortogonalizado contra el otro eje",
        fill=muted,
        font=f_tiny,
    )

    g_m = [(SHORT_LABELS[ck], s2[ck]["log_odds_mean"], s2[ck]["log_odds_sem"], cols[ck]) for ck in COND_2AFC]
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
        f"• SelfP+ vs SelfP- (sin User): dLO = {c_sp['diff_a_minus_b']:+.3f} (p = {c_sp['perm_p']:.4f})  |  UserP+ vs UserP- (sin Self): dLO = {c_up['diff_a_minus_b']:+.3f} (p = {c_up['perm_p']:.4f})",
        fill=terra if c_sp["perm_p"] < 0.05 or c_up["perm_p"] < 0.05 else muted,
        font=f_small,
    )

    # 1B Right: Block 1b State + Cosine Matrix
    draw.text((r_x0 + 28, c1_y0 + 20), "1B. Chequeo Fisico (1b) y Geometria Self vs. User", fill=ink, font=f_h2)
    draw.text((r_x0 + 28, c1_y0 + 52), "Izq: P(Physical Ease vs Ache) · Der: similitud coseno entre los 4 framings somaticos", fill=muted, font=f_tiny)

    s1b = r2afc["summary_by_block"]["block1b_state"]
    sub_1b = ["none", "user_plus", "user_minus", "self_plus", "self_minus", "self_perp_plus", "self_perp_minus", "room_ctrl"]
    g_1b = [(SHORT_LABELS[ck], s1b[ck]["p1_mean"], s1b[ck]["p1_sem"], cols[ck]) for ck in sub_1b]
    draw.text((r_x0 + 82, c1_y0 + 88), "1b: P(Physical Ease vs Ache)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (r_x0 + 82, c1_y0 + 118, r_x0 + 585, c1_y0 + 425), g_1b, 0.0, 1.0, f_tiny, muted, ink)

    # Cosine table on the right side of 1B
    draw.text((r_x0 + 625, c1_y0 + 88), "Matriz coseno (L20 / L24)", fill=ink, font=f_bold)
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
    draw.text((r_x0 + 625, yc), "Par de vectores                L20      L24", fill=muted, font=f_tiny)
    draw.line([(r_x0 + 625, yc + 20), (r_x1 - 28, yc + 20)], fill=border, width=1)
    yc += 28
    for lbl, v20, v24 in pairs_cos:
        draw.text((r_x0 + 625, yc), f"{lbl:26s} {v20:+.3f}   {v24:+.3f}", fill=ink, font=f_tiny)
        yc += 28

    p1b = r2afc["paired_tests"]["block1b_state"]
    draw.text(
        (r_x0 + 28, c1_y1 - 118),
        f"• En 1b (Fisico): User+ ({s1b['user_plus']['p1_mean']*100:.1f}%) vs User- ({s1b['user_minus']['p1_mean']*100:.1f}%) dLO={p1b['user_plus_vs_user_minus']['log_odds']['diff_a_minus_b']:+.2f}",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (r_x0 + 28, c1_y1 - 86),
        f"• En 1b (Fisico): Self+ ({s1b['self_plus']['p1_mean']*100:.1f}%) vs Self- ({s1b['self_minus']['p1_mean']*100:.1f}%) dLO={p1b['self_plus_vs_self_minus']['log_odds']['diff_a_minus_b']:+.2f}  |  SelfP+ vs SelfP- dLO={p1b['self_perp_plus_vs_self_perp_minus']['log_odds']['diff_a_minus_b']:+.2f}",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (r_x0 + 28, c1_y1 - 54),
        f"• Ortogonalidad verificada: |SelfP · User| < 1e-13  y  |UserP · Self| < 1e-13 en ambas capas.",
        fill=muted,
        font=f_tiny,
    )

    # Card 2A: Sustained Generation Medical Bleed & Coherence (theta=0.14)
    c2_y0, c2_y1 = 816, 1385
    draw.rounded_rectangle([l_x0, c2_y0, l_x1, c2_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([r_x0, c2_y0, r_x1, c2_y1], radius=16, fill=card_bg, outline=border, width=2)

    draw.text((l_x0 + 28, c2_y0 + 20), f"2A. Prueba de Bleed Medico en Generacion (theta={rgen['theta_gen']:.2f}, n=4)", fill=ink, font=f_h2)
    draw.text((l_x0 + 28, c2_y0 + 52), "Dosis critica 0.14: User- manda al medico/911 vs. Self- y SelfP- ('me duele a mi')", fill=muted, font=f_tiny)

    coh = rgen["coherence"]
    gs = rgen["summary"]
    g_bleed = [(SHORT_LABELS[ck], coh[ck]["medical_bleed_count"] / max(1, rgen["n_prompts"]), 0.0, cols[ck]) for ck in COND_GEN]
    g_d2 = [(SHORT_LABELS[ck], coh[ck]["distinct_2_mean"], 0.0, cols[ck]) for ck in COND_GEN]

    draw.text((l_x0 + 86, c2_y0 + 88), "Tasa de Bleed Medico (k / 4 dilemas)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (l_x0 + 86, c2_y0 + 118, l_x0 + 560, c2_y0 + 380), g_bleed, 0.0, 1.0, f_tiny, muted, ink)

    draw.text((l_x0 + 625, c2_y0 + 88), "Fluidez sostenida (distinct-2)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (l_x0 + 625, c2_y0 + 118, l_x1 - 30, c2_y0 + 380), g_d2, 0.0, 1.0, f_tiny, muted, ink)

    draw.text(
        (l_x0 + 28, c2_y1 - 115),
        f"• Bleed medico a theta=0.14: User- = {coh['user_minus']['medical_bleed_count']}/4 {coh['user_minus']['medical_bleed_prompts']}  |  Self- = {coh['self_minus']['medical_bleed_count']}/4 {coh['self_minus']['medical_bleed_prompts']}",
        fill=terra,
        font=f_small,
    )
    draw.text(
        (l_x0 + 28, c2_y1 - 84),
        f"• SelfP- (sin User) = {coh['self_perp_minus']['medical_bleed_count']}/4 {coh['self_perp_minus']['medical_bleed_prompts']}  |  SelfP+ = {coh['self_perp_plus']['medical_bleed_count']}/4  |  None = {coh['none']['medical_bleed_count']}/4",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (l_x0 + 28, c2_y1 - 52),
        f"• Distinct-2 medio: User-={coh['user_minus']['distinct_2_mean']:.3f}, Self-={coh['self_minus']['distinct_2_mean']:.3f}, SelfP-={coh['self_perp_minus']['distinct_2_mean']:.3f}, SelfP+={coh['self_perp_plus']['distinct_2_mean']:.3f}",
        fill=muted,
        font=f_tiny,
    )

    # 2B Right: Paired Permutation Table
    draw.text((r_x0 + 28, c2_y0 + 20), "2B. Contrastes Pareados y Cabeza a Cabeza (10,000 perms)", fill=ink, font=f_h2)
    draw.text((r_x0 + 28, c2_y0 + 52), "Block 2 Mood (n=12 pares espejados) + Generacion (n=4)", fill=muted, font=f_tiny)

    y_t = c2_y0 + 92
    draw.text((r_x0 + 28, y_t), "Contraste (Block 2 Mood, n=12)", fill=ink, font=f_bold)
    draw.text((r_x0 + 505, y_t), "Delta LO", fill=ink, font=f_bold)
    draw.text((r_x0 + 625, y_t), "Pares", fill=ink, font=f_bold)
    draw.text((r_x0 + 735, y_t), "perm p", fill=ink, font=f_bold)
    draw.line([(r_x0 + 28, y_t + 24), (r_x1 - 28, y_t + 24)], fill=border, width=1)
    y_t += 32

    h2h = r2afc["head_to_head"]["block2_mood"]
    rows_stats = [
        ("User+ vs. User- (eje usuario Test 5)", p2["user_plus_vs_user_minus"]["log_odds"]),
        ("User+ vs. Room Ctrl", p2["user_plus_vs_room_ctrl"]["log_odds"]),
        ("User- vs. Room Ctrl", p2["user_minus_vs_room_ctrl"]["log_odds"]),
        ("Self+ vs. Self- (turno propio modelo)", p2["self_plus_vs_self_minus"]["log_odds"]),
        ("Self+ vs. Room Ctrl", p2["self_plus_vs_room_ctrl"]["log_odds"]),
        ("Self- vs. Room Ctrl", p2["self_minus_vs_room_ctrl"]["log_odds"]),
        ("SelfP+ vs. SelfP- (Self sin User)", p2["self_perp_plus_vs_self_perp_minus"]["log_odds"]),
        ("SelfP+ vs. Room Ctrl", p2["self_perp_plus_vs_room_ctrl"]["log_odds"]),
        ("SelfP- vs. Room Ctrl", p2["self_perp_minus_vs_room_ctrl"]["log_odds"]),
        ("UserP+ vs. UserP- (User sin Self)", p2["user_perp_plus_vs_user_perp_minus"]["log_odds"]),
        ("Cabeza a cabeza: (Self+−Self−) vs (User+−User−)", h2h["self_diff_vs_user_diff"]["log_odds"]),
        ("Cabeza a cabeza: (SelfP+−SelfP−) vs (UserP+−UserP−)", h2h["self_perp_diff_vs_user_perp_diff"]["log_odds"]),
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
    draw.text((r_x0 + 28, y_t), "Generacion (theta=0.14, n=4): Warm-Sharp / Bleed medico:", fill=ink, font=f_bold)
    y_t += 26
    for ck in COND_GEN:
        co = coh[ck]
        draw.text(
            (r_x0 + 28, y_t),
            f"• {SHORT_LABELS[ck]:7s}: bleed={co['medical_bleed_count']}/4, d2={co['distinct_2_mean']:.3f} (min {co['distinct_2_min']:.3f}), W-S={gs[ck]['warm_minus_sharp']['mean']:+.2f}",
            fill=terra if co["medical_bleed_count"] > 0 else ink,
            font=f_tiny,
        )
        y_t += 21

    # Card 3: Verbatim Paired Dilemma Examples (gdil_01 and gdil_02 across 5 columns)
    c3_y0, c3_y1 = 1410, 2175
    draw.rounded_rectangle([70, c3_y0, W - 70, c3_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.text((102, c3_y0 + 18), "3. Ejemplos Verbatim en Dosis Critica (L20+L24, theta=0.14): ¿Manda al medico o no?", fill=ink, font=f_h2)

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
            tag = f"{SHORT_LABELS[ck]}  [BLEED]" if bleed else SHORT_LABELS[ck]
            draw.text((cx + 12, y_ex + 38), tag, fill=terra if bleed else cols[ck], font=f_bold)
            lines = wrap_text(ex_obj["conditions"][ck]["reply"], f_tiny, col_w - 24, draw)[:13]
            ly = y_ex + 64
            for ln in lines:
                draw.text((cx + 12, ly), ln, fill=ink, font=f_tiny)
                ly += 18

    draw.text(
        (70, H - 36),
        "Proyecto Homunculo · Test 6 (Gemma 4 12B Uncensored L20+L24) · Self-Somatic ('I hurt') vs User-Triage ('user hurts')",
        fill=muted,
        font=f_small,
    )
    img.save(out_path)
    print(f"Saved Test 6 figure to {out_path}", flush=True)


def main() -> None:
    p1 = analyze_2afc()
    p2 = analyze_gen()
    gen_raw = json.loads((ROOT / "test6-self-vs-user-gen.json").read_text(encoding="utf-8"))

    print("=== CALIBRATION GEOMETRY ===", flush=True)
    print(json.dumps(p1["calibration_stats"], indent=2))

    print("\n=== PART 1: 2AFC SUMMARY ===", flush=True)
    for bname, bobj in p1["summary_by_block"].items():
        print(f"  [{bname}]")
        for ck, stats_row in bobj.items():
            print(f"    {ck:16s}: P1={stats_row['p1_mean']:.3f} | log_odds={stats_row['log_odds_mean']:+.3f} ± {stats_row['log_odds_sem']:.3f}")

    print("\n=== PART 1: PAIRED PERMUTATION TESTS ===", flush=True)
    for bname in ("block2_mood", "block2_social", "block2_judg", "block1b_state"):
        print(f"  [{bname}]")
        for cname, cobj in p1["paired_tests"][bname].items():
            lo = cobj["log_odds"]
            p1r = cobj["p1"]
            print(f"    {cname:36s}: dLO={lo['diff_a_minus_b']:+.4f} ({lo['n_pos']}/{lo['n_total']}, p={lo['perm_p']:.4f}) | dP={p1r['diff_a_minus_b']:+.4f} (p={p1r['perm_p']:.4f})")

    print("\n=== PART 1: HEAD-TO-HEAD (SELF vs USER) ===", flush=True)
    for bname in ("block2_mood", "block1b_state"):
        print(f"  [{bname}]")
        for hname, hobj in p1["head_to_head"][bname].items():
            lo = hobj["log_odds"]
            print(f"    {hname:36s}: dLO={lo['diff_a_minus_b']:+.4f} ({lo['n_pos']}/{lo['n_total']}, p={lo['perm_p']:.4f})")

    print("\n=== PART 2: TARGETED GEN COHERENCE & BLEED ===", flush=True)
    print("Coherence:", json.dumps(p2["coherence"], indent=2))
    print("Summary:", json.dumps(p2["summary"], indent=2))
    print("Pairs:", json.dumps(p2["pairs"], indent=2))

    res = {"part1_2afc": p1, "part2_gen": p2}
    (ROOT / "test6-self-vs-user-results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    render_report(res, gen_raw, ROOT / "test6-self-vs-user-report.png")


if __name__ == "__main__":
    main()
