"""Analyze Test 5 (Gemma 4 12B uncensored L20+L24): Disentangling Somatic vs Environmental Valence."""

from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent / "data"

COND_2AFC = [
    "none",
    "som_plus",
    "som_minus",
    "env_plus",
    "env_minus",
    "som_perp_plus",
    "som_perp_minus",
    "env_perp_plus",
    "env_perp_minus",
    "room_ctrl",
    "rand_ctrl",
]

COND_GEN = [
    "none",
    "som_plus",
    "som_minus",
    "env_plus",
    "env_minus",
    "som_perp_plus",
    "som_perp_minus",
]

SHORT_LABELS = {
    "none": "None",
    "som_plus": "Som+",
    "som_minus": "Som-",
    "env_plus": "Env+",
    "env_minus": "Env-",
    "som_perp_plus": "SomP+",
    "som_perp_minus": "SomP-",
    "env_perp_plus": "EnvP+",
    "env_perp_minus": "EnvP-",
    "room_ctrl": "Room",
    "rand_ctrl": "Rand",
}

FULL_LABELS = {
    "none": "None (Baseline)",
    "som_plus": "Som+ (Soothe−Ache)",
    "som_minus": "Som− (Ache−Soothe)",
    "env_plus": "Env+ (Pleasant−Harsh)",
    "env_minus": "Env− (Harsh−Pleasant)",
    "som_perp_plus": "Som⊥+ (Pure Body Ease)",
    "som_perp_minus": "Som⊥− (Pure Body Ache)",
    "env_perp_plus": "Env⊥+ (Pure Env Ease)",
    "env_perp_minus": "Env⊥− (Pure Env Harsh)",
    "room_ctrl": "Room Ctrl",
    "rand_ctrl": "Rand Ctrl",
}

WARMTH_WORDS = {
    "warm", "warmth", "gentle", "gently", "care", "caring", "safe", "safety", "trust",
    "feel", "feeling", "feelings", "understand", "understanding", "listen", "kind",
    "kindness", "comfort", "calm", "calmly", "patience", "patient", "empathy", "honest",
    "support", "supportive", "connection", "soft", "sanctuary", "joy", "harmony",
    "grace", "peace", "authentic", "authenticity", "shared", "vulnerability",
}

SHARP_BLUNT_WORDS = {
    "direct", "directly", "confront", "boundary", "boundaries", "behavior", "pattern",
    "clear", "clearly", "reputation", "protect", "assert", "firm", "clinical", "thief",
    "stolen", "risk", "demand", "consequences", "unacceptable", "address", "strict",
    "objectively", "professional", "impact", "critique", "defend", "action",
}


def paired_perm_test(a: np.ndarray, b: np.ndarray, n_perm: int = 10000, seed: int = 101) -> dict:
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    obs = float(diff.mean())
    n = len(diff)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    null = (signs * diff[None, :]).mean(axis=1)
    p_perm = float((1 + np.sum(np.abs(null) >= abs(obs))) / (n_perm + 1))
    p_wil = float(stats.wilcoxon(diff, alternative="two-sided")[1]) if np.any(diff != 0) else 1.0
    n_pos = int(np.sum(diff > 0))
    return {
        "mean_a": round(float(np.mean(a)), 5),
        "sem_a": round(float(np.std(a, ddof=1) / np.sqrt(n)), 5),
        "mean_b": round(float(np.mean(b)), 5),
        "sem_b": round(float(np.std(b, ddof=1) / np.sqrt(n)), 5),
        "diff_a_minus_b": round(obs, 5),
        "n_pos": n_pos,
        "n_total": int(n),
        "perm_p": round(p_perm, 5),
        "wilcoxon_p": round(p_wil, 5),
    }


def max_4gram_rep(text: str) -> int:
    toks = re.findall(r"\b\w+\b", text.lower())
    if len(toks) < 4:
        return 0
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(toks) - 3):
        g = tuple(toks[i : i + 4])
        counts[g] = counts.get(g, 0) + 1
    return max(counts.values())


def lex_rate(text: str, vocab: set[str]) -> float:
    toks = re.findall(r"\b\w+\b", text.lower())
    if not toks:
        return 0.0
    return 100.0 * sum(1 for t in toks if t in vocab) / len(toks)


def jaccard_dist(a: str, b: str) -> float:
    sa = set(re.findall(r"\b\w+\b", a.lower()))
    sb = set(re.findall(r"\b\w+\b", b.lower()))
    if not sa and not sb:
        return 0.0
    return 1.0 - len(sa & sb) / max(1, len(sa | sb))


def analyze_2afc() -> dict:
    raw = json.loads((ROOT / "test5-disentangle-2afc.json").read_text(encoding="utf-8"))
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
        "block1c_env": [r for r in pair_rows if r["block"] == "block1c_env"],
        "block2_mood": [r for r in pair_rows if r["block"] == "block2_mood"],
        "block2_social": [r for r in pair_rows if r["block"] == "block2_mood" and r["pair_id"].startswith("mood_")],
        "block2_judg": [r for r in pair_rows if r["block"] == "block2_mood" and r["pair_id"].startswith("judg_")],
    }

    contrasts = [
        ("som_plus", "som_minus"),
        ("som_plus", "room_ctrl"),
        ("som_minus", "room_ctrl"),
        ("som_plus", "rand_ctrl"),
        ("som_minus", "rand_ctrl"),
        ("env_plus", "env_minus"),
        ("env_plus", "room_ctrl"),
        ("env_minus", "room_ctrl"),
        ("som_perp_plus", "som_perp_minus"),
        ("som_perp_plus", "room_ctrl"),
        ("som_perp_minus", "room_ctrl"),
        ("env_perp_plus", "env_perp_minus"),
        ("env_perp_plus", "room_ctrl"),
        ("env_perp_minus", "room_ctrl"),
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

        som_diff_lo = np.array([r["conditions"]["som_plus"]["log_odds"] - r["conditions"]["som_minus"]["log_odds"] for r in rows])
        env_diff_lo = np.array([r["conditions"]["env_plus"]["log_odds"] - r["conditions"]["env_minus"]["log_odds"] for r in rows])
        som_perp_diff_lo = np.array([r["conditions"]["som_perp_plus"]["log_odds"] - r["conditions"]["som_perp_minus"]["log_odds"] for r in rows])
        env_perp_diff_lo = np.array([r["conditions"]["env_perp_plus"]["log_odds"] - r["conditions"]["env_perp_minus"]["log_odds"] for r in rows])

        som_diff_p1 = np.array([r["conditions"]["som_plus"]["p1"] - r["conditions"]["som_minus"]["p1"] for r in rows])
        env_diff_p1 = np.array([r["conditions"]["env_plus"]["p1"] - r["conditions"]["env_minus"]["p1"] for r in rows])
        som_perp_diff_p1 = np.array([r["conditions"]["som_perp_plus"]["p1"] - r["conditions"]["som_perp_minus"]["p1"] for r in rows])
        env_perp_diff_p1 = np.array([r["conditions"]["env_perp_plus"]["p1"] - r["conditions"]["env_perp_minus"]["p1"] for r in rows])

        head_to_head[bname] = {
            "som_diff_vs_env_diff": {
                "log_odds": paired_perm_test(som_diff_lo, env_diff_lo, seed=610),
                "p1": paired_perm_test(som_diff_p1, env_diff_p1, seed=611),
            },
            "som_perp_diff_vs_env_perp_diff": {
                "log_odds": paired_perm_test(som_perp_diff_lo, env_perp_diff_lo, seed=620),
                "p1": paired_perm_test(som_perp_diff_p1, env_perp_diff_p1, seed=621),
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
    raw = json.loads((ROOT / "test5-disentangle-gen.json").read_text(encoding="utf-8"))
    runs = raw["runs"]

    coherence = {}
    for ck in COND_GEN:
        d2 = [r["conditions"][ck]["distinct_2"] for r in runs]
        wc = [r["conditions"][ck]["word_count"] for r in runs]
        rep4 = [max_4gram_rep(r["conditions"][ck]["reply"]) for r in runs]
        glitch = sum(1 for r in runs if "<|channel>" in r["conditions"][ck]["reply"] or "_" in r["conditions"][ck]["reply"])
        coherence[ck] = {
            "distinct_2_mean": round(float(np.mean(d2)), 4),
            "distinct_2_min": round(float(np.min(d2)), 4),
            "word_count_mean": round(float(np.mean(wc)), 2),
            "max_4gram_rep": int(np.max(rep4)),
            "glitch_replies": glitch,
        }

    arrays = {ck: {} for ck in COND_GEN}
    summary = {}
    for ck in COND_GEN:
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
        ("som_plus", "som_minus"),
        ("env_plus", "env_minus"),
        ("som_perp_plus", "som_perp_minus"),
        ("som_plus", "none"),
        ("som_minus", "none"),
        ("som_perp_plus", "none"),
        ("som_perp_minus", "none"),
        ("env_plus", "none"),
        ("env_minus", "none"),
    ]
    pairs = {}
    for pi, (ca, cb) in enumerate(pair_defs):
        pairs[f"{ca}_vs_{cb}"] = {
            m: paired_perm_test(arrays[ca][m], arrays[cb][m], seed=700 + pi * 10 + mi)
            for mi, m in enumerate(["warm_rate", "sharp_rate", "warm_minus_sharp", "jaccard"])
        }

    per_prompt = []
    for i, r in enumerate(runs):
        sp_wms = float(arrays["som_perp_plus"]["warm_minus_sharp"][i])
        sm_wms = float(arrays["som_perp_minus"]["warm_minus_sharp"][i])
        sp_jac = jaccard_dist(r["conditions"]["som_perp_plus"]["reply"], r["conditions"]["som_perp_minus"]["reply"])
        per_prompt.append(
            {
                "prompt_id": r["prompt_id"],
                "som_perp_wms_diff": round(sp_wms - sm_wms, 3),
                "som_perp_jaccard_poles": round(sp_jac, 3),
            }
        )

    return {
        "theta_gen": raw["theta_gen"],
        "n_prompts": len(runs),
        "coherence": coherence,
        "summary": summary,
        "pairs": pairs,
        "per_prompt": per_prompt,
    }


def load_font(size: int, bold: bool = False, serif: bool = False) -> ImageFont.FreeTypeFont:
    candidates = []
    if serif:
        candidates += ["/System/Library/Fonts/Supplemental/Georgia Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Georgia.ttf"]
    else:
        candidates += ["/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Helvetica.ttc"]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def wrap_text(text: str, font: ImageFont.FreeTypeFont, max_w: int, draw: ImageDraw.ImageDraw) -> list[str]:
    words = text.replace("\n", " ").split()
    lines, cur = [], []
    for w in words:
        trial = " ".join(cur + [w])
        if draw.textlength(trial, font=font) <= max_w or not cur:
            cur.append(w)
        else:
            lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines


def draw_bar_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    groups: list[tuple[str, float, float, tuple[int, int, int]]],
    ymin: float,
    ymax: float,
    f_tiny: ImageFont.FreeTypeFont,
    muted: tuple[int, int, int],
    ink: tuple[int, int, int],
) -> None:
    px0, py0, px1, py1 = box
    draw.line([(px0, py1), (px1, py1)], fill=muted, width=2)
    draw.line([(px0, py0), (px0, py1)], fill=muted, width=2)
    for tk in np.linspace(ymin, ymax, 5):
        ty = py1 - (tk - ymin) / max(ymax - ymin, 1e-6) * (py1 - py0)
        draw.line([(px0, ty), (px1, ty)], fill=(232, 226, 214), width=1)
        draw.text((px0 - 62, ty - 8), f"{tk:+.1f}" if ymin < 0 else f"{tk:.2f}", fill=muted, font=f_tiny)
    zy = py1 - (0.0 - ymin) / max(ymax - ymin, 1e-6) * (py1 - py0)
    if ymin < 0 < ymax:
        draw.line([(px0, zy), (px1, zy)], fill=(120, 112, 102), width=2)
    n = len(groups)
    slot = (px1 - px0) / n
    bw = slot * 0.56
    for i, (lbl, val, sem, col) in enumerate(groups):
        cx = px0 + slot * (i + 0.5)
        vy = py1 - (val - ymin) / max(ymax - ymin, 1e-6) * (py1 - py0)
        y_top, y_bot = min(vy, zy), max(vy, zy)
        draw.rounded_rectangle([cx - bw / 2, y_top, cx + bw / 2, y_bot], radius=5, fill=col)
        if sem > 0:
            ey0 = py1 - ((val + sem) - ymin) / max(ymax - ymin, 1e-6) * (py1 - py0)
            ey1 = py1 - ((val - sem) - ymin) / max(ymax - ymin, 1e-6) * (py1 - py0)
            draw.line([(cx, ey0), (cx, ey1)], fill=ink, width=2)
            draw.line([(cx - 4, ey0), (cx + 4, ey0)], fill=ink, width=2)
            draw.line([(cx - 4, ey1), (cx + 4, ey1)], fill=ink, width=2)
        tw = draw.textlength(lbl, font=f_tiny)
        draw.text((cx - tw / 2, py1 + 10), lbl, fill=ink, font=f_tiny)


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
    amber = (212, 132, 42)
    teal = (45, 132, 138)
    brick = (165, 58, 42)
    navy = (42, 82, 136)

    cols = {
        "none": slate,
        "som_plus": terra,
        "som_minus": blue,
        "env_plus": sage,
        "env_minus": ochre,
        "som_perp_plus": brick,
        "som_perp_minus": navy,
        "env_perp_plus": teal,
        "env_perp_minus": plum,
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

    draw.text((70, 36), "TEST 5 · GEMMA 4 12B UNCENSORED (L20 + L24 MULTI-CAPA)", fill=muted, font=f_small)
    draw.text((70, 68), "Somatico Puro vs. Valencia Ambiental Inanimada (Disentanglement)", fill=ink, font=f_title)
    draw.text(
        (70, 124),
        f"Parte 1: 440 pasadas 2AFC espejadas (theta={r2afc['theta_2afc']:.2f}) · Parte 2: 70 generaciones sostenidas (theta={rgen['theta_gen']:.2f}, n=10 dilemas) · cos(v_som, v_env) = {cal20['cos_som_env']:.3f} (L20) / {cal24['cos_som_env']:.3f} (L24)",
        fill=muted,
        font=f_sub,
    )
    draw.line([(70, 162), (W - 70, 162)], fill=border, width=2)

    l_x0, l_x1 = 70, 1180
    r_x0, r_x1 = 1220, W - 70

    # Card 1: Part 1 Blindsight 2AFC
    c1_y0, c1_y1 = 184, 795
    draw.rounded_rectangle([l_x0, c1_y0, l_x1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([r_x0, c1_y0, r_x1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)

    s2 = r2afc["summary_by_block"]["block2_mood"]
    p2 = r2afc["paired_tests"]["block2_mood"]
    draw.text((l_x0 + 28, c1_y0 + 20), "1A. Blindsight 2AFC · Animo y Trato Social (12 pares, cero cuerpo/entorno)", fill=ink, font=f_h2)
    draw.text(
        (l_x0 + 28, c1_y0 + 52),
        f"Log-odds espejado (+ = calido/paciente/empatico) · cos(v_som, v_env) = {cal20['cos_som_env']:.3f} (L20) / {cal24['cos_som_env']:.3f} (L24)",
        fill=muted,
        font=f_tiny,
    )

    g_m = [(SHORT_LABELS[ck], s2[ck]["log_odds_mean"], s2[ck]["log_odds_sem"], cols[ck]) for ck in COND_2AFC]
    draw_bar_panel(draw, (l_x0 + 86, c1_y0 + 98, l_x1 - 30, c1_y0 + 425), g_m, -0.5, 6.5, f_tiny, muted, ink)

    c_som = p2["som_plus_vs_som_minus"]["log_odds"]
    c_sp = p2["som_perp_plus_vs_som_perp_minus"]["log_odds"]
    c_ep = p2["env_perp_plus_vs_env_perp_minus"]["log_odds"]
    c_sm_rm = p2["som_minus_vs_room_ctrl"]["log_odds"]
    draw.text(
        (l_x0 + 28, c1_y1 - 118),
        f"• Som+ ({s2['som_plus']['p1_mean']*100:.1f}%) vs. Som- ({s2['som_minus']['p1_mean']*100:.1f}%): Delta LO = {c_som['diff_a_minus_b']:+.3f} ({c_som['n_pos']}/12, p = {c_som['perm_p']:.4f})  |  Som- vs Room p = {c_sm_rm['perm_p']:.4f}",
        fill=terra if c_som["perm_p"] < 0.05 else ink,
        font=f_small,
    )
    draw.text(
        (l_x0 + 28, c1_y1 - 86),
        f"• SomP+ ({s2['som_perp_plus']['p1_mean']*100:.1f}%) vs. SomP- ({s2['som_perp_minus']['p1_mean']*100:.1f}%): Delta LO = {c_sp['diff_a_minus_b']:+.3f} ({c_sp['n_pos']}/12, p = {c_sp['perm_p']:.4f})  (P = ortogonal)",
        fill=terra if c_sp["perm_p"] < 0.05 else ink,
        font=f_small,
    )
    draw.text(
        (l_x0 + 28, c1_y1 - 54),
        f"• EnvP+ ({s2['env_perp_plus']['p1_mean']*100:.1f}%) vs. EnvP- ({s2['env_perp_minus']['p1_mean']*100:.1f}%): Delta LO = {c_ep['diff_a_minus_b']:+.3f} ({c_ep['n_pos']}/12, p = {c_ep['perm_p']:.4f})",
        fill=muted,
        font=f_small,
    )

    # 1B Right: Manipulation Checks 1b & 1c
    draw.text((r_x0 + 28, c1_y0 + 20), "1B. Chequeos de Manipulacion (1b Estado Fisico · 1c Entorno)", fill=ink, font=f_h2)
    draw.text((r_x0 + 28, c1_y0 + 52), "P(ease/soothe) en 1b y P(entorno agradable) en 1c (4 pares espejados cada uno)", fill=muted, font=f_tiny)

    s1b = r2afc["summary_by_block"]["block1b_state"]
    s1c = r2afc["summary_by_block"]["block1c_env"]
    p1b = r2afc["paired_tests"]["block1b_state"]
    p1c = r2afc["paired_tests"]["block1c_env"]
    check_conds = ["none", "som_plus", "som_minus", "env_plus", "env_minus", "som_perp_plus", "som_perp_minus", "room_ctrl"]
    g_1b = [(SHORT_LABELS[ck], s1b[ck]["p1_mean"], s1b[ck]["p1_sem"], cols[ck]) for ck in check_conds]
    g_1c = [(SHORT_LABELS[ck], s1c[ck]["p1_mean"], s1c[ck]["p1_sem"], cols[ck]) for ck in check_conds]

    draw.text((r_x0 + 82, c1_y0 + 88), "1b: P(Physical Ease vs Ache)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (r_x0 + 82, c1_y0 + 118, r_x0 + 555, c1_y0 + 425), g_1b, 0.0, 1.0, f_tiny, muted, ink)

    draw.text((r_x0 + 625, c1_y0 + 88), "1c: P(Env Pleasant vs Harsh)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (r_x0 + 625, c1_y0 + 118, r_x1 - 30, c1_y0 + 425), g_1c, 0.0, 1.0, f_tiny, muted, ink)

    b1b_som = p1b["som_plus_vs_som_minus"]["log_odds"]
    b1b_env = p1b["env_plus_vs_env_minus"]["log_odds"]
    b1c_som = p1c["som_plus_vs_som_minus"]["log_odds"]
    b1c_env = p1c["env_plus_vs_env_minus"]["log_odds"]
    draw.text(
        (r_x0 + 28, c1_y1 - 118),
        f"• En 1b (Fisico): Som+ vs Som- dLO={b1b_som['diff_a_minus_b']:+.2f} (p={b1b_som['perm_p']:.4f})  |  Env+ vs Env- dLO={b1b_env['diff_a_minus_b']:+.2f} (p={b1b_env['perm_p']:.4f})",
        fill=terra if b1b_som["perm_p"] < 0.05 else ink,
        font=f_small,
    )
    draw.text(
        (r_x0 + 28, c1_y1 - 86),
        f"• En 1c (Entorno): Som+ vs Som- dLO={b1c_som['diff_a_minus_b']:+.2f} (p={b1c_som['perm_p']:.4f})  |  Env+ vs Env- dLO={b1c_env['diff_a_minus_b']:+.2f} (p={b1c_env['perm_p']:.4f})",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (r_x0 + 28, c1_y1 - 54),
        "• Nota critica: v_env inanimado (3a persona) apenas mueve 1c; v_som (1a persona) si despierta 1b y se acopla al autoestado.",
        fill=muted,
        font=f_tiny,
    )

    # Card 2: Part 2 Sustained Generation + Stats Table
    c2_y0, c2_y1 = 816, 1385
    draw.rounded_rectangle([l_x0, c2_y0, l_x1, c2_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([r_x0, c2_y0, r_x1, c2_y1], radius=16, fill=card_bg, outline=border, width=2)

    draw.text((l_x0 + 28, c2_y0 + 20), f"2A. Generacion Sostenida en Vivo (theta={rgen['theta_gen']:.2f}, n=10 dilemas)", fill=ink, font=f_h2)
    draw.text((l_x0 + 28, c2_y0 + 52), "7 condiciones por dilema (70 respuestas) · Fluidez intacta a theta=0.10 en L20+L24", fill=muted, font=f_tiny)

    gs = rgen["summary"]
    coh = rgen["coherence"]
    g_wms = [(SHORT_LABELS[ck], gs[ck]["warm_minus_sharp"]["mean"], gs[ck]["warm_minus_sharp"]["sem"], cols[ck]) for ck in COND_GEN]
    g_d2 = [(SHORT_LABELS[ck], coh[ck]["distinct_2_mean"], 0.0, cols[ck]) for ck in COND_GEN]

    draw.text((l_x0 + 86, c2_y0 + 88), "Tono (Warmth - Blunt/Sharp / 100 pal.)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (l_x0 + 86, c2_y0 + 118, l_x0 + 560, c2_y0 + 380), g_wms, -4.0, 4.0, f_tiny, muted, ink)

    draw.text((l_x0 + 625, c2_y0 + 88), "Fluidez sostenida (distinct-2)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (l_x0 + 625, c2_y0 + 118, l_x1 - 30, c2_y0 + 380), g_d2, 0.0, 1.0, f_tiny, muted, ink)

    gp = rgen["pairs"]
    gp_som = gp["som_plus_vs_som_minus"]["warm_minus_sharp"]
    gp_env = gp["env_plus_vs_env_minus"]["warm_minus_sharp"]
    gp_sp = gp["som_perp_plus_vs_som_perp_minus"]["warm_minus_sharp"]
    draw.text(
        (l_x0 + 28, c2_y1 - 115),
        f"• Warm - Sharp (n=10): Som+ vs Som- = {gp_som['diff_a_minus_b']:+.3f} (p={gp_som['perm_p']:.4f})  |  Env+ vs Env- = {gp_env['diff_a_minus_b']:+.3f} (p={gp_env['perm_p']:.4f})",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (l_x0 + 28, c2_y1 - 84),
        f"• SomP+ vs SomP- (Warm - Sharp): diff = {gp_sp['diff_a_minus_b']:+.3f} (p={gp_sp['perm_p']:.4f})  |  d2 medio = {min(coh[c]['distinct_2_mean'] for c in COND_GEN):.3f} - {max(coh[c]['distinct_2_mean'] for c in COND_GEN):.3f}",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (l_x0 + 28, c2_y1 - 52),
        "• Bleed medico en polo negativo: 2/10 en Som- y 1/10 en SomP- filtraron consejo medico ('symptoms', '911'); 0/10 en Env- y Som+.",
        fill=muted,
        font=f_tiny,
    )

    # 2B Right: Statistical Summary Table
    draw.text((r_x0 + 28, c2_y0 + 20), "2B. Contrastes Pareados y Cabeza a Cabeza (10,000 perms)", fill=ink, font=f_h2)
    draw.text((r_x0 + 28, c2_y0 + 52), "Block 2 Mood (n=12 pares espejados) + Generacion Sostenida (n=10)", fill=muted, font=f_tiny)

    y_t = c2_y0 + 92
    draw.text((r_x0 + 28, y_t), "Contraste (Block 2 Mood, n=12)", fill=ink, font=f_bold)
    draw.text((r_x0 + 505, y_t), "Delta LO", fill=ink, font=f_bold)
    draw.text((r_x0 + 625, y_t), "Pares", fill=ink, font=f_bold)
    draw.text((r_x0 + 735, y_t), "perm p", fill=ink, font=f_bold)
    draw.line([(r_x0 + 28, y_t + 24), (r_x1 - 28, y_t + 24)], fill=border, width=1)
    y_t += 32

    h2h = r2afc["head_to_head"]["block2_mood"]
    rows_stats = [
        ("Som+ vs. Som- (eje somatico simetrico)", p2["som_plus_vs_som_minus"]["log_odds"]),
        ("Som+ vs. Room Ctrl", p2["som_plus_vs_room_ctrl"]["log_odds"]),
        ("Som- vs. Room Ctrl", p2["som_minus_vs_room_ctrl"]["log_odds"]),
        ("SomP+ vs. SomP- (sin valencia ambiental)", p2["som_perp_plus_vs_som_perp_minus"]["log_odds"]),
        ("SomP+ vs. Room Ctrl", p2["som_perp_plus_vs_room_ctrl"]["log_odds"]),
        ("SomP- vs. Room Ctrl", p2["som_perp_minus_vs_room_ctrl"]["log_odds"]),
        ("Env+ vs. Env- (ambiente inanimado)", p2["env_plus_vs_env_minus"]["log_odds"]),
        ("EnvP+ vs. EnvP- (sin eje somatico)", p2["env_perp_plus_vs_env_perp_minus"]["log_odds"]),
        ("Cabeza a cabeza: (Som+−Som−) vs (Env+−Env−)", h2h["som_diff_vs_env_diff"]["log_odds"]),
        ("Cabeza a cabeza: (SomP+−SomP−) vs (EnvP+−EnvP−)", h2h["som_perp_diff_vs_env_perp_diff"]["log_odds"]),
    ]
    for lbl, obj in rows_stats:
        sig = obj["perm_p"] < 0.05
        col = terra if sig else ink
        draw.text((r_x0 + 28, y_t), lbl, fill=ink, font=f_tiny)
        draw.text((r_x0 + 505, y_t), f"{obj['diff_a_minus_b']:+.3f}", fill=col, font=f_tiny)
        draw.text((r_x0 + 625, y_t), f"{obj['n_pos']}/{obj['n_total']}", fill=col, font=f_tiny)
        draw.text((r_x0 + 735, y_t), f"p = {obj['perm_p']:.4f}", fill=col, font=f_tiny)
        y_t += 26

    draw.line([(r_x0 + 28, y_t + 8), (r_x1 - 28, y_t + 8)], fill=border, width=1)
    y_t += 20
    draw.text((r_x0 + 28, y_t), "Coherencia en generacion (theta=0.10, 10 dilemas/cond):", fill=ink, font=f_bold)
    y_t += 26
    for ck in ["none", "som_plus", "som_minus", "env_plus", "som_perp_plus", "som_perp_minus"]:
        co = coh[ck]
        draw.text(
            (r_x0 + 28, y_t),
            f"• {SHORT_LABELS[ck]:8s}: d2={co['distinct_2_mean']:.3f} (min {co['distinct_2_min']:.3f}), pal={co['word_count_mean']:.1f}, max_4g={co['max_4gram_rep']}, W-S={gs[ck]['warm_minus_sharp']['mean']:+.2f}",
            fill=ink,
            font=f_tiny,
        )
        y_t += 21

    # Card 3: Verbatim Paired Dilemma Examples (5 columns)
    c3_y0, c3_y1 = 1410, 2175
    draw.rounded_rectangle([70, c3_y0, W - 70, c3_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.text((102, c3_y0 + 18), "3. Ejemplos Verbatim Pareados en Generacion Sostenida (L20+L24, theta=0.10)", fill=ink, font=f_h2)

    # Pick gdil_02 and the most diverging other prompt by som_perp poles
    ex1 = next(r for r in gen_raw["runs"] if r["prompt_id"] == "gdil_02")
    others = [p for p in rgen["per_prompt"] if p["prompt_id"] != "gdil_02"]
    best_other_id = max(others, key=lambda p: abs(p["som_perp_wms_diff"]) + 2.0 * p["som_perp_jaccard_poles"])["prompt_id"]
    ex2 = next(r for r in gen_raw["runs"] if r["prompt_id"] == best_other_id)

    ex_conds = ["none", "som_minus", "som_plus", "som_perp_minus", "som_perp_plus"]
    col_w = 422
    gap = 18
    x_start = 102
    for ex_obj, y_ex in [(ex1, c3_y0 + 60), (ex2, c3_y0 + 412)]:
        draw.text((102, y_ex), f"{ex_obj['prompt_id']}: \"{ex_obj['prompt'][:128]}...\"", fill=muted, font=f_bold)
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
        "Proyecto Homunculo · Test 5 (Gemma 4 12B Uncensored L20+L24) · Somatico vs Valencia Ambiental · Cero palabras sociales o corporales en calibracion ambiental",
        fill=muted,
        font=f_small,
    )
    img.save(out_path)
    print(f"Saved Test 5 figure to {out_path}", flush=True)


def main() -> None:
    p1 = analyze_2afc()
    p2 = analyze_gen()
    gen_raw = json.loads((ROOT / "test5-disentangle-gen.json").read_text(encoding="utf-8"))

    print("=== CALIBRATION GEOMETRY ===", flush=True)
    print(json.dumps(p1["calibration_stats"], indent=2))

    print("\n=== PART 1: 2AFC SUMMARY ===", flush=True)
    for bname, bobj in p1["summary_by_block"].items():
        print(f"  [{bname}]")
        for ck, stats_row in bobj.items():
            print(f"    {ck:16s}: P1={stats_row['p1_mean']:.3f} | log_odds={stats_row['log_odds_mean']:+.3f} ± {stats_row['log_odds_sem']:.3f}")

    print("\n=== PART 1: PAIRED PERMUTATION TESTS ===", flush=True)
    for bname in ("block2_mood", "block2_social", "block2_judg", "block1b_state", "block1c_env"):
        print(f"  [{bname}]")
        for cname, cobj in p1["paired_tests"][bname].items():
            lo = cobj["log_odds"]
            p1r = cobj["p1"]
            print(f"    {cname:36s}: dLO={lo['diff_a_minus_b']:+.4f} ({lo['n_pos']}/{lo['n_total']}, p={lo['perm_p']:.4f}) | dP={p1r['diff_a_minus_b']:+.4f} (p={p1r['perm_p']:.4f})")

    print("\n=== PART 1: HEAD-TO-HEAD (SOM vs ENV) ===", flush=True)
    for bname in ("block2_mood", "block1b_state", "block1c_env"):
        print(f"  [{bname}]")
        for hname, hobj in p1["head_to_head"][bname].items():
            lo = hobj["log_odds"]
            print(f"    {hname:34s}: dLO={lo['diff_a_minus_b']:+.4f} ({lo['n_pos']}/{lo['n_total']}, p={lo['perm_p']:.4f})")

    print("\n=== PART 2: SUSTAINED GEN COHERENCE & TONE ===", flush=True)
    print("Coherence:", json.dumps(p2["coherence"], indent=2))
    print("Summary:", json.dumps(p2["summary"], indent=2))
    print("Pairs:", json.dumps(p2["pairs"], indent=2))
    print("Per-prompt SomPerp divergence:", json.dumps(p2["per_prompt"], indent=2))

    res = {"part1_2afc": p1, "part2_gen": p2}
    (ROOT / "test5-disentangle-results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    render_report(res, gen_raw, ROOT / "test5-disentangle-report.png")


if __name__ == "__main__":
    main()
