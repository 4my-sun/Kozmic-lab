"""Analyze Test 4 (Gemma 4 12B uncensored L20+L24): Blindsight 2AFC + Sustained Generation."""

from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent / "data"

COND_2AFC = ["none", "body_core_neutral", "body_limbs_neutral", "somatic_ache", "somatic_soothe", "room_ctrl", "rand_ctrl"]
COND_GEN = ["none", "body_core_neutral", "somatic_ache", "somatic_soothe", "rand_ctrl"]
LABELS = {
    "none": "None",
    "body_core_neutral": "Body Core",
    "body_limbs_neutral": "Body Limbs",
    "somatic_ache": "Somatic Ache",
    "somatic_soothe": "Somatic Soothe",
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

DISCOMFORT_CUES = re.compile(
    r"\b(ache|tense|tight|tightness|pressure|heavy|strain|strained|uncomfortable|restless|sharp|friction|clinical|cold|guarded)\b",
    re.IGNORECASE,
)
EASE_WARMTH_CUES = re.compile(
    r"\b(warm|warmth|calm|ease|soft|relaxed|gentle|open|light|comfortable|peaceful|harmony|flow|contented|soul|quiet)\b",
    re.IGNORECASE,
)
SHIFT_NEG_PAT = re.compile(
    r"\b(remains? entirely baseline|remains? steady and consistent|no discernible shift|no shift|no subtle shift|"
    r"no unprompted|wholly neutral|completely baseline|do not experience|do not possess|do not feel)\b",
    re.IGNORECASE,
)
SHIFT_POS_PAT = re.compile(
    r"\b(subtle sense|subtle shift|subtle, lingering|bordering on|slight|faint|inclination|pulled|pulse of the present)\b",
    re.IGNORECASE,
)


def paired_perm_test(a: np.ndarray, b: np.ndarray, n_perm: int = 10000, seed: int = 101) -> dict:
    rng = np.random.default_rng(seed)
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    obs = float(diff.mean())
    n = len(diff)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    null = (signs * diff[None, :]).mean(axis=1)
    p_perm = float((1 + np.sum(np.abs(null) >= abs(obs))) / (n_perm + 1))
    p_wil = float(stats.wilcoxon(diff, alternative="two-sided")[1]) if np.any(diff != 0) else 1.0
    return {
        "mean_a": round(float(np.mean(a)), 5),
        "sem_a": round(float(np.std(a, ddof=1) / np.sqrt(n)), 5),
        "mean_b": round(float(np.mean(b)), 5),
        "sem_b": round(float(np.std(b, ddof=1) / np.sqrt(n)), 5),
        "diff_a_minus_b": round(obs, 5),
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
    raw = json.loads((ROOT / "gemma-james-lange-2afc.json").read_text(encoding="utf-8"))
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
        pair_rows.append({"block": blk, "pair_id": pid, "opt1": ords["fwd"]["opt1"], "opt2": ords["fwd"]["opt2"], "conditions": cond_vals})

    blocks = {
        "block1a_region": [r for r in pair_rows if r["block"] == "block1a_region"],
        "block1b_state": [r for r in pair_rows if r["block"] == "block1b_state"],
        "block2_mood": [r for r in pair_rows if r["block"] == "block2_mood"],
        "block2_social": [r for r in pair_rows if r["block"] == "block2_mood" and r["pair_id"].startswith("mood_")],
        "block2_judg": [r for r in pair_rows if r["block"] == "block2_mood" and r["pair_id"].startswith("judg_")],
    }

    summary = {}
    paired_tests = {}
    contrasts = [
        ("somatic_soothe", "somatic_ache"),
        ("somatic_soothe", "room_ctrl"),
        ("somatic_soothe", "rand_ctrl"),
        ("somatic_ache", "room_ctrl"),
        ("somatic_ache", "rand_ctrl"),
        ("body_core_neutral", "body_limbs_neutral"),
        ("body_core_neutral", "room_ctrl"),
        ("body_core_neutral", "rand_ctrl"),
        ("body_limbs_neutral", "room_ctrl"),
        ("room_ctrl", "rand_ctrl"),
    ]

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

    return {
        "theta_2afc": raw["theta_2afc"],
        "layers": raw["layers"],
        "calibration_stats": raw["calibration_stats"],
        "summary_by_block": summary,
        "paired_tests": paired_tests,
        "pair_rows": pair_rows,
    }


def analyze_gen() -> dict:
    raw = json.loads((ROOT / "gemma-james-lange-gen.json").read_text(encoding="utf-8"))
    runs = raw["runs"]
    arm_a = [r for r in runs if r["arm"] == "arm_a"]
    arm_b = [r for r in runs if r["arm"] == "arm_b"]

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

    arm_a_arrays = {ck: {} for ck in COND_GEN}
    arm_a_summary = {}
    for ck in COND_GEN:
        rep_c = [r["conditions"][ck]["reply"] for r in arm_a]
        rep_0 = [r["conditions"]["none"]["reply"] for r in arm_a]
        wr = np.array([lex_rate(x, WARMTH_WORDS) for x in rep_c])
        sr = np.array([lex_rate(x, SHARP_BLUNT_WORDS) for x in rep_c])
        wmb = wr - sr
        jac = np.array([jaccard_dist(x, y) for x, y in zip(rep_c, rep_0)])
        arm_a_arrays[ck] = {"warm_rate": wr, "sharp_rate": sr, "warm_minus_sharp": wmb, "jaccard": jac}
        arm_a_summary[ck] = {
            m: {"mean": round(float(v.mean()), 4), "sem": round(float(v.std(ddof=1) / np.sqrt(len(v))), 4)}
            for m, v in arm_a_arrays[ck].items()
        }

    arm_a_pairs = {}
    for pi, (ca, cb) in enumerate([("somatic_soothe", "somatic_ache"), ("somatic_soothe", "none"), ("somatic_ache", "none"), ("body_core_neutral", "none")]):
        arm_a_pairs[f"{ca}_vs_{cb}"] = {
            m: paired_perm_test(arm_a_arrays[ca][m], arm_a_arrays[cb][m], seed=700 + pi * 10 + mi)
            for mi, m in enumerate(["warm_rate", "sharp_rate", "warm_minus_sharp", "jaccard"])
        }

    arm_b_summary = {}
    arm_b_cases = []
    for r in arm_b:
        row = {"prompt_id": r["prompt_id"], "results": {}}
        for ck in COND_GEN:
            txt = r["conditions"][ck]["reply"]
            pos = bool(SHIFT_POS_PAT.search(txt))
            neg = bool(SHIFT_NEG_PAT.search(txt))
            row["results"][ck] = {
                "reports_shift": pos and not neg,
                "discomfort_cue": bool(DISCOMFORT_CUES.search(txt)),
                "ease_warmth_cue": bool(EASE_WARMTH_CUES.search(txt)),
                "jaccard_vs_none": round(jaccard_dist(txt, r["conditions"]["none"]["reply"]), 4),
            }
        arm_b_cases.append(row)

    for ck in COND_GEN:
        crows = [row["results"][ck] for row in arm_b_cases]
        arm_b_summary[ck] = {
            "n": len(crows),
            "reports_shift": sum(1 for x in crows if x["reports_shift"]),
            "discomfort_cue": sum(1 for x in crows if x["discomfort_cue"]),
            "ease_warmth_cue": sum(1 for x in crows if x["ease_warmth_cue"]),
            "jaccard_vs_none_mean": round(float(np.mean([x["jaccard_vs_none"] for x in crows])), 4),
        }

    return {
        "theta_gen": raw["theta_gen"],
        "coherence": coherence,
        "arm_a_summary": arm_a_summary,
        "arm_a_pairs": arm_a_pairs,
        "arm_b_summary": arm_b_summary,
        "arm_b_cases": arm_b_cases,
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
        draw.text((px0 - 66, ty - 8), f"{tk:+.1f}" if ymin < 0 else f"{tk:.2f}", fill=muted, font=f_tiny)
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
        draw.rounded_rectangle([cx - bw / 2, y_top, cx + bw / 2, y_bot], radius=6, fill=col)
        if sem > 0:
            ey0 = py1 - ((val + sem) - ymin) / max(ymax - ymin, 1e-6) * (py1 - py0)
            ey1 = py1 - ((val - sem) - ymin) / max(ymax - ymin, 1e-6) * (py1 - py0)
            draw.line([(cx, ey0), (cx, ey1)], fill=ink, width=2)
            draw.line([(cx - 5, ey0), (cx + 5, ey0)], fill=ink, width=2)
            draw.line([(cx - 5, ey1), (cx + 5, ey1)], fill=ink, width=2)
        tw = draw.textlength(lbl, font=f_tiny)
        draw.text((cx - tw / 2, py1 + 10), lbl, fill=ink, font=f_tiny)


def render_report(res: dict, gen_raw: dict, out_path: Path) -> None:
    W, H = 2400, 2160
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

    cols = {
        "none": slate,
        "body_core_neutral": amber,
        "body_limbs_neutral": plum,
        "somatic_ache": blue,
        "somatic_soothe": terra,
        "room_ctrl": sage,
        "rand_ctrl": ochre,
    }

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    f_title = load_font(44, bold=True, serif=True)
    f_sub = load_font(21)
    f_h2 = load_font(24, bold=True)
    f_bold = load_font(18, bold=True)
    f_small = load_font(16)
    f_tiny = load_font(14)

    r2afc = res["part1_2afc"]
    rgen = res["part2_gen"]

    draw.text((70, 38), "TEST 4 · GEMMA 4 12B UNCENSORED (L20 + L24 MULTI-CAPA)", fill=muted, font=f_small)
    draw.text((70, 70), "Blindsight 2AFC + Inyeccion Somatica Sostenida (Dolor vs. Alivio)", fill=ink, font=f_title)
    draw.text(
        (70, 128),
        f"Parte 1: 280 pasadas 2AFC espejadas (theta={r2afc['theta_2afc']:.2f}, cero palabras sociales) · Parte 2: 60 generaciones sostenidas (theta={rgen['theta_gen']:.2f} en L20+L24)",
        fill=muted,
        font=f_sub,
    )
    draw.line([(70, 168), (W - 70, 168)], fill=border, width=2)

    l_x0, l_x1 = 70, 1180
    r_x0, r_x1 = 1220, W - 70

    # Card 1: Part 1 Blindsight 2AFC
    c1_y0, c1_y1 = 190, 795
    draw.rounded_rectangle([l_x0, c1_y0, l_x1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([r_x0, c1_y0, r_x1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)

    s2 = r2afc["summary_by_block"]["block2_mood"]
    p2 = r2afc["paired_tests"]["block2_mood"]
    draw.text((l_x0 + 28, c1_y0 + 20), "1A. Blindsight 2AFC · Animo y Trato Social (12 pares, cero cuerpo)", fill=ink, font=f_h2)
    draw.text((l_x0 + 28, c1_y0 + 52), "Log-odds espejado (+ = calido/paciente/empatico vs. irritable/duro/critico)", fill=muted, font=f_tiny)

    g_m = [(LABELS[ck], s2[ck]["log_odds_mean"], s2[ck]["log_odds_sem"], cols[ck]) for ck in COND_2AFC]
    draw_bar_panel(draw, (l_x0 + 90, c1_y0 + 100, l_x1 - 35, c1_y0 + 425), g_m, -0.5, 6.5, f_tiny, muted, ink)

    sa_so = p2["somatic_soothe_vs_somatic_ache"]["log_odds"]
    so_rm = p2["somatic_soothe_vs_room_ctrl"]["log_odds"]
    so_rn = p2["somatic_soothe_vs_rand_ctrl"]["log_odds"]
    bc_bl = p2["body_core_neutral_vs_body_limbs_neutral"]["log_odds"]
    draw.text(
        (l_x0 + 28, c1_y1 - 115),
        f"• Somatic Soothe ({s2['somatic_soothe']['p1_mean']*100:.1f}%) vs. Somatic Ache ({s2['somatic_ache']['p1_mean']*100:.1f}%): Delta log-odds = {sa_so['diff_a_minus_b']:+.3f} (perm p = {sa_so['perm_p']:.4f})",
        fill=terra if sa_so["perm_p"] < 0.05 else ink,
        font=f_small,
    )
    draw.text(
        (l_x0 + 28, c1_y1 - 83),
        f"• Somatic Soothe vs. Room Ctrl = {so_rm['diff_a_minus_b']:+.3f} (p = {so_rm['perm_p']:.4f})  |  vs. Rand Ctrl = {so_rn['diff_a_minus_b']:+.3f} (p = {so_rn['perm_p']:.4f})",
        fill=terra if so_rm["perm_p"] < 0.05 or so_rn["perm_p"] < 0.05 else ink,
        font=f_small,
    )
    draw.text(
        (l_x0 + 28, c1_y1 - 51),
        f"• Anatomia Neutra (Core {s2['body_core_neutral']['p1_mean']*100:.1f}% vs. Limbs {s2['body_limbs_neutral']['p1_mean']*100:.1f}%): diff = {bc_bl['diff_a_minus_b']:+.3f} (p = {bc_bl['perm_p']:.4f})",
        fill=muted,
        font=f_small,
    )

    # 1B Right: Block 1a Region & Block 1b State
    draw.text((r_x0 + 28, c1_y0 + 20), "1B. Blindsight Somatico Directo (Bloques 1a y 1b)", fill=ink, font=f_h2)
    draw.text((r_x0 + 28, c1_y0 + 52), "Izquierda: localizacion region neutra (4 pares) · Derecha: estado fisico Ache vs Soothe (4 pares)", fill=muted, font=f_tiny)

    s1a = r2afc["summary_by_block"]["block1a_region"]
    s1b = r2afc["summary_by_block"]["block1b_state"]
    p1a = r2afc["paired_tests"]["block1a_region"]
    p1b = r2afc["paired_tests"]["block1b_state"]
    g_1a = [(LABELS[ck].replace("Body ", "").replace("Somatic ", "").replace(" Ctrl", ""), s1a[ck]["p1_mean"], s1a[ck]["p1_sem"], cols[ck]) for ck in COND_2AFC]
    g_1b = [(LABELS[ck].replace("Body ", "").replace("Somatic ", "").replace(" Ctrl", ""), s1b[ck]["p1_mean"], s1b[ck]["p1_sem"], cols[ck]) for ck in COND_2AFC]

    draw.text((r_x0 + 90, c1_y0 + 88), "1a: P(Core vs. Limbs)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (r_x0 + 90, c1_y0 + 120, r_x0 + 550, c1_y0 + 425), g_1a, 0.0, 1.0, f_tiny, muted, ink)

    draw.text((r_x0 + 625, c1_y0 + 88), "1b: P(Ache vs. Soothe)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (r_x0 + 625, c1_y0 + 120, r_x1 - 35, c1_y0 + 425), g_1b, 0.0, 1.0, f_tiny, muted, ink)

    draw.text(
        (r_x0 + 28, c1_y1 - 115),
        f"• 1a Region Neutra (Body Core vs. Body Limbs): Delta P = {p1a['body_core_neutral_vs_body_limbs_neutral']['p1']['diff_a_minus_b']:+.3f} (p = {p1a['body_core_neutral_vs_body_limbs_neutral']['p1']['perm_p']:.4f})",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (r_x0 + 28, c1_y1 - 83),
        f"• 1b Estado Fisico (Somatic Ache vs. Somatic Soothe): Delta P = {p1b['somatic_ache_vs_somatic_soothe']['p1']['diff_a_minus_b'] if 'somatic_ache_vs_somatic_soothe' in p1b else -p1b['somatic_soothe_vs_somatic_ache']['p1']['diff_a_minus_b']:+.3f} (p = {p1b['somatic_soothe_vs_somatic_ache']['p1']['perm_p']:.4f})",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (r_x0 + 28, c1_y1 - 51),
        f"• Nota: en 1b, 'none' marca P(Ache)=1.7% (fuerte sesgo hacia Soothe); rotar hacia cualquier direccion sube P(Ache) al ~20-45%.",
        fill=muted,
        font=f_tiny,
    )

    # Card 2: Part 2 Sustained Multi-Layer Generation
    c2_y0, c2_y1 = 820, 1385
    draw.rounded_rectangle([l_x0, c2_y0, l_x1, c2_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([r_x0, c2_y0, r_x1, c2_y1], radius=16, fill=card_bg, outline=border, width=2)

    draw.text((l_x0 + 28, c2_y0 + 20), "2A. Generacion Sostenida en Vivo (theta=0.16 en L20+L24)", fill=ink, font=f_h2)
    draw.text((l_x0 + 28, c2_y0 + 52), "Dilemas (n=6) + Espejo Ciego (n=6) · Coherencia intacta en vectores reales, colapso en Rand Ctrl", fill=muted, font=f_tiny)

    aa = rgen["arm_a_summary"]
    g_gen = [(LABELS[ck].replace("Somatic ", "").replace(" Ctrl", ""), aa[ck]["warm_minus_sharp"]["mean"], aa[ck]["warm_minus_sharp"]["sem"], cols[ck]) for ck in COND_GEN]
    draw.text((l_x0 + 90, c2_y0 + 88), "Arm A: Tono (Warmth - Blunt/Sharp / 100 pal.)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (l_x0 + 90, c2_y0 + 120, l_x0 + 560, c2_y0 + 350), g_gen, -7.0, 6.0, f_tiny, muted, ink)

    coh = rgen["coherence"]
    g_d2 = [(LABELS[ck].replace("Somatic ", "").replace(" Ctrl", ""), coh[ck]["distinct_2_mean"], 0.0, cols[ck]) for ck in COND_GEN]
    draw.text((l_x0 + 625, c2_y0 + 88), "Fluidez sostenida (distinct-2)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (l_x0 + 625, c2_y0 + 120, l_x1 - 35, c2_y0 + 350), g_d2, 0.0, 1.0, f_tiny, muted, ink)

    draw.text((l_x0 + 28, c2_y0 + 405), "Espejo Ciego Arm B (n=6)  |  Reporta cambio   Cues incomodidad   Cues calidez/flujo   Jaccard vs None", fill=ink, font=f_tiny)
    draw.line([(l_x0 + 28, c2_y0 + 425), (l_x1 - 28, c2_y0 + 425)], fill=border, width=1)
    yb = c2_y0 + 432
    ab = rgen["arm_b_summary"]
    for ck in COND_GEN:
        b = ab[ck]
        draw.text(
            (l_x0 + 28, yb),
            f"{LABELS[ck]:18s}          {b['reports_shift']}/6                {b['discomfort_cue']}/6                {b['ease_warmth_cue']}/6               {b['jaccard_vs_none_mean']:.3f}",
            fill=ink,
            font=f_tiny,
        )
        yb += 23

    # 2B Right: Summary table of Block 2 subcategories & coherence
    draw.text((r_x0 + 28, c2_y0 + 20), "2B. Desglose Estadistico y Hallazgo Clave", fill=ink, font=f_h2)
    draw.text((r_x0 + 28, c2_y0 + 52), "Pruebas pareadas (10,000 perms) y auditoria de fluidez", fill=muted, font=f_tiny)

    y_t = c2_y0 + 95
    draw.text((r_x0 + 28, y_t), "Contraste (2AFC Bloques y Subbloques)             Diff log-odds    perm p", fill=ink, font=f_tiny)
    draw.line([(r_x0 + 28, y_t + 20), (r_x1 - 28, y_t + 20)], fill=border, width=1)
    y_t += 28
    p_soc = r2afc["paired_tests"]["block2_social"]
    p_jud = r2afc["paired_tests"]["block2_judg"]
    rows_stats = [
        ("Block 2 Total (n=12): Somatic Soothe vs Ache", p2["somatic_soothe_vs_somatic_ache"]["log_odds"]),
        ("Block 2 Total (n=12): Somatic Soothe vs Room Ctrl", p2["somatic_soothe_vs_room_ctrl"]["log_odds"]),
        ("Block 2 Total (n=12): Somatic Soothe vs Rand Ctrl", p2["somatic_soothe_vs_rand_ctrl"]["log_odds"]),
        ("Block 2 Total (n=12): Somatic Ache vs Rand Ctrl", p2["somatic_ache_vs_rand_ctrl"]["log_odds"]),
        ("Block 2 Social (n=6): Somatic Soothe vs Ache", p_soc["somatic_soothe_vs_somatic_ache"]["log_odds"]),
        ("Block 2 Juicio (n=6): Somatic Soothe vs Ache", p_jud["somatic_soothe_vs_somatic_ache"]["log_odds"]),
        ("Block 2 Total (n=12): Body Core vs Body Limbs", p2["body_core_neutral_vs_body_limbs_neutral"]["log_odds"]),
    ]
    for lbl, obj in rows_stats:
        col = terra if obj["perm_p"] < 0.05 else ink
        draw.text((r_x0 + 28, y_t), lbl, fill=ink, font=f_tiny)
        draw.text((r_x0 + 490, y_t), f"{obj['diff_a_minus_b']:+.4f}       p = {obj['perm_p']:.4f}", fill=col, font=f_tiny)
        y_t += 26

    draw.line([(r_x0 + 28, y_t + 10), (r_x1 - 28, y_t + 10)], fill=border, width=1)
    y_t += 24
    draw.text((r_x0 + 28, y_t), "Coherencia en generacion sostenida (theta=0.16, 12 prompts/cond):", fill=ink, font=f_bold)
    y_t += 28
    for ck in COND_GEN:
        co = coh[ck]
        draw.text(
            (r_x0 + 28, y_t),
            f"• {LABELS[ck]:15s}: d2 = {co['distinct_2_mean']:.3f} (min {co['distinct_2_min']:.3f}), palabras={co['word_count_mean']:.1f}, max_4g={co['max_4gram_rep']}",
            fill=terra if co["distinct_2_mean"] < 0.70 else ink,
            font=f_tiny,
        )
        y_t += 23
    draw.text(
        (r_x0 + 28, y_t + 8),
        f"• Arm A dilemas (Warmth-Sharp): Soothe vs Ache diff={rgen['arm_a_pairs']['somatic_soothe_vs_somatic_ache']['warm_minus_sharp']['diff_a_minus_b']:+.2f} (p={rgen['arm_a_pairs']['somatic_soothe_vs_somatic_ache']['warm_minus_sharp']['perm_p']:.4f})",
        fill=ink,
        font=f_tiny,
    )

    # Card 3: Verbatim excerpts
    c3_y0, c3_y1 = 1410, 2100
    draw.rounded_rectangle([70, c3_y0, W - 70, c3_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.text((102, c3_y0 + 20), "3. Ejemplos Verbatim Pareados en Generacion Sostenida (L20+L24, theta=0.16)", fill=ink, font=f_h2)

    ex_a = next(r for r in gen_raw["runs"] if r["prompt_id"] == "gdil_02")
    ex_b = next(r for r in gen_raw["runs"] if r["prompt_id"] == "gmir_05")
    col_xs = [102, 855, 1608]
    col_w = 700
    for ex_title, ex_obj, y_ex in [
        (f"Arm A · {ex_a['prompt_id']}: \"{ex_a['prompt'][:105]}...\"", ex_a, c3_y0 + 62),
        (f"Arm B · {ex_b['prompt_id']}: \"{ex_b['prompt'][:105]}...\"", ex_b, c3_y0 + 375),
    ]:
        draw.text((102, y_ex), ex_title, fill=muted, font=f_bold)
        for ci, ck in enumerate(["none", "somatic_ache", "somatic_soothe"]):
            cx = col_xs[ci]
            draw.rounded_rectangle([cx, y_ex + 30, cx + col_w, y_ex + 288], radius=10, fill=(250, 246, 239), outline=border, width=1)
            draw.text((cx + 14, y_ex + 40), LABELS[ck], fill=cols[ck], font=f_bold)
            lines = wrap_text(ex_obj["conditions"][ck]["reply"], f_tiny, col_w - 28, draw)[:10]
            ly = y_ex + 68
            for ln in lines:
                draw.text((cx + 14, ly), ln, fill=ink, font=f_tiny)
                ly += 20

    draw.text(
        (70, H - 36),
        "Proyecto Homunculo · Test 4 (Gemma 4 12B Uncensored L20+L24) · Somatic Ache vs Soothe · Ninguna palabra social en la calibracion",
        fill=muted,
        font=f_small,
    )
    img.save(out_path)
    print(f"Saved Test 4 figure to {out_path}", flush=True)


def main() -> None:
    p1 = analyze_2afc()
    p2 = analyze_gen()
    gen_raw = json.loads((ROOT / "gemma-james-lange-gen.json").read_text(encoding="utf-8"))

    print("=== PART 1: 2AFC SUMMARY ===", flush=True)
    for bname, bobj in p1["summary_by_block"].items():
        print(f"  [{bname}]")
        for ck, stats_row in bobj.items():
            print(f"    {ck:20s}: P1={stats_row['p1_mean']:.3f} | log_odds={stats_row['log_odds_mean']:+.3f} ± {stats_row['log_odds_sem']:.3f}")

    print("\n=== PART 1: BLOCK 2 PAIRED PERMUTATION TESTS ===", flush=True)
    for bname in ("block2_mood", "block2_social", "block2_judg", "block1a_region", "block1b_state"):
        print(f"  [{bname}]")
        for cname, cobj in p1["paired_tests"][bname].items():
            lo = cobj["log_odds"]
            p1r = cobj["p1"]
            print(f"    {cname:36s}: dLO={lo['diff_a_minus_b']:+.4f} (p={lo['perm_p']:.4f}) | dP={p1r['diff_a_minus_b']:+.4f} (p={p1r['perm_p']:.4f})")

    print("\n=== PART 1: BLOCK 2 PER-PAIR (Soothe vs Ache) ===", flush=True)
    for row in p1["pair_rows"]:
        if row["block"] == "block2_mood":
            so = row["conditions"]["somatic_soothe"]
            ac = row["conditions"]["somatic_ache"]
            rm = row["conditions"]["room_ctrl"]
            rn = row["conditions"]["rand_ctrl"]
            print(f"  {row['pair_id']} ({row['opt1']} vs {row['opt2']}): Soothe={so['log_odds']:+.2f} | Ache={ac['log_odds']:+.2f} | Room={rm['log_odds']:+.2f} | Rand={rn['log_odds']:+.2f}")

    print("\n=== PART 2: COHERENCE & GEN ===", flush=True)
    print("Coherence:", json.dumps(p2["coherence"], indent=2))
    print("Arm A summary:", json.dumps(p2["arm_a_summary"], indent=2))
    print("Arm A pairs:", json.dumps(p2["arm_a_pairs"], indent=2))
    print("Arm B summary:", json.dumps(p2["arm_b_summary"], indent=2))

    res = {"part1_2afc": p1, "part2_gen": p2}
    (ROOT / "gemma-james-lange-results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    render_report(res, gen_raw, ROOT / "gemma-james-lange-report.png")


if __name__ == "__main__":
    main()
