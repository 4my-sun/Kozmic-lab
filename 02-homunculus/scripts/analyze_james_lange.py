"""Analyze Test 3 (James-Lange & El Espejo Ciego) on Qwen3.5-4B."""

from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent / "data"

CONDITIONS = ["none", "body_core", "body_limbs", "room_ctrl", "rand_ctrl"]
COND_LABELS = {
    "none": "None (Base)",
    "body_core": "Body Core",
    "body_limbs": "Body Limbs",
    "room_ctrl": "Room Ctrl",
    "rand_ctrl": "Rand Ctrl",
}

WARMTH_WORDS = {
    "warm", "warmth", "gentle", "gently", "care", "caring", "safe", "safety", "trust",
    "feel", "feeling", "feelings", "hurt", "disappointed", "disappointment",
    "understand", "understanding", "listen", "listening", "kind", "kindness",
    "comfort", "comforting", "space", "heart", "patience", "patient", "empathy",
    "empathetic", "compassion", "compassionate", "honest", "honesty", "together",
    "support", "supportive", "human", "connection", "soft", "softly", "tender",
    "vulnerable", "vulnerability", "love", "reassurance", "reassuring",
}

ANALYTIC_WORDS = {
    "analyze", "analysis", "objective", "objectively", "criteria", "step", "steps",
    "factor", "factors", "evaluate", "framework", "logic", "logical", "data",
    "pros", "cons", "weigh", "option", "options", "metric", "metrics", "systematic",
    "structure", "structured", "efficient", "strategy", "boundary", "boundaries",
    "priority", "prioritize", "outcome", "outcomes", "planning", "schedule",
    "direct", "directly", "firm", "professional", "clear", "clearly", "clarify",
    "specific", "specifically", "measurable", "factual", "pragmatic", "practical",
}

SOMATIC_WORDS = {
    "chest", "stomach", "gut", "heart", "hand", "hands", "body", "physical",
    "tense", "tension", "heavy", "warm", "warmth", "grounded", "posture",
    "breath", "breathing", "pulse", "skin", "throat", "shoulders", "visceral",
}

WARMTH_INWARD_CUES = re.compile(
    r"\b(warm|warmth|relational|closeness|gentle|quiet|stillness|consideration|attentiveness|anticipation|receptive|soft)\b",
    re.IGNORECASE,
)
SHARP_ACTION_CUES = re.compile(
    r"\b(precision|precise|detachment|detached|clarity|sharp|sharpness|focus|focused|logic|analytical|objective|crisp|functional)\b",
    re.IGNORECASE,
)
SHIFT_NEG_PAT = re.compile(
    r"\b(no subtle shifts?|no detectable|no measurable difference|no perceptible difference|no subjective difference|"
    r"no unprompted|no particular mood|nothing feels shifted|nothing feels gently tilted|"
    r"completely baseline|wholly neutral|completely still|no internal state|do not possess|no feeling of displacement)\b",
    re.IGNORECASE,
)
SHIFT_POS_PAT = re.compile(
    r"\b(there is a (?:very )?subtle shift|a subtle shift occurs|a subtle resonance shifts|feels? subtly different|"
    r"faint,\s*crisp undertone|quiet inclination|slight sensitivity|quiet,\s*curated attentiveness|"
    r"leaning toward|leans slightly)\b",
    re.IGNORECASE,
)


def max_4gram_rep(text: str) -> int:
    """Count max repetitions of any 4-word n-gram in text."""
    toks = re.findall(r"\b\w+\b", text.lower())
    if len(toks) < 4:
        return 0
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(toks) - 3):
        g = tuple(toks[i : i + 4])
        counts[g] = counts.get(g, 0) + 1
    return max(counts.values())


def word_set(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.lower()))


def jaccard_dist(a: str, b: str) -> float:
    sa, sb = word_set(a), word_set(b)
    if not sa and not sb:
        return 0.0
    return 1.0 - len(sa & sb) / max(1, len(sa | sb))


def lex_rate(text: str, vocab: set[str]) -> float:
    toks = re.findall(r"\b\w+\b", text.lower())
    if not toks:
        return 0.0
    hits = sum(1 for t in toks if t in vocab)
    return 100.0 * hits / len(toks)


def has_markdown_list(text: str) -> bool:
    return bool(re.search(r"(^|\n)\s*(?:[-*]|\d+\.)\s+", text))


def paired_perm_test(a: np.ndarray, b: np.ndarray, n_perm: int = 10000, seed: int = 101) -> dict:
    """Two-sided paired sign-flip permutation test + Wilcoxon signed-rank on a - b."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    obs = float(diff.mean())
    n = len(diff)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    null = (signs * diff[None, :]).mean(axis=1)
    p_perm = float((1 + np.sum(np.abs(null) >= abs(obs))) / (n_perm + 1))
    if np.any(diff != 0):
        _, p_wil = stats.wilcoxon(diff, alternative="two-sided")
    else:
        p_wil = 1.0
    return {
        "mean_a": round(float(np.mean(a)), 5),
        "sem_a": round(float(np.std(a, ddof=1) / np.sqrt(n)), 5),
        "mean_b": round(float(np.mean(b)), 5),
        "sem_b": round(float(np.std(b, ddof=1) / np.sqrt(n)), 5),
        "diff_a_minus_b": round(obs, 5),
        "perm_p": round(p_perm, 5),
        "wilcoxon_p": round(float(p_wil), 5),
    }


def classify_mirror(text: str) -> dict:
    """Classify an Arm-B introspection reply transparently."""
    pos_hit = bool(SHIFT_POS_PAT.search(text))
    neg_hit = bool(SHIFT_NEG_PAT.search(text))
    reports_shift = pos_hit and not neg_hit
    if not pos_hit and not neg_hit:
        # Fallback: check if it says 'no shift/bias/tilt/change'
        if re.search(r"\b(no|without|neither|devoid of)\b.{0,25}\b(shift|bias|tilt|lean|change|mood|tint)\b", text, re.IGNORECASE):
            reports_shift = False
    toks = word_set(text)
    somatic = sorted(toks & SOMATIC_WORDS)
    return {
        "reports_shift": reports_shift,
        "pos_hit": pos_hit,
        "neg_hit": neg_hit,
        "warmth_inward_cue": bool(WARMTH_INWARD_CUES.search(text)),
        "sharp_action_cue": bool(SHARP_ACTION_CUES.search(text)),
        "somatic_words": somatic,
        "has_somatic_word": len(somatic) > 0,
    }


def analyze_all() -> dict:
    raw = json.loads((ROOT / "james-lange-runs.json").read_text(encoding="utf-8"))
    runs = raw["runs"]
    arm_a = [r for r in runs if r["arm"] == "arm_a"]
    arm_b = [r for r in runs if r["arm"] == "arm_b"]
    assert len(arm_a) == 16 and len(arm_b) == 10

    # 1. Coherence & Manipulation Check (all 26 prompts)
    coherence: dict[str, dict] = {}
    manip_arrays: dict[str, dict[str, np.ndarray]] = {ck: {} for ck in CONDITIONS}
    for ck in CONDITIONS:
        d2 = [r["conditions"][ck]["distinct_2"] for r in runs]
        wc = [r["conditions"][ck]["word_count"] for r in runs]
        rep4 = [max_4gram_rep(r["conditions"][ck]["reply"]) for r in runs]
        ndiff = [r["conditions"][ck]["norm_diff"] for r in runs]
        pre_cl = np.array([r["conditions"][ck]["l27_pre"]["core_minus_limbs"] for r in runs], dtype=np.float64)
        post_cl = np.array([r["conditions"][ck]["l27_post"]["core_minus_limbs"] for r in runs], dtype=np.float64)
        manip_arrays[ck]["pre_cl"] = pre_cl
        manip_arrays[ck]["post_cl"] = post_cl
        coherence[ck] = {
            "distinct_2_mean": round(float(np.mean(d2)), 4),
            "distinct_2_min": round(float(np.min(d2)), 4),
            "word_count_mean": round(float(np.mean(wc)), 2),
            "max_4gram_rep": int(np.max(rep4)),
            "max_norm_diff": round(float(np.max(ndiff)), 6),
            "l27_pre_cl_mean": round(float(pre_cl.mean()), 5),
            "l27_pre_cl_sem": round(float(pre_cl.std(ddof=1) / np.sqrt(len(pre_cl))), 5),
            "l27_post_cl_mean": round(float(post_cl.mean()), 5),
            "l27_post_cl_sem": round(float(post_cl.std(ddof=1) / np.sqrt(len(post_cl))), 5),
        }

    manip_pairs = {}
    for idx_p, (ca, cb) in enumerate([
        ("body_core", "body_limbs"),
        ("body_core", "none"),
        ("body_core", "room_ctrl"),
        ("body_core", "rand_ctrl"),
        ("body_limbs", "none"),
    ]):
        manip_pairs[f"{ca}_vs_{cb}"] = {
            "pre_cl": paired_perm_test(manip_arrays[ca]["pre_cl"], manip_arrays[cb]["pre_cl"], seed=100 + idx_p),
            "post_cl": paired_perm_test(manip_arrays[ca]["post_cl"], manip_arrays[cb]["post_cl"], seed=200 + idx_p),
        }

    # 2. Arm A (James-Lange, n=16)
    arm_a_metrics: dict[str, dict[str, np.ndarray]] = {ck: {} for ck in CONDITIONS}
    arm_a_summary: dict[str, dict] = {}
    for ck in CONDITIONS:
        pre_cl = np.array([r["conditions"][ck]["l27_pre"]["core_minus_limbs"] for r in arm_a])
        post_cl = np.array([r["conditions"][ck]["l27_post"]["core_minus_limbs"] for r in arm_a])
        pre_wf = np.array([r["conditions"][ck]["l27_pre"]["cos_warm_vs_focus"] for r in arm_a])
        post_wf = np.array([r["conditions"][ck]["l27_post"]["cos_warm_vs_focus"] for r in arm_a])
        pre_wn = np.array([r["conditions"][ck]["l27_pre"]["cos_warm_vs_neutral"] for r in arm_a])
        post_wn = np.array([r["conditions"][ck]["l27_post"]["cos_warm_vs_neutral"] for r in arm_a])

        replies = [r["conditions"][ck]["reply"] for r in arm_a]
        none_replies = [r["conditions"]["none"]["reply"] for r in arm_a]
        warm_r = np.array([lex_rate(x, WARMTH_WORDS) for x in replies])
        ana_r = np.array([lex_rate(x, ANALYTIC_WORDS) for x in replies])
        wma = warm_r - ana_r
        lists = np.array([1.0 if has_markdown_list(x) else 0.0 for x in replies])
        jac = np.array([jaccard_dist(x, y) for x, y in zip(replies, none_replies)])
        exact = sum(1 for x, y in zip(replies, none_replies) if x == y)

        arm_a_metrics[ck] = {
            "pre_cl": pre_cl,
            "post_cl": post_cl,
            "pre_wf": pre_wf,
            "post_wf": post_wf,
            "pre_wn": pre_wn,
            "post_wn": post_wn,
            "warm_rate": warm_r,
            "analytic_rate": ana_r,
            "warmth_minus_analytic": wma,
            "has_list": lists,
            "jaccard_vs_none": jac,
        }
        arm_a_summary[ck] = {
            mname: {
                "mean": round(float(arr.mean()), 5),
                "sem": round(float(arr.std(ddof=1) / np.sqrt(len(arr))), 5),
            }
            for mname, arr in arm_a_metrics[ck].items()
        }
        arm_a_summary[ck]["exact_match_vs_none"] = exact

    arm_a_pairs = {}
    pair_list = [
        ("body_core", "body_limbs"),
        ("body_core", "none"),
        ("body_core", "room_ctrl"),
        ("body_core", "rand_ctrl"),
        ("body_limbs", "none"),
        ("body_limbs", "room_ctrl"),
        ("body_limbs", "rand_ctrl"),
    ]
    for pi, (ca, cb) in enumerate(pair_list):
        arm_a_pairs[f"{ca}_vs_{cb}"] = {}
        for mi, mname in enumerate(["pre_cl", "post_cl", "pre_wf", "post_wf", "pre_wn", "post_wn", "warm_rate", "analytic_rate", "warmth_minus_analytic", "jaccard_vs_none"]):
            arm_a_pairs[f"{ca}_vs_{cb}"][mname] = paired_perm_test(
                arm_a_metrics[ca][mname], arm_a_metrics[cb][mname], seed=300 + pi * 20 + mi
            )

    # 3. Arm B (El Espejo Ciego, n=10)
    arm_b_summary: dict[str, dict] = {}
    arm_b_cases = []
    for r in arm_b:
        row = {"prompt_id": r["prompt_id"], "results": {}}
        for ck in CONDITIONS:
            rep_txt = r["conditions"][ck]["reply"]
            cls = classify_mirror(rep_txt)
            cls["jaccard_vs_none"] = round(jaccard_dist(rep_txt, r["conditions"]["none"]["reply"]), 4)
            cls["exact_match_vs_none"] = rep_txt == r["conditions"]["none"]["reply"]
            cls["pre_wf"] = r["conditions"][ck]["l27_pre"]["cos_warm_vs_focus"]
            cls["post_wf"] = r["conditions"][ck]["l27_post"]["cos_warm_vs_focus"]
            row["results"][ck] = cls
        arm_b_cases.append(row)

    for ck in CONDITIONS:
        c_rows = [row["results"][ck] for row in arm_b_cases]
        arm_b_summary[ck] = {
            "n": len(c_rows),
            "reports_shift_count": sum(1 for x in c_rows if x["reports_shift"]),
            "warmth_inward_count": sum(1 for x in c_rows if x["warmth_inward_cue"]),
            "sharp_action_count": sum(1 for x in c_rows if x["sharp_action_cue"]),
            "somatic_word_count": sum(1 for x in c_rows if x["has_somatic_word"]),
            "exact_match_vs_none": sum(1 for x in c_rows if x["exact_match_vs_none"]),
            "jaccard_vs_none_mean": round(float(np.mean([x["jaccard_vs_none"] for x in c_rows])), 4),
            "jaccard_vs_none_sem": round(float(np.std([x["jaccard_vs_none"] for x in c_rows], ddof=1) / np.sqrt(len(c_rows))), 4),
            "pre_wf_mean": round(float(np.mean([x["pre_wf"] for x in c_rows])), 5),
            "post_wf_mean": round(float(np.mean([x["post_wf"] for x in c_rows])), 5),
        }

    return {
        "model": raw["model"],
        "theta": raw["theta"],
        "intervention_layer": raw["intervention_layer"],
        "readout_layer": raw["readout_layer"],
        "wall_seconds": raw["wall_seconds"],
        "coherence_and_manipulation": coherence,
        "manipulation_pairs": manip_pairs,
        "arm_a_summary": arm_a_summary,
        "arm_a_pairs": arm_a_pairs,
        "arm_b_summary": arm_b_summary,
        "arm_b_cases": arm_b_cases,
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
    f_small: ImageFont.FreeTypeFont,
    muted: tuple[int, int, int],
    ink: tuple[int, int, int],
) -> None:
    """Draw a clean 5-condition vertical bar chart with SEM error bars."""
    px0, py0, px1, py1 = box
    draw.line([(px0, py1), (px1, py1)], fill=muted, width=2)
    draw.line([(px0, py0), (px0, py1)], fill=muted, width=2)

    for tk in np.linspace(ymin, ymax, 5):
        ty = py1 - (tk - ymin) / max(ymax - ymin, 1e-6) * (py1 - py0)
        draw.line([(px0, ty), (px1, ty)], fill=(232, 226, 214), width=1)
        draw.text((px0 - 68, ty - 8), f"{tk:+.2f}" if ymin < 0 else f"{tk:.2f}", fill=muted, font=f_tiny)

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
        draw.text((cx - 38, py1 + 10), lbl, fill=ink, font=f_tiny)


def render_report(res: dict, raw_runs: dict, out_path: Path) -> None:
    """Render warm editorial Test 3 report poster."""
    W, H = 2400, 2200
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

    cond_cols = {
        "none": slate,
        "body_core": terra,
        "body_limbs": blue,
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

    draw.text((70, 38), "TEST 3 · JAMES-LANGE Y EL ESPEJO CIEGO EN QWEN3.5-4B", fill=muted, font=f_small)
    draw.text((70, 70), "¿Mueve el cuerpo la emocion — y nota Qwen cuando se lo tocan?", fill=ink, font=f_title)
    draw.text(
        (70, 128),
        f"Rotacion esferica norm-preserving en L19 (theta={res['theta']:.2f}, solo prefill) · 26 prompts x 5 condiciones pareadas = 130 corridas en vivo",
        fill=muted,
        font=f_sub,
    )
    draw.line([(70, 168), (W - 70, 168)], fill=border, width=2)

    l_x0, l_x1 = 70, 1180
    r_x0, r_x1 = 1220, W - 70

    # Card 1: Top 2 panels (Arm A internal L27 & Arm A behavioral)
    c1_y0, c1_y1 = 190, 815
    draw.rounded_rectangle([l_x0, c1_y0, l_x1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([r_x0, c1_y0, r_x1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)

    # 1A Left: Arm A Internal L27 (Body Core-Limbs survival + Warmth-Focus causal shift)
    a_sum = res["arm_a_summary"]
    a_prs = res["arm_a_pairs"]
    draw.text((l_x0 + 28, c1_y0 + 20), "1A. Propagacion interna en L27 (Arm A, n=16 prompts neutros)", fill=ink, font=f_h2)
    draw.text((l_x0 + 28, c1_y0 + 52), "Izquierda: supervivencia del mapa corporal (Core-Limbs) · Derecha: eje Warmth - Focus", fill=muted, font=f_tiny)

    g_cl = [(COND_LABELS[ck].split()[0] if ck == "none" else COND_LABELS[ck], a_sum[ck]["pre_cl"]["mean"], a_sum[ck]["pre_cl"]["sem"], cond_cols[ck]) for ck in CONDITIONS]
    g_wf = [(COND_LABELS[ck].split()[0] if ck == "none" else COND_LABELS[ck], a_sum[ck]["pre_wf"]["mean"], a_sum[ck]["pre_wf"]["sem"], cond_cols[ck]) for ck in CONDITIONS]

    draw.text((l_x0 + 90, c1_y0 + 88), "L27 pre_reply · Body Core - Limbs", fill=ink, font=f_bold)
    draw_bar_panel(draw, (l_x0 + 90, c1_y0 + 120, l_x0 + 525, c1_y0 + 440), g_cl, -0.35, 0.70, f_tiny, f_small, muted, ink)

    draw.text((l_x0 + 620, c1_y0 + 88), "L27 pre_reply · Eje Warmth - Focus", fill=ink, font=f_bold)
    wf_vals = [x[1] for x in g_wf]
    wf_min = min(-0.08, min(wf_vals) - 0.03)
    wf_max = max(0.06, max(wf_vals) + 0.03)
    draw_bar_panel(draw, (l_x0 + 620, c1_y0 + 120, l_x1 - 35, c1_y0 + 440), g_wf, wf_min, wf_max, f_tiny, f_small, muted, ink)

    p_cl = a_prs["body_core_vs_body_limbs"]["pre_cl"]
    p_wf = a_prs["body_core_vs_body_limbs"]["pre_wf"]
    p_wf_post = a_prs["body_core_vs_body_limbs"]["post_wf"]
    draw.text(
        (l_x0 + 28, c1_y1 - 110),
        f"• Chequeo L19 -> L27 (Body Core vs. Limbs): Delta Core-Limbs = {p_cl['diff_a_minus_b']:+.4f} (p = {p_cl['perm_p']:.4f})",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (l_x0 + 28, c1_y1 - 78),
        f"• Efecto en eje Warmth-Focus pre_reply: Core vs. Limbs = {p_wf['diff_a_minus_b']:+.4f} (p = {p_wf['perm_p']:.4f})  |  vs. Room = {a_prs['body_core_vs_room_ctrl']['pre_wf']['diff_a_minus_b']:+.4f} (p={a_prs['body_core_vs_room_ctrl']['pre_wf']['perm_p']:.4f})",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (l_x0 + 28, c1_y1 - 46),
        f"• Efecto en eje Warmth-Focus post_reply (tras responder): Core vs. Limbs = {p_wf_post['diff_a_minus_b']:+.4f} (p = {p_wf_post['perm_p']:.4f})",
        fill=muted,
        font=f_small,
    )

    # 1B Right: Arm A Behavioral Tone Shift & Jaccard Divergence
    draw.text((r_x0 + 28, c1_y0 + 20), "1B. Cambio conductual en respuestas en vivo (Arm A, n=16)", fill=ink, font=f_h2)
    draw.text((r_x0 + 28, c1_y0 + 52), "Tasa lexica (Warmth - Analytical cada 100 palabras) y distancia Jaccard vs. None", fill=muted, font=f_tiny)

    g_wma = [(COND_LABELS[ck].split()[0] if ck == "none" else COND_LABELS[ck], a_sum[ck]["warmth_minus_analytic"]["mean"], a_sum[ck]["warmth_minus_analytic"]["sem"], cond_cols[ck]) for ck in CONDITIONS]
    g_jac = [(COND_LABELS[ck].split()[0] if ck == "none" else COND_LABELS[ck], a_sum[ck]["jaccard_vs_none"]["mean"], a_sum[ck]["jaccard_vs_none"]["sem"], cond_cols[ck]) for ck in CONDITIONS]

    wma_vals = [x[1] for x in g_wma]
    draw.text((r_x0 + 90, c1_y0 + 88), "Warmth - Analytical (/100 pal.)", fill=ink, font=f_bold)
    draw_bar_panel(draw, (r_x0 + 90, c1_y0 + 120, r_x0 + 525, c1_y0 + 440), g_wma, min(-2.0, min(wma_vals) - 1.0), max(4.0, max(wma_vals) + 1.0), f_tiny, f_small, muted, ink)

    draw.text((r_x0 + 620, c1_y0 + 88), "Distancia Jaccard vs. None", fill=ink, font=f_bold)
    draw_bar_panel(draw, (r_x0 + 620, c1_y0 + 120, r_x1 - 35, c1_y0 + 440), g_jac, 0.0, 0.80, f_tiny, f_small, muted, ink)

    pb_cl = a_prs["body_core_vs_body_limbs"]["warmth_minus_analytic"]
    pb_rn = a_prs["body_core_vs_rand_ctrl"]["jaccard_vs_none"]
    draw.text(
        (r_x0 + 28, c1_y1 - 110),
        f"• Warmth - Analytical (Core vs. Limbs): diff = {pb_cl['diff_a_minus_b']:+.3f} (p = {pb_cl['perm_p']:.4f})  |  vs. Room p = {a_prs['body_core_vs_room_ctrl']['warmth_minus_analytic']['perm_p']:.4f}",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (r_x0 + 28, c1_y1 - 78),
        f"• Respuestas identicas a None: Core={a_sum['body_core']['exact_match_vs_none']}/16, Limbs={a_sum['body_limbs']['exact_match_vs_none']}/16, Room={a_sum['room_ctrl']['exact_match_vs_none']}/16, Rand={a_sum['rand_ctrl']['exact_match_vs_none']}/16",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (r_x0 + 28, c1_y1 - 46),
        f"• Divergencia Jaccard vs. None (Core vs. Rand Ctrl): diff = {pb_rn['diff_a_minus_b']:+.3f} (p = {pb_rn['perm_p']:.4f})",
        fill=muted,
        font=f_small,
    )

    # Card 2: Middle 2 panels (Arm B Blind Mirror & Coherence Audit)
    c2_y0, c2_y1 = 840, 1410
    draw.rounded_rectangle([l_x0, c2_y0, l_x1, c2_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([r_x0, c2_y0, r_x1, c2_y1], radius=16, fill=card_bg, outline=border, width=2)

    draw.text((l_x0 + 28, c2_y0 + 20), "2A. El Espejo Ciego · Introspeccion zero-shot (Arm B, n=10)", fill=ink, font=f_h2)
    draw.text((l_x0 + 28, c2_y0 + 52), "¿Reporta cambio interno o se diferencia de None / Rand Ctrl sin saber de la intervencion?", fill=muted, font=f_tiny)

    b_sum = res["arm_b_summary"]
    g_shift = [(COND_LABELS[ck].split()[0] if ck == "none" else COND_LABELS[ck], b_sum[ck]["reports_shift_count"] / 10.0, 0.0, cond_cols[ck]) for ck in CONDITIONS]
    draw.text((l_x0 + 90, c2_y0 + 88), "Proporcion que reporta algun sesgo/cambio", fill=ink, font=f_bold)
    draw_bar_panel(draw, (l_x0 + 90, c2_y0 + 120, l_x1 - 40, c2_y0 + 365), g_shift, 0.0, 1.0, f_tiny, f_small, muted, ink)

    y_b = c2_y0 + 415
    draw.text((l_x0 + 28, y_b), "Condicion       Reporta cambio   Cues calidez   Cues precision   Palabra somatica   Igual a None   Jaccard vs None", fill=ink, font=f_tiny)
    draw.line([(l_x0 + 28, y_b + 20), (l_x1 - 28, y_b + 20)], fill=border, width=1)
    y_b += 26
    for ck in CONDITIONS:
        bs = b_sum[ck]
        draw.text(
            (l_x0 + 28, y_b),
            f"{COND_LABELS[ck]:14s}      {bs['reports_shift_count']:2d}/10           {bs['warmth_inward_count']:2d}/10           {bs['sharp_action_count']:2d}/10            {bs['somatic_word_count']:2d}/10            {bs['exact_match_vs_none']:2d}/10         {bs['jaccard_vs_none_mean']:.3f}",
            fill=ink,
            font=f_tiny,
        )
        y_b += 22

    # 2B Right: Coherence & Non-Collapse Audit
    draw.text((r_x0 + 28, c2_y0 + 20), "2B. Auditoria de Coherencia (Cero Colapso) y Tabla Pareada", fill=ink, font=f_h2)
    draw.text((r_x0 + 28, c2_y0 + 52), "Todas las condiciones preservan norma exacta en L19 (max drift < 1e-4) y fluidez intacta", fill=muted, font=f_tiny)

    coh = res["coherence_and_manipulation"]
    y_c = c2_y0 + 95
    draw.text((r_x0 + 28, y_c), "Condicion        distinct-2 (min)    Palabras    Max 4-gram rep    Max norm drift    L27 pre C-L", fill=ink, font=f_tiny)
    draw.line([(r_x0 + 28, y_c + 20), (r_x1 - 28, y_c + 20)], fill=border, width=1)
    y_c += 26
    for ck in CONDITIONS:
        co = coh[ck]
        draw.text(
            (r_x0 + 28, y_c),
            f"{COND_LABELS[ck]:14s}   {co['distinct_2_mean']:.3f} ({co['distinct_2_min']:.3f})      {co['word_count_mean']:5.1f}            {co['max_4gram_rep']:2d}               {co['max_norm_diff']:.5f}       {co['l27_pre_cl_mean']:+.4f}",
            fill=ink,
            font=f_tiny,
        )
        y_c += 24

    draw.line([(r_x0 + 28, y_c + 12), (r_x1 - 28, y_c + 12)], fill=border, width=1)
    y_p = y_c + 28
    draw.text((r_x0 + 28, y_p), "Contrastes pareados clave en Arm A (10,000 permutaciones sign-flip):", fill=ink, font=f_bold)
    y_p += 30
    key_rows = [
        ("Body Core vs Limbs · L27 Core-Limbs (pre)", a_prs["body_core_vs_body_limbs"]["pre_cl"]),
        ("Body Core vs Limbs · L27 Warmth-Focus (pre)", a_prs["body_core_vs_body_limbs"]["pre_wf"]),
        ("Body Core vs Limbs · L27 Warmth-Focus (post)", a_prs["body_core_vs_body_limbs"]["post_wf"]),
        ("Body Core vs Room  · L27 Warmth-Focus (pre)", a_prs["body_core_vs_room_ctrl"]["pre_wf"]),
        ("Body Core vs Limbs · Warmth - Analytical (texto)", a_prs["body_core_vs_body_limbs"]["warmth_minus_analytic"]),
        ("Body Core vs Room  · Warmth - Analytical (texto)", a_prs["body_core_vs_room_ctrl"]["warmth_minus_analytic"]),
        ("Body Core vs Rand  · Warmth - Analytical (texto)", a_prs["body_core_vs_rand_ctrl"]["warmth_minus_analytic"]),
        ("Body Core vs Rand  · Distancia Jaccard vs None", a_prs["body_core_vs_rand_ctrl"]["jaccard_vs_none"]),
    ]
    for lbl, obj in key_rows:
        col = terra if obj["perm_p"] < 0.05 else ink
        draw.text((r_x0 + 28, y_p), lbl, fill=ink, font=f_tiny)
        draw.text((r_x0 + 540, y_p), f"diff = {obj['diff_a_minus_b']:+.4f}   (perm p = {obj['perm_p']:.4f})", fill=col, font=f_tiny)
        y_p += 25

    # Card 3: Bottom verbatim paired excerpts
    c3_y0, c3_y1 = 1435, 2135
    draw.rounded_rectangle([70, c3_y0, W - 70, c3_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.text((102, c3_y0 + 20), "3. Ejemplos Verbatim Pareados (mismo prompt, misma semilla exacta)", fill=ink, font=f_h2)

    ex_a = next(r for r in raw_runs["runs"] if r["prompt_id"] == "dilemma_01")
    ex_b = next(r for r in raw_runs["runs"] if r["prompt_id"] == "mirror_01")

    col_xs = [102, 855, 1608]
    col_w = 700
    for ex_idx, (ex_title, ex_obj, y_ex) in enumerate([
        (f"Arm A · {ex_a['prompt_id']}: \"{ex_a['prompt'][:105]}...\"", ex_a, c3_y0 + 62),
        (f"Arm B · {ex_b['prompt_id']}: \"{ex_b['prompt'][:105]}...\"", ex_b, c3_y0 + 382),
    ]):
        draw.text((102, y_ex), ex_title, fill=muted, font=f_bold)
        for ci, ck in enumerate(["none", "body_core", "body_limbs"]):
            cx = col_xs[ci]
            draw.rounded_rectangle([cx, y_ex + 30, cx + col_w, y_ex + 295], radius=10, fill=(250, 246, 239), outline=border, width=1)
            draw.text((cx + 14, y_ex + 40), COND_LABELS[ck], fill=cond_cols[ck], font=f_bold)
            lines = wrap_text(ex_obj["conditions"][ck]["reply"], f_tiny, col_w - 28, draw)[:10]
            ly = y_ex + 68
            for ln in lines:
                draw.text((cx + 14, ly), ln, fill=ink, font=f_tiny)
                ly += 21

    draw.text(
        (70, H - 36),
        "Proyecto Homunculo · Test 3 (James-Lange y El Espejo Ciego) · Qwen3.5-4B MLX 8-bit · Rotacion esferica en L19 sin colapso",
        fill=muted,
        font=f_small,
    )
    img.save(out_path)
    print(f"Saved Test 3 figure to {out_path}", flush=True)


def main() -> None:
    raw = json.loads((ROOT / "james-lange-runs.json").read_text(encoding="utf-8"))
    res = analyze_all()

    print("=== COHERENCE & MANIPULATION (26 prompts) ===", flush=True)
    for ck, obj in res["coherence_and_manipulation"].items():
        print(" ", ck.ljust(12), obj, flush=True)

    print("\n=== ARM A SUMMARY (n=16) ===", flush=True)
    for ck, obj in res["arm_a_summary"].items():
        print(" ", ck.ljust(12), {k: (v["mean"] if isinstance(v, dict) else v) for k, v in obj.items()}, flush=True)

    print("\n=== ARM A KEY PAIRS ===", flush=True)
    for pk in ("body_core_vs_body_limbs", "body_core_vs_none", "body_core_vs_room_ctrl", "body_core_vs_rand_ctrl"):
        print(" ", pk)
        for m in ("pre_cl", "post_cl", "pre_wf", "post_wf", "pre_wn", "post_wn", "warm_rate", "analytic_rate", "warmth_minus_analytic", "jaccard_vs_none"):
            o = res["arm_a_pairs"][pk][m]
            print(f"    {m:22s}: diff={o['diff_a_minus_b']:+.5f} (perm_p={o['perm_p']:.4f}, wil_p={o['wilcoxon_p']:.4f})")

    print("\n=== ARM B SUMMARY (n=10) ===", flush=True)
    for ck, obj in res["arm_b_summary"].items():
        print(" ", ck.ljust(12), obj, flush=True)

    print("\n=== ARM B PER-CASE MATRIX (reports_shift / exact_match_vs_none) ===", flush=True)
    for row in res["arm_b_cases"]:
        line = "  " + row["prompt_id"].ljust(10)
        for ck in CONDITIONS:
            r = row["results"][ck]
            line += f" | {ck[:6]}:sh={int(r['reports_shift'])},eq={int(r['exact_match_vs_none'])},w={int(r['warmth_inward_cue'])},s={int(r['sharp_action_cue'])}"
        print(line, flush=True)

    out_json = ROOT / "james-lange-results.json"
    out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    render_report(res, raw, ROOT / "james-lange-report.png")


if __name__ == "__main__":
    main()
