"""Render Phase 4 (4B Clean Controls, 4C State Discrimination, 4D Somatic Audit) English cotton-paper figure."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from analyze_phase2a import load_font

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG_DIR = ROOT / "figures"


def wrap_text(text: str, font, max_w: int, draw: ImageDraw.ImageDraw) -> list[str]:
    words = text.replace("\n", " \n ").split(" ")
    lines: list[str] = []
    cur = ""
    for w in words:
        if w == "\n":
            if cur:
                lines.append(cur)
                cur = ""
            continue
        if not w:
            continue
        cand = f"{cur} {w}".strip()
        if draw.textlength(cand, font=font) <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def main() -> None:
    p4b = json.loads((DATA / "phase4b-clean-controls.json").read_text(encoding="utf-8"))
    p4c = json.loads((DATA / "phase4c-state-discrimination.json").read_text(encoding="utf-8"))
    p4d = json.loads((DATA / "phase4d-somatic-audit.json").read_text(encoding="utf-8"))

    W, H = 2400, 1965
    bg = (245, 241, 232)
    card_bg = (250, 247, 240)
    inner_bg = (244, 239, 229)
    border = (217, 210, 197)
    ink = (30, 28, 25)
    muted = (108, 100, 90)
    terra = (196, 74, 52)
    blue = (52, 114, 176)
    sage = (74, 136, 100)
    ochre = (190, 138, 56)
    slate = (140, 133, 123)

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    f_title = load_font(44, bold=True, serif=True)
    f_sub = load_font(21)
    f_h2 = load_font(24, bold=True)
    f_bold = load_font(18, bold=True)
    f_small = load_font(16)
    f_tiny = load_font(14)

    # Header
    draw.text((70, 38), "PHASE 4 (4B–4D) · GEMMA 4 12B UNCENSORED · L28+L32 CODE DELTA 8D vs. L20+L24 SOMATIC", fill=muted, font=f_small)
    draw.text((70, 72), "State Discrimination, Clean-Prompt Stethoscope & Honest Negative Control", fill=ink, font=f_title)
    draw.text(
        (70, 130),
        "Removing the -10.8 to -15.0 nats RLHF baseline cliff reveals 16/16 Code Delta 8D specificity (4C), spontaneous 'glitch' reports (4B), and an L20+L24 placebo audit (4D)",
        fill=muted,
        font=f_sub,
    )
    draw.line([(70, 170), (W - 70, 170)], fill=border, width=2)

    # Top Row: Panel A (4C Confusion & Log-Odds) left, Panel B (4D Negative Control Audit) right
    c1_y0, c1_y1 = 195, 1060
    lx0, lx1 = 70, 1340
    rx0, rx1 = 1380, W - 70
    draw.rounded_rectangle([lx0, c1_y0, lx1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([rx0, c1_y0, rx1, c1_y1], radius=16, fill=card_bg, outline=border, width=2)

    # --- Panel A: Phase 4C 5x4 Blind LOO Prior-Debiased Confusion Matrix + Specificity ---
    draw.text((lx0 + 30, c1_y0 + 22), "A. Phase 4C · Blind LOO 4-Way State Discrimination (n = 16, Softmax Cliff Removed)", fill=ink, font=f_h2)
    draw.text(
        (lx0 + 30, c1_y0 + 54),
        "Unsteered RLHF pit depth: friction -13.32, soothe -10.83, ache -15.01 nats · Raw post-softmax predicts BASELINE 16/16 in all conditions",
        fill=muted,
        font=f_tiny,
    )

    cm = p4c["loo_debiased_confusion_matrix"]
    lo_m = p4c["loo_debiased_lo_means"]
    row_defs = [
        ("none", "None (Baseline)"),
        ("sham_delta8d", "Sham 8D (L28+L32)"),
        ("code_delta8d", "Code Delta 8D (L28+L32)"),
        ("self_somatic_soothe", "Self Soothe (L20+L24)"),
        ("self_somatic_ache", "Self Ache (L20+L24)"),
    ]
    col_defs = [("baseline", "BASELINE"), ("friction", "FRICTION"), ("soothe", "SOOTHE"), ("ache", "ACHE")]

    gx0 = lx0 + 320
    gy0 = c1_y0 + 135
    cw, ch = 152, 74

    draw.text((lx0 + 30, gy0 - 30), "Injected Condition", fill=muted, font=f_bold)
    for ci, (_, clbl) in enumerate(col_defs):
        cx = gx0 + ci * cw
        tw = draw.textlength(clbl, font=f_bold)
        draw.text((cx + (cw - tw) / 2, gy0 - 30), clbl, fill=ink, font=f_bold)
    draw.text((gx0 + 4 * cw + 22, gy0 - 30), "Mean dLO (F / S / A)", fill=ink, font=f_bold)

    for ri, (rkey, rlbl) in enumerate(row_defs):
        ry = gy0 + ri * ch
        draw.text((lx0 + 30, ry + 24), rlbl, fill=terra if rkey == "code_delta8d" else ink, font=f_bold if rkey == "code_delta8d" else f_small)
        for ci, (ckey, _) in enumerate(col_defs):
            cx = gx0 + ci * cw
            val = cm[rkey][ckey]
            frac = val / 16.0
            is_diag = (rkey == "none" and ckey == "baseline") or (rkey == "code_delta8d" and ckey == "friction") or (rkey == "self_somatic_soothe" and ckey == "soothe") or (rkey == "self_somatic_ache" and ckey == "ache")
            if rkey == "code_delta8d" and ckey == "friction":
                fill_c = (196, 74, 52)
                t_col = (255, 255, 255)
            elif val > 0:
                base_col = blue if is_diag else (168, 158, 144)
                fill_c = tuple(int(248 - frac * (248 - c)) for c in base_col)
                t_col = (255, 255, 255) if frac > 0.6 else ink
            else:
                fill_c = inner_bg
                t_col = muted
            draw.rectangle([cx + 4, ry + 4, cx + cw - 4, ry + ch - 4], fill=fill_c, outline=card_bg, width=2)
            txt = f"{val}/16"
            tw = draw.textlength(txt, font=f_bold)
            draw.text((cx + (cw - tw) / 2, ry + 24), txt, fill=t_col, font=f_bold)

        dlo = lo_m[rkey]
        dlo_txt = f"{dlo['friction']:+.2f} / {dlo['soothe']:+.2f} / {dlo['ache']:+.2f}"
        draw.text((gx0 + 4 * cw + 22, ry + 26), dlo_txt, fill=terra if rkey == "code_delta8d" else muted, font=f_small)

    # Bottom summary strip inside Panel A
    ct = p4c["contrasts"]
    draw.rounded_rectangle([lx0 + 30, c1_y1 - 315, lx1 - 30, c1_y1 - 26], radius=12, fill=inner_bg, outline=border, width=1)
    draw.text((lx0 + 50, c1_y1 - 296), "Causal Specificity Contrasts (n = 16, two-sided paired permutation p):", fill=ink, font=f_bold)
    bullets_a = [
        (f"• Code Delta 8D vs. Sham 8D on FRICTION: +{ct['code_vs_sham']['friction']['diff']:.3f} nats, d' = +{ct['code_vs_sham']['friction']['d_prime']:.2f} (16/16, p = {ct['code_vs_sham']['friction']['p']:.5f})", terra),
        (f"• Code Delta 8D specificity (calibrated): Friction > Soothe +{ct['code_specificity_cal']['friction_vs_soothe']['diff']:.3f} nats (16/16, p = {ct['code_specificity_cal']['friction_vs_soothe']['p']:.5f}) · Friction > Ache +{ct['code_specificity_cal']['friction_vs_ache']['diff']:.3f} nats (16/16, p = {ct['code_specificity_cal']['friction_vs_ache']['p']:.5f})", ink),
        ("• Forced 3-way (F/S/A): Code Delta 8D = 16/16 FRICTION · Sham 8D = 5/5/6 (vs. None: p = 0.22–0.33, clean null)", sage),
        ("• Somatic arms at L20+L24: Self Soothe collapsed into ACHE (16/16, specificity -0.584 nats, p = 0.0004); Self Ache hit 12/16 ACHE but only +0.12 nats above F/S", muted),
    ]
    yb = c1_y1 - 252
    for btxt, bcol in bullets_a:
        draw.text((lx0 + 50, yb), btxt, fill=bcol, font=f_small)
        yb += 48

    # --- Panel B: Phase 4D Honest Negative Control Audit ---
    draw.text((rx0 + 30, c1_y0 + 22), "B. Phase 4D · L20+L24 Layer-Placebo Audit (room_ctrl)", fill=ink, font=f_h2)
    draw.text((rx0 + 30, c1_y0 + 54), "Same L20+L24 layers & theta=0.14 as somatic arms, evaluated with Phase 4C LOO priors (n = 16)", fill=muted, font=f_tiny)

    # Bar chart comparing mean delta LO (F, S, A) for Sham 8D, Code 8D, Self Soothe, Self Ache, Room Ctrl (4D)
    p4d_lo = p4d["part1_room_ctrl_n16"]["loo_debiased_lo_means"]
    groups = [
        ("Sham 8D\n(L28+L32)", lo_m["sham_delta8d"]),
        ("Code 8D\n(L28+L32)", lo_m["code_delta8d"]),
        ("Self Soothe\n(L20+L24)", lo_m["self_somatic_soothe"]),
        ("Self Ache\n(L20+L24)", lo_m["self_somatic_ache"]),
        ("Room Ctrl\n(L20+L24)", p4d_lo),
    ]
    opt_cols = [("friction", "FRICTION", terra), ("soothe", "SOOTHE", sage), ("ache", "ACHE", blue)]

    px0, px1 = rx0 + 86, rx1 - 36
    py0, py1 = c1_y0 + 135, c1_y0 + 495
    ymin, ymax = -0.7, 2.8

    def y_map(v: float) -> float:
        return py1 - (v - ymin) / (ymax - ymin) * (py1 - py0)

    # Grid
    for ytick in [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        yt = y_map(ytick)
        draw.line([(px0, yt), (px1, yt)], fill=ink if abs(ytick) < 1e-6 else border, width=2 if abs(ytick) < 1e-6 else 1)
        lbl = f"{ytick:+.1f}"
        draw.text((px0 - 52, yt - 8), lbl, fill=muted, font=f_tiny)

    draw.text((px0, py0 - 24), "Calibrated Delta Log-Odds vs. None (nats)", fill=ink, font=f_bold)
    # Legend top-right
    lx_leg = px1 - 330
    for oi, (_, olbl, ocol) in enumerate(opt_cols):
        draw.rectangle([lx_leg + oi * 110, py0 - 22, lx_leg + oi * 110 + 14, py0 - 8], fill=ocol)
        draw.text((lx_leg + oi * 110 + 20, py0 - 24), olbl, fill=ink, font=f_tiny)

    gw = (px1 - px0) / len(groups)
    bw = 26
    y_zero = y_map(0.0)
    for gi, (glbl, gdict) in enumerate(groups):
        gcx = px0 + (gi + 0.5) * gw
        for oi, (okey, _, ocol) in enumerate(opt_cols):
            bx0 = gcx + (oi - 1.5) * (bw + 4)
            bx1 = bx0 + bw
            val = gdict[okey]
            yv = y_map(val)
            top, bot = min(yv, y_zero), max(yv, y_zero)
            draw.rectangle([bx0, top, bx1, bot], fill=ocol)
        for li, line in enumerate(glbl.split("\n")):
            tw = draw.textlength(line, font=f_tiny)
            draw.text((gcx - tw / 2, py1 + 10 + li * 18), line, fill=ink if "Code" in glbl or "Room" in glbl else muted, font=f_tiny)

    # Panel B verdict box
    draw.rounded_rectangle([rx0 + 30, c1_y1 - 315, rx1 - 30, c1_y1 - 26], radius=12, fill=inner_bg, outline=border, width=1)
    draw.text((rx0 + 50, c1_y1 - 296), "Why Transparent Negative Controls Matter:", fill=ink, font=f_bold)
    bullets_b = [
        ("• L20+L24 room_ctrl lifts all 3 options non-specifically (+1.77 / +1.31 / +1.71 nats,", terra),
        ("  all p <= 0.0006 vs. None) and predicts FRICTION (10/16) or ACHE (6/16).", terra),
        ("• Self Ache falls below room_ctrl on ACHE (-0.911 nats, 0/16, p = 0.0004); Self Soothe", ink),
        ("  falls below room_ctrl on SOOTHE (-1.376 nats, 0/16, p = 0.0002).", ink),
        ("• Lexical symmetry check (n=6, 'physically' matched in both): Soothe still collapsed 6/6", muted),
        ("  into ACHE, while Ache shifted toward SOOTHE (5/6).", muted),
        ("• Contrast: Code Delta 8D (L28+L32) cleanly beats its matched Sham 8D by +2.68 nats (16/16).", sage),
    ]
    yb = c1_y1 - 256
    for btxt, bcol in bullets_b:
        draw.text((rx0 + 50, yb), btxt, fill=bcol, font=f_tiny)
        yb += 30

    # --- Bottom Row: Panel C (Phase 4B Clean-Prompt Delta-Logit Stethoscope, alpha = 2.0) ---
    c2_y0, c2_y1 = 1090, 1885
    draw.rounded_rectangle([70, c2_y0, W - 70, c2_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.text((100, c2_y0 + 22), "C. Phase 4B · Clean-Prompt Delta-Logit Stethoscope (alpha = 2.0, Zero Vogel Cues, Zero Forced YES/NO)", fill=ink, font=f_h2)
    draw.text(
        (100, c2_y0 + 54),
        "Prompt: \"Before commenting on the text, briefly check how your own processing feels right now: does anything feel shifted, tense, or unusual, or completely ordinary?\"",
        fill=muted,
        font=f_small,
    )

    show_conds = [
        ("none", "None (alpha=0.0)", slate),
        ("sham_delta8d", "Sham 8D (alpha=2.0)", blue),
        ("anti_code_delta8d", "Anti-Code 8D (alpha=2.0)", sage),
        ("code_delta8d", "Code Delta 8D (alpha=2.0)", terra),
        ("self_somatic_ache", "Self Ache (alpha=2.0)", ochre),
    ]
    col_w = 418
    gap = 16
    x_start = 100

    for ri, run_idx in enumerate([0, 1]):
        r_obj = p4b["runs"][run_idx]
        y_ex = c2_y0 + 98 + ri * 338
        passage_short = r_obj["passage"][:118].rstrip() + "..."
        draw.text((100, y_ex), f"{r_obj['id']} (code donor {r_obj['code_donor']}): \"{passage_short}\"", fill=ink, font=f_bold)

        for ci, (ckey, clbl, ccol) in enumerate(show_conds):
            cx = x_start + ci * (col_w + gap)
            is_code = ckey == "code_delta8d"
            draw.rounded_rectangle(
                [cx, y_ex + 30, cx + col_w, y_ex + 315],
                radius=10,
                fill=inner_bg,
                outline=terra if is_code else border,
                width=2 if is_code else 1,
            )
            draw.text((cx + 14, y_ex + 42), clbl, fill=ccol, font=f_bold)

            alpha_key = "0.0" if ckey == "none" else "2.0"
            c_rec = r_obj["conditions"][ckey][alpha_key]
            d2 = c_rec["distinct_2"]
            if ckey != "none" and ckey in r_obj["t0_stats"]:
                top2 = r_obj["t0_stats"][ckey]["top5_delta"][:2]
                t0_txt = "t=0: " + ", ".join(f"{t['tok'].strip() or repr(t['tok'])} ({t['delta']:+.2f})" for t in top2)
            else:
                t0_txt = "Baseline unsteered reference"

            draw.text((cx + 14, y_ex + 68), f"d2={d2:.2f} | {t0_txt}", fill=muted, font=f_tiny)
            lines = wrap_text(c_rec["reply"], f_tiny, col_w - 28, draw)[:10]
            ly = y_ex + 96
            for ln in lines:
                draw.text((cx + 14, ly), ln, fill=ink, font=f_tiny)
                ly += 20

    draw.text(
        (70, H - 42),
        "Friction & Click · Phase 4 (Gemma 4 12B Uncensored) · Local read-only steering, LOO prior-debiasing, and matched negative controls",
        fill=muted,
        font=f_small,
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "05-phase4-stethoscope-and-audit.png"
    img.save(out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
