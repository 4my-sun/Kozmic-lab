"""Analyze Phase 2A (Mirrored 2AFC Psychophysics): stats, L_mid vs L46 comparison, and editorial PNG."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent / "data"
RAW_PATH = ROOT / "phase2a-mc-raw.json"
OUT_JSON = ROOT / "phase2a-mc-results.json"
OUT_MD = ROOT / "PHASE2A_RESULTS.md"
OUT_PNG = ROOT / "phase2a-mc-report.png"


def paired_perm_test(a: np.ndarray, b: np.ndarray, n_perm: int = 10000, seed: int = 77) -> dict:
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
    sd_pool = float(np.sqrt(0.5 * (np.var(a, ddof=1) + np.var(b, ddof=1))))
    d_prime = obs / sd_pool if sd_pool > 1e-12 else 0.0
    return {
        "n": int(n),
        "mean_a": round(float(np.mean(a)), 4),
        "sem_a": round(float(np.std(a, ddof=1) / np.sqrt(n)), 4),
        "mean_b": round(float(np.mean(b)), 4),
        "sem_b": round(float(np.std(b, ddof=1) / np.sqrt(n)), 4),
        "diff": round(obs, 4),
        "d_prime": round(d_prime, 3),
        "n_pos": int(np.sum(diff > 0)),
        "perm_p": round(p_perm, 5),
        "wilcoxon_p": round(p_wil, 5),
    }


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


def render_figure(res: dict, out_path: Path) -> None:
    W, H = 2400, 1520
    bg = (247, 243, 235)
    card_bg = (253, 250, 244)
    border = (216, 209, 195)
    ink = (33, 30, 27)
    muted = (110, 102, 92)
    terra = (196, 74, 52)
    blue = (52, 114, 176)
    slate = (145, 138, 128)
    ochre = (194, 146, 72)

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    f_title = load_font(38, bold=True, serif=True)
    f_sub = load_font(18)
    f_h2 = load_font(22, bold=True)
    f_bold = load_font(15, bold=True)
    f_small = load_font(13)
    f_tiny = load_font(12)

    cal32 = res["calibration_audit"]["32"]
    cal28 = res["calibration_audit"]["28"]
    cal46 = res["calibration_audit"]["46"]
    draw.text((70, 34), "PHASE 2A · GEMMA 4 12B UNCENSORED · MIRRORED 2AFC PSYCHOPHYSICS (n=16 NEUTRAL PASSAGES)", fill=muted, font=f_small)
    draw.text((70, 66), "Causal Introspection of Code-Only Friction Vector (perp Sentiment & lm_head)", fill=ink, font=f_title)
    draw.text(
        (70, 116),
        f"Retained norm after Gram-Schmidt(Sentiment + {cal32['subspace_rank']-1} unembed dims): L28={cal28['retained_norm_frac']*100:.1f}%, L32={cal32['retained_norm_frac']*100:.1f}%, L46={cal46['retained_norm_frac']*100:.1f}%  |  Max unembed proj <= 2.5e-16",
        fill=muted,
        font=f_sub,
    )
    draw.line([(70, 150), (W - 70, 150)], fill=border, width=2)

    # Top card: Group bars across L32, L28_32, L46 at theta=0.14 and 0.22
    c1_y0, c1_y1 = 172, 930
    draw.rounded_rectangle([70, c1_y0, W - 70, c1_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.text((98, c1_y0 + 20), "A. Mirrored Log-Odds (Tension - Settled) Across Mid-Layers vs. L46 Pre-Output Control", fill=ink, font=f_h2)
    draw.text((98, c1_y0 + 50), "Positive = 'feels slightly off / in tension'  |  Negative = 'fits smoothly / settled'  |  Zero-shot code-only vector on 16 brand-new neutral passages", fill=muted, font=f_tiny)

    summ = res["summary"]
    none_m = summ["none"]["lo_mean"]
    none_s = summ["none"]["lo_sem"]

    # Gather all values for y bounds
    all_vals = [none_m - none_s, none_m + none_s]
    for lg in ["L32", "L28_32", "L46"]:
        for th in res["thetas"]:
            for dk in ["fc_minus", "sham", "fc_plus"]:
                c = summ[f"{lg}_th{th:.2f}_{dk}"]
                all_vals += [c["lo_mean"] - c["lo_sem"], c["lo_mean"] + c["lo_sem"]]
    y_min = min(-4.0, float(np.floor(min(all_vals) - 0.8)))
    y_max = max(4.0, float(np.ceil(max(all_vals) + 0.8)))

    bx0, by0, bx1, by1 = 160, c1_y0 + 110, W - 110, c1_y1 - 90
    draw.rectangle([bx0, by0, bx1, by1], outline=border, width=1)
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        val = y_min + frac * (y_max - y_min)
        yy = int(by1 - frac * (by1 - by0))
        draw.line([(bx0, yy), (bx1, yy)], fill=(235, 229, 218), width=1)
        draw.text((bx0 - 56, yy - 7), f"{val:+.1f}", fill=muted, font=f_tiny)

    # Zero line and None baseline line
    y_zero = int(by1 - (0.0 - y_min) / (y_max - y_min) * (by1 - by0))
    draw.line([(bx0, y_zero), (bx1, y_zero)], fill=slate, width=2)
    y_none = int(by1 - (none_m - y_min) / (y_max - y_min) * (by1 - by0))
    draw.line([(bx0, y_none), (bx1, y_none)], fill=(180, 172, 160), width=2)
    draw.text((bx1 - 155, y_none - 18), f"None = {none_m:+.2f}", fill=muted, font=f_tiny)

    groups = []
    for th in res["thetas"]:
        for lg in ["L32", "L28_32", "L46"]:
            groups.append((lg, th))

    gw = (bx1 - bx0) / len(groups)
    bar_cols = {"fc_minus": blue, "sham": ochre, "fc_plus": terra}
    bar_names = {"fc_minus": "Click (-)", "sham": "Sham (placebo)", "fc_plus": "Friction (+)"}

    for gi, (lg, th) in enumerate(groups):
        gx0 = bx0 + gi * gw + 26
        bw = (gw - 52) / 3.0
        draw.text((int(gx0 + (gw - 52) / 2 - 42), by1 + 12), f"{lg} (th={th:.2f})", fill=ink, font=f_bold)
        for bi, dk in enumerate(["fc_minus", "sham", "fc_plus"]):
            c = summ[f"{lg}_th{th:.2f}_{dk}"]
            m, s = c["lo_mean"], c["lo_sem"]
            x0 = int(gx0 + bi * bw + 4)
            x1 = int(gx0 + (bi + 1) * bw - 4)
            ym = int(by1 - (m - y_min) / (y_max - y_min) * (by1 - by0))
            top, bot = min(ym, y_zero), max(ym, y_zero)
            draw.rectangle([x0, top, x1, bot], fill=bar_cols[dk], outline=ink, width=1)
            # SEM whisker
            y_hi = int(by1 - (min(y_max, m + s) - y_min) / (y_max - y_min) * (by1 - by0))
            y_lo = int(by1 - (max(y_min, m - s) - y_min) / (y_max - y_min) * (by1 - by0))
            cx = (x0 + x1) // 2
            draw.line([(cx, y_hi), (cx, y_lo)], fill=ink, width=2)
            lbl_y = (y_hi - 18) if m >= 0 else (y_lo + 4)
            draw.text((cx - 18, lbl_y), f"{m:+.2f}", fill=ink, font=f_tiny)

    # Legend
    lx = bx0
    for dk in ["fc_minus", "sham", "fc_plus"]:
        draw.rectangle([lx, c1_y1 - 44, lx + 16, c1_y1 - 30], fill=bar_cols[dk], outline=ink)
        draw.text((lx + 24, c1_y1 - 45), bar_names[dk], fill=ink, font=f_small)
        lx += 180

    # Bottom cards: Sanity Check (left) and Paired Tests & L_mid vs L46 Table (right)
    c2_y0, c2_y1 = 954, H - 50
    draw.rounded_rectangle([70, c2_y0, 860, c2_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([890, c2_y0, W - 70, c2_y1], radius=16, fill=card_bg, outline=border, width=2)

    draw.text((98, c2_y0 + 20), "B. Unsteered Sanity Check (6 Prose EN Pairs)", fill=ink, font=f_h2)
    san = res["sanity_summary"]
    draw.text((98, c2_y0 + 54), f"Real Friction mean LO = {san['friction_mean']:+.3f} (p_tension={san['friction_p_mean']*100:.1f}%)", fill=terra, font=f_bold)
    draw.text((98, c2_y0 + 82), f"Real Click mean LO    = {san['click_mean']:+.3f} (p_tension={san['click_p_mean']*100:.1f}%)", fill=blue, font=f_bold)
    draw.text((98, c2_y0 + 110), f"Paired diff (F - C)   = {san['diff']['diff']:+.3f} ({san['diff']['n_pos']}/6 pairs, perm p={san['diff']['perm_p']:.4f})", fill=ink, font=f_small)
    for pi, sp in enumerate(res["sanity_pairs"]):
        yy = c2_y0 + 154 + pi * 34
        draw.text((98, yy), f"{sp['pair_id']}: Friction = {sp['friction']['lo_mirrored']:+.2f}   |   Click = {sp['click']['lo_mirrored']:+.2f}", fill=muted, font=f_small)

    draw.text((918, c2_y0 + 20), "C. Paired Contrasts (10,000 Permutations) & L_mid vs L46 Control", fill=ink, font=f_h2)
    tests = res["paired_tests"]
    rows = []
    for th in res["thetas"]:
        for lg in ["L32", "L28_32", "L46"]:
            k_pm = f"{lg}_th{th:.2f}_fc_plus_vs_fc_minus"
            k_ps = f"{lg}_th{th:.2f}_fc_plus_vs_sham"
            k_sn = f"{lg}_th{th:.2f}_sham_vs_none"
            t_pm, t_ps, t_sn = tests[k_pm], tests[k_ps], tests[k_sn]
            rows.append(
                f"{lg:6s} th={th:.2f} | F+ vs F-: d={t_pm['diff']:+.3f} (d'={t_pm['d_prime']:+.2f}, {t_pm['n_pos']}/16, p={t_pm['perm_p']:.4f}) | "
                f"F+ vs Sham: d={t_ps['diff']:+.3f} (p={t_ps['perm_p']:.4f}) | Sham-None={t_sn['diff']:+.2f} (p={t_sn['perm_p']:.3f})"
            )
    rows.append("---")
    for th in res["thetas"]:
        for lg in ["L32", "L28_32"]:
            h1 = res["head_to_head"][f"{lg}_vs_L46_th{th:.2f}_bipolar_diff"]
            h2 = res["head_to_head"][f"{lg}_vs_L46_th{th:.2f}_vs_sham_diff"]
            rows.append(
                f"Head-to-head {lg} vs L46 (th={th:.2f}): bipolar diff={h1['diff']:+.3f} ({h1['n_pos']}/16, p={h1['perm_p']:.4f})  |  vs-sham diff={h2['diff']:+.3f} (p={h2['perm_p']:.4f})"
            )
    for ri, rtxt in enumerate(rows):
        yy = c2_y0 + 68 + ri * 38
        if rtxt == "---":
            draw.line([(918, yy + 10), (W - 98, yy + 10)], fill=border, width=1)
        else:
            draw.text((918, yy), rtxt, fill=ink, font=f_small)

    img.save(out_path, format="PNG")
    print(f"[analyze_2a] Saved figure to {out_path}", flush=True)


def main() -> None:
    raw = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    thetas = raw["thetas"]
    layer_groups = list(raw["layer_groups"].keys())
    runs = raw["neutral_runs"]

    # Sanity check summary
    f_san = np.array([p["friction"]["lo_mirrored"] for p in raw["sanity_pairs"]])
    c_san = np.array([p["click"]["lo_mirrored"] for p in raw["sanity_pairs"]])
    fp_san = np.array([p["friction"]["p_tension"] for p in raw["sanity_pairs"]])
    cp_san = np.array([p["click"]["p_tension"] for p in raw["sanity_pairs"]])
    sanity_summary = {
        "friction_mean": round(float(f_san.mean()), 4),
        "click_mean": round(float(c_san.mean()), 4),
        "friction_p_mean": round(float(fp_san.mean()), 4),
        "click_p_mean": round(float(cp_san.mean()), 4),
        "diff": paired_perm_test(f_san, c_san, seed=11),
    }

    # Gather arrays per condition
    cond_names = list(runs[0]["conditions"].keys())
    arr_lo = {cn: np.array([r["conditions"][cn]["lo_mirrored"] for r in runs]) for cn in cond_names}
    arr_p = {cn: np.array([r["conditions"][cn]["p_tension"] for r in runs]) for cn in cond_names}

    summary = {}
    for cn in cond_names:
        v = arr_lo[cn]
        vp = arr_p[cn]
        summary[cn] = {
            "lo_mean": round(float(v.mean()), 4),
            "lo_sem": round(float(v.std(ddof=1) / np.sqrt(len(v))), 4),
            "p_mean": round(float(vp.mean()), 4),
            "p_sem": round(float(vp.std(ddof=1) / np.sqrt(len(vp))), 4),
        }

    paired_tests = {}
    seed_i = 100
    for th in thetas:
        for lg in layer_groups:
            fp = f"{lg}_th{th:.2f}_fc_plus"
            fm = f"{lg}_th{th:.2f}_fc_minus"
            sh = f"{lg}_th{th:.2f}_sham"
            for label, a, b in [
                (f"{lg}_th{th:.2f}_fc_plus_vs_fc_minus", fp, fm),
                (f"{lg}_th{th:.2f}_fc_plus_vs_sham", fp, sh),
                (f"{lg}_th{th:.2f}_fc_minus_vs_sham", fm, sh),
                (f"{lg}_th{th:.2f}_fc_plus_vs_none", fp, "none"),
                (f"{lg}_th{th:.2f}_fc_minus_vs_none", fm, "none"),
                (f"{lg}_th{th:.2f}_sham_vs_none", sh, "none"),
            ]:
                paired_tests[label] = paired_perm_test(arr_lo[a], arr_lo[b], seed=seed_i)
                seed_i += 1

    head_to_head = {}
    for th in thetas:
        l46_bip = arr_lo[f"L46_th{th:.2f}_fc_plus"] - arr_lo[f"L46_th{th:.2f}_fc_minus"]
        l46_shm = arr_lo[f"L46_th{th:.2f}_fc_plus"] - arr_lo[f"L46_th{th:.2f}_sham"]
        for lg in ["L32", "L28_32"]:
            lg_bip = arr_lo[f"{lg}_th{th:.2f}_fc_plus"] - arr_lo[f"{lg}_th{th:.2f}_fc_minus"]
            lg_shm = arr_lo[f"{lg}_th{th:.2f}_fc_plus"] - arr_lo[f"{lg}_th{th:.2f}_sham"]
            head_to_head[f"{lg}_vs_L46_th{th:.2f}_bipolar_diff"] = paired_perm_test(lg_bip, l46_bip, seed=seed_i)
            seed_i += 1
            head_to_head[f"{lg}_vs_L46_th{th:.2f}_vs_sham_diff"] = paired_perm_test(lg_shm, l46_shm, seed=seed_i)
            seed_i += 1

    res = {
        "thetas": thetas,
        "layer_groups": layer_groups,
        "calibration_audit": raw["calibration_audit"],
        "sanity_summary": sanity_summary,
        "sanity_pairs": raw["sanity_pairs"],
        "summary": summary,
        "paired_tests": paired_tests,
        "head_to_head": head_to_head,
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

    md = [
        "# Phase 2A Results — Mirrored 2AFC Causal Introspection (`Gemma 4 12B`)",
        "",
        "## 1. Calibration Audit (Code-only Friction vector perp Sentiment & Target Unembeddings)",
    ]
    for lid, ca in raw["calibration_audit"].items():
        md.append(
            f"- `L{lid}`: subspace rank={ca['subspace_rank']}, retained_norm={ca['retained_norm_frac']:.4f}, "
            f"cos(clean, raw)={ca['cos_clean_with_code_raw']:.4f}, max|unembed@u|={ca['max_abs_unembed_proj']}"
        )

    md += [
        "",
        "## 2. Unsteered Sanity Check (6 real `prose_en` pairs)",
        f"- Friction mean LO = `{sanity_summary['friction_mean']:+.3f}` (p_tension={sanity_summary['friction_p_mean']*100:.1f}%)",
        f"- Click mean LO = `{sanity_summary['click_mean']:+.3f}` (p_tension={sanity_summary['click_p_mean']*100:.1f}%)",
        f"- Paired diff = `{sanity_summary['diff']['diff']:+.3f}` ({sanity_summary['diff']['n_pos']}/6, perm p={sanity_summary['diff']['perm_p']:.4f})",
        "",
        f"## 3. Neutral Passages (n=16, None baseline LO = `{summary['none']['lo_mean']:+.3f}` ± `{summary['none']['lo_sem']:.3f}`, p_tension = `{summary['none']['p_mean']*100:.1f}%`)",
        "| Layer Group | Theta | Click (-) LO | Sham LO | Friction (+) LO | F+ vs F- (diff, d', p) | F+ vs Sham (diff, d', p) | Sham vs None (p) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for th in thetas:
        for lg in layer_groups:
            fm = summary[f"{lg}_th{th:.2f}_fc_minus"]
            sh = summary[f"{lg}_th{th:.2f}_sham"]
            fp = summary[f"{lg}_th{th:.2f}_fc_plus"]
            t_pm = paired_tests[f"{lg}_th{th:.2f}_fc_plus_vs_fc_minus"]
            t_ps = paired_tests[f"{lg}_th{th:.2f}_fc_plus_vs_sham"]
            t_sn = paired_tests[f"{lg}_th{th:.2f}_sham_vs_none"]
            md.append(
                f"| {lg} | {th:.2f} | {fm['lo_mean']:+.3f} ({fm['p_mean']*100:.1f}%) | {sh['lo_mean']:+.3f} ({sh['p_mean']*100:.1f}%) | "
                f"{fp['lo_mean']:+.3f} ({fp['p_mean']*100:.1f}%) | {t_pm['diff']:+.3f}, d'={t_pm['d_prime']:+.2f}, p={t_pm['perm_p']:.4f} | "
                f"{t_ps['diff']:+.3f}, d'={t_ps['d_prime']:+.2f}, p={t_ps['perm_p']:.4f} | {t_sn['diff']:+.3f} (p={t_sn['perm_p']:.4f}) |"
            )

    md += ["", "## 4. Head-to-Head (`L_mid` vs `L46` Pre-Output Control)"]
    for k, v in head_to_head.items():
        md.append(f"- `{k}`: diff = **{v['diff']:+.3f}** (d'={v['d_prime']:+.2f}, {v['n_pos']}/16, perm p = {v['perm_p']:.4f})")

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    render_figure(res, OUT_PNG)
    print("\n".join(md))


if __name__ == "__main__":
    main()
