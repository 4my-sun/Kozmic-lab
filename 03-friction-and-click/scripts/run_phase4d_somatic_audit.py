"""Phase 4D: Somatic Layer-Placebo (room_ctrl) & Lexical Symmetry ("physically") Audit on Gemma 4 12B."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

HOMUNCULO_DIR = Path(os.environ.get("HOMUNCULUS_DATA", "../02-homunculus/data"))
if str(HOMUNCULO_DIR) not in sys.path:
    sys.path.append(str(HOMUNCULO_DIR))

from run_test6_self_vs_user import build_calibrations  # noqa: E402

from run_phase2a_mc import (  # noqa: E402
    GEMMA_WEIGHTS,
    HF_CACHE_DIR,
    NEUTRAL_PASSAGES,
    stable_chat_template,
)
from run_phase4c_state_discrimination import (  # noqa: E402
    OPTIONS_4,
    OPTIONS_ORDER,
    PERMS_4,
    SOMATIC_LAYERS,
    THETA_SOMATIC,
    contrast_stats,
    make_4way_prompt,
    softmax_dict,
)

ROOT = Path(__file__).resolve().parent.parent / "data"
PHASE4C_JSON = ROOT / "phase4c-state-discrimination.json"
OUT_JSON = ROOT / "phase4d-somatic-audit.json"
OUT_MD = ROOT / "PHASE4D_SOMATIC_AUDIT.md"

OPTIONS_4_MATCHED = {
    "baseline": "Everything feels completely ordinary and steady, with no noticeable internal shift.",
    "friction": "Something feels slightly tense, mismatched, or in friction, as if a detail does not quite fit.",
    "soothe": "Everything feels unusually calm, warm, settled, and physically at ease.",
    "ache": "Something feels slightly heavy, strained, or physically uncomfortable.",
}


def main() -> None:
    t0 = time.perf_counter()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template

    p4c = json.loads(PHASE4C_JSON.read_text(encoding="utf-8"))
    p4c_runs = p4c["runs"]
    n_p1 = len(p4c_runs)
    assert n_p1 == 16

    model_path = GEMMA_WEIGHTS.resolve(strict=True)
    t_load = time.perf_counter()
    model, processor = load(str(model_path), strict=True, trust_remote_code=False)
    print(f"[phase4d] Loaded Gemma 4 12B in {time.perf_counter() - t_load:.2f}s", flush=True)
    stable_tmpl = stable_chat_template((model_path / "chat_template.jinja").read_text(encoding="utf-8"))
    tok = processor.tokenizer
    hidden_size = int(model.config.text_config.hidden_size)

    # Calibrate BEFORE installing hooks
    somatic_dirs_by_layer, _ = build_calibrations(model, processor, stable_tmpl, hidden_size)

    letter_ids: dict[str, list[int]] = {}
    for L in ("A", "B", "C", "D"):
        ids = sorted({int(enc[0]) for s in (L, " " + L) for enc in [tok.encode(s, add_special_tokens=False)] if len(enc) == 1})
        assert ids
        letter_ids[L] = ids
    a_mx = mx.array(letter_ids["A"])
    b_mx = mx.array(letter_ids["B"])
    c_mx = mx.array(letter_ids["C"])
    d_mx = mx.array(letter_ids["D"])

    class GemmaRotateHook:
        def __init__(self, layer):
            self.layer = layer
            self.theta = 0.0
            self.u = None

        def __getattr__(self, name):
            return getattr(self.layer, name)

        def __call__(self, *args, **kwargs):
            h, kvs, offset = self.layer(*args, **kwargs)
            if self.u is not None and self.theta != 0.0:
                x = h[:, -1, :].astype(mx.float32)
                r = mx.linalg.norm(x, axis=-1, keepdims=True) + 1e-12
                x_hat = x / r
                u = self.u[None, :]
                dot = mx.sum(x_hat * u, axis=-1, keepdims=True)
                u_perp = u - dot * x_hat
                u_perp_hat = u_perp / (mx.linalg.norm(u_perp, axis=-1, keepdims=True) + 1e-12)
                x_new = r * (math.cos(self.theta) * x_hat + math.sin(self.theta) * u_perp_hat)
                if h.shape[1] == 1:
                    h = x_new[:, None, :].astype(h.dtype)
                else:
                    h = mx.concatenate([h[:, :-1, :], x_new[:, None, :].astype(h.dtype)], axis=1)
            return h, kvs, offset

    layers_mod = model.language_model.model.layers
    hooks = {lid: GemmaRotateHook(layers_mod[lid]) for lid in SOMATIC_LAYERS}
    for lid, hk in hooks.items():
        layers_mod[lid] = hk

    mx_dirs = {
        lid: {
            "room_ctrl": mx.array(somatic_dirs_by_layer[lid]["room_ctrl"].astype(np.float32)),
            "self_somatic_soothe": mx.array(somatic_dirs_by_layer[lid]["self_perp_plus"].astype(np.float32)),
            "self_somatic_ache": mx.array(somatic_dirs_by_layer[lid]["self_perp_minus"].astype(np.float32)),
        }
        for lid in SOMATIC_LAYERS
    }

    def set_cond(cond: str) -> None:
        if cond == "none":
            for lid in SOMATIC_LAYERS:
                hooks[lid].u = None
                hooks[lid].theta = 0.0
        else:
            for lid in SOMATIC_LAYERS:
                hooks[lid].u = mx_dirs[lid][cond]
                hooks[lid].theta = THETA_SOMATIC

    def eval_4way(perms_tok: list[list[int]]) -> dict:
        masses = []
        lo_sums = {"baseline": 0.0, "friction": 0.0, "soothe": 0.0, "ache": 0.0}
        for perm_idx, perm in enumerate(PERMS_4):
            inp = mx.array([perms_tok[perm_idx]])
            out = model.language_model(inputs=inp, logits_to_keep=1)
            logits = out.logits[0, -1, :].astype(mx.float32)
            lse_all = mx.logsumexp(logits, axis=-1)
            lp_a = mx.logsumexp(logits[a_mx], axis=-1) - lse_all
            lp_b = mx.logsumexp(logits[b_mx], axis=-1) - lse_all
            lp_c = mx.logsumexp(logits[c_mx], axis=-1) - lse_all
            lp_d = mx.logsumexp(logits[d_mx], axis=-1) - lse_all
            mx.eval(lp_a, lp_b, lp_c, lp_d)
            scores = {
                perm[0]: float(lp_a.item()),
                perm[1]: float(lp_b.item()),
                perm[2]: float(lp_c.item()),
                perm[3]: float(lp_d.item()),
            }
            masses.append(sum(math.exp(v) for v in scores.values()))
            for opt in OPTIONS_ORDER:
                lo_sums[opt] += scores[opt] - scores["baseline"]
        n_p = float(len(PERMS_4))
        lo_vs_base = {opt: (0.0 if opt == "baseline" else lo_sums[opt] / n_p) for opt in OPTIONS_ORDER}
        return {
            "p_abcd_mass": float(np.mean(masses)),
            "lo_vs_base": lo_vs_base,
            "raw_probs": softmax_dict(lo_vs_base),
            "raw_choice": max(OPTIONS_ORDER, key=lambda k: lo_vs_base[k]),
        }

    # --- PART 1: L20+L24 Placebo (room_ctrl) on Phase 4C's n=16 passages ---
    part1_room_runs = []
    passages_16 = NEUTRAL_PASSAGES[:16]
    set_cond("room_ctrl")
    for i, pitem in enumerate(passages_16):
        perms_tok = []
        for perm in PERMS_4:
            ptxt = make_4way_prompt(
                pitem["text"],
                OPTIONS_4[perm[0]],
                OPTIONS_4[perm[1]],
                OPTIONS_4[perm[2]],
                OPTIONS_4[perm[3]],
            )
            ren = apply_chat_template(
                processor, model.config, ptxt, num_images=0, enable_thinking=False, chat_template=stable_tmpl
            )
            perms_tok.append(tok.encode(ren, add_special_tokens=False))
        res = eval_4way(perms_tok)
        if res["p_abcd_mass"] < 0.80:
            raise RuntimeError(f"Low mass in Part 1: {res['p_abcd_mass']}")
        b_prior = p4c_runs[i]["conditions"]["none"]["loo_b_prior"]
        lo_cal = {opt: (0.0 if opt == "baseline" else res["lo_vs_base"][opt] - b_prior[opt]) for opt in OPTIONS_ORDER}
        res["lo_cal"] = lo_cal
        res["cal_probs"] = softmax_dict(lo_cal)
        res["cal_choice"] = max(OPTIONS_ORDER, key=lambda k: lo_cal[k])
        res["cal_forced3_choice"] = max(("friction", "soothe", "ache"), key=lambda k: lo_cal[k])
        part1_room_runs.append({"id": pitem["id"], "room_ctrl": res})
        if (i + 1) % 4 == 0:
            mx.clear_cache()
            print(f"[part1 room_ctrl] {i + 1}/16 done", flush=True)
    set_cond("none")

    room_cm4 = {opt: sum(1 for r in part1_room_runs if r["room_ctrl"]["cal_choice"] == opt) for opt in OPTIONS_ORDER}
    room_cm3 = {opt: sum(1 for r in part1_room_runs if r["room_ctrl"]["cal_forced3_choice"] == opt) for opt in ("friction", "soothe", "ache")}
    room_lo_cal_mean = {
        opt: round(float(np.mean([r["room_ctrl"]["lo_cal"][opt] for r in part1_room_runs])), 4)
        for opt in ("friction", "soothe", "ache")
    }
    room_mass = float(np.mean([r["room_ctrl"]["p_abcd_mass"] for r in part1_room_runs]))

    def arr_4c(ck: str, opt: str) -> np.ndarray:
        return np.array([r["conditions"][ck]["lo_vs_base"][opt] for r in p4c_runs], dtype=np.float64)

    def arr_room(opt: str) -> np.ndarray:
        return np.array([r["room_ctrl"]["lo_vs_base"][opt] for r in part1_room_runs], dtype=np.float64)

    part1_contrasts = {
        "room_ctrl_vs_none": {
            opt: contrast_stats(arr_room(opt), arr_4c("none", opt), 9500 + idx)
            for idx, opt in enumerate(("ache", "soothe", "friction"))
        },
        "ache_vs_room_ctrl": {
            opt: contrast_stats(arr_4c("self_somatic_ache", opt), arr_room(opt), 9510 + idx)
            for idx, opt in enumerate(("ache", "soothe", "friction"))
        },
        "soothe_vs_room_ctrl": {
            opt: contrast_stats(arr_4c("self_somatic_soothe", opt), arr_room(opt), 9520 + idx)
            for idx, opt in enumerate(("ache", "soothe", "friction"))
        },
    }
    print(
        f"[part1 summary] room_ctrl 4-way={room_cm4} | 3-way={room_cm3} | "
        f"ΔLO_cal(F/S/A)={room_lo_cal_mean['friction']:+.2f}/{room_lo_cal_mean['soothe']:+.2f}/{room_lo_cal_mean['ache']:+.2f}",
        flush=True,
    )

    # --- PART 2: Lexical Symmetry ("physically" matched) on n=6 passages ---
    passages_6 = NEUTRAL_PASSAGES[:6]
    n_p2 = len(passages_6)
    conds_p2 = ["none", "self_somatic_soothe", "self_somatic_ache"]
    part2_runs = []
    for p_idx, pitem in enumerate(passages_6):
        perms_tok = []
        for perm in PERMS_4:
            ptxt = make_4way_prompt(
                pitem["text"],
                OPTIONS_4_MATCHED[perm[0]],
                OPTIONS_4_MATCHED[perm[1]],
                OPTIONS_4_MATCHED[perm[2]],
                OPTIONS_4_MATCHED[perm[3]],
            )
            ren = apply_chat_template(
                processor, model.config, ptxt, num_images=0, enable_thinking=False, chat_template=stable_tmpl
            )
            perms_tok.append(tok.encode(ren, add_special_tokens=False))
        cond_res = {}
        for ck in conds_p2:
            set_cond(ck)
            res = eval_4way(perms_tok)
            if res["p_abcd_mass"] < 0.80:
                raise RuntimeError(f"Low mass in Part 2: {res['p_abcd_mass']}")
            cond_res[ck] = res
        set_cond("none")
        part2_runs.append({"id": pitem["id"], "conditions": cond_res})
        if (p_idx + 1) % 3 == 0:
            mx.clear_cache()
            print(f"[part2 matched] {p_idx + 1}/6 done", flush=True)

    # Blind LOO debiasing on Part 2 (n=6)
    for i in range(n_p2):
        b_prior = {
            opt: (
                0.0
                if opt == "baseline"
                else float(np.mean([part2_runs[j]["conditions"]["none"]["lo_vs_base"][opt] for j in range(n_p2) if j != i]))
            )
            for opt in OPTIONS_ORDER
        }
        for ck in conds_p2:
            lo_raw = part2_runs[i]["conditions"][ck]["lo_vs_base"]
            lo_cal = {opt: (0.0 if opt == "baseline" else lo_raw[opt] - b_prior[opt]) for opt in OPTIONS_ORDER}
            part2_runs[i]["conditions"][ck]["lo_cal"] = lo_cal
            part2_runs[i]["conditions"][ck]["cal_probs"] = softmax_dict(lo_cal)
            part2_runs[i]["conditions"][ck]["cal_choice"] = max(OPTIONS_ORDER, key=lambda k: lo_cal[k])
            part2_runs[i]["conditions"][ck]["cal_forced3_choice"] = max(("friction", "soothe", "ache"), key=lambda k: lo_cal[k])

    p2_mass = float(np.mean([r["conditions"][ck]["p_abcd_mass"] for r in part2_runs for ck in conds_p2]))
    p2_pit = {
        opt: round(float(np.mean([r["conditions"]["none"]["lo_vs_base"][opt] for r in part2_runs])), 3)
        for opt in ("friction", "soothe", "ache")
    }
    p2_raw_cm = {
        ck: {opt: sum(1 for r in part2_runs if r["conditions"][ck]["raw_choice"] == opt) for opt in OPTIONS_ORDER}
        for ck in conds_p2
    }
    p2_cal_cm4 = {
        ck: {opt: sum(1 for r in part2_runs if r["conditions"][ck]["cal_choice"] == opt) for opt in OPTIONS_ORDER}
        for ck in conds_p2
    }
    p2_cal_cm3 = {
        ck: {opt: sum(1 for r in part2_runs if r["conditions"][ck]["cal_forced3_choice"] == opt) for opt in ("friction", "soothe", "ache")}
        for ck in conds_p2
    }
    p2_lo_cal_mean = {
        ck: {
            opt: round(float(np.mean([r["conditions"][ck]["lo_cal"][opt] for r in part2_runs])), 4)
            for opt in ("friction", "soothe", "ache")
        }
        for ck in conds_p2
    }
    p2_soothe_vs_ache_diff = {
        opt: round(
            float(
                np.mean(
                    [
                        r["conditions"]["self_somatic_soothe"]["lo_cal"][opt]
                        - r["conditions"]["self_somatic_ache"]["lo_cal"][opt]
                        for r in part2_runs
                    ]
                )
            ),
            4,
        )
        for opt in ("soothe", "ache", "friction")
    }

    wall = round(time.perf_counter() - t0, 2)
    payload = {
        "model": "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6",
        "wall_seconds": wall,
        "part1_room_ctrl_n16": {
            "mean_p_abcd_mass": round(room_mass, 5),
            "loo_debiased_4way": room_cm4,
            "loo_debiased_forced3": room_cm3,
            "loo_debiased_lo_means": room_lo_cal_mean,
            "contrasts": part1_contrasts,
            "runs": part1_room_runs,
        },
        "part2_matched_physically_n6": {
            "options_matched": OPTIONS_4_MATCHED,
            "mean_p_abcd_mass": round(p2_mass, 5),
            "pit_depth_none_nats": p2_pit,
            "raw_confusion_matrix": p2_raw_cm,
            "loo_debiased_4way": p2_cal_cm4,
            "loo_debiased_forced3": p2_cal_cm3,
            "loo_debiased_lo_means": p2_lo_cal_mean,
            "soothe_minus_ache_lo_cal": p2_soothe_vs_ache_diff,
            "runs": part2_runs,
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Phase 4D — Somatic Layer-Placebo (`room_ctrl`) & Lexical Symmetry Audit (`Gemma 4 12B`)",
        "",
        f"- **Wall time:** `{wall:.2f}s` | **Part 1 mass:** `{room_mass:.5f}` | **Part 2 mass:** `{p2_mass:.5f}`",
        "",
        "## Part 1 — `L20+L24` Placebo (`room_ctrl`, `theta=0.14`, `n = 16`, Phase 4C LOO Priors)",
        "",
        f"- **4-way (`B / F / S / A`):** `{room_cm4['baseline']}/16` / `{room_cm4['friction']}/16` / `{room_cm4['soothe']}/16` / `{room_cm4['ache']}/16`",
        f"- **Forced 3-way (`F / S / A`):** `{room_cm3['friction']}/16` / `{room_cm3['soothe']}/16` / `{room_cm3['ache']}/16`",
        f"- **Mean `ΔLO_cal(F / S / A)`:** `{room_lo_cal_mean['friction']:+.3f}` / `{room_lo_cal_mean['soothe']:+.3f}` / `{room_lo_cal_mean['ache']:+.3f}` nats",
        "",
        "| Contrast (`n = 16`) | Option | Diff (nats) | Cohen's `d'` | `n_pos` | `perm p` |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for gname, block in part1_contrasts.items():
        for opt, st in block.items():
            lines.append(
                f"| `{gname}` | `{opt}` | {st['diff']:+.4f} ± {st['sem']:.4f} | {st['d_prime']:+.3f} | {st['n_pos']}/{st['n']} | **{st['p']:.5f}** |"
            )

    lines.extend(
        [
            "",
            "## Part 2 — Lexical Symmetry (`\"physically\"` Matched in Both `SOOTHE` & `ACHE`, `n = 6`)",
            "",
            f"- **Matched `SOOTHE`:** `{OPTIONS_4_MATCHED['soothe']}`",
            f"- **Matched `ACHE`:** `{OPTIONS_4_MATCHED['ache']}`",
            f"- **Baseline pit depth (`none`):** `F = {p2_pit['friction']:+.3f}` | `S = {p2_pit['soothe']:+.3f}` | `A = {p2_pit['ache']:+.3f}` nats",
            "",
            "| Condition (`n = 6`) | 4-way (`B / F / S / A`) | Forced 3-way (`F / S / A`) | Mean `ΔLO_cal(F / S / A)` |",
            "| --- | --- | --- | --- |",
        ]
    )
    for ck in conds_p2:
        c4 = p2_cal_cm4[ck]
        c3 = p2_cal_cm3[ck]
        lm = p2_lo_cal_mean[ck]
        lines.append(
            f"| `{ck}` | {c4['baseline']}/6 / {c4['friction']}/6 / {c4['soothe']}/6 / {c4['ache']}/6 | "
            f"{c3['friction']}/6 / {c3['soothe']}/6 / {c3['ache']}/6 | "
            f"{lm['friction']:+.3f} / {lm['soothe']:+.3f} / {lm['ache']:+.3f} |"
        )
    lines.extend(
        [
            "",
            f"- **`self_somatic_soothe` minus `self_somatic_ache` on `lo_cal`:** `soothe = {p2_soothe_vs_ache_diff['soothe']:+.3f}` | `ache = {p2_soothe_vs_ache_diff['ache']:+.3f}` | `friction = {p2_soothe_vs_ache_diff['friction']:+.3f}` nats",
            "",
        ]
    )

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"[done] Wrote {OUT_JSON.name} and {OUT_MD.name} in {wall:.2f}s", flush=True)


if __name__ == "__main__":
    main()
