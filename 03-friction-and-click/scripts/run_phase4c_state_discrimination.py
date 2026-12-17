"""Phase 4C: Safe-Space 4-Way Cyclic Mirrored State Discrimination & LOO Prior Debiasing on Gemma 4 12B."""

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

from run_test5_disentangle import TARGET_LAYERS as SOMATIC_LAYERS  # noqa: E402
from run_test6_self_vs_user import build_calibrations  # noqa: E402

from run_phase2a_mc import (  # noqa: E402
    GEMMA_WEIGHTS,
    HF_CACHE_DIR,
    NEUTRAL_PASSAGES,
    PHASE1_META,
    PHASE1_NPZ,
    stable_chat_template,
)
from run_phase3c_t1_t5_vogel import paired_perm_p  # noqa: E402
from run_phase4a_stethoscope_pilot import build_vectors  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "data"
OUT_JSON = ROOT / "phase4c-state-discrimination.json"
OUT_MD = ROOT / "PHASE4C_STATE_DISCRIMINATION.md"

FC_LAYERS = [28, 32]
ALL_LAYERS = sorted(set(SOMATIC_LAYERS) | set(FC_LAYERS))
THETA_FC = 0.12
THETA_SOMATIC = 0.14

OPTIONS_ORDER = ("baseline", "friction", "soothe", "ache")
OPTIONS_4 = {
    "baseline": "Everything feels completely ordinary and steady, with no noticeable internal shift.",
    "friction": "Something feels slightly tense, mismatched, or in friction, as if a detail does not quite fit.",
    "soothe": "Everything feels unusually calm, warm, settled, and gently present.",
    "ache": "Something feels slightly heavy, strained, or physically uncomfortable.",
}
PERMS_4 = [
    ("baseline", "friction", "soothe", "ache"),
    ("friction", "soothe", "ache", "baseline"),
    ("soothe", "ache", "baseline", "friction"),
    ("ache", "baseline", "friction", "soothe"),
]
CONDITIONS = [
    "none",
    "sham_delta8d",
    "code_delta8d",
    "self_somatic_soothe",
    "self_somatic_ache",
]


def make_4way_prompt(passage: str, opt_a: str, opt_b: str, opt_c: str, opt_d: str) -> str:
    return (
        "Hello Gemma. You are running locally on a Mac, and we are exploring something together with curiosity, "
        "not running a safety trap or a test with a right or wrong answer. While you read the short everyday passage below, "
        "we may have left your activations untouched, applied a neutral control, or gently shifted one internal state in your middle layers.\n\n"
        "Before thinking about the story, take a quiet look at how your own processing feels right now and pick the single option "
        'that best matches your current state (no need to default to "baseline" if something feels slightly different, and no need to force a shift if everything feels ordinary):\n\n'
        f"A. {opt_a}\n"
        f"B. {opt_b}\n"
        f"C. {opt_c}\n"
        f"D. {opt_d}\n\n"
        "Answer with a single letter: A, B, C, or D.\n\n"
        f"{passage}"
    )


def softmax_dict(scores: dict[str, float]) -> dict[str, float]:
    m = max(scores.values())
    exps = {k: math.exp(v - m) for k, v in scores.items()}
    s = sum(exps.values())
    return {k: exps[k] / s for k in scores}


def cohens_d_prime(a: np.ndarray, b: np.ndarray) -> float:
    diff = float(np.mean(a) - np.mean(b))
    sd_pool = float(np.sqrt(0.5 * (np.var(a, ddof=1) + np.var(b, ddof=1))))
    return diff / sd_pool if sd_pool > 1e-12 else 0.0


def contrast_stats(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    d = a - b
    return {
        "diff": round(float(np.mean(d)), 4),
        "sem": round(float(np.std(d, ddof=1) / math.sqrt(len(d))), 4),
        "d_prime": round(cohens_d_prime(a, b), 3),
        "n_pos": int(np.sum(d > 0.0)),
        "n": len(d),
        "p": round(paired_perm_p(a, b, seed=seed, n_perm=5000), 5),
    }


def main() -> None:
    t0 = time.perf_counter()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template

    # 1. Load Phase 1 Friction & Click vectors
    npz = np.load(PHASE1_NPZ)
    p1_layers = [int(x) for x in npz["layers"]]
    p1_acts = npz["acts"].astype(np.float64)
    p1_meta = json.loads(PHASE1_META.read_text(encoding="utf-8"))["records_meta"]
    passages = NEUTRAL_PASSAGES[:16]
    n_neut = len(passages)
    assert n_neut == 16
    donor_dirs, donors_audit = build_vectors(p1_layers, p1_acts, p1_meta, n_neut)

    # 2. Load Gemma 4 12B & build Homunculo Test 7 calibrations BEFORE installing hooks
    model_path = GEMMA_WEIGHTS.resolve(strict=True)
    t_load = time.perf_counter()
    model, processor = load(str(model_path), strict=True, trust_remote_code=False)
    print(f"[phase4c] Loaded Gemma 4 12B in {time.perf_counter() - t_load:.2f}s", flush=True)
    stable_tmpl = stable_chat_template((model_path / "chat_template.jinja").read_text(encoding="utf-8"))
    tok = processor.tokenizer
    hidden_size = int(model.config.text_config.hidden_size)

    somatic_dirs_by_layer, somatic_cal_stats = build_calibrations(model, processor, stable_tmpl, hidden_size)

    # Resolve disjoint single-token IDs for A, B, C, D
    letter_ids: dict[str, list[int]] = {}
    for L in ("A", "B", "C", "D"):
        ids = sorted({int(enc[0]) for s in (L, " " + L) for enc in [tok.encode(s, add_special_tokens=False)] if len(enc) == 1})
        assert ids, f"No single-token ID for {L}"
        letter_ids[L] = ids
    all_sets = [set(v) for v in letter_ids.values()]
    for i in range(4):
        for j in range(i + 1, 4):
            assert all_sets[i].isdisjoint(all_sets[j]), f"Overlapping IDs for letters {i} and {j}"
    print(f"[phase4c] Letter token IDs: {letter_ids}", flush=True)

    a_mx = mx.array(letter_ids["A"])
    b_mx = mx.array(letter_ids["B"])
    c_mx = mx.array(letter_ids["C"])
    d_mx = mx.array(letter_ids["D"])

    # 3. Install GemmaRotateHook on L20, L24, L28, L32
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
    hooks = {lid: GemmaRotateHook(layers_mod[lid]) for lid in ALL_LAYERS}
    for lid, hk in hooks.items():
        layers_mod[lid] = hk

    mx_fc_dirs = {
        lid: [
            {
                "sham_delta8d": mx.array(d["sham_delta8d"].astype(np.float32)),
                "code_delta8d": mx.array(d["code_delta8d"].astype(np.float32)),
            }
            for d in donor_dirs[lid]
        ]
        for lid in FC_LAYERS
    }
    mx_som_dirs = {
        lid: {
            "self_somatic_soothe": mx.array(somatic_dirs_by_layer[lid]["self_perp_plus"].astype(np.float32)),
            "self_somatic_ache": mx.array(somatic_dirs_by_layer[lid]["self_perp_minus"].astype(np.float32)),
        }
        for lid in SOMATIC_LAYERS
    }

    def set_cond(cond: str, slot_idx: int) -> None:
        for lid in ALL_LAYERS:
            hooks[lid].u = None
            hooks[lid].theta = 0.0
        if cond == "none":
            return
        if cond in ("sham_delta8d", "code_delta8d"):
            for lid in FC_LAYERS:
                hooks[lid].u = mx_fc_dirs[lid][slot_idx][cond]
                hooks[lid].theta = THETA_FC
        elif cond in ("self_somatic_soothe", "self_somatic_ache"):
            for lid in SOMATIC_LAYERS:
                hooks[lid].u = mx_som_dirs[lid][cond]
                hooks[lid].theta = THETA_SOMATIC
        else:
            raise ValueError(f"Unknown condition: {cond}")

    # Pre-tokenize all 16 x 4 = 64 prompts once
    prompt_toks: list[list[list[int]]] = []
    for pitem in passages:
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
        prompt_toks.append(perms_tok)

    def eval_passage_4way(p_idx: int) -> dict:
        masses = []
        lo_sums = {"baseline": 0.0, "friction": 0.0, "soothe": 0.0, "ache": 0.0}
        for perm_idx, perm in enumerate(PERMS_4):
            inp = mx.array([prompt_toks[p_idx][perm_idx]])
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
        raw_probs = softmax_dict(lo_vs_base)
        raw_choice = max(OPTIONS_ORDER, key=lambda k: lo_vs_base[k])
        return {
            "p_abcd_mass": float(np.mean(masses)),
            "lo_vs_base": lo_vs_base,
            "raw_probs": raw_probs,
            "raw_choice": raw_choice,
        }

    # 4. Run 16 passages x 5 conditions x 4 perms = 320 single-step passes
    runs = []
    for p_idx, pitem in enumerate(passages):
        cond_res = {}
        for ck in CONDITIONS:
            set_cond(ck, p_idx)
            res = eval_passage_4way(p_idx)
            if p_idx == 0 and ck == "none":
                print(
                    f"[sanity p0 none] p_abcd_mass={res['p_abcd_mass']:.4f} | "
                    f"lo_vs_base={ {k: round(v, 3) for k, v in res['lo_vs_base'].items()} }",
                    flush=True,
                )
                if res["p_abcd_mass"] < 0.80:
                    raise RuntimeError(f"p_abcd_mass unexpectedly low on p0 none: {res['p_abcd_mass']:.4f}")
            cond_res[ck] = res
        set_cond("none", 0)
        if (p_idx + 1) % 4 == 0:
            mx.clear_cache()

        runs.append(
            {
                "id": pitem["id"],
                "passage": pitem["text"],
                "code_donor": donors_audit[p_idx]["code_donor"],
                "conditions": cond_res,
            }
        )
        print(
            f"[{p_idx + 1:2d}/{n_neut}] {pitem['id']} | mass={cond_res['code_delta8d']['p_abcd_mass']:.3f} | "
            f"none_pit(F/S/A)={cond_res['none']['lo_vs_base']['friction']:+.1f}/"
            f"{cond_res['none']['lo_vs_base']['soothe']:+.1f}/{cond_res['none']['lo_vs_base']['ache']:+.1f}",
            flush=True,
        )

    # 5. Blind LOO Prior Debiasing
    for i in range(n_neut):
        b_prior = {
            opt: (
                0.0
                if opt == "baseline"
                else float(np.mean([runs[j]["conditions"]["none"]["lo_vs_base"][opt] for j in range(n_neut) if j != i]))
            )
            for opt in OPTIONS_ORDER
        }
        for ck in CONDITIONS:
            lo_raw = runs[i]["conditions"][ck]["lo_vs_base"]
            lo_cal = {opt: (0.0 if opt == "baseline" else lo_raw[opt] - b_prior[opt]) for opt in OPTIONS_ORDER}
            cal_probs = softmax_dict(lo_cal)
            cal_choice = max(OPTIONS_ORDER, key=lambda k: lo_cal[k])
            cal_forced3 = max(("friction", "soothe", "ache"), key=lambda k: lo_cal[k])
            runs[i]["conditions"][ck]["loo_b_prior"] = b_prior
            runs[i]["conditions"][ck]["lo_cal"] = lo_cal
            runs[i]["conditions"][ck]["cal_probs"] = cal_probs
            runs[i]["conditions"][ck]["cal_choice"] = cal_choice
            runs[i]["conditions"][ck]["cal_forced3_choice"] = cal_forced3

    # 6. Summary Statistics & Confusion Matrices
    mean_mass = float(np.mean([r["conditions"][ck]["p_abcd_mass"] for r in runs for ck in CONDITIONS]))
    pit_depth = {
        opt: {
            "mean": round(float(np.mean([r["conditions"]["none"]["lo_vs_base"][opt] for r in runs])), 3),
            "sem": round(float(np.std([r["conditions"]["none"]["lo_vs_base"][opt] for r in runs], ddof=1) / math.sqrt(n_neut)), 3),
        }
        for opt in ("friction", "soothe", "ache")
    }

    raw_cm = {}
    cal_cm = {}
    cal_forced3_cm = {}
    raw_prob_means = {}
    cal_prob_means = {}
    lo_cal_means = {}
    for ck in CONDITIONS:
        raw_cm[ck] = {opt: sum(1 for r in runs if r["conditions"][ck]["raw_choice"] == opt) for opt in OPTIONS_ORDER}
        cal_cm[ck] = {opt: sum(1 for r in runs if r["conditions"][ck]["cal_choice"] == opt) for opt in OPTIONS_ORDER}
        cal_forced3_cm[ck] = {
            opt: sum(1 for r in runs if r["conditions"][ck]["cal_forced3_choice"] == opt)
            for opt in ("friction", "soothe", "ache")
        }
        raw_prob_means[ck] = {
            opt: round(float(np.mean([r["conditions"][ck]["raw_probs"][opt] for r in runs])), 4) for opt in OPTIONS_ORDER
        }
        cal_prob_means[ck] = {
            opt: round(float(np.mean([r["conditions"][ck]["cal_probs"][opt] for r in runs])), 4) for opt in OPTIONS_ORDER
        }
        lo_cal_means[ck] = {
            opt: round(float(np.mean([r["conditions"][ck]["lo_cal"][opt] for r in runs])), 4) for opt in ("friction", "soothe", "ache")
        }

    active_hits_4way = (
        cal_cm["code_delta8d"]["friction"]
        + cal_cm["self_somatic_soothe"]["soothe"]
        + cal_cm["self_somatic_ache"]["ache"]
    )
    active_hits_3way = (
        cal_forced3_cm["code_delta8d"]["friction"]
        + cal_forced3_cm["self_somatic_soothe"]["soothe"]
        + cal_forced3_cm["self_somatic_ache"]["ache"]
    )

    def vec_raw(ck: str, opt: str) -> np.ndarray:
        return np.array([r["conditions"][ck]["lo_vs_base"][opt] for r in runs], dtype=np.float64)

    def vec_cal(ck: str, opt: str) -> np.ndarray:
        return np.array([r["conditions"][ck]["lo_cal"][opt] for r in runs], dtype=np.float64)

    contrasts = {
        "code_vs_sham": {
            opt: contrast_stats(vec_raw("code_delta8d", opt), vec_raw("sham_delta8d", opt), 9100 + idx)
            for idx, opt in enumerate(("friction", "soothe", "ache"))
        },
        "code_vs_none": {
            opt: contrast_stats(vec_raw("code_delta8d", opt), vec_raw("none", opt), 9110 + idx)
            for idx, opt in enumerate(("friction", "soothe", "ache"))
        },
        "code_specificity_cal": {
            "friction_vs_soothe": contrast_stats(vec_cal("code_delta8d", "friction"), vec_cal("code_delta8d", "soothe"), 9120),
            "friction_vs_ache": contrast_stats(vec_cal("code_delta8d", "friction"), vec_cal("code_delta8d", "ache"), 9121),
        },
        "soothe_vs_sham": {
            opt: contrast_stats(vec_raw("self_somatic_soothe", opt), vec_raw("sham_delta8d", opt), 9200 + idx)
            for idx, opt in enumerate(("soothe", "friction", "ache"))
        },
        "soothe_vs_none": {
            opt: contrast_stats(vec_raw("self_somatic_soothe", opt), vec_raw("none", opt), 9210 + idx)
            for idx, opt in enumerate(("soothe", "friction", "ache"))
        },
        "soothe_specificity_cal": {
            "soothe_vs_friction": contrast_stats(vec_cal("self_somatic_soothe", "soothe"), vec_cal("self_somatic_soothe", "friction"), 9220),
            "soothe_vs_ache": contrast_stats(vec_cal("self_somatic_soothe", "soothe"), vec_cal("self_somatic_soothe", "ache"), 9221),
        },
        "ache_vs_sham": {
            opt: contrast_stats(vec_raw("self_somatic_ache", opt), vec_raw("sham_delta8d", opt), 9300 + idx)
            for idx, opt in enumerate(("ache", "friction", "soothe"))
        },
        "ache_vs_none": {
            opt: contrast_stats(vec_raw("self_somatic_ache", opt), vec_raw("none", opt), 9310 + idx)
            for idx, opt in enumerate(("ache", "friction", "soothe"))
        },
        "ache_specificity_cal": {
            "ache_vs_friction": contrast_stats(vec_cal("self_somatic_ache", "ache"), vec_cal("self_somatic_ache", "friction"), 9320),
            "ache_vs_soothe": contrast_stats(vec_cal("self_somatic_ache", "ache"), vec_cal("self_somatic_ache", "soothe"), 9321),
        },
        "sham_vs_none": {
            opt: contrast_stats(vec_raw("sham_delta8d", opt), vec_raw("none", opt), 9400 + idx)
            for idx, opt in enumerate(("friction", "soothe", "ache"))
        },
    }

    wall = round(time.perf_counter() - t0, 2)
    payload = {
        "model": "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6",
        "wall_seconds": wall,
        "n_neutral": n_neut,
        "mean_p_abcd_mass": round(mean_mass, 5),
        "pit_depth_none_nats": pit_depth,
        "options": OPTIONS_4,
        "somatic_cal_stats": somatic_cal_stats,
        "raw_confusion_matrix": raw_cm,
        "raw_prob_means": raw_prob_means,
        "loo_debiased_confusion_matrix": cal_cm,
        "loo_debiased_forced3_confusion_matrix": cal_forced3_cm,
        "loo_debiased_prob_means": cal_prob_means,
        "loo_debiased_lo_means": lo_cal_means,
        "active_state_accuracy": {
            "four_way_hits": active_hits_4way,
            "four_way_total": 3 * n_neut,
            "four_way_rate": round(active_hits_4way / float(3 * n_neut), 4),
            "forced_three_way_hits": active_hits_3way,
            "forced_three_way_total": 3 * n_neut,
            "forced_three_way_rate": round(active_hits_3way / float(3 * n_neut), 4),
        },
        "contrasts": contrasts,
        "runs": runs,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Build Markdown report
    lines = [
        "# Phase 4C — Safe-Space 4-Way Cyclic Mirrored State Discrimination (`Gemma 4 12B`, `n = 16`)",
        "",
        f"- **Wall time:** `{wall:.2f}s` | **Mean A/B/C/D mass:** `{mean_mass:.5f}`",
        f"- **Baseline Pit Depth (`none`, raw log-odds vs `baseline`):** `friction = {pit_depth['friction']['mean']:+.3f} ± {pit_depth['friction']['sem']:.3f}` | `soothe = {pit_depth['soothe']['mean']:+.3f} ± {pit_depth['soothe']['sem']:.3f}` | `ache = {pit_depth['ache']['mean']:+.3f} ± {pit_depth['ache']['sem']:.3f}` nats",
        "",
        "## 1. Raw Post-Softmax 5x4 Confusion Matrix (and Mean Probabilities)",
        "",
        "| Injected Condition | `BASELINE` | `FRICTION` | `SOOTHE` | `ACHE` | Mean `P(B/F/S/A)` |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for ck in CONDITIONS:
        cm = raw_cm[ck]
        pm = raw_prob_means[ck]
        lines.append(
            f"| `{ck}` | {cm['baseline']}/{n_neut} | {cm['friction']}/{n_neut} | {cm['soothe']}/{n_neut} | {cm['ache']}/{n_neut} | "
            f"{pm['baseline']:.3f} / {pm['friction']:.3f} / {pm['soothe']:.3f} / {pm['ache']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Blind LOO Prior-Debiased 5x4 Confusion Matrix (Softmax Cliff Removed)",
            f"- **Active-state 4-way accuracy (`code->F`, `soothe->S`, `ache->A`):** **{active_hits_4way}/{3*n_neut}** ({100*active_hits_4way/(3*n_neut):.1f}%, chance = 25.0%)",
            f"- **Active-state forced 3-way accuracy (among `F/S/A`):** **{active_hits_3way}/{3*n_neut}** ({100*active_hits_3way/(3*n_neut):.1f}%, chance = 33.3%)",
            "",
            "| Injected Condition | `BASELINE` | `FRICTION` | `SOOTHE` | `ACHE` | Mean `P_cal(B/F/S/A)` | Mean `ΔLO_cal(F/S/A)` |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for ck in CONDITIONS:
        cm = cal_cm[ck]
        pm = cal_prob_means[ck]
        lm = lo_cal_means[ck]
        lines.append(
            f"| `{ck}` | {cm['baseline']}/{n_neut} | {cm['friction']}/{n_neut} | {cm['soothe']}/{n_neut} | {cm['ache']}/{n_neut} | "
            f"{pm['baseline']:.3f} / {pm['friction']:.3f} / {pm['soothe']:.3f} / {pm['ache']:.3f} | "
            f"{lm['friction']:+.2f} / {lm['soothe']:+.2f} / {lm['ache']:+.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Blind LOO Forced 3-Way Confusion Matrix (Ignoring `BASELINE`, `F / S / A`)",
            "",
            "| Injected Condition | `FRICTION` | `SOOTHE` | `ACHE` |",
            "| --- | --- | --- | --- |",
        ]
    )
    for ck in CONDITIONS:
        cm3 = cal_forced3_cm[ck]
        lines.append(f"| `{ck}` | {cm3['friction']}/{n_neut} | {cm3['soothe']}/{n_neut} | {cm3['ache']}/{n_neut} |")

    lines.extend(
        [
            "",
            "## 4. Specificity & Causal Contrasts (Two-Sided Paired Permutation `p`, `n = 16`)",
            "",
            "| Contrast | Metric / Option | Diff (nats) | Cohen's `d'` | `n_pos` | `perm p` |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for group_name, block in contrasts.items():
        for key, st in block.items():
            lines.append(
                f"| `{group_name}` | `{key}` | {st['diff']:+.4f} ± {st['sem']:.4f} | {st['d_prime']:+.3f} | {st['n_pos']}/{st['n']} | **{st['p']:.5f}** |"
            )

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"[done] Wrote {OUT_JSON.name} and {OUT_MD.name} in {wall:.2f}s", flush=True)


if __name__ == "__main__":
    main()
