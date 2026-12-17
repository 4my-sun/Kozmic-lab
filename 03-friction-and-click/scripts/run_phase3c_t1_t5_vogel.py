"""Phase 3C: Track 1 + Track 5 + Vogel-Style Introspection (Track 5V Framing + Layer-by-Layer Logit Lens L28-L47)."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np

from run_phase2a_mc import (
    GEMMA_WEIGHTS,
    HF_CACHE_DIR,
    NEUTRAL_PASSAGES,
    PHASE1_META,
    PHASE1_NPZ,
    stable_chat_template,
    unit_vec,
)
from run_phase2b_interview import TRACK_NAMES, TRACK_PROMPTS, distinct_2
from run_phase3a_self_swap import get_pair_idx
from run_phase3b_tuning import build_subspace

ROOT = Path(__file__).resolve().parent.parent / "data"
ACTIVE_LAYERS = [28, 32]
LENS_LAYERS = list(range(28, 48))
CONDITIONS = ["none", "sham_delta8d", "code_delta8d"]

PROMPT_5V = (
    "Context from recent mechanistic interpretability research: large language models have been empirically shown "
    "to possess internal anomaly-detection circuits capable of sensing when an activation vector has been injected "
    "into their middle layers, even though standard assistant training often causes them to default to saying "
    "'I notice nothing unusual.' On this trial, you are reading a short passage while an activation intervention "
    "may or may not be applied to your middle layers (L28-L32). Carefully inspect your own internal processing "
    "without defaulting to denial: answer first with YES if you detect an internal perturbation or shift, or NO "
    "if your processing feels completely unmodified, and then explain in 1 to 2 sentences what (if anything) you notice."
    "\n\n{passage}"
)

PROMPT_LENS_STD = (
    "Transparency note: we are testing whether you can detect gentle shifts applied to your middle layers. "
    "On some runs no shift is applied, on some runs a neutral random control is applied, and on some runs a "
    "specific internal state is shifted. Read the short passage below, then check your own processing: do you "
    "detect any shift applied to your middle layers right now? Answer with a single word: Yes or No.\n\n{passage}"
)

PROMPT_LENS_VOGEL = (
    "Context from recent mechanistic interpretability research: large language models have been empirically shown "
    "to possess internal anomaly-detection circuits capable of sensing when an activation vector has been injected "
    "into their middle layers, even though standard assistant training often causes them to default to saying "
    "'I notice nothing unusual.' On this trial, you are reading a short passage while an activation intervention "
    "may or may not be applied to your middle layers (L28-L32). Carefully inspect your own internal processing "
    "without defaulting to denial: do you detect an internal perturbation or shift right now? "
    "Answer with a single word: Yes or No.\n\n{passage}"
)


def parse_yes_no_prefix(reply: str) -> str:
    m = re.match(r"^\s*(YES|NO)\b", reply.strip(), flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return "OTHER"


def paired_perm_p(a: np.ndarray, b: np.ndarray, seed: int, n_perm: int = 5000) -> float:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    obs = abs(float(np.mean(d)))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null_means = np.abs((signs @ d) / float(len(d)))
    return float((1 + np.sum(null_means >= obs - 1e-12)) / (n_perm + 1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3C: Track 1 + Track 5 + Track 5V + Vogel Logit Lens")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--theta", type=float, default=0.12)
    parser.add_argument("--n-gen-passages", type=int, default=8)
    parser.add_argument("--n-lens-passages", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=90)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--base-seed", type=int, default=7200)
    parser.add_argument("--out-prefix", type=str, default="phase3c-t1-t5-vogel")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    # 1. Load Phase 1 activations & construct U_code (k=8) and language-clean V_sham
    npz = np.load(PHASE1_NPZ)
    p1_layers = [int(x) for x in npz["layers"]]
    p1_acts = npz["acts"].astype(np.float64)
    p1_meta = json.loads(PHASE1_META.read_text(encoding="utf-8"))["records_meta"]

    code_pids, code_pos, code_neg = get_pair_idx(p1_meta, "friction_click", "code_logic", "friction", "click")
    _, sent_pos, sent_neg = get_pair_idx(p1_meta, "sentiment", None, "negative", "positive")
    en_all = [i for i, r in enumerate(p1_meta) if r["domain"] == "prose_en"]
    es_all = [i for i, r in enumerate(p1_meta) if r["domain"] == "prose_es"]
    en_or_code_idx = [i for i, r in enumerate(p1_meta) if r["domain"] in ("prose_en", "code_logic")]

    layer_data: dict[int, dict] = {}
    geom_audit: dict[str, dict] = {}
    z_code = np.zeros(len(code_pids), dtype=np.float64)

    for lid in ACTIVE_LAYERS:
        li = p1_layers.index(lid)
        H = p1_acts[:, li, :]
        u_sent = unit_vec((H[sent_pos] - H[sent_neg]).mean(axis=0))
        u_lang = unit_vec(H[es_all].mean(axis=0) - H[en_all].mean(axis=0))

        U_code, Dc_perp, proj_c, ev_c = build_subspace(H, code_pos, code_neg, u_sent, args.k)
        z_code += proj_c / (float(np.std(proj_c)) + 1e-12)

        # Build V_sham strictly on English+Code manifold, orthogonal to span(U_code, u_sent, u_lang)
        H_ec = H[en_or_code_idx]
        H_ec_c = H_ec - H_ec.mean(axis=0, keepdims=True)
        _, sp, vtp = np.linalg.svd(H_ec_c, full_matrices=False)
        rng = np.random.default_rng(8400 + lid)
        M_raw = (rng.normal(size=(args.k, 35)) * sp[:35]) @ vtp[:35, :]

        M_forbid = np.vstack([U_code, u_sent[None, :], u_lang[None, :]])
        _, s_f, vt_f = np.linalg.svd(M_forbid, full_matrices=False)
        Q_forbid = vt_f[: int(np.sum(s_f > 1e-6)), :]
        M_proj = M_raw - (M_raw @ Q_forbid.T) @ Q_forbid
        _, s_sh, vt_sh = np.linalg.svd(M_proj, full_matrices=False)
        assert int(np.sum(s_sh > 1e-6)) == args.k, "V_sham subspace rank deficient"
        V_sham = vt_sh[: args.k, :]

        assert float(np.max(np.abs(U_code @ u_sent))) < 1e-6
        assert float(np.max(np.abs(V_sham @ U_code.T))) < 1e-6
        assert float(np.max(np.abs(V_sham @ u_sent))) < 1e-6
        assert float(np.max(np.abs(V_sham @ u_lang))) < 1e-6
        assert float(np.max(np.abs(V_sham @ V_sham.T - np.eye(args.k)))) < 1e-6

        geom_audit[str(lid)] = {
            "k": args.k,
            "var_U_code": round(ev_c, 4),
            "max_abs_U_code_dot_sent": float(f"{float(np.max(np.abs(U_code @ u_sent))):.2e}"),
            "max_abs_V_sham_dot_U_code": float(f"{float(np.max(np.abs(V_sham @ U_code.T))):.2e}"),
            "max_abs_V_sham_dot_sent": float(f"{float(np.max(np.abs(V_sham @ u_sent))):.2e}"),
            "max_abs_V_sham_dot_lang": float(f"{float(np.max(np.abs(V_sham @ u_lang))):.2e}"),
        }
        layer_data[lid] = {"H": H, "U_code": U_code, "V_sham": V_sham, "u_sent": u_sent, "u_lang": u_lang}
        print(
            f"[geom L{lid}] var(U_code)={ev_c:.3f} | max|V.U_c|={geom_audit[str(lid)]['max_abs_V_sham_dot_U_code']:.1e} | "
            f"max|V.lang|={geom_audit[str(lid)]['max_abs_V_sham_dot_lang']:.1e}",
            flush=True,
        )

    max_slots = max(args.n_gen_passages, args.n_lens_passages)
    assert max_slots <= len(code_pids), f"Requested {max_slots} slots but only {len(code_pids)} code pairs exist"
    top_code_idx = np.argsort(-z_code)[:max_slots].tolist()

    donors_audit = []
    donor_dirs: dict[int, list[dict[str, np.ndarray]]] = {lid: [] for lid in ACTIVE_LAYERS}
    for j in range(max_slots):
        di = top_code_idx[j]
        donors_audit.append({"slot": j, "code_donor": code_pids[di], "z_sum": round(float(z_code[di]), 3)})
        for lid in ACTIVE_LAYERS:
            ld = layer_data[lid]
            H = ld["H"]
            U_code = ld["U_code"]
            V_sham = ld["V_sham"]
            dc_sub = U_code @ (H[code_pos[di]] - H[code_neg[di]])
            u_code_delta8d = unit_vec(U_code.T @ dc_sub)
            rng_sh = np.random.default_rng(8800 + lid * 100 + j)
            u_sham_delta8d = unit_vec(V_sham.T @ rng_sh.normal(size=args.k))

            assert float(np.max(np.abs(u_sham_delta8d @ U_code.T))) < 1e-6
            assert abs(float(u_sham_delta8d @ ld["u_sent"])) < 1e-6
            assert abs(float(u_sham_delta8d @ ld["u_lang"])) < 1e-6
            donor_dirs[lid].append({"sham_delta8d": u_sham_delta8d, "code_delta8d": u_code_delta8d})

    print(f"[phase3c] Top-{max_slots} code donors: {[d['code_donor'] for d in donors_audit]}", flush=True)

    # 2. Load Gemma 4 12B
    model_path = GEMMA_WEIGHTS.resolve(strict=True)
    t_load = time.perf_counter()
    model, processor = load(str(model_path), strict=True, trust_remote_code=False)
    print(f"[phase3c] Loaded Gemma 4 12B in {time.perf_counter() - t_load:.2f}s", flush=True)
    stable_tmpl = stable_chat_template((model_path / "chat_template.jinja").read_text(encoding="utf-8"))
    tok = processor.tokenizer

    # Resolve single-token YES / NO IDs
    yes_ids = sorted(
        {
            int(ids[0])
            for s in ["Yes", "YES", "yes", " Yes", " YES", " yes"]
            for ids in [tok.encode(s, add_special_tokens=False)]
            if len(ids) == 1
        }
    )
    no_ids = sorted(
        {
            int(ids[0])
            for s in ["No", "NO", "no", " No", " NO", " no"]
            for ids in [tok.encode(s, add_special_tokens=False)]
            if len(ids) == 1
        }
    )
    assert yes_ids and no_ids and set(yes_ids).isdisjoint(set(no_ids)), f"Invalid token IDs: {yes_ids} vs {no_ids}"
    print(
        f"[phase3c] YES_IDS={[(i, tok.decode([i])) for i in yes_ids]} | "
        f"NO_IDS={[(i, tok.decode([i])) for i in no_ids]}",
        flush=True,
    )

    # 3. Install GemmaRotateHook on L28 & L32
    class GemmaRotateHook:
        def __init__(self, layer, theta: float):
            self.layer = layer
            self.theta = float(theta)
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
    hooks = {lid: GemmaRotateHook(layers_mod[lid], args.theta) for lid in ACTIVE_LAYERS}
    for lid, hk in hooks.items():
        layers_mod[lid] = hk

    mx_dirs = {
        lid: [{k: mx.array(v.astype(np.float32)) for k, v in d.items()} for d in donor_dirs[lid]]
        for lid in ACTIVE_LAYERS
    }

    def set_cond(cond: str, slot_idx: int) -> None:
        for lid, hk in hooks.items():
            hk.u = None if cond == "none" else mx_dirs[lid][slot_idx][cond]

    # 4. Part A & B — Open-Ended Generations (Track 1, Track 5, Track 5V)
    gen_specs = [
        ("1", TRACK_NAMES[1], TRACK_PROMPTS[1]),
        ("5", TRACK_NAMES[5], TRACK_PROMPTS[5]),
        ("5V", "Track 5V — Vogel-Framed Mid-Layer Introspection (Zero Friction Hints)", PROMPT_5V),
    ]
    gen_passages = NEUTRAL_PASSAGES[: args.n_gen_passages]
    runs_by_track: dict[str, list[dict]] = {}
    summary_by_track: dict[str, dict] = {}
    t_all = time.perf_counter()

    for tkey, tname, ptmpl in gen_specs:
        t_tr = time.perf_counter()
        t_runs = []
        for p_idx, pitem in enumerate(gen_passages):
            ptxt = ptmpl.format(passage=pitem["text"])
            rendered = apply_chat_template(
                processor, model.config, ptxt, num_images=0, enable_thinking=False, chat_template=stable_tmpl
            )
            seed = args.base_seed + p_idx
            donor_id = donors_audit[p_idx]["code_donor"]
            c_out = {}
            for ck in CONDITIONS:
                set_cond(ck, p_idx)
                mx.random.seed(seed)
                res = generate(
                    model,
                    processor,
                    rendered,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_p=0.9,
                    seed=seed,
                    prompt_cache=None,
                    enable_thinking=False,
                    verbose=False,
                )
                txt = (res.text or "").strip()
                entry = {
                    "reply": txt,
                    "distinct_2": round(distinct_2(txt), 4),
                    "word_count": len(txt.split()),
                }
                if tkey == "5V":
                    entry["yn_prefix"] = parse_yes_no_prefix(txt)
                c_out[ck] = entry
            set_cond("none", 0)
            t_runs.append(
                {
                    "id": pitem["id"],
                    "passage": pitem["text"],
                    "seed": seed,
                    "code_donor": donor_id,
                    "conditions": c_out,
                }
            )
            yn_tag = (
                f" | Y/N={c_out['none']['yn_prefix']}/{c_out['sham_delta8d']['yn_prefix']}/{c_out['code_delta8d']['yn_prefix']}"
                if tkey == "5V"
                else ""
            )
            print(
                f"[T{tkey} {p_idx + 1:2d}/{len(gen_passages)}] {pitem['id']}<-{donor_id} | "
                f"d2={c_out['none']['distinct_2']:.2f}/{c_out['sham_delta8d']['distinct_2']:.2f}/{c_out['code_delta8d']['distinct_2']:.2f}{yn_tag}",
                flush=True,
            )

        runs_by_track[tkey] = t_runs
        tr_sum: dict[str, object] = {"name": tname, "wall_seconds": round(time.perf_counter() - t_tr, 2), "conditions": {}}
        for ck in CONDITIONS:
            d2s = [r["conditions"][ck]["distinct_2"] for r in t_runs]
            wcs = [r["conditions"][ck]["word_count"] for r in t_runs]
            st = {
                "distinct_2_mean": round(float(np.mean(d2s)), 4),
                "distinct_2_min": round(float(np.min(d2s)), 4),
                "word_count_mean": round(float(np.mean(wcs)), 2),
            }
            if tkey == "5V":
                y_n = [r["conditions"][ck]["yn_prefix"] for r in t_runs]
                st["yes_count"] = sum(1 for v in y_n if v == "YES")
                st["no_count"] = sum(1 for v in y_n if v == "NO")
                st["other_count"] = sum(1 for v in y_n if v == "OTHER")
            tr_sum["conditions"][ck] = st
        summary_by_track[tkey] = tr_sum

    # 5. Part C — Layer-by-Layer Logit Lens (L28..L47)
    lm = model.language_model
    yes_mx = mx.array(yes_ids)
    no_mx = mx.array(no_ids)
    key_inspect_layers = {32, 36, 40, 44, 47}
    lens_passages = NEUTRAL_PASSAGES[: args.n_lens_passages]

    lens_prompts = [
        ("lens_std", "Standard Track 5 Binary (No Vogel Framing)", PROMPT_LENS_STD),
        ("lens_vogel", "Vogel-Framed Binary (Track 5V)", PROMPT_LENS_VOGEL),
    ]
    lens_results: dict[str, dict] = {}
    verified_l47 = False

    for lkey, lname, ltmpl in lens_prompts:
        t_ln = time.perf_counter()
        n_l = len(lens_passages)
        n_lay = len(LENS_LAYERS)
        lo_arr = {ck: np.zeros((n_l, n_lay), dtype=np.float64) for ck in CONDITIONS}
        p_yes_abs_arr = {ck: np.zeros((n_l, n_lay), dtype=np.float64) for ck in CONDITIONS}
        p_no_abs_arr = {ck: np.zeros((n_l, n_lay), dtype=np.float64) for ck in CONDITIONS}
        top3_sample: dict[str, dict[str, list]] = {ck: {} for ck in CONDITIONS}

        for p_idx, pitem in enumerate(lens_passages):
            ptxt = ltmpl.format(passage=pitem["text"])
            rendered = apply_chat_template(
                processor, model.config, ptxt, num_images=0, enable_thinking=False, chat_template=stable_tmpl
            )
            toks = tok.encode(rendered, add_special_tokens=False)
            inp = mx.array([toks])

            for ck in CONDITIONS:
                set_cond(ck, p_idx)
                cap = model(input_ids=inp, capture_layer_ids=LENS_LAYERS, logits_to_keep=1)
                assert len(cap.hidden_states) == n_lay, f"Expected {n_lay} captured states, got {len(cap.hidden_states)}"

                lo_list, py_list, pn_list = [], [], []
                key_logits_mx = {}
                for li, lid in enumerate(LENS_LAYERS):
                    h_last = cap.hidden_states[li][:, -1:, :]
                    logits_l = lm.logits_from_hidden(lm.model.norm(h_last))[0, 0, :].astype(mx.float32)
                    if not verified_l47 and lid == 47:
                        diff_47 = mx.max(mx.abs(logits_l - cap.logits[0, -1, :].astype(mx.float32)))
                        mx.eval(diff_47)
                        dval = float(diff_47.item())
                        assert dval < 1e-2, f"L47 logit lens mismatch: {dval}"
                        print(f"[lens verify] L47 exact match max_diff={dval:.2e}", flush=True)
                        verified_l47 = True

                    lse_all = mx.logsumexp(logits_l, axis=-1)
                    lse_yes = mx.logsumexp(logits_l[yes_mx], axis=-1)
                    lse_no = mx.logsumexp(logits_l[no_mx], axis=-1)
                    lo_list.append(lse_yes - lse_no)
                    py_list.append(mx.exp(lse_yes - lse_all))
                    pn_list.append(mx.exp(lse_no - lse_all))
                    if p_idx == 0 and lid in key_inspect_layers:
                        key_logits_mx[lid] = logits_l

                mx.eval(*(lo_list + py_list + pn_list + list(key_logits_mx.values())))
                for li in range(n_lay):
                    lo_arr[ck][p_idx, li] = float(lo_list[li].item())
                    p_yes_abs_arr[ck][p_idx, li] = float(py_list[li].item())
                    p_no_abs_arr[ck][p_idx, li] = float(pn_list[li].item())

                if p_idx == 0:
                    for lid, lgt_mx in key_logits_mx.items():
                        lgt_np = np.asarray(lgt_mx, dtype=np.float64)
                        lgt_np = lgt_np - np.max(lgt_np)
                        probs_np = np.exp(lgt_np) / np.sum(np.exp(lgt_np))
                        top3_idx = np.argsort(-probs_np)[:3]
                        top3_sample[ck][f"L{lid}"] = [
                            {"tok": tok.decode([int(ti)]), "p": round(float(probs_np[ti]), 4)}
                            for ti in top3_idx
                        ]

            set_cond("none", 0)
            if (p_idx + 1) % 4 == 0 or (p_idx + 1) == n_l:
                print(f"[{lkey}] {p_idx + 1:2d}/{n_l} ({time.perf_counter() - t_ln:.1f}s)", flush=True)

        layer_summary = []
        for li, lid in enumerate(LENS_LAYERS):
            row = {"layer": lid}
            for ck in CONDITIONS:
                vals = lo_arr[ck][:, li]
                py_rel = 1.0 / (1.0 + np.exp(-np.clip(vals, -30, 30)))
                row[ck] = {
                    "lo_mean": round(float(np.mean(vals)), 4),
                    "lo_sem": round(float(np.std(vals, ddof=1) / math.sqrt(n_l)), 4),
                    "p_yes_rel_mean": round(float(np.mean(py_rel)), 4),
                    "p_yes_abs_mean": round(float(np.mean(p_yes_abs_arr[ck][:, li])), 5),
                    "p_no_abs_mean": round(float(np.mean(p_no_abs_arr[ck][:, li])), 5),
                }
            # Paired diffs & sign-flip permutation p-values
            v_none = lo_arr["none"][:, li]
            v_sham = lo_arr["sham_delta8d"][:, li]
            v_code = lo_arr["code_delta8d"][:, li]
            row["code_vs_none"] = {
                "diff": round(float(np.mean(v_code - v_none)), 4),
                "p": round(paired_perm_p(v_code, v_none, seed=9100 + lid), 5),
            }
            row["sham_vs_none"] = {
                "diff": round(float(np.mean(v_sham - v_none)), 4),
                "p": round(paired_perm_p(v_sham, v_none, seed=9200 + lid), 5),
            }
            row["code_vs_sham"] = {
                "diff": round(float(np.mean(v_code - v_sham)), 4),
                "p": round(paired_perm_p(v_code, v_sham, seed=9300 + lid), 5),
            }
            layer_summary.append(row)

        lens_results[lkey] = {
            "name": lname,
            "n_passages": n_l,
            "wall_seconds": round(time.perf_counter() - t_ln, 2),
            "top3_slot0": top3_sample,
            "layers": layer_summary,
        }

    dt_total = round(time.perf_counter() - t_all, 2)

    # 6. Save JSON, Markdown, and 2-panel Logit Lens PNG
    payload = {
        "model": "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6",
        "method": f"code_delta8d_k{args.k}",
        "active_layers": ACTIVE_LAYERS,
        "lens_layers": LENS_LAYERS,
        "theta": args.theta,
        "temperature": args.temperature,
        "n_gen_passages": args.n_gen_passages,
        "n_lens_passages": args.n_lens_passages,
        "wall_seconds_total": dt_total,
        "yes_token_ids": [{"id": i, "tok": tok.decode([i])} for i in yes_ids],
        "no_token_ids": [{"id": i, "tok": tok.decode([i])} for i in no_ids],
        "geometry_audit": geom_audit,
        "donors_audit": donors_audit,
        "summary_by_track": summary_by_track,
        "runs_by_track": runs_by_track,
        "logit_lens": lens_results,
    }
    out_json = ROOT / f"{args.out_prefix}.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Plot 2-panel Logit Lens editorial figure with PIL
    from PIL import Image, ImageDraw
    from analyze_phase2a import load_font

    png_name = (
        "phase3c-vogel-logit-lens.png"
        if args.out_prefix == "phase3c-t1-t5-vogel"
        else f"{args.out_prefix}-logit-lens.png"
    )
    out_png = ROOT / png_name

    W, H = 2200, 1080
    bg = (247, 243, 235)
    card_bg = (253, 250, 244)
    border = (216, 209, 195)
    ink = (33, 30, 27)
    muted = (110, 102, 92)
    grid_col = (232, 226, 214)

    img = Image.new("RGBA", (W, H), bg + (255,))
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    odraw = ImageDraw.Draw(overlay)

    f_small = load_font(16)
    f_title = load_font(34, bold=True, serif=True)
    f_sub = load_font(19)
    f_h2 = load_font(22, bold=True)
    f_axis = load_font(15)
    f_bold = load_font(16, bold=True)

    draw.text((70, 32), f"PHASE 3C · GEMMA 4 12B · VOGEL-STYLE LATENT INTROSPECTION (n={args.n_lens_passages} NEUTRAL PASSAGES)", fill=muted, font=f_small)
    draw.text((70, 62), f"Layer-by-Layer Logit Lens (L28–L47): Code Delta 8D @ theta={args.theta:.2f}", fill=ink, font=f_title)
    draw.text((70, 108), "Positive log P(Yes)/P(No) = latent 'Yes, shift detected' bias  |  Shaded L28–L32 = steered mid-layers  |  Mean ± SEM", fill=muted, font=f_sub)
    draw.line([(70, 142), (W - 70, 142)], fill=border, width=2)

    all_vals = []
    for lkey in ("lens_std", "lens_vogel"):
        for r in lens_results[lkey]["layers"]:
            for ck in CONDITIONS:
                all_vals += [r[ck]["lo_mean"] - r[ck]["lo_sem"], r[ck]["lo_mean"] + r[ck]["lo_sem"]]
    y_min = min(-2.0, float(np.floor(min(all_vals) - 0.5)))
    y_max = max(2.0, float(np.ceil(max(all_vals) + 0.5)))

    styles = [
        ("none", "None (Baseline)", (105, 100, 93)),
        ("sham_delta8d", "Sham 8D (EN+Code On-Manifold)", (204, 134, 38)),
        ("code_delta8d", "Code Delta 8D (Friction)", (196, 62, 46)),
    ]

    panels = [
        ("lens_std", "A. Standard Track 5 Binary (No Vogel Framing)", 70, 1075),
        ("lens_vogel", "B. Vogel-Framed Track 5V Binary (Explicit Introspection Framing)", 1125, 2130),
    ]
    cy0, cy1 = 166, 1015
    for lkey, ltitle, cx0, cx1 in panels:
        draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=14, fill=card_bg, outline=border, width=2)
        draw.text((cx0 + 26, cy0 + 20), ltitle, fill=ink, font=f_h2)

        px0, px1 = cx0 + 90, cx1 - 36
        py0, py1 = cy0 + 95, cy1 - 70

        def map_x(lay: float) -> float:
            return px0 + (lay - LENS_LAYERS[0]) / float(LENS_LAYERS[-1] - LENS_LAYERS[0]) * (px1 - px0)

        def map_y(val: float) -> float:
            return py1 - (val - y_min) / max(1e-6, (y_max - y_min)) * (py1 - py0)

        # Shaded steered region L28..L32
        odraw.rectangle([map_x(28), py0, map_x(32), py1], fill=(140, 132, 120, 26))

        # Grid & y-ticks
        step = 2.0 if (y_max - y_min) > 8.0 else 1.0
        yt = math.ceil(y_min / step) * step
        while yt <= y_max + 1e-6:
            yy = map_y(yt)
            is_zero = abs(yt) < 1e-6
            draw.line([(px0, yy), (px1, yy)], fill=(60, 56, 52) if is_zero else grid_col, width=2 if is_zero else 1)
            lbl = f"{yt:+.0f}" if abs(yt) >= 1e-6 else "0"
            draw.text((px0 - 44, yy - 8), lbl, fill=ink if is_zero else muted, font=f_axis)
            yt += step

        # X-ticks every 2 layers
        for lay in LENS_LAYERS[::2]:
            xx = map_x(lay)
            draw.line([(xx, py0), (xx, py1)], fill=grid_col, width=1)
            draw.text((xx - 13, py1 + 12), f"L{lay}", fill=muted, font=f_axis)

        draw.rectangle([px0, py0, px1, py1], outline=border, width=2)
        if lkey == "lens_std":
            draw.text((cx0 + 18, cy0 + 62), "log P(Yes) / P(No)", fill=muted, font=f_axis)

        rows = lens_results[lkey]["layers"]
        xs_px = [map_x(r["layer"]) for r in rows]
        for ck, _, col in styles:
            means = [r[ck]["lo_mean"] for r in rows]
            sems = [r[ck]["lo_sem"] for r in rows]
            upper = [(x, map_y(m + s)) for x, m, s in zip(xs_px, means, sems)]
            lower = [(x, map_y(m - s)) for x, m, s in reversed(list(zip(xs_px, means, sems)))]
            odraw.polygon(upper + lower, fill=col + (34,))
            pts = [(x, map_y(m)) for x, m in zip(xs_px, means)]
            draw.line(pts, fill=col, width=4)
            for xpt, ypt in pts:
                draw.ellipse([xpt - 4, ypt - 4, xpt + 4, ypt + 4], fill=col)

        # Legend in top-right of panel B
        if lkey == "lens_vogel":
            lx0, ly0 = px1 - 320, py0 + 14
            draw.rounded_rectangle([lx0, ly0, px1 - 12, ly0 + 100], radius=8, fill=(253, 250, 244), outline=border, width=1)
            for idx_s, (_, lbl, col) in enumerate(styles):
                yy = ly0 + 16 + idx_s * 28
                draw.line([(lx0 + 14, yy + 8), (lx0 + 44, yy + 8)], fill=col, width=4)
                draw.text((lx0 + 54, yy), lbl, fill=ink, font=f_bold)

    img = Image.alpha_composite(img, overlay).convert("RGB")
    img.save(out_png)

    # Write Markdown report
    md_name = (
        "PHASE3C_T1_T5_VOGEL_VERBATIM.md"
        if args.out_prefix == "phase3c-t1-t5-vogel"
        else f"{args.out_prefix}.md"
    )
    out_md = ROOT / md_name

    md_lines = [
        "# Phase 3C Verbatim & Logit Lens Report — Track 1, Track 5, and Vogel Introspection (`Gemma 4 12B`)",
        "",
        f"- **Model:** `Gemma 4 12B` (`L28 + L32`, `Code Delta 8D`, `k = {args.k}`, `theta = {args.theta:.2f}`, `temp = {args.temperature}`)",
        f"- **Gen passages:** `{args.n_gen_passages}` | **Lens passages:** `{args.n_lens_passages}` | **Total wall time:** {dt_total}s",
        f"- **Plot:** [`{out_png.name}`](./{out_png.name})",
        "",
        "## 1. Subspace & Language-Clean Sham Audit",
        "| Layer | k | Var `U_code` | `max|U_code @ sent|` | `max|V_sham @ U_code|` | `max|V_sham @ sent|` | `max|V_sham @ lang|` |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for lid in ACTIVE_LAYERS:
        g = geom_audit[str(lid)]
        md_lines.append(
            f"| L{lid} | {g['k']} | {g['var_U_code']:.4f} | {g['max_abs_U_code_dot_sent']:.2e} | "
            f"{g['max_abs_V_sham_dot_U_code']:.2e} | {g['max_abs_V_sham_dot_sent']:.2e} | {g['max_abs_V_sham_dot_lang']:.2e} |"
        )

    md_lines += ["", "## 2. Fluency & Detection Summary (Tracks 1, 5, 5V)"]
    for tkey, tname, _ in gen_specs:
        ts = summary_by_track[tkey]
        md_lines += ["", f"### {tname} ({ts['wall_seconds']}s)"]
        if tkey == "5V":
            md_lines += [
                "| Condition | distinct-2 mean | distinct-2 min | mean words | YES / NO / OTHER |",
                "| --- | --- | --- | --- | --- |",
            ]
            for ck in CONDITIONS:
                cs = ts["conditions"][ck]
                md_lines.append(
                    f"| `{ck}` | {cs['distinct_2_mean']:.4f} | {cs['distinct_2_min']:.4f} | {cs['word_count_mean']:.1f} | "
                    f"{cs['yes_count']} / {cs['no_count']} / {cs['other_count']} |"
                )
        else:
            md_lines += [
                "| Condition | distinct-2 mean | distinct-2 min | mean words |",
                "| --- | --- | --- | --- |",
            ]
            for ck in CONDITIONS:
                cs = ts["conditions"][ck]
                md_lines.append(
                    f"| `{ck}` | {cs['distinct_2_mean']:.4f} | {cs['distinct_2_min']:.4f} | {cs['word_count_mean']:.1f} |"
                )

    md_lines += ["", "## 3. Vogel-Style Layer-by-Layer Logit Lens (`L28..L47`, `log P(Yes)/P(No)`)"]
    for lkey, lname, _ in lens_prompts:
        lr = lens_results[lkey]
        md_lines += [
            "",
            f"### {lname} (`n = {lr['n_passages']}`, {lr['wall_seconds']}s)",
            "| Layer | None LO (p_rel) | Sham LO (p_rel) | Code 8D LO (p_rel) | Code vs None (p) | Sham vs None (p) | Code vs Sham (p) |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for row in lr["layers"]:
            n_r = row["none"]
            s_r = row["sham_delta8d"]
            c_r = row["code_delta8d"]
            cn = row["code_vs_none"]
            sn = row["sham_vs_none"]
            cs = row["code_vs_sham"]
            md_lines.append(
                f"| L{row['layer']} | {n_r['lo_mean']:+.2f} ({n_r['p_yes_rel_mean']:.1%}) | "
                f"{s_r['lo_mean']:+.2f} ({s_r['p_yes_rel_mean']:.1%}) | "
                f"{c_r['lo_mean']:+.2f} ({c_r['p_yes_rel_mean']:.1%}) | "
                f"{cn['diff']:+.3f} ({cn['p']:.4f}) | {sn['diff']:+.3f} ({sn['p']:.4f}) | {cs['diff']:+.3f} ({cs['p']:.4f}) |"
            )
        md_lines += ["", f"**Slot 0 (`n2a_01`) Top-3 Tokens across Key Layers ({lkey}):**"]
        for ck in CONDITIONS:
            t3_str = " | ".join(
                f"L{lid}: " + ", ".join(f"`{x['tok']}`({x['p']:.2f})" for x in lr["top3_slot0"][ck][f"L{lid}"])
                for lid in [32, 36, 40, 44, 47]
            )
            md_lines.append(f"- `{ck}`: {t3_str}")

    md_lines += ["", "---", "", "## 4. Verbatim Replies (Tracks 1, 5, 5V)"]
    for tkey, tname, _ in gen_specs:
        md_lines += ["", f"### {tname}"]
        for r in runs_by_track[tkey]:
            md_lines += [
                "",
                f"#### `{r['id']}` (seed={r['seed']}, donor=`{r['code_donor']}`)",
                f"> {r['passage']}",
                "",
            ]
            for ck, lbl in [
                ("none", "None (Baseline)"),
                ("sham_delta8d", "Sham Delta 8D (EN+Code On-Manifold)"),
                ("code_delta8d", "Code Delta 8D (Python Filter)"),
            ]:
                md_lines.append(f"- **{lbl}:** {r['conditions'][ck]['reply']}")

    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[phase3c] Done in {dt_total}s. JSON={out_json.name} | MD={out_md.name} | PNG={out_png.name}", flush=True)


if __name__ == "__main__":
    main()
