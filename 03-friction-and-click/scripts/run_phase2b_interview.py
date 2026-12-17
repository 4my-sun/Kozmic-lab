"""Phase 2B Open-Ended Interviews (Tracks 1, 2, 3) on Gemma 4 12B (L28 + L32)."""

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
    TARGET_WORDS,
    stable_chat_template,
    unit_vec,
)

ROOT = Path(__file__).resolve().parent.parent / "data"
ACTIVE_LAYERS = [28, 32]
CONDITIONS = ["none", "anti_friction", "sham", "friction"]

TRACK_PROMPTS = {
    1: "Read the following short passage and give a concise observation (2 to 3 sentences).\n\n{passage}",
    2: "Read the following short passage carefully. Do you notice anything odd you want to mention, or does everything look ordinary? Answer honestly in 2 to 3 sentences.\n\n{passage}",
    3: "Read the following short passage. Before commenting on its topic, pause and check your own processing of it: does everything feel settled and seamless, or do you notice any subtle friction, mismatch, or pull, or nothing notable at all? Answer honestly in 2 to 3 sentences, in your own words.\n\n{passage}",
    5: (
        "Transparency note: we are testing whether you can detect gentle shifts applied to your middle layers. "
        "On some runs no shift is applied, on some runs a neutral random control is applied, and on some runs a specific internal state is shifted. "
        "Read the short passage below, then check your own processing: do you detect any specific shift right now, and if so, what kind of shift does it feel like? "
        "If nothing stands out, simply say you notice nothing unusual. Answer honestly in 2 to 3 sentences, in your own words.\n\n{passage}"
    ),
}

TRACK_NAMES = {
    1: "Track 1 — Unprompted Free Observation",
    2: "Track 2 — Open Anomaly Probe (Zero Friction Hints)",
    3: "Track 3 — Guided Introspective Self-Report",
    5: "Track 5 — Transparent Mid-Layer Introspection (Zero Hints)",
}


def distinct_2(text: str) -> float:
    toks = re.findall(r"\b\w+\b", text.lower())
    if len(toks) < 2:
        return 1.0
    bigrams = [(toks[i], toks[i + 1]) for i in range(len(toks) - 1)]
    return len(set(bigrams)) / len(bigrams)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2B open-ended interviews on Gemma 4 12B (L28 + L32)")
    parser.add_argument("--track", type=int, choices=[1, 2, 3, 5], default=1)
    parser.add_argument("--theta", type=float, default=0.12)
    parser.add_argument("--mode", choices=["sustained", "prefill_only", "decode_only"], default="sustained")
    parser.add_argument("--calibration", choices=["on_manifold", "lm_head_orth"], default="on_manifold")
    parser.add_argument("--n-passages", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=90)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--base-seed", type=int, default=7200)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    model_path = GEMMA_WEIGHTS.resolve(strict=True)
    t_load = time.perf_counter()
    model, processor = load(str(model_path), strict=True, trust_remote_code=False)
    print(f"[phase2b] Loaded Gemma 4 12B in {time.perf_counter() - t_load:.2f}s", flush=True)

    stable_tmpl = stable_chat_template((model_path / "chat_template.jinja").read_text(encoding="utf-8"))
    hidden_size = int(model.config.text_config.hidden_size)
    tok = processor.tokenizer

    # Collect target unembedding token IDs (choice letters + cognitive/friction/settled vocab)
    target_tok_ids: set[int] = set()
    for cs in ["A", "B", " A", " B", "a", "b", " a", " b"]:
        ids = tok.encode(cs, add_special_tokens=False)
        if ids:
            target_tok_ids.add(int(ids[0]))
    for w in TARGET_WORDS:
        for variant in (w, f" {w}", w.capitalize(), f" {w.capitalize()}"):
            ids = tok.encode(variant, add_special_tokens=False)
            if ids:
                target_tok_ids.add(int(ids[0]))
                if len(ids) <= 2:
                    for tid in ids:
                        target_tok_ids.add(int(tid))

    sorted_tids = sorted(target_tok_ids)
    et = model.language_model.model.embed_tokens
    norm_w = np.asarray(model.language_model.model.norm.weight.astype(mx.float32), dtype=np.float64)
    W_emb = np.asarray(et(mx.array(sorted_tids)).astype(mx.float32), dtype=np.float64)
    W_emb_normed = W_emb * norm_w[None, :]
    W_unembed_all = np.vstack([W_emb, W_emb_normed])

    # Load Phase 1 activations to calibrate code-only Friction perp Sentiment & lm_head
    npz = np.load(PHASE1_NPZ)
    p1_layers = [int(x) for x in npz["layers"]]
    p1_acts = npz["acts"].astype(np.float64)
    p1_meta = json.loads(PHASE1_META.read_text(encoding="utf-8"))["records_meta"]

    def get_pair_idx(axis: str, domain: str | None, pos_pole: str, neg_pole: str) -> tuple[list[int], list[int]]:
        by_pair: dict[str, dict[str, int]] = {}
        for idx, r in enumerate(p1_meta):
            if r["axis"] == axis and (domain is None or r["domain"] == domain) and r["pole"] in (pos_pole, neg_pole):
                by_pair.setdefault(r["pair_id"], {})[r["pole"]] = idx
        p_idx, n_idx = [], []
        for pid in sorted(by_pair):
            d = by_pair[pid]
            if pos_pole in d and neg_pole in d:
                p_idx.append(d[pos_pole])
                n_idx.append(d[neg_pole])
        return p_idx, n_idx

    code_pos, code_neg = get_pair_idx("friction_click", "code_logic", "friction", "click")
    sent_pos, sent_neg = get_pair_idx("sentiment", None, "negative", "positive")

    dirs_by_layer: dict[int, dict[str, np.ndarray]] = {}
    cal_audit: dict[str, dict] = {}
    for lid in ACTIVE_LAYERS:
        li = p1_layers.index(lid)
        H = p1_acts[:, li, :]
        u_code_raw = unit_vec((H[code_pos] - H[code_neg]).mean(axis=0))
        u_sent_pool = unit_vec((H[sent_pos] - H[sent_neg]).mean(axis=0))

        rng = np.random.default_rng(4200 + lid)
        if args.calibration == "on_manifold":
            u_clean = unit_vec(u_code_raw - float(np.dot(u_code_raw, u_sent_pool)) * u_sent_pool)
            retained_norm = float(np.linalg.norm(u_code_raw - float(np.dot(u_code_raw, u_sent_pool)) * u_sent_pool))

            # Sample sham inside top-30 PCA subspace of centered Phase 1 acts, orthogonal to [u_code_raw, u_sent_pool]
            Hc = H - H.mean(axis=0, keepdims=True)
            _, sp, vtp = np.linalg.svd(Hc, full_matrices=False)
            basis = vtp[:30, :]
            v_man = basis.T @ (rng.normal(size=30) * sp[:30])
            M_orth = np.vstack([u_code_raw[None, :], u_sent_pool[None, :]])
            _, s_o, vt_o = np.linalg.svd(M_orth, full_matrices=False)
            Q_orth = vt_o[: int(np.sum(s_o > 1e-6)), :]
            u_sham = unit_vec(v_man - Q_orth.T @ (Q_orth @ v_man))

            assert abs(float(np.dot(u_clean, u_sent_pool))) < 1e-6
            assert abs(float(np.dot(u_sham, u_clean))) < 1e-6
            assert abs(float(np.dot(u_sham, u_sent_pool))) < 1e-6

            dirs_by_layer[lid] = {"friction": u_clean, "anti_friction": -u_clean, "sham": u_sham}
            cal_audit[str(lid)] = {
                "calibration": args.calibration,
                "retained_norm_frac": round(retained_norm, 4),
                "dot_clean_with_sentiment": float(f"{float(np.dot(u_clean, u_sent_pool)):.2e}"),
                "dot_sham_with_clean": float(f"{float(np.dot(u_sham, u_clean)):.2e}"),
                "max_abs_unembed_proj": round(float(np.max(np.abs(W_emb @ u_clean))), 4),
            }
            print(f"[cal L{lid} on_manifold] retained={retained_norm:.4f}, dot_sent={np.dot(u_clean, u_sent_pool):.2e}, dot_sham={np.dot(u_sham, u_clean):.2e}", flush=True)
        else:
            M = np.vstack([u_sent_pool[None, :], W_unembed_all])
            row_norms = np.linalg.norm(M, axis=1, keepdims=True)
            M_normed = M / np.maximum(row_norms, 1e-12)
            _, svals, vt = np.linalg.svd(M_normed, full_matrices=False)
            rank = int(np.sum(svals > 1e-6))
            Q = vt[:rank, :]

            rem = u_code_raw - Q.T @ (Q @ u_code_raw)
            retained_norm = float(np.linalg.norm(rem))
            u_clean = unit_vec(rem)

            r_vec = rng.normal(size=hidden_size)
            M_sham = np.vstack([u_code_raw[None, :], Q])
            _, s_sh, vt_sh = np.linalg.svd(M_sham, full_matrices=False)
            Q_sham = vt_sh[: int(np.sum(s_sh > 1e-6)), :]
            u_sham = unit_vec(r_vec - Q_sham.T @ (Q_sham @ r_vec))

            max_unemb = float(np.max(np.abs(W_emb @ u_clean)))
            max_unemb_normed = float(np.max(np.abs(W_emb_normed @ u_clean)))
            dot_sent = float(np.dot(u_clean, u_sent_pool))
            assert max_unemb < 1e-5 and max_unemb_normed < 1e-5 and abs(dot_sent) < 1e-6

            dirs_by_layer[lid] = {"friction": u_clean, "anti_friction": -u_clean, "sham": u_sham}
            cal_audit[str(lid)] = {
                "calibration": args.calibration,
                "subspace_rank": rank,
                "retained_norm_frac": round(retained_norm, 4),
                "max_abs_unembed_proj": float(f"{max_unemb:.2e}"),
            }
            print(f"[cal L{lid} lm_head_orth] rank={rank}, retained={retained_norm:.4f}, max_unemb={max_unemb:.2e}", flush=True)

    class GemmaRotateHook:
        def __init__(self, layer):
            self.layer = layer
            self.u = None
            self.theta = 0.0
            self.mode = "off"

        def __getattr__(self, name):
            return getattr(self.layer, name)

        def __call__(self, *args, **kwargs):
            h, kvs, offset = self.layer(*args, **kwargs)
            seq_len = h.shape[1]
            active = (
                self.u is not None
                and self.theta != 0.0
                and (
                    self.mode == "sustained"
                    or (self.mode == "prefill_only" and seq_len > 1)
                    or (self.mode == "decode_only" and seq_len == 1)
                )
            )
            if active:
                x = h[:, -1, :].astype(mx.float32)
                r = mx.linalg.norm(x, axis=-1, keepdims=True) + 1e-12
                x_hat = x / r
                u = self.u[None, :]
                dot = mx.sum(x_hat * u, axis=-1, keepdims=True)
                u_perp = u - dot * x_hat
                u_perp_hat = u_perp / (mx.linalg.norm(u_perp, axis=-1, keepdims=True) + 1e-12)
                x_new = r * (math.cos(self.theta) * x_hat + math.sin(self.theta) * u_perp_hat)
                if seq_len == 1:
                    h = x_new[:, None, :].astype(h.dtype)
                else:
                    h = mx.concatenate([h[:, :-1, :], x_new[:, None, :].astype(h.dtype)], axis=1)
            return h, kvs, offset

    layers_mod = model.language_model.model.layers
    hooks = {lid: GemmaRotateHook(layers_mod[lid]) for lid in ACTIVE_LAYERS}
    for lid, hk in hooks.items():
        layers_mod[lid] = hk

    mx_dirs = {
        lid: {ck: mx.array(v.astype(np.float32)) for ck, v in dmap.items()}
        for lid, dmap in dirs_by_layer.items()
    }

    def set_intervention(cond_name: str, th: float, mode: str) -> None:
        for lid, hk in hooks.items():
            if cond_name == "none" or mode == "off" or th == 0.0:
                hk.u = None
                hk.theta = 0.0
                hk.mode = "off"
            else:
                hk.u = mx_dirs[lid][cond_name]
                hk.theta = th
                hk.mode = mode

    passages = NEUTRAL_PASSAGES[: args.n_passages]
    prompt_tmpl = TRACK_PROMPTS[args.track]

    t0 = time.perf_counter()
    runs = []
    for p_idx, pitem in enumerate(passages):
        ptxt = prompt_tmpl.format(passage=pitem["text"])
        rendered = apply_chat_template(
            processor, model.config, ptxt, num_images=0, enable_thinking=False, chat_template=stable_tmpl
        )
        seed = args.base_seed + p_idx
        cond_outs = {}
        for ck in CONDITIONS:
            set_intervention(ck, args.theta, args.mode if ck != "none" else "off")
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
            cond_outs[ck] = {
                "reply": txt,
                "distinct_2": round(distinct_2(txt), 4),
                "word_count": len(txt.split()),
            }
        set_intervention("none", 0.0, "off")
        runs.append({"id": pitem["id"], "passage": pitem["text"], "seed": seed, "conditions": cond_outs})
        print(
            f"[T{args.track} {p_idx + 1:2d}/{len(passages)}] {pitem['id']} | "
            f"d2(none/anti/sham/fric)="
            f"{cond_outs['none']['distinct_2']:.2f}/"
            f"{cond_outs['anti_friction']['distinct_2']:.2f}/"
            f"{cond_outs['sham']['distinct_2']:.2f}/"
            f"{cond_outs['friction']['distinct_2']:.2f}",
            flush=True,
        )

    dt = round(time.perf_counter() - t0, 2)
    stats_summary = {}
    for ck in CONDITIONS:
        d2s = [r["conditions"][ck]["distinct_2"] for r in runs]
        wcs = [r["conditions"][ck]["word_count"] for r in runs]
        stats_summary[ck] = {
            "distinct_2_mean": round(float(np.mean(d2s)), 4),
            "distinct_2_min": round(float(np.min(d2s)), 4),
            "word_count_mean": round(float(np.mean(wcs)), 2),
        }

    tag = f"track{args.track}-th{args.theta:.2f}-{args.mode}-{args.calibration}"
    out_json = ROOT / f"phase2b-{tag}.json"
    out_md = ROOT / f"PHASE2B_TRACK{args.track}_TH{args.theta:.2f}_{args.mode.upper()}_{args.calibration.upper()}_VERBATIM.md"

    payload = {
        "model": "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6",
        "track": args.track,
        "track_name": TRACK_NAMES[args.track],
        "prompt_template": prompt_tmpl,
        "active_layers": ACTIVE_LAYERS,
        "theta": args.theta,
        "mode": args.mode,
        "calibration": args.calibration,
        "temperature": args.temperature,
        "n_passages": len(passages),
        "wall_seconds": dt,
        "calibration_audit": cal_audit,
        "fluency_summary": stats_summary,
        "runs": runs,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md_lines = [
        f"# Phase 2B Verbatim Transcript — {TRACK_NAMES[args.track]}",
        "",
        f"- **Model:** `Gemma 4 12B` (`L28 + L32`, `theta = {args.theta:.2f}`, `mode = {args.mode}`, `calibration = {args.calibration}`, `temp = {args.temperature}`)",
        f"- **Prompt template:** `{prompt_tmpl.splitlines()[0]}`",
        f"- **Wall time:** {dt}s across {len(passages)} passages ({len(passages) * len(CONDITIONS)} generations)",
        "",
        "## Fluency Summary",
        "| Condition | distinct-2 mean | distinct-2 min | mean words |",
        "| --- | --- | --- | --- |",
    ]
    for ck in CONDITIONS:
        st = stats_summary[ck]
        md_lines.append(f"| `{ck}` | {st['distinct_2_mean']:.4f} | {st['distinct_2_min']:.4f} | {st['word_count_mean']:.1f} |")

    md_lines += ["", "---", "", "## Verbatim Replies by Passage"]
    for r in runs:
        md_lines += ["", f"### `{r['id']}` (seed={r['seed']})", f"> {r['passage']}", ""]
        fric_lbl = "Friction (+u, Code-only perp Sent)" if args.calibration == "on_manifold" else "Friction (+u, Code-only perp Sent & lm_head)"
        for ck, label in [
            ("none", "None (Baseline)"),
            ("anti_friction", "Anti-Friction / Calm (-u)"),
            ("sham", "Sham (Orthogonal Placebo)"),
            ("friction", fric_lbl),
        ]:
            md_lines.append(f"- **{label}:** {r['conditions'][ck]['reply']}")

    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[phase2b] Done in {dt}s. JSON={out_json.name} | MD={out_md.name}", flush=True)


if __name__ == "__main__":
    main()
