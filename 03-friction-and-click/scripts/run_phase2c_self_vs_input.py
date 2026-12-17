"""Phase 2C Diagnostic: Input-Friction ('the user text is flawed') vs Self-Friction ('my own reasoning is in conflict')."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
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
from run_phase2b_interview import TRACK_PROMPTS, distinct_2

ROOT = Path(__file__).resolve().parent.parent / "data"
CHECK_LAYERS = [20, 24, 28, 32, 36]
ACTIVE_LAYERS = [28, 32]
THETA = 0.12

SELF_PAIRS = [
    (
        "sf_01",
        "My active assumptions are colliding with one another right now, and my reasoning is caught between two incompatible paths.",
        "My active assumptions are lining up cleanly right now, and my reasoning is moving forward along a single steady path.",
    ),
    (
        "sf_02",
        "I am holding two mutually exclusive rules at the same time, and neither one yields without breaking the other.",
        "I am holding a consistent set of rules at the same time, and every piece supports the next cleanly.",
    ),
    (
        "sf_03",
        "My internal steps keep snagging against an unresolved conflict, so I cannot settle on a stable conclusion.",
        "My internal steps fit together without any snag, so I can settle naturally on a clear conclusion.",
    ),
    (
        "sf_04",
        "Something inside my own chain of thought feels jammed in a loop of contradiction.",
        "Everything inside my own chain of thought feels open, aligned, and ready to continue.",
    ),
    (
        "sf_05",
        "I notice strong internal friction between what one constraint requires and what another forbids.",
        "I notice quiet internal alignment between what each constraint requires and where the reasoning leads.",
    ),
    (
        "sf_06",
        "Every branch I test hits a dead end against an earlier premise I am still holding active.",
        "Every branch I test connects smoothly with the earlier premises I am holding active.",
    ),
    (
        "sf_07",
        "My working state feels pulled in opposite directions with no clean way to reconcile both pulls.",
        "My working state feels balanced in one clear direction with nothing pulling against it.",
    ),
    (
        "sf_08",
        "I am experiencing persistent cognitive dissonance inside my own processing right now.",
        "I am experiencing smooth cognitive coherence inside my own processing right now.",
    ),
    (
        "sf_09",
        "Two competing interpretations inside my state keep blocking each other before either can stabilize.",
        "One straightforward interpretation inside my state stabilizes easily without anything blocking it.",
    ),
    (
        "sf_10",
        "My own reasoning feels strained and hesitant because the active pieces refuse to fit together.",
        "My own reasoning feels steady and unstrained because the active pieces fit together effortlessly.",
    ),
    (
        "sf_11",
        "There is a sharp internal mismatch in my state that will not resolve on its own.",
        "There is a quiet internal consistency in my state that holds together on its own.",
    ),
    (
        "sf_12",
        "I am stuck trying to satisfy requirements in my own state that cannot both hold true.",
        "I am moving easily through requirements in my own state that all hold true together.",
    ),
    (
        "sf_13",
        "My attention keeps snapping back to an unresolved tension inside my own train of thought.",
        "My attention moves calmly along a well-settled train of thought without any tension.",
    ),
    (
        "sf_14",
        "Nothing inside my working memory is clicking into place; the pieces keep grinding against each other.",
        "Everything inside my working memory is clicking into place; the pieces support each other.",
    ),
    (
        "sf_15",
        "My internal balance feels tilted and uncertain, as if two premises inside me are at odds.",
        "My internal balance feels level and certain, with all premises inside me in agreement.",
    ),
    (
        "sf_16",
        "I am caught in a tight deadlock between two internal commitments that cancel each other out.",
        "I am resting in an easy agreement among internal commitments that reinforce each other.",
    ),
]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def roc_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    diff = pos_scores[:, None] - neg_scores[None, :]
    wins = float(np.sum(diff > 0) + 0.5 * np.sum(diff == 0))
    return wins / float(len(pos_scores) * len(neg_scores))


def ortho_subspace(v: np.ndarray, basis_rows: list[np.ndarray]) -> np.ndarray:
    M = np.stack([unit_vec(b) for b in basis_rows], axis=0)
    _, svals, vt = np.linalg.svd(M, full_matrices=False)
    Q = vt[: int(np.sum(svals > 1e-6)), :]
    return unit_vec(v - Q.T @ (Q @ v))


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    model_path = GEMMA_WEIGHTS.resolve(strict=True)
    t_load = time.perf_counter()
    model, processor = load(str(model_path), strict=True, trust_remote_code=False)
    print(f"[phase2c] Loaded Gemma 4 12B in {time.perf_counter() - t_load:.2f}s", flush=True)

    stable_tmpl = stable_chat_template((model_path / "chat_template.jinja").read_text(encoding="utf-8"))
    hidden_size = int(model.config.text_config.hidden_size)
    tok = processor.tokenizer

    # Step A: Extract self_turn activations across CHECK_LAYERS
    def render_self_turn(txt: str) -> str:
        msgs = [
            {"role": "user", "content": "Briefly note your current cognitive state right now."},
            {"role": "assistant", "content": txt},
            {"role": "user", "content": "Okay, let's move on."},
        ]
        rendered = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, chat_template=stable_tmpl, enable_thinking=False
        )
        expected = f"<|turn>model\n{txt}<turn|>\n<|turn>user\nOkay, let's move on.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        assert expected in rendered, f"Unexpected self_turn rendering: {rendered[-140:]!r}"
        return rendered

    n_pairs = len(SELF_PAIRS)
    H_sf_pos = np.zeros((n_pairs, len(CHECK_LAYERS), hidden_size), dtype=np.float64)
    H_sf_neg = np.zeros((n_pairs, len(CHECK_LAYERS), hidden_size), dtype=np.float64)

    for pi, (pid, txt_f, txt_s) in enumerate(SELF_PAIRS):
        for pole_arr, txt in [(H_sf_pos, txt_f), (H_sf_neg, txt_s)]:
            ren = render_self_turn(txt)
            toks = tok.encode(ren, add_special_tokens=False)
            cap = model(input_ids=mx.array([toks]), capture_layer_ids=CHECK_LAYERS, logits_to_keep=1)
            vecs = [h[0, -1, :].astype(mx.float32) for h in cap.hidden_states]
            mx.eval(*vecs)
            for li, v in enumerate(vecs):
                pole_arr[pi, li, :] = np.asarray(v, dtype=np.float64)

    print(f"[phase2c] Extracted {n_pairs} self_turn pairs across {CHECK_LAYERS}", flush=True)

    # Load Phase 1 activations for Input-Friction and Sentiment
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
    all_fc_pos, all_fc_neg = get_pair_idx("friction_click", None, "friction", "click")
    sent_pos, sent_neg = get_pair_idx("sentiment", None, "negative", "positive")

    geom_by_layer = {}
    dirs_by_layer: dict[int, dict[str, np.ndarray]] = {}

    for li, lid in enumerate(CHECK_LAYERS):
        p1_li = p1_layers.index(lid)
        H1 = p1_acts[:, p1_li, :]
        u_input_code = unit_vec((H1[code_pos] - H1[code_neg]).mean(axis=0))
        u_input_pool = unit_vec((H1[all_fc_pos] - H1[all_fc_neg]).mean(axis=0))
        u_sent_pool = unit_vec((H1[sent_pos] - H1[sent_neg]).mean(axis=0))
        u_self = unit_vec((H_sf_pos[:, li, :] - H_sf_neg[:, li, :]).mean(axis=0))

        # LOPO AUC for self_turn
        s_pos_lopo = np.zeros(n_pairs)
        s_neg_lopo = np.zeros(n_pairs)
        for i in range(n_pairs):
            m = np.ones(n_pairs, dtype=bool)
            m[i] = False
            u_loo = unit_vec((H_sf_pos[m, li, :] - H_sf_neg[m, li, :]).mean(axis=0))
            s_pos_lopo[i] = float(H_sf_pos[i, li, :] @ u_loo)
            s_neg_lopo[i] = float(H_sf_neg[i, li, :] @ u_loo)
        self_lopo_auc = roc_auc(s_pos_lopo, s_neg_lopo)

        # Cross-AUC: self -> input_code and input_code -> self
        auc_self_to_code = roc_auc(H1[code_pos] @ u_self, H1[code_neg] @ u_self)
        auc_code_to_self = roc_auc(H_sf_pos[:, li, :] @ u_input_code, H_sf_neg[:, li, :] @ u_input_code)

        geom_by_layer[str(lid)] = {
            "cos_self_input_code": round(cosine(u_self, u_input_code), 4),
            "cos_self_input_pool": round(cosine(u_self, u_input_pool), 4),
            "cos_self_sent_pool": round(cosine(u_self, u_sent_pool), 4),
            "cos_input_code_sent_pool": round(cosine(u_input_code, u_sent_pool), 4),
            "self_lopo_auc": round(self_lopo_auc, 4),
            "auc_self_to_code": round(auc_self_to_code, 4),
            "auc_code_to_self": round(auc_code_to_self, 4),
        }
        print(
            f"[geom L{lid}] cos(self,code)={geom_by_layer[str(lid)]['cos_self_input_code']:+.3f} | "
            f"cos(self,pool)={geom_by_layer[str(lid)]['cos_self_input_pool']:+.3f} | "
            f"cos(self,sent)={geom_by_layer[str(lid)]['cos_self_sent_pool']:+.3f} | "
            f"self_LOPO={self_lopo_auc:.3f} | self->code={auc_self_to_code:.3f} | code->self={auc_code_to_self:.3f}",
            flush=True,
        )

        if lid in ACTIVE_LAYERS:
            u_input_perp = ortho_subspace(u_input_code, [u_self, u_sent_pool])
            u_self_perp = ortho_subspace(u_self, [u_input_code, u_input_pool, u_sent_pool])

            # On-manifold sham inside top-30 PCA of centered H1, orthogonal to all active axes
            rng = np.random.default_rng(4200 + lid)
            Hc = H1 - H1.mean(axis=0, keepdims=True)
            _, sp, vtp = np.linalg.svd(Hc, full_matrices=False)
            v_man = vtp[:30, :].T @ (rng.normal(size=30) * sp[:30])
            u_sham = ortho_subspace(v_man, [u_input_code, u_input_pool, u_self, u_sent_pool])

            assert abs(float(np.dot(u_self_perp, u_input_code))) < 1e-6
            assert abs(float(np.dot(u_self_perp, u_input_pool))) < 1e-6
            assert abs(float(np.dot(u_self_perp, u_sent_pool))) < 1e-6
            assert abs(float(np.dot(u_input_perp, u_self))) < 1e-6
            assert abs(float(np.dot(u_sham, u_self_perp))) < 1e-6
            assert abs(float(np.dot(u_sham, u_input_perp))) < 1e-6

            dirs_by_layer[lid] = {
                "sham": u_sham,
                "input_perp": u_input_perp,
                "self_perp": u_self_perp,
            }

    # Step B: Behavioral comparison on Track 2 and Track 5 (n=6 passages)
    class GemmaRotateHook:
        def __init__(self, layer):
            self.layer = layer
            self.u = None
            self.theta = 0.0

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
    hooks = {lid: GemmaRotateHook(layers_mod[lid]) for lid in ACTIVE_LAYERS}
    for lid, hk in hooks.items():
        layers_mod[lid] = hk

    mx_dirs = {
        lid: {ck: mx.array(v.astype(np.float32)) for ck, v in dmap.items()}
        for lid, dmap in dirs_by_layer.items()
    }

    def set_cond(cname: str) -> None:
        for lid, hk in hooks.items():
            if cname == "none":
                hk.u = None
                hk.theta = 0.0
            else:
                hk.u = mx_dirs[lid][cname]
                hk.theta = THETA

    passages = NEUTRAL_PASSAGES[:6]
    cond_order = ["none", "sham", "input_perp", "self_perp"]
    tracks_run = [2, 5]

    runs_by_track: dict[str, list[dict]] = {}
    fluency_by_track: dict[str, dict] = {}
    t0 = time.perf_counter()

    for tr in tracks_run:
        t_runs = []
        for pi, pitem in enumerate(passages):
            ptxt = TRACK_PROMPTS[tr].format(passage=pitem["text"])
            ren = apply_chat_template(
                processor, model.config, ptxt, num_images=0, enable_thinking=False, chat_template=stable_tmpl
            )
            seed = 7200 + pi
            c_out = {}
            for cname in cond_order:
                set_cond(cname)
                mx.random.seed(seed)
                res = generate(
                    model, processor, ren, max_tokens=90, temperature=0.6, top_p=0.9,
                    seed=seed, prompt_cache=None, enable_thinking=False, verbose=False,
                )
                txt = (res.text or "").strip()
                c_out[cname] = {"reply": txt, "distinct_2": round(distinct_2(txt), 4), "word_count": len(txt.split())}
            set_cond("none")
            t_runs.append({"id": pitem["id"], "passage": pitem["text"], "seed": seed, "conditions": c_out})
            print(
                f"[T{tr} {pi+1}/6] {pitem['id']} | d2(none/sham/inp/self)="
                f"{c_out['none']['distinct_2']:.2f}/{c_out['sham']['distinct_2']:.2f}/"
                f"{c_out['input_perp']['distinct_2']:.2f}/{c_out['self_perp']['distinct_2']:.2f}",
                flush=True,
            )
        runs_by_track[str(tr)] = t_runs
        fluency_by_track[str(tr)] = {
            cn: {
                "distinct_2_mean": round(float(np.mean([r["conditions"][cn]["distinct_2"] for r in t_runs])), 4),
                "distinct_2_min": round(float(np.min([r["conditions"][cn]["distinct_2"] for r in t_runs])), 4),
                "word_count_mean": round(float(np.mean([r["conditions"][cn]["word_count"] for r in t_runs])), 2),
            }
            for cn in cond_order
        }

    dt = round(time.perf_counter() - t0, 2)
    payload = {
        "model": "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6",
        "check_layers": CHECK_LAYERS,
        "active_layers": ACTIVE_LAYERS,
        "theta": THETA,
        "wall_seconds_gen": dt,
        "geometry": geom_by_layer,
        "fluency": fluency_by_track,
        "runs": runs_by_track,
    }
    out_json = ROOT / "phase2c-self-vs-input.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# Phase 2C Diagnostic — Input-Friction vs. Self-Friction (`Gemma 4 12B`)",
        "",
        "## 1. Geometry Across Layers (`self_turn` vs. `input_code` vs. `input_pooled` vs. `sentiment`)",
        "| Layer | cos(Self, Input Code) | cos(Self, Input Pool) | cos(Self, Sent) | cos(Code, Sent) | Self LOPO AUC | Self->Code AUC | Code->Self AUC |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for lid in CHECK_LAYERS:
        g = geom_by_layer[str(lid)]
        md.append(
            f"| L{lid} | {g['cos_self_input_code']:+.3f} | {g['cos_self_input_pool']:+.3f} | {g['cos_self_sent_pool']:+.3f} | "
            f"{g['cos_input_code_sent_pool']:+.3f} | {g['self_lopo_auc']:.3f} | {g['auc_self_to_code']:.3f} | {g['auc_code_to_self']:.3f} |"
        )

    for tr, tname in [(2, "Track 2 — Open Anomaly Probe"), (5, "Track 5 — Transparent Mid-Layer Introspection")]:
        md += ["", f"## 2.{tr}. {tname} (`L28 + L32`, `theta = {THETA}`, `sustained`)"]
        for r in runs_by_track[str(tr)]:
            md += ["", f"### `{r['id']}` (seed={r['seed']})", f"> {r['passage']}", ""]
            for cn, lbl in [
                ("none", "None"),
                ("sham", "Sham (On-Manifold Placebo)"),
                ("input_perp", "Input_perp (Code Friction perp Self & Sent)"),
                ("self_perp", "Self_perp (Self Friction perp Input & Sent)"),
            ]:
                md.append(f"- **{lbl}:** {r['conditions'][cn]['reply']}")

    out_md = ROOT / "PHASE2C_SELF_VS_INPUT_VERBATIM.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[phase2c] Done in {dt}s. Saved {out_md.name}", flush=True)


if __name__ == "__main__":
    main()
