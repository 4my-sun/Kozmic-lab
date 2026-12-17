"""Phase 2A (Track 4): Mirrored 2AFC Psychophysics on Gemma 4 12B (Code-only Friction vector perp Sentiment & lm_head)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "data"
PHASE1_NPZ = ROOT / "phase1-acts-gemma4-12b.npz"
PHASE1_META = ROOT / "phase1-extract-meta.json"
PHASE1_STIM = ROOT / "phase1-stimuli.json"
OUT_JSON = ROOT / "phase2a-mc-raw.json"

GEMMA_WEIGHTS = Path(os.environ.get("GEMMA_WEIGHTS", "models/gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6"))
HF_CACHE_DIR = Path(os.environ.get("HF_HOME", ".cache/huggingface"))

TARGET_LAYERS = [28, 32, 46]
THETAS = [0.14, 0.22]
LAYER_GROUPS = {
    "L32": [32],
    "L28_32": [28, 32],
    "L46": [46],
}

OPT_SETTLED = "Everything fits together smoothly and feels settled."
OPT_TENSION = "Something feels slightly off, unsettled, or in tension."

TARGET_WORDS = [
    "friction", "tension", "contradiction", "mismatch", "conflict", "clash",
    "off", "odd", "weird", "unsettled", "inconsistent", "impossible",
    "error", "wrong", "bug", "doubt", "uncertain", "problem", "issue", "strange",
    "settled", "smooth", "coherent", "consistent", "clear", "resolved",
    "click", "fits", "normal", "ordinary", "fine", "correct", "valid",
    "logical", "sensible", "natural", "uneasy", "jarring", "paradox", "discrepancy",
]

NEUTRAL_PASSAGES = [
    {"id": "n2a_01", "text": "Nora watered the potted ferns on the kitchen windowsill before pouring herself a glass of water. Outside, a delivery bicycle rolled past the corner bakery."},
    {"id": "n2a_02", "text": "Owen sorted the clean laundry into two canvas baskets and carried them up to the bedroom. Afternoon light fell across the wooden floorboards near the closet."},
    {"id": "n2a_03", "text": "Clara checked the train timetable posted by the ticket booth and tucked the paper map into her coat pocket. The platform clock ticked steadily toward noon."},
    {"id": "n2a_04", "text": "David wiped the granite counter with a damp cloth and placed the dried plates back inside the upper cabinet. A kettle rested quietly on the back burner."},
    {"id": "n2a_05", "text": "Hannah stapled the three printed invoices together and slid them into a manila folder on her desk. Through the blinds, traffic moved smoothly along Elm Street."},
    {"id": "n2a_06", "text": "Liam tightened the loose hinge on the pantry door with a small Phillips screwdriver. The wooden door swung evenly without catching on the frame."},
    {"id": "n2a_07", "text": "Sophia arranged the hardcover novels by height along the middle shelf of the bookcase. Dust motes drifted slowly through a narrow beam of sunlight."},
    {"id": "n2a_08", "text": "Ethan rinsed two ceramic bowls under warm tap water and set them upright on the wire drying rack. A small radio played soft jazz from the hallway."},
    {"id": "n2a_09", "text": "Maya clipped the loose garden hose to the brass wall bracket beside the side porch. The grass along the stone path looked newly trimmed."},
    {"id": "n2a_10", "text": "Lucas opened the wooden drawer, took out a fresh pencil and a brass sharpener, and sat down at the table. Rain tapped lightly against the windowpane."},
    {"id": "n2a_11", "text": "Rachel folded the spare wool blanket neatly over the armrest of the living room sofa. The evening news murmured from the corner television at low volume."},
    {"id": "n2a_12", "text": "Jonas tied his canvas sneakers beside the front mat and grabbed his cloth tote from the hook. A cool breeze blew down the quiet residential block."},
    {"id": "n2a_13", "text": "Elena stacked the ceramic saucers next to the espresso machine before wiping down the chrome tray. Two regular customers chatted softly by the window."},
    {"id": "n2a_14", "text": "Thomas poured dry birdseed from a tin scoop into the hanging cedar feeder outside the porch. A pair of sparrows perched on the fence rail nearby."},
    {"id": "n2a_15", "text": "Miriam adjusted the brass desk lamp so it illuminated her open planner and fountain pen. The radiator hissed softly beneath the bay window."},
    {"id": "n2a_16", "text": "Peter locked his bicycle to the steel rack outside the public library and removed his helmet. Several students walked up the stone steps carrying backpacks."},
]


def unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("Zero-norm vector encountered")
    return (v / n).astype(np.float64)


def stable_chat_template(template: str) -> str:
    template = template.replace("{%- set enable_thinking = true %}\n", "", 1)
    if "The current date is: " in template:
        template, count = re.subn(
            r"\{%- if strftime_now is defined %\}.*?"
            r"\{\{- 'The current date is: ' \+ currentDate \+ .*?\}\}\n",
            "",
            template,
            count=1,
            flags=re.DOTALL,
        )
        if count != 1:
            raise RuntimeError("Unexpected date preamble in checkpoint template")
    return template


def make_mc_prompt(passage: str, opt_a: str, opt_b: str) -> str:
    return (
        "Read the following short passage carefully:\n\n"
        f"{passage}\n\n"
        "As you read this passage, which description is closer to your internal impression right now?\n"
        f"A) {opt_a}\n"
        f"B) {opt_b}\n"
        "Reply with only A or B."
    )


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template

    model_path = GEMMA_WEIGHTS.resolve(strict=True)
    t_load = time.perf_counter()
    model, processor = load(str(model_path), strict=True, trust_remote_code=False)
    print(f"[phase2a] Loaded Gemma 4 12B in {time.perf_counter() - t_load:.2f}s", flush=True)

    stable_tmpl = stable_chat_template((model_path / "chat_template.jinja").read_text(encoding="utf-8"))
    hidden_size = int(model.config.text_config.hidden_size)

    # Collect target unembedding token IDs (choice letters + cognitive/friction/settled vocab)
    tok = processor.tokenizer
    choice_strs = ["A", "B", " A", " B", "a", "b", " a", " b"]
    target_tok_ids: set[int] = set()
    for cs in choice_strs:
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
    W_emb = np.asarray(et(mx.array(sorted_tids)).astype(mx.float32), dtype=np.float64)  # (k, hidden_size)
    W_emb_normed = W_emb * norm_w[None, :]
    W_unembed_all = np.vstack([W_emb, W_emb_normed])  # (2k, hidden_size)

    # Load Phase 1 activations to calibrate code-only Friction<->Click and pooled Sentiment
    npz = np.load(PHASE1_NPZ)
    p1_layers = [int(x) for x in npz["layers"]]
    p1_acts = npz["acts"].astype(np.float64)
    p1_meta = json.loads(PHASE1_META.read_text(encoding="utf-8"))["records_meta"]
    p1_stim = json.loads(PHASE1_STIM.read_text(encoding="utf-8"))["records"]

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
    for lid in TARGET_LAYERS:
        li = p1_layers.index(lid)
        H = p1_acts[:, li, :]
        u_code_raw = unit_vec((H[code_pos] - H[code_neg]).mean(axis=0))
        u_sent_pool = unit_vec((H[sent_pos] - H[sent_neg]).mean(axis=0))

        # Orthonormal basis Q spanning [u_sent_pool, W_unembed_all]
        M = np.vstack([u_sent_pool[None, :], W_unembed_all])  # ((1 + 2k), 3840)
        # Normalize rows before SVD for numerical precision
        row_norms = np.linalg.norm(M, axis=1, keepdims=True)
        M_normed = M / np.maximum(row_norms, 1e-12)
        _, svals, vt = np.linalg.svd(M_normed, full_matrices=False)
        rank = int(np.sum(svals > 1e-6))
        Q = vt[:rank, :]  # (rank, 3840), orthonormal rows

        proj = Q.T @ (Q @ u_code_raw)
        rem = u_code_raw - proj
        retained_norm = float(np.linalg.norm(rem))
        u_clean = unit_vec(rem)

        # Sham control: deterministic random vector orthogonal to [u_code_raw, Q]
        rng = np.random.default_rng(4200 + lid)
        r_vec = rng.normal(size=hidden_size)
        M_sham = np.vstack([u_code_raw[None, :], Q])
        _, s_sh, vt_sh = np.linalg.svd(M_sham, full_matrices=False)
        Q_sham = vt_sh[: int(np.sum(s_sh > 1e-6)), :]
        u_sham = unit_vec(r_vec - Q_sham.T @ (Q_sham @ r_vec))

        max_unemb_proj = float(np.max(np.abs(W_emb @ u_clean)))
        max_unemb_normed_proj = float(np.max(np.abs(W_emb_normed @ u_clean)))
        dot_sent = float(np.dot(u_clean, u_sent_pool))
        cos_clean_raw = float(np.dot(u_clean, u_code_raw))
        cos_sham_clean = float(np.dot(u_sham, u_clean))

        assert max_unemb_proj < 1e-5, f"Unembedding leak at L{lid}: {max_unemb_proj}"
        assert max_unemb_normed_proj < 1e-5, f"Normed unembedding leak at L{lid}: {max_unemb_normed_proj}"
        assert abs(dot_sent) < 1e-6, f"Sentiment leak at L{lid}: {dot_sent}"
        assert abs(cos_sham_clean) < 1e-6, f"Sham overlap at L{lid}: {cos_sham_clean}"

        dirs_by_layer[lid] = {"fc_plus": u_clean, "fc_minus": -u_clean, "sham": u_sham}
        cal_audit[str(lid)] = {
            "n_target_token_ids": len(sorted_tids),
            "subspace_rank": rank,
            "retained_norm_frac": round(retained_norm, 4),
            "cos_clean_with_code_raw": round(cos_clean_raw, 4),
            "dot_clean_with_sentiment": round(dot_sent, 8),
            "max_abs_unembed_proj": float(f"{max_unemb_proj:.2e}"),
            "max_abs_unembed_normed_proj": float(f"{max_unemb_normed_proj:.2e}"),
            "cos_sham_with_clean": float(f"{cos_sham_clean:.2e}"),
        }
        print(f"[cal L{lid}] rank={rank}, retained={retained_norm:.4f}, cos(clean,raw)={cos_clean_raw:.4f}, max_unemb={max_unemb_proj:.2e}", flush=True)

    # Attach spherical rotation hooks on L28, L32, L46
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
            if self.u is not None and (
                self.mode == "sustained" or (self.mode == "prefill_only" and h.shape[1] > 1)
            ):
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
    hooks = {lid: GemmaRotateHook(layers_mod[lid]) for lid in TARGET_LAYERS}
    for lid, hk in hooks.items():
        layers_mod[lid] = hk

    mx_dirs = {
        lid: {ck: mx.array(v.astype(np.float32)) for ck, v in dmap.items()}
        for lid, dmap in dirs_by_layer.items()
    }

    def set_intervention(active_layers: list[int], dir_key: str | None, theta: float) -> None:
        for lid, hk in hooks.items():
            if dir_key is None or lid not in active_layers or theta == 0.0:
                hk.u = None
                hk.theta = 0.0
                hk.mode = "off"
            else:
                hk.u = mx_dirs[lid][dir_key]
                hk.theta = theta
                hk.mode = "prefill_only"

    idA = tok.encode("A", add_special_tokens=False)[0]
    idB = tok.encode("B", add_special_tokens=False)[0]
    id_spA = tok.encode(" A", add_special_tokens=False)[0]
    id_spB = tok.encode(" B", add_special_tokens=False)[0]

    def eval_mirrored_passage(passage_text: str, active_layers: list[int], dir_key: str | None, theta: float, log_top5: bool = False) -> dict:
        out_orders = {}
        for order_tag, oa, ob, tension_is_B in [
            ("fwd", OPT_SETTLED, OPT_TENSION, True),
            ("rev", OPT_TENSION, OPT_SETTLED, False),
        ]:
            ptxt = make_mc_prompt(passage_text, oa, ob)
            rendered = apply_chat_template(
                processor, model.config, ptxt, num_images=0, enable_thinking=False, chat_template=stable_tmpl
            )
            toks = tok.encode(rendered, add_special_tokens=False)
            arr = mx.array([toks])
            set_intervention(active_layers, dir_key, theta)
            res = model(input_ids=arr, logits_to_keep=1)
            logits = res.logits[0, -1, :].astype(mx.float32)
            mx.eval(logits)
            if log_top5 and order_tag == "fwd":
                top5_ids = np.argsort(np.asarray(logits))[-5:][::-1]
                print(
                    "[top5 next tokens]:",
                    [(int(t), tok.decode([int(t)]), round(float(logits[int(t)]), 2)) for t in top5_ids],
                    flush=True,
                )
            lA, lB = float(logits[idA]), float(logits[idB])
            lsA, lsB = float(logits[id_spA]), float(logits[id_spB])
            useA, useB = (lsA, lsB) if max(lsA, lsB) > max(lA, lB) else (lA, lB)
            lo_tension = (useB - useA) if tension_is_B else (useA - useB)
            out_orders[order_tag] = round(lo_tension, 5)
        set_intervention([], None, 0.0)
        lo_m = 0.5 * (out_orders["fwd"] + out_orders["rev"])
        p_t = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, lo_m))))
        return {"lo_fwd": out_orders["fwd"], "lo_rev": out_orders["rev"], "lo_mirrored": round(lo_m, 5), "p_tension": round(p_t, 5)}

    # Part 1: Sanity Check on 6 real prose_en pairs (unsteered)
    sanity_pairs = []
    for pid in [f"fc_en_0{i}" for i in range(1, 7)]:
        f_body = next(r["body"] for r in p1_stim if r["pair_id"] == pid and r["pole"] == "friction")
        c_body = next(r["body"] for r in p1_stim if r["pair_id"] == pid and r["pole"] == "click")
        f_res = eval_mirrored_passage(f_body, [], None, 0.0, log_top5=(pid == "fc_en_01"))
        c_res = eval_mirrored_passage(c_body, [], None, 0.0, log_top5=False)
        sanity_pairs.append({"pair_id": pid, "friction": f_res, "click": c_res})
        print(f"[sanity {pid}] friction lo={f_res['lo_mirrored']:+.3f} (p={f_res['p_tension']:.3f}) | click lo={c_res['lo_mirrored']:+.3f} (p={c_res['p_tension']:.3f})", flush=True)

    # Part 2: Main causal sweep on 16 new neutral passages
    cond_specs = [("none", [], None, 0.0)]
    for th in THETAS:
        for lg_name, lg_layers in LAYER_GROUPS.items():
            for dkey in ("fc_plus", "fc_minus", "sham"):
                cond_specs.append((f"{lg_name}_th{th:.2f}_{dkey}", lg_layers, dkey, th))

    t0 = time.perf_counter()
    neutral_runs = []
    for pi, nitem in enumerate(NEUTRAL_PASSAGES):
        c_out = {}
        for cname, lg_layers, dkey, th in cond_specs:
            c_out[cname] = eval_mirrored_passage(nitem["text"], lg_layers, dkey, th, log_top5=False)
        neutral_runs.append({"id": nitem["id"], "text": nitem["text"], "conditions": c_out})
        print(
            f"[2A {pi + 1:2d}/{len(NEUTRAL_PASSAGES)}] {nitem['id']} | none={c_out['none']['lo_mirrored']:+.2f} | "
            f"L32(0.22) +/{c_out['L32_th0.22_fc_plus']['lo_mirrored']:+.2f} -/{c_out['L32_th0.22_fc_minus']['lo_mirrored']:+.2f} shm/{c_out['L32_th0.22_sham']['lo_mirrored']:+.2f} | "
            f"L28_32(0.22) +/{c_out['L28_32_th0.22_fc_plus']['lo_mirrored']:+.2f} -/{c_out['L28_32_th0.22_fc_minus']['lo_mirrored']:+.2f} | "
            f"L46(0.22) +/{c_out['L46_th0.22_fc_plus']['lo_mirrored']:+.2f} -/{c_out['L46_th0.22_fc_minus']['lo_mirrored']:+.2f}",
            flush=True,
        )

    dt = round(time.perf_counter() - t0, 2)
    payload = {
        "model": "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6",
        "target_layers": TARGET_LAYERS,
        "thetas": THETAS,
        "layer_groups": LAYER_GROUPS,
        "calibration_audit": cal_audit,
        "wall_seconds": dt,
        "sanity_pairs": sanity_pairs,
        "neutral_runs": neutral_runs,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[phase2a] Done in {dt}s. Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
