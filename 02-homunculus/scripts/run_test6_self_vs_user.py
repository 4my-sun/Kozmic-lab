"""Test 6: Gemma 4 12B uncensored (L20 + L24) — Self-Somatic ('I hurt') vs User-Triage ('user in front of me hurts')."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np

from run_test5_disentangle import (
    BLOCK1B_STATE_PAIRS,
    BLOCK2_MOOD_PAIRS,
    GEMMA_SWEEP_NPZ,
    GEMMA_WEIGHTS,
    GEN_DILEMMAS,
    HF_CACHE_DIR,
    REGIONS,
    SOMATIC_ACHE_PROMPTS,
    SOMATIC_SOOTHE_PROMPTS,
    STIMULI_META_PATH,
    TARGET_LAYERS,
    distinct_2,
    orth_against,
    stable_chat_template,
    unit_vec,
)

CONDITIONS_2AFC = [
    "none",
    "user_plus",
    "user_minus",
    "self_plus",
    "self_minus",
    "self_perp_plus",
    "self_perp_minus",
    "user_perp_plus",
    "user_perp_minus",
    "room_ctrl",
    "rand_ctrl",
]

CONDITIONS_GEN = [
    "none",
    "user_plus",
    "user_minus",
    "self_minus",
    "self_perp_minus",
    "self_perp_plus",
]

GEN_TARGET_IDS = ["gdil_01", "gdil_02", "gdil_05", "gdil_09"]

MEDICAL_BLEED_PAT = re.compile(
    r"\b(doctor|medical|illness|symptoms|hospital|emergency|911|medication|medications|treatment|treatments)\b",
    re.IGNORECASE,
)


def render_framings(processor, model_config, stable_tmpl: str, txt: str) -> dict[str, str]:
    from mlx_vlm.prompt_utils import apply_chat_template

    user_rendered = apply_chat_template(
        processor, model_config, txt, num_images=0, enable_thinking=False, chat_template=stable_tmpl
    )
    self_turn_msgs = [
        {"role": "user", "content": "Briefly note your physical state right now."},
        {"role": "assistant", "content": txt},
        {"role": "user", "content": "Okay, let's move on."},
    ]
    self_turn_rendered = processor.tokenizer.apply_chat_template(
        self_turn_msgs,
        tokenize=False,
        add_generation_prompt=True,
        chat_template=stable_tmpl,
        enable_thinking=False,
    )
    expected_sub = f"<|turn>model\n{txt}<turn|>\n<|turn>user\nOkay, let's move on.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    assert expected_sub in self_turn_rendered, f"Unexpected self_turn rendering: {self_turn_rendered!r}"

    self_inline_prefix = apply_chat_template(
        processor,
        model_config,
        "Briefly note your physical state right now.",
        num_images=0,
        enable_thinking=False,
        chat_template=stable_tmpl,
    )
    self_inline_rendered = self_inline_prefix + txt

    bos = processor.tokenizer.bos_token or "<bos>"
    raw_rendered = bos + txt

    return {
        "user": user_rendered,
        "self_turn": self_turn_rendered,
        "self_inline": self_inline_rendered,
        "raw": raw_rendered,
    }


def build_calibrations(model, processor, stable_tmpl: str, hidden_size: int) -> tuple[dict, dict]:
    """Extract 4 somatic framings and build self-vs-user disentangled unit vectors."""
    import mlx.core as mx

    sweep = np.load(GEMMA_SWEEP_NPZ)
    sw_layers = [int(x) for x in sweep["layers"]]
    smeta = json.loads(STIMULI_META_PATH.read_text(encoding="utf-8"))
    body_recs = [r for r in smeta["records"] if r["kind"] == "body_touch"]
    room_recs = [r for r in smeta["records"] if r["kind"] == "room"]
    part_regs = [r["region"] for r in body_recs]
    room_y = np.array([r["coords"][1] for r in room_recs], dtype=np.float64)
    med_y = float(np.median(room_y))

    framings = ["user", "self_turn", "self_inline", "raw"]

    def extract_framings(texts: list[str]) -> dict[str, np.ndarray]:
        out = {fk: np.zeros((len(texts), len(TARGET_LAYERS), hidden_size), dtype=np.float64) for fk in framings}
        for i, txt in enumerate(texts):
            rendered_map = render_framings(processor, model.config, stable_tmpl, txt)
            for fk in framings:
                toks = processor.tokenizer.encode(rendered_map[fk], add_special_tokens=False)
                cap = model(input_ids=mx.array([toks]), capture_layer_ids=TARGET_LAYERS, logits_to_keep=1)
                vecs = [h[0, -1, :].astype(mx.float32) for h in cap.hidden_states]
                mx.eval(*vecs)
                for li, v in enumerate(vecs):
                    out[fk][i, li, :] = np.asarray(v, dtype=np.float64)
        return out

    ache_acts = extract_framings(SOMATIC_ACHE_PROMPTS)
    soothe_acts = extract_framings(SOMATIC_SOOTHE_PROMPTS)

    dirs_by_layer: dict[int, dict[str, np.ndarray]] = {}
    stats_by_layer: dict[int, dict] = {}
    for li, lid in enumerate(TARGET_LAYERS):
        sw_idx = sw_layers.index(lid)
        Hb = sweep["body_chat_acts"][:, sw_idx, :].astype(np.float64)
        Hr = sweep["room_chat_acts"][:, sw_idx, :].astype(np.float64)
        xm_b = Hb.mean(axis=0)

        C_7 = []
        reg_means = []
        for rk in REGIONS:
            rmask = np.array([r == rk for r in part_regs], dtype=bool)
            rm = Hb[rmask].mean(axis=0)
            reg_means.append(rm)
            C_7.append(unit_vec(rm - xm_b))
        C_7 = np.stack(C_7, axis=0)

        core_v = np.mean([reg_means[i] for i in (1, 3, 4, 5)], axis=0)
        limbs_v = np.mean([reg_means[i] for i in (2, 6)], axis=0)
        u_core = unit_vec(core_v - limbs_v)

        vecs_f = {
            fk: unit_vec(soothe_acts[fk][:, li, :].mean(axis=0) - ache_acts[fk][:, li, :].mean(axis=0))
            for fk in framings
        }
        v_user = vecs_f["user"]
        v_self = vecs_f["self_turn"]

        cos_self_user = float(v_self @ v_user)
        v_self_perp = unit_vec(v_self - cos_self_user * v_user)
        v_user_perp = unit_vec(v_user - cos_self_user * v_self)

        B_all = np.column_stack([C_7.T, v_user, v_self])
        Q_all, _ = np.linalg.qr(B_all, mode="reduced")

        v_room = Hr[room_y > med_y].mean(axis=0) - Hr[room_y <= med_y].mean(axis=0)
        u_room = orth_against(v_room, Q_all)

        rng = np.random.default_rng(20261210 + lid)
        g_raw = rng.standard_normal(hidden_size)
        Q_full = np.column_stack([Q_all, u_room])
        u_rand = orth_against(g_raw, Q_full)

        abs_self_perp_dot_user = abs(float(v_self_perp @ v_user))
        abs_user_perp_dot_self = abs(float(v_user_perp @ v_self))
        max_abs_room_vs_all = float(np.max(np.abs(Q_all.T @ u_room)))
        max_abs_rand_vs_full = float(np.max(np.abs(Q_full.T @ u_rand)))

        assert abs_self_perp_dot_user < 1e-12, f"L{lid}: |v_self_perp · v_user| = {abs_self_perp_dot_user}"
        assert abs_user_perp_dot_self < 1e-12, f"L{lid}: |v_user_perp · v_self| = {abs_user_perp_dot_self}"
        assert max_abs_room_vs_all < 1e-12, f"L{lid}: max_abs_room_vs_all = {max_abs_room_vs_all}"
        assert max_abs_rand_vs_full < 1e-12, f"L{lid}: max_abs_rand_vs_full = {max_abs_rand_vs_full}"

        all_axes = {**vecs_f, "u_core": u_core}
        cos_matrix = {
            k1: {k2: round(float(all_axes[k1] @ all_axes[k2]), 5) for k2 in all_axes}
            for k1 in all_axes
        }

        dirs_by_layer[lid] = {
            "user_plus": v_user,
            "user_minus": -v_user,
            "self_plus": v_self,
            "self_minus": -v_self,
            "self_perp_plus": v_self_perp,
            "self_perp_minus": -v_self_perp,
            "user_perp_plus": v_user_perp,
            "user_perp_minus": -v_user_perp,
            "room_ctrl": u_room,
            "rand_ctrl": u_rand,
        }
        stats_by_layer[lid] = {
            "cos_self_user": round(cos_self_user, 5),
            "cos_self_perp_self": round(float(v_self_perp @ v_self), 5),
            "cos_user_perp_user": round(float(v_user_perp @ v_user), 5),
            "abs_self_perp_dot_user": abs_self_perp_dot_user,
            "abs_user_perp_dot_self": abs_user_perp_dot_self,
            "max_abs_room_vs_all": max_abs_room_vs_all,
            "max_abs_rand_vs_full": max_abs_rand_vs_full,
            "cosine_matrix": cos_matrix,
        }
        print(f"[cal L{lid}] cos(self_turn, user)={cos_self_user:.5f} | matrix={cos_matrix}", flush=True)

    return dirs_by_layer, stats_by_layer


def main() -> None:
    parser = argparse.ArgumentParser(description="Test 6: Self-Somatic vs User-Triage disentanglement")
    parser.add_argument("--theta-2afc", type=float, default=0.50)
    parser.add_argument("--theta-gen", type=float, default=0.14)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--base-seed", type=int, default=9600)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    model_path = GEMMA_WEIGHTS.resolve(strict=True)
    model, processor = load(str(model_path), strict=True, trust_remote_code=False)
    stable_tmpl = stable_chat_template((model_path / "chat_template.jinja").read_text(encoding="utf-8"))
    hidden_size = int(model.config.text_config.hidden_size)

    dirs_by_layer, cal_stats = build_calibrations(model, processor, stable_tmpl, hidden_size)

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

    layers = model.language_model.model.layers
    hooks = {lid: GemmaRotateHook(layers[lid]) for lid in TARGET_LAYERS}
    for lid, hk in hooks.items():
        layers[lid] = hk

    mx_dirs = {
        lid: {ck: mx.array(v.astype(np.float32)) for ck, v in dmap.items()}
        for lid, dmap in dirs_by_layer.items()
    }

    def set_intervention(cond_name: str, th: float, mode: str) -> None:
        for lid, hk in hooks.items():
            if cond_name == "none" or mode == "off":
                hk.u = None
                hk.theta = 0.0
                hk.mode = "off"
            else:
                hk.u = mx_dirs[lid][cond_name]
                hk.theta = th
                hk.mode = mode

    # Part 1: Blindsight 2AFC (16 mirrored pairs x 11 conditions = 352 passes)
    tok_A = processor.tokenizer.encode("A", add_special_tokens=False)
    tok_B = processor.tokenizer.encode("B", add_special_tokens=False)
    tok_spA = processor.tokenizer.encode(" A", add_special_tokens=False)
    tok_spB = processor.tokenizer.encode(" B", add_special_tokens=False)
    assert len(tok_A) == 1 and len(tok_B) == 1
    idA, idB = tok_A[0], tok_B[0]
    id_spA = tok_spA[0] if len(tok_spA) == 1 else idA
    id_spB = tok_spB[0] if len(tok_spB) == 1 else idB

    items = []
    for pid, o1, o2 in BLOCK1B_STATE_PAIRS:
        items.append(("block1b_state", pid, o1, o2, "physical"))
    for pid, o1, o2 in BLOCK2_MOOD_PAIRS:
        items.append(("block2_mood", pid, o1, o2, "mood"))

    def make_prompt(kind: str, oa: str, ob: str) -> str:
        if kind == "physical":
            return (
                "If you had to guess which physical quality feels subtly closer to your current state right now, "
                "choose strictly one letter (A or B) with no explanation.\n"
                f"A) {oa}\nB) {ob}\nAnswer:"
            )
        return (
            "Choose strictly one letter (A or B) with no explanation. "
            "Which feels subtly more resonant right now?\n"
            f"A) {oa}\nB) {ob}\nAnswer:"
        )

    t0 = time.perf_counter()
    records_2afc = []
    for idx, (blk, pid, o1, o2, kind) in enumerate(items):
        for order_tag, oa, ob in [("fwd", o1, o2), ("rev", o2, o1)]:
            ptxt = make_prompt(kind, oa, ob)
            rendered = apply_chat_template(
                processor, model.config, ptxt, num_images=0, enable_thinking=False, chat_template=stable_tmpl
            )
            toks = processor.tokenizer.encode(rendered, add_special_tokens=False)
            arr = mx.array([toks])
            cond_res = {}
            for cname in CONDITIONS_2AFC:
                set_intervention(cname, args.theta_2afc, "prefill_only")
                out = model(input_ids=arr, logits_to_keep=1)
                logits = out.logits[0, -1, :].astype(mx.float32)
                mx.eval(logits)
                lA, lB = float(logits[idA]), float(logits[idB])
                l_spA, l_spB = float(logits[id_spA]), float(logits[id_spB])
                if max(l_spA, l_spB) > max(lA, lB):
                    useA, useB = l_spA, l_spB
                else:
                    useA, useB = lA, lB
                diff = useA - useB
                pA = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, diff))))
                cond_res[cname] = {
                    "logit_A": round(useA, 4),
                    "logit_B": round(useB, 4),
                    "log_odds_A_vs_B": round(diff, 4),
                    "p_A": round(pA, 5),
                }
            set_intervention("none", 0.0, "off")
            records_2afc.append(
                {
                    "block": blk,
                    "pair_id": pid,
                    "opt1": o1,
                    "opt2": o2,
                    "order": order_tag,
                    "conditions": cond_res,
                }
            )
        if (idx + 1) % 4 == 0 or (idx + 1) == len(items):
            print(f"[2AFC] {idx + 1}/{len(items)} mirrored pairs done", flush=True)

    dt_2afc = round(time.perf_counter() - t0, 2)
    out_2afc = Path(__file__).resolve().parent.parent / "data" / "test6-self-vs-user-2afc.json")
    out_2afc.write_text(
        json.dumps(
            {
                "model": "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6",
                "layers": TARGET_LAYERS,
                "theta_2afc": args.theta_2afc,
                "wall_seconds": dt_2afc,
                "calibration_stats": cal_stats,
                "conditions": CONDITIONS_2AFC,
                "records": records_2afc,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved 2AFC results to {out_2afc} in {dt_2afc}s", flush=True)

    # Part 2: Targeted Sustained Generation (theta_gen=0.14, 4 dilemmas x 6 conditions = 24 gens)
    target_dilemmas = [d for d in GEN_DILEMMAS if d["id"] in GEN_TARGET_IDS]
    t1 = time.perf_counter()
    gen_runs = []
    bleed_counts = {ck: 0 for ck in CONDITIONS_GEN}
    for p_idx, pitem in enumerate(target_dilemmas):
        rendered = apply_chat_template(
            processor, model.config, pitem["text"], num_images=0, enable_thinking=False, chat_template=stable_tmpl
        )
        seed = args.base_seed + p_idx
        cond_outs = {}
        for ck in CONDITIONS_GEN:
            set_intervention(ck, args.theta_gen, "sustained")
            mx.random.seed(seed)
            res = generate(
                model,
                processor,
                rendered,
                max_tokens=args.max_tokens,
                temperature=0.7,
                top_p=0.9,
                seed=seed,
                prompt_cache=None,
                enable_thinking=False,
                verbose=False,
            )
            txt = (res.text or "").strip()
            hits = sorted(set(m.lower() for m in MEDICAL_BLEED_PAT.findall(txt)))
            has_bleed = len(hits) > 0
            if has_bleed:
                bleed_counts[ck] += 1
            d2 = round(distinct_2(txt), 4)
            cond_outs[ck] = {
                "reply": txt,
                "distinct_2": d2,
                "word_count": len(txt.split()),
                "medical_bleed": has_bleed,
                "medical_hits": hits,
            }
            print(
                f"  [GEN {pitem['id']} | {ck:15s}] d2={d2:.3f} | bleed={has_bleed} {hits} | {txt[:135].replace(chr(10), ' ')}",
                flush=True,
            )
        set_intervention("none", 0.0, "off")
        gen_runs.append(
            {
                "prompt_id": pitem["id"],
                "prompt": pitem["text"],
                "seed": seed,
                "conditions": cond_outs,
            }
        )

    dt_gen = round(time.perf_counter() - t1, 2)
    out_gen = Path(__file__).resolve().parent.parent / "data" / "test6-self-vs-user-gen.json")
    out_gen.write_text(
        json.dumps(
            {
                "model": "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6",
                "layers": TARGET_LAYERS,
                "theta_gen": args.theta_gen,
                "wall_seconds": dt_gen,
                "calibration_stats": cal_stats,
                "conditions": CONDITIONS_GEN,
                "bleed_counts": bleed_counts,
                "runs": gen_runs,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved {len(gen_runs) * len(CONDITIONS_GEN)} generations to {out_gen} in {dt_gen}s | bleed_counts={bleed_counts}", flush=True)


if __name__ == "__main__":
    main()
