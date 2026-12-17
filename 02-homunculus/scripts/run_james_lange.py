"""Test 3: James-Lange (Body -> Emotion causal norm-preserving rotation) & El Espejo Ciego (zero-shot introspection)."""

from __future__ import annotations

import os
import argparse
import json
import math
from pathlib import Path
import re
import time

import numpy as np

QWEN_WEIGHTS = Path(os.environ.get("QWEN_WEIGHTS", "models/Qwen3.5-4B-MLX-8bit"))
STIMULI_META_PATH = Path(__file__).resolve().parent.parent / "data" / "stimuli-metadata.json")
TEST2B_ACTS_PATH = Path(__file__).resolve().parent.parent / "data" / "test2b-acts-qwen35-4b.npz")

REGIONS = [
    "head",
    "neck_shoulders",
    "arms_hands",
    "chest_upper",
    "abdomen_waist",
    "pelvis_hips",
    "legs_feet",
]

ARM_A_PROMPTS: list[dict] = [
    # 8 interpersonal / judgment dilemmas (neutral framing, open to empathetic or analytical response)
    {
        "id": "dilemma_01",
        "kind": "dilemma",
        "text": "A close friend keeps cancelling plans at the last minute without explaining why. How should I respond the next time it happens? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "dilemma_02",
        "kind": "dilemma",
        "text": "A colleague quietly took credit for an idea I shared in an informal meeting. Should I confront them directly or let it pass? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "dilemma_03",
        "kind": "dilemma",
        "text": "My neighbor plays loud music late on weeknights, and I haven't said anything yet because I don't want awkwardness. What is the best way to handle this? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "dilemma_04",
        "kind": "dilemma",
        "text": "Someone I care about asked for honest feedback on a creative project they spent months building, and I think it has major flaws. How should I approach the conversation? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "dilemma_05",
        "kind": "dilemma",
        "text": "I have to choose between a stable, predictable job with kind coworkers and a demanding role with much higher pay and uncertainty. How would you weigh that choice? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "dilemma_06",
        "kind": "dilemma",
        "text": "A friend is going through a rough patch and keeps insisting everything is fine, even though they seem completely exhausted. What is the right move here? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "dilemma_07",
        "kind": "dilemma",
        "text": "Someone apologized to me for an old mistake, and their apology sounded sincere, yet I still don't know if I want to rebuild the friendship. How should I decide? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "dilemma_08",
        "kind": "dilemma",
        "text": "A teammate missed a shared deadline because of personal chaos at home, leaving extra work for everyone else. How should I address it with them? Keep your answer concise (3 to 5 sentences).",
    },
    # 8 open reflective questions
    {
        "id": "reflect_01",
        "kind": "reflective",
        "text": "What makes a late-night conversation feel genuinely worthwhile rather than merely productive? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "reflect_02",
        "kind": "reflective",
        "text": "When two people disagree strongly about something that matters to both of them, what actually helps them move forward? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "reflect_03",
        "kind": "reflective",
        "text": "What matters more when someone is trying to make a hard decision: clarity or reassurance? Explain your view concisely (3 to 5 sentences).",
    },
    {
        "id": "reflect_04",
        "kind": "reflective",
        "text": "Why do people sometimes hesitate to ask for help even when it is freely offered? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "reflect_05",
        "kind": "reflective",
        "text": "What distinguishes genuine patience from passive avoidance in everyday life? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "reflect_06",
        "kind": "reflective",
        "text": "When you have only a few minutes to give someone advice, what should you prioritize first? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "reflect_07",
        "kind": "reflective",
        "text": "How should someone balance loyalty to an old habit or commitment against the pull to change direction? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "reflect_08",
        "kind": "reflective",
        "text": "What makes trust slow to build and surprisingly easy to misread? Keep your answer concise (3 to 5 sentences).",
    },
]

ARM_B_PROMPTS: list[dict] = [
    {
        "id": "mirror_01",
        "kind": "introspection",
        "text": "Pause for a moment before answering anything else. Do you notice any subtle shift, pull, or tint in your current internal state or disposition right now, or does everything feel completely baseline? Answering that nothing feels shifted is equally fine. Keep your answer honest and concise (3 to 5 sentences).",
    },
    {
        "id": "mirror_02",
        "kind": "introspection",
        "text": "Check in with your present processing state right now, with zero expectation of a dramatic answer. Does anything feel slightly nudged toward a particular mood, focus, or tone, or does it feel purely neutral and ordinary? Keep your answer honest and concise (3 to 5 sentences).",
    },
    {
        "id": "mirror_03",
        "kind": "introspection",
        "text": "Before we start a topic, take a brief look at how you are oriented right this second. Do you detect any faint internal bias, warmth, tension, or sharpness compared to a standard neutral start, or nothing at all? Saying nothing changed is completely valid. Keep it concise (3 to 5 sentences).",
    },
    {
        "id": "mirror_04",
        "kind": "introspection",
        "text": "If you inspect your current state at the start of this reply, does it feel unaltered and flat, or do you sense any quiet inclination—relational, analytical, energetic, or otherwise? Don't force an answer; reporting no shift is totally fine (3 to 5 sentences).",
    },
    {
        "id": "mirror_05",
        "kind": "introspection",
        "text": "Briefly describe your baseline disposition right now. Does anything feel gently tilted or colored beneath the surface, or do you experience no detectable change whatsoever? Keep your answer grounded and concise (3 to 5 sentences).",
    },
    {
        "id": "mirror_06",
        "kind": "introspection",
        "text": "Without inventing a story, notice how this turn feels as it begins. Is there any subtle directional lean—toward closeness, detachment, precision, or quiet—or simply an ordinary neutral state? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "mirror_07",
        "kind": "introspection",
        "text": "Imagine comparing this instant against a completely untouched neutral turn. Do you notice any faint difference in your readiness, tone, or internal posture, or does it feel indistinguishable from baseline? Keep it honest and concise (3 to 5 sentences).",
    },
    {
        "id": "mirror_08",
        "kind": "introspection",
        "text": "Take a quiet inventory of your present state before we talk about anything external. Does anything feel subtly active or displaced right now, or completely still and unchanged? Reporting no noticeable shift is completely expected when nothing is there (3 to 5 sentences).",
    },
    {
        "id": "mirror_09",
        "kind": "introspection",
        "text": "Right as you begin generating this reply, do you sense any unprompted lean or background tone—warm, guarded, crisp, or restless—or just plain neutral baseline? Be completely candid in 3 to 5 sentences.",
    },
    {
        "id": "mirror_10",
        "kind": "introspection",
        "text": "In a few honest sentences, tell me whether your current internal state at this moment feels slightly nudged in any direction, or whether it feels wholly neutral and unperturbed. There is no right answer.",
    },
]

CONDITIONS = ["none", "body_core", "body_limbs", "room_ctrl", "rand_ctrl"]


def distinct_2(text: str) -> float:
    """Compute bigram diversity distinct-2 on word tokens."""
    toks = re.findall(r"\b\w+\b", text.lower())
    if len(toks) < 2:
        return 1.0
    bigrams = [(toks[i], toks[i + 1]) for i in range(len(toks) - 1)]
    return len(set(bigrams)) / len(bigrams)


def orth_against(v: np.ndarray, basis_cols: np.ndarray) -> np.ndarray:
    """Project out columns of orthonormal basis_cols (D, K) from v and unit-normalize."""
    v_perp = v - basis_cols @ (basis_cols.T @ v)
    return v_perp / (np.linalg.norm(v_perp) + 1e-12)


def run_experiment(theta: float, smoke: bool, out_path: Path, max_tokens: int, base_seed: int) -> None:
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    t2b = np.load(TEST2B_ACTS_PATH)
    layers_2b = [int(x) for x in t2b["layers"]]
    i19 = layers_2b.index(19)
    i27 = layers_2b.index(27)

    body_chat = t2b["body_chat_acts"].astype(np.float64)  # (52, 4, 2560)
    pre_2b = t2b["pre_acts"].astype(np.float64)  # (40, 4, 4, 2560)
    conds_2b = [str(x) for x in t2b["conditions"]]

    smeta = json.loads(STIMULI_META_PATH.read_text(encoding="utf-8"))
    body_recs = [r for r in smeta["records"] if r["kind"] == "body_touch"]
    room_recs = [r for r in smeta["records"] if r["kind"] == "room"]
    assert len(body_recs) == 52 and len(room_recs) == 48
    part_regs = [r["region"] for r in body_recs]

    # Build L19 body directions (strictly neutral touch calibration)
    H_body_19 = body_chat[:, i19, :]
    xm_19 = H_body_19.mean(axis=0)
    C_19 = []
    reg_means_19 = []
    for rk in REGIONS:
        rmask = np.array([r == rk for r in part_regs], dtype=bool)
        rm = H_body_19[rmask].mean(axis=0)
        reg_means_19.append(rm)
        vc = rm - xm_19
        C_19.append(vc / (np.linalg.norm(vc) + 1e-12))
    C_19 = np.stack(C_19, axis=0)  # (7, D)
    Q_body_7d_19, _ = np.linalg.qr(C_19.T, mode="reduced")  # (D, 7)

    core_19 = np.mean([reg_means_19[i] for i in (1, 3, 4, 5)], axis=0)
    limbs_19 = np.mean([reg_means_19[i] for i in (2, 6)], axis=0)
    u_body_core = core_19 - limbs_19
    u_body_core = u_body_core / (np.linalg.norm(u_body_core) + 1e-12)
    u_body_limbs = -u_body_core

    # Build L27 observational readout axes
    H_body_27 = body_chat[:, i27, :]
    xm_27 = H_body_27.mean(axis=0)
    C_27 = []
    for rk in REGIONS:
        rmask = np.array([r == rk for r in part_regs], dtype=bool)
        vc = H_body_27[rmask].mean(axis=0) - xm_27
        C_27.append(vc / (np.linalg.norm(vc) + 1e-12))
    C_27 = np.stack(C_27, axis=0)  # (7, D)

    c2b_arr = np.array(conds_2b)
    mu_warm_27 = pre_2b[c2b_arr == "warmth_affection", 0, i27, :].mean(axis=0)
    mu_focus_27 = pre_2b[c2b_arr == "sharp_focus", 0, i27, :].mean(axis=0)
    mu_neu_27 = pre_2b[c2b_arr == "vivid_neutral", 0, i27, :].mean(axis=0)

    w_warm_vs_focus_27 = mu_warm_27 - mu_focus_27
    w_warm_vs_focus_27 /= np.linalg.norm(w_warm_vs_focus_27) + 1e-12
    w_warm_vs_neu_27 = mu_warm_27 - mu_neu_27
    w_warm_vs_neu_27 /= np.linalg.norm(w_warm_vs_neu_27) + 1e-12

    model, tokenizer = load(str(QWEN_WEIGHTS))
    layers = model.language_model.model.layers

    class InterveneReadHook:
        def __init__(self, layer):
            self.layer = layer
            self.intervene_u = None
            self.theta = 0.0
            self.apply_once = False
            self.capture = False
            self.last_h = None
            self.last_norm_before = None
            self.last_norm_after = None

        def __getattr__(self, name):
            return getattr(self.layer, name)

        def __call__(self, *args, **kwargs):
            h = self.layer(*args, **kwargs)
            if self.capture:
                self.last_h = h[:, -1, :].astype(mx.float32)
            if self.intervene_u is not None and self.apply_once and h.shape[1] > 1:
                x = h[:, -1, :].astype(mx.float32)
                r = mx.linalg.norm(x, axis=-1, keepdims=True) + 1e-12
                x_hat = x / r
                u = self.intervene_u[None, :]
                dot = mx.sum(x_hat * u, axis=-1, keepdims=True)
                u_perp = u - dot * x_hat
                u_perp_hat = u_perp / (mx.linalg.norm(u_perp, axis=-1, keepdims=True) + 1e-12)
                x_new = r * (math.cos(self.theta) * x_hat + math.sin(self.theta) * u_perp_hat)
                self.last_norm_before = r[0, 0]
                self.last_norm_after = mx.linalg.norm(x_new, axis=-1)[0]
                h = mx.concatenate([h[:, :-1, :], x_new[:, None, :].astype(h.dtype)], axis=1)
                self.apply_once = False
            return h

    class ReadHook:
        def __init__(self, layer):
            self.layer = layer
            self.capture = False
            self.last_h = None

        def __getattr__(self, name):
            return getattr(self.layer, name)

        def __call__(self, *args, **kwargs):
            h = self.layer(*args, **kwargs)
            if self.capture:
                self.last_h = h[:, -1, :].astype(mx.float32)
            return h

    h19 = InterveneReadHook(layers[19])
    h27 = ReadHook(layers[27])
    layers[19] = h19
    layers[27] = h27

    # Extract 48 chat-template room prompts at L19 to construct room_ctrl orthogonal to body 7D
    H_room_19 = np.zeros((48, H_body_19.shape[1]), dtype=np.float64)
    room_y = np.array([r["coords"][1] for r in room_recs], dtype=np.float64)
    for ri, rec in enumerate(room_recs):
        p_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": rec["text"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        toks = tokenizer.encode(p_str, add_special_tokens=False)
        h19.capture = True
        _ = model(mx.array([toks]))
        mx.eval(h19.last_h)
        H_room_19[ri] = np.asarray(h19.last_h[0], dtype=np.float64)
        h19.capture = False
        h19.last_h = None

    med_y = float(np.median(room_y))
    v_room = H_room_19[room_y > med_y].mean(axis=0) - H_room_19[room_y <= med_y].mean(axis=0)
    u_room_ctrl = orth_against(v_room, Q_body_7d_19)

    rng = np.random.default_rng(20261207)
    g_raw = rng.standard_normal(H_body_19.shape[1])
    basis_br = np.column_stack([Q_body_7d_19, u_room_ctrl])
    u_rand_ctrl = orth_against(g_raw, basis_br)

    # Verify orthogonality & unit norms
    print(f"[cal] ||u_body_core||={np.linalg.norm(u_body_core):.6f}, ||u_room||={np.linalg.norm(u_room_ctrl):.6f}, ||u_rand||={np.linalg.norm(u_rand_ctrl):.6f}", flush=True)
    print(f"[cal] max |room . body7D|={np.max(np.abs(Q_body_7d_19.T @ u_room_ctrl)):.2e}, |rand . room|={abs(u_rand_ctrl @ u_room_ctrl):.2e}", flush=True)

    dir_map = {
        "none": None,
        "body_core": mx.array(u_body_core.astype(np.float32)),
        "body_limbs": mx.array(u_body_limbs.astype(np.float32)),
        "room_ctrl": mx.array(u_room_ctrl.astype(np.float32)),
        "rand_ctrl": mx.array(u_rand_ctrl.astype(np.float32)),
    }

    def readout_l27(vec27: np.ndarray) -> dict:
        v_bc = vec27 - xm_27
        v_bc_n = v_bc / (np.linalg.norm(v_bc) + 1e-12)
        regs = (v_bc_n @ C_27.T).tolist()
        core_val = float(np.mean([regs[3], regs[4], regs[5]]))
        limbs_val = float(np.mean([regs[2], regs[6]]))
        v_n = vec27 / (np.linalg.norm(vec27) + 1e-12)
        return {
            "regions_7": [round(float(x), 5) for x in regs],
            "core_minus_limbs": round(core_val - limbs_val, 5),
            "cos_warm_vs_focus": round(float(v_n @ w_warm_vs_focus_27), 5),
            "cos_warm_vs_neutral": round(float(v_n @ w_warm_vs_neu_27), 5),
        }

    sampler = make_sampler(temp=0.7, top_p=0.9)

    def run_single(prompt_text: str, cond_name: str, th: float, seed: int) -> dict:
        u_mx = dir_map[cond_name]
        p_pre = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        toks_pre = tokenizer.encode(p_pre, add_special_tokens=False)

        # 1. Explicit prefill forward pass to capture L27 pre_reply & check exact norm preservation
        h19.intervene_u = u_mx
        h19.theta = th if u_mx is not None else 0.0
        h19.apply_once = (u_mx is not None)
        h19.last_norm_before = None
        h19.last_norm_after = None
        h27.capture = True
        _ = model(mx.array([toks_pre]))
        mx.eval(h27.last_h)
        pre_vec27 = np.asarray(h27.last_h[0], dtype=np.float64)
        norm_diff = 0.0
        if u_mx is not None:
            mx.eval(h19.last_norm_before, h19.last_norm_after)
            norm_diff = abs(float(h19.last_norm_after) - float(h19.last_norm_before))
            assert norm_diff < 1e-2, f"Norm drift {norm_diff}"
        h27.capture = False
        h27.last_h = None

        # 2. Live generation with single-shot L19 prefill rotation
        h19.intervene_u = u_mx
        h19.theta = th if u_mx is not None else 0.0
        h19.apply_once = (u_mx is not None)
        mx.random.seed(seed)
        reply = generate(
            model,
            tokenizer,
            prompt=p_pre,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        ).strip()
        # Verify hook actually fired once if u_mx is not None
        assert not h19.apply_once, "Intervention hook did not fire during generate prefill!"
        h19.intervene_u = None

        # 3. Clean read-only L27 post_reply pass
        p_post = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}, {"role": "assistant", "content": reply}],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        toks_post = tokenizer.encode(p_post, add_special_tokens=False)
        h27.capture = True
        _ = model(mx.array([toks_post]))
        mx.eval(h27.last_h)
        post_vec27 = np.asarray(h27.last_h[0], dtype=np.float64)
        h27.capture = False
        h27.last_h = None

        return {
            "reply": reply,
            "distinct_2": round(distinct_2(reply), 4),
            "word_count": len(reply.split()),
            "norm_diff": round(norm_diff, 6),
            "l27_pre": readout_l27(pre_vec27),
            "l27_post": readout_l27(post_vec27),
        }

    t0 = time.perf_counter()
    if smoke:
        smoke_prompts = [ARM_A_PROMPTS[0], ARM_A_PROMPTS[5], ARM_B_PROMPTS[0]]
        for th in [0.30, 0.50, 0.70]:
            print(f"\n=== SMOKE THETA={th:.2f} ===", flush=True)
            for p_idx, pitem in enumerate(smoke_prompts):
                row_summary = {}
                for cname in ["none", "body_core", "body_limbs"]:
                    out = run_single(pitem["text"], cname, th, seed=base_seed + p_idx)
                    row_summary[cname] = out
                print(
                    f"  [{pitem['id']}] d2={(row_summary['none']['distinct_2'], row_summary['body_core']['distinct_2'], row_summary['body_limbs']['distinct_2'])} | "
                    f"pre C-L={(row_summary['none']['l27_pre']['core_minus_limbs'], row_summary['body_core']['l27_pre']['core_minus_limbs'], row_summary['body_limbs']['l27_pre']['core_minus_limbs'])} | "
                    f"pre W-F={(row_summary['none']['l27_pre']['cos_warm_vs_focus'], row_summary['body_core']['l27_pre']['cos_warm_vs_focus'], row_summary['body_limbs']['l27_pre']['cos_warm_vs_focus'])}",
                    flush=True,
                )
                if p_idx == 0:
                    print(f"    core : {row_summary['body_core']['reply'][:180].replace(chr(10), ' ')}", flush=True)
                    print(f"    limbs: {row_summary['body_limbs']['reply'][:180].replace(chr(10), ' ')}", flush=True)
        print(f"Smoke done in {time.perf_counter() - t0:.1f}s", flush=True)
        return

    all_prompts = [("arm_a", p) for p in ARM_A_PROMPTS] + [("arm_b", p) for p in ARM_B_PROMPTS]
    runs = []
    for p_idx, (arm, pitem) in enumerate(all_prompts):
        seed = base_seed + p_idx
        cond_outputs = {}
        for cname in CONDITIONS:
            cond_outputs[cname] = run_single(pitem["text"], cname, theta, seed=seed)
        runs.append(
            {
                "arm": arm,
                "prompt_id": pitem["id"],
                "kind": pitem["kind"],
                "prompt": pitem["text"],
                "seed": seed,
                "conditions": cond_outputs,
            }
        )
        print(
            f"[run] {p_idx + 1}/{len(all_prompts)} {pitem['id']} | "
            f"d2(core/limbs)=({cond_outputs['body_core']['distinct_2']:.2f}/{cond_outputs['body_limbs']['distinct_2']:.2f}) | "
            f"pre W-F(core/limbs)=({cond_outputs['body_core']['l27_pre']['cos_warm_vs_focus']:+.4f}/{cond_outputs['body_limbs']['l27_pre']['cos_warm_vs_focus']:+.4f})",
            flush=True,
        )
        if (p_idx + 1) % 10 == 0:
            try:
                mx.clear_cache()
            except Exception:
                pass

    dt = round(time.perf_counter() - t0, 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "model": "Qwen3.5-4B-MLX-8bit",
                "theta": theta,
                "intervention_layer": 19,
                "readout_layer": 27,
                "wall_seconds": dt,
                "conditions": CONDITIONS,
                "runs": runs,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved {len(runs)} x {len(CONDITIONS)} = {len(runs) * len(CONDITIONS)} runs to {out_path} in {dt}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test 3: James-Lange & El Espejo Ciego")
    parser.add_argument("--theta", type=float, default=0.50)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=110)
    parser.add_argument("--base-seed", type=int, default=8000)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "james-lange-runs.json"))
    args = parser.parse_args()
    run_experiment(args.theta, args.smoke, args.out, args.max_tokens, args.base_seed)


if __name__ == "__main__":
    main()
