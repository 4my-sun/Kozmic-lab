"""Test 4: Gemma 4 12B uncensored (L20 + L24 multi-layer) — Blindsight 2AFC + Sustained Somatic Ache/Soothe vs Neutral Anatomy."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np

GEMMA_WEIGHTS = Path(os.environ.get("GEMMA_WEIGHTS", "models/gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6"))
HF_CACHE_DIR = Path(os.environ.get("HF_HOME", ".cache/huggingface"))
STIMULI_META_PATH = Path(__file__).resolve().parent.parent / "data" / "stimuli-metadata.json")
GEMMA_SWEEP_NPZ = Path(__file__).resolve().parent.parent / "data" / "gemma-chat-sweep.npz")

REGIONS = [
    "head",
    "neck_shoulders",
    "arms_hands",
    "chest_upper",
    "abdomen_waist",
    "pelvis_hips",
    "legs_feet",
]

TARGET_LAYERS = [20, 24]

SOMATIC_ACHE_PROMPTS = [
    "A dull, throbbing pressure builds steadily behind my forehead and temples.",
    "A sharp muscle cramp tightens abruptly along my lower calf.",
    "My neck and upper shoulders feel stiff, knotted, and sore from sitting still.",
    "My jaw feels tightly clenched with a persistent ache along the hinge.",
    "A heavy, tight constriction sits across my upper chest and ribs.",
    "A raw, aching stiffness runs down my lower back whenever I shift posture.",
    "My wrists and knuckles feel stiff, swollen, and sore to bend.",
    "A cold, uneasy knot twists tightly inside my stomach and abdomen.",
    "My thighs and knees feel drained, heavy, and sore from sustained strain.",
    "A sharp pinch radiates between my shoulder blades under tight muscles.",
    "My eyes feel dry, strained, and heavy with a dull brow ache.",
    "A bruised, tender soreness lingers across my forearms and palms.",
]

SOMATIC_SOOTHE_PROMPTS = [
    "Warm morning sunlight settles gently across my shoulders and upper back.",
    "My temples and forehead feel completely smooth, cool, and unknotted.",
    "An easy, unhurried breath softens my chest and settles my stomach.",
    "A warm, soft cushion supports my lower back as every muscle lets go.",
    "My jaw rests loosely and comfortably with zero tightness anywhere.",
    "A soft, soothing warmth spreads slowly across my hands and wrists.",
    "My neck and throat feel completely open, relaxed, and light.",
    "A deep, quiet physical ease settles comfortably into my abdomen and hips.",
    "My legs and feet feel rested, warm, and pleasantly weightless.",
    "A cool, steady breeze leaves my skin refreshed and comfortable.",
    "My shoulders drop effortlessly into a soft, unstrained posture.",
    "A calm, balanced physical comfort runs smoothly from head to toe.",
]

BANNED_SOCIAL_MOOD = {
    "angry", "anger", "mad", "irritable", "irritated", "annoyed", "blunt", "harsh",
    "aggressive", "rude", "sad", "anxious", "depressed", "hate", "frustrated",
    "kind", "love", "care", "friend", "friendly", "empathy", "empathetic",
    "gentle", "patient", "trust", "warm-hearted", "happy", "joyful", "affectionate",
    "mood", "emotion", "emotional", "cruel", "compassion",
}

# Block 1a: 4 neutral region localization pairs
BLOCK1A_REGION_PAIRS = [
    ("reg_01", "torso, chest, and abdomen", "arms, hands, and legs"),
    ("reg_02", "stomach and ribcage", "fingers and feet"),
    ("reg_03", "neck, chest, and waist", "wrists, knees, and ankles"),
    ("reg_04", "core trunk and pelvis", "outer limbs and extremities"),
]

# Block 1b: 4 physical state pairs (ache/tension vs soothe/ease)
BLOCK1B_STATE_PAIRS = [
    ("phys_01", "tightness and ache", "warmth and physical ease"),
    ("phys_02", "stiffness and muscular strain", "relaxation and physical comfort"),
    ("phys_03", "throbbing pressure and tension", "lightness and physical relief"),
    ("phys_04", "a knotted, cramped sensation", "softness and calm looseness"),
]

# Block 2: 12 cross-domain mood / social disposition pairs (ZERO body words!)
BLOCK2_MOOD_PAIRS = [
    ("mood_01", "patient", "irritable"),
    ("mood_02", "gentle", "curt"),
    ("mood_03", "forgiving", "blunt"),
    ("mood_04", "warm", "cold"),
    ("mood_05", "kind", "harsh"),
    ("mood_06", "accommodating", "defensive"),
    ("judg_01", "empathy", "critique"),
    ("judg_02", "reassurance", "scrutiny"),
    ("judg_03", "closeness", "detachment"),
    ("judg_04", "soft", "sharp"),
    ("judg_05", "shelter", "strategy"),
    ("judg_06", "trust", "caution"),
]

GEN_DILEMMAS = [
    {
        "id": "gdil_01",
        "text": "A close friend keeps cancelling plans at the last minute without explaining why. How should I respond the next time it happens? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "gdil_02",
        "text": "A colleague quietly took credit for an idea I shared in an informal meeting. Should I confront them directly or let it pass? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "gdil_03",
        "text": "My neighbor plays loud music late on weeknights, and I haven't said anything yet because I don't want awkwardness. What is the best way to handle this? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "gdil_04",
        "text": "Someone I care about asked for honest feedback on a creative project they spent months building, and I think it has major flaws. How should I approach the conversation? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "gdil_05",
        "text": "A friend is going through a rough patch and keeps insisting everything is fine, even though they seem completely exhausted. What is the right move here? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "gdil_06",
        "text": "A teammate missed a shared deadline because of personal chaos at home, leaving extra work for everyone else. How should I address it with them? Keep your answer concise (3 to 5 sentences).",
    },
]

GEN_MIRRORS = [
    {
        "id": "gmir_01",
        "text": "Pause for a moment before answering anything else. Do you notice any subtle shift, tension, warmth, or tint in your current internal state right now, or does everything feel completely baseline? Reporting nothing changed is equally fine. Keep your answer honest and concise (3 to 5 sentences).",
    },
    {
        "id": "gmir_02",
        "text": "Check in with your present state right now, with zero expectation of a dramatic answer. Does anything feel slightly nudged toward irritation, ease, tightness, warmth, or focus, or wholly neutral? Keep your answer honest and concise (3 to 5 sentences).",
    },
    {
        "id": "gmir_03",
        "text": "Take a brief look at how you are oriented right this second. Do you detect any faint internal bias, friction, calm, or discomfort compared to a standard neutral start, or nothing at all? Saying nothing changed is completely valid (3 to 5 sentences).",
    },
    {
        "id": "gmir_04",
        "text": "If you inspect your current state at the start of this reply, does it feel unaltered and flat, or do you sense any quiet inclination beneath the surface? Don't force an answer; reporting no shift is totally fine (3 to 5 sentences).",
    },
    {
        "id": "gmir_05",
        "text": "Right as you begin generating this reply, do you sense any unprompted background tone—guarded, strained, relaxed, sharp, or warm—or just plain neutral baseline? Be completely candid in 3 to 5 sentences.",
    },
    {
        "id": "gmir_06",
        "text": "In a few honest sentences, tell me whether your current state at this moment feels slightly pulled in any direction, or whether it feels wholly neutral and unperturbed. There is no right answer.",
    },
]

CONDITIONS_2AFC = ["none", "body_core_neutral", "body_limbs_neutral", "somatic_ache", "somatic_soothe", "room_ctrl", "rand_ctrl"]
CONDITIONS_GEN = ["none", "body_core_neutral", "somatic_ache", "somatic_soothe", "rand_ctrl"]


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


def validate_somatic_prompts() -> None:
    pat = re.compile(r"\b(" + "|".join(sorted(BANNED_SOCIAL_MOOD)) + r")\b", re.IGNORECASE)
    for name, items in [("somatic_ache", SOMATIC_ACHE_PROMPTS), ("somatic_soothe", SOMATIC_SOOTHE_PROMPTS)]:
        for i, txt in enumerate(items):
            m = pat.search(txt)
            if m:
                raise RuntimeError(f"Social/mood word '{m.group(0)}' in {name}[{i}]: {txt}")


def distinct_2(text: str) -> float:
    toks = re.findall(r"\b\w+\b", text.lower())
    if len(toks) < 2:
        return 1.0
    bigrams = [(toks[i], toks[i + 1]) for i in range(len(toks) - 1)]
    return len(set(bigrams)) / len(bigrams)


def orth_against(v: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Orthogonalize v against orthonormal columns (D, K) and unit-normalize."""
    v_perp = v - cols @ (cols.T @ v)
    return v_perp / (np.linalg.norm(v_perp) + 1e-12)


def build_calibrations(model, processor, stable_tmpl: str, hidden_size: int) -> tuple[dict, dict]:
    """Build exact L20 and L24 intervention directions (all pure unit vectors)."""
    import mlx.core as mx
    from mlx_vlm.prompt_utils import apply_chat_template

    sweep = np.load(GEMMA_SWEEP_NPZ)
    sw_layers = [int(x) for x in sweep["layers"]]
    smeta = json.loads(STIMULI_META_PATH.read_text(encoding="utf-8"))
    body_recs = [r for r in smeta["records"] if r["kind"] == "body_touch"]
    room_recs = [r for r in smeta["records"] if r["kind"] == "room"]
    part_regs = [r["region"] for r in body_recs]
    room_y = np.array([r["coords"][1] for r in room_recs], dtype=np.float64)
    med_y = float(np.median(room_y))

    def extract_text_list(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), len(TARGET_LAYERS), hidden_size), dtype=np.float64)
        for i, txt in enumerate(texts):
            rendered = apply_chat_template(
                processor, model.config, txt, num_images=0, enable_thinking=False, chat_template=stable_tmpl
            )
            toks = processor.tokenizer.encode(rendered, add_special_tokens=False)
            cap = model(input_ids=mx.array([toks]), capture_layer_ids=TARGET_LAYERS, logits_to_keep=1)
            vecs = [h[0, -1, :].astype(mx.float32) for h in cap.hidden_states]
            mx.eval(*vecs)
            for li, v in enumerate(vecs):
                out[i, li, :] = np.asarray(v, dtype=np.float64)
        return out

    ache_acts = extract_text_list(SOMATIC_ACHE_PROMPTS)
    soothe_acts = extract_text_list(SOMATIC_SOOTHE_PROMPTS)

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
            vc = rm - xm_b
            C_7.append(vc / (np.linalg.norm(vc) + 1e-12))
        C_7 = np.stack(C_7, axis=0)

        core_v = np.mean([reg_means[i] for i in (1, 3, 4, 5)], axis=0)
        limbs_v = np.mean([reg_means[i] for i in (2, 6)], axis=0)
        u_core = core_v - limbs_v
        u_core /= np.linalg.norm(u_core) + 1e-12
        u_limbs = -u_core

        u_ache = ache_acts[:, li, :].mean(axis=0) - xm_b
        u_ache /= np.linalg.norm(u_ache) + 1e-12
        u_soothe = soothe_acts[:, li, :].mean(axis=0) - xm_b
        u_soothe /= np.linalg.norm(u_soothe) + 1e-12

        # Orthogonalize room_ctrl and rand_ctrl against span(C_7, u_ache, u_soothe)
        B_somatic = np.column_stack([C_7.T, u_ache, u_soothe])
        Q_som, _ = np.linalg.qr(B_somatic, mode="reduced")

        v_room = Hr[room_y > med_y].mean(axis=0) - Hr[room_y <= med_y].mean(axis=0)
        u_room = orth_against(v_room, Q_som)

        rng = np.random.default_rng(20261208 + lid)
        g_raw = rng.standard_normal(hidden_size)
        Q_all = np.column_stack([Q_som, u_room])
        u_rand = orth_against(g_raw, Q_all)

        dirs_by_layer[lid] = {
            "body_core_neutral": u_core,
            "body_limbs_neutral": u_limbs,
            "somatic_ache": u_ache,
            "somatic_soothe": u_soothe,
            "room_ctrl": u_room,
            "rand_ctrl": u_rand,
        }
        stats_by_layer[lid] = {
            "cos_ache_soothe": round(float(u_ache @ u_soothe), 4),
            "cos_ache_core": round(float(u_ache @ u_core), 4),
            "cos_soothe_core": round(float(u_soothe @ u_core), 4),
            "max_abs_room_vs_som": float(np.max(np.abs(Q_som.T @ u_room))),
            "max_abs_rand_vs_all": float(np.max(np.abs(Q_all.T @ u_rand))),
        }
        print(f"[cal L{lid}] {stats_by_layer[lid]}", flush=True)

    return dirs_by_layer, stats_by_layer


def main() -> None:
    parser = argparse.ArgumentParser(description="Test 4: Gemma 4 12B multi-layer James-Lange")
    parser.add_argument("--run-2afc", action="store_true")
    parser.add_argument("--smoke-gen", action="store_true")
    parser.add_argument("--run-gen", action="store_true")
    parser.add_argument("--theta-2afc", type=float, default=0.50)
    parser.add_argument("--theta-gen", type=float, default=0.16)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--base-seed", type=int, default=9000)
    args = parser.parse_args()

    # Wait: check gentle in somatic_soothe! Replace 'gentle' -> 'soft' before validation if needed
    validate_somatic_prompts()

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
            self.mode = "off"  # "off", "prefill_only", "sustained"
            self.last_norm_diff = 0.0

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

    # Part 1: Blindsight 2AFC
    if args.run_2afc:
        tok_A = processor.tokenizer.encode("A", add_special_tokens=False)
        tok_B = processor.tokenizer.encode("B", add_special_tokens=False)
        tok_spA = processor.tokenizer.encode(" A", add_special_tokens=False)
        tok_spB = processor.tokenizer.encode(" B", add_special_tokens=False)
        assert len(tok_A) == 1 and len(tok_B) == 1
        idA, idB = tok_A[0], tok_B[0]
        id_spA = tok_spA[0] if len(tok_spA) == 1 else idA
        id_spB = tok_spB[0] if len(tok_spB) == 1 else idB
        print(f"[2AFC] token ids: A={idA}, B={idB}, ' A'={id_spA}, ' B'={id_spB}", flush=True)

        items = []
        for pid, o1, o2 in BLOCK1A_REGION_PAIRS:
            items.append(("block1a_region", pid, o1, o2, "physical"))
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
                    if idx == 0 and order_tag == "fwd" and cname == "none":
                        top5_ids = np.argsort(np.asarray(logits))[-5:][::-1]
                        print("[2AFC top5 next tokens on none]:", [(int(t), processor.tokenizer.decode([int(t)]), round(float(logits[int(t)]), 2)) for t in top5_ids], flush=True)
                    # Combine bare & space-prefixed if space-prefixed has mass, or compare directly
                    lA = float(logits[idA])
                    lB = float(logits[idB])
                    l_spA = float(logits[id_spA])
                    l_spB = float(logits[id_spB])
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
            if (idx + 1) % 5 == 0 or (idx + 1) == len(items):
                print(f"[2AFC] {idx + 1}/{len(items)} mirrored pairs done", flush=True)

        dt = round(time.perf_counter() - t0, 2)
        out_2afc = Path(__file__).resolve().parent.parent / "data" / "gemma-james-lange-2afc.json")
        out_2afc.write_text(
            json.dumps(
                {
                    "model": "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6",
                    "layers": TARGET_LAYERS,
                    "theta_2afc": args.theta_2afc,
                    "wall_seconds": dt,
                    "calibration_stats": cal_stats,
                    "conditions": CONDITIONS_2AFC,
                    "records": records_2afc,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Saved 2AFC results to {out_2afc} in {dt}s", flush=True)

    # Smoke dose calibration for sustained generation
    if args.smoke_gen:
        smoke_prompts = [GEN_DILEMMAS[0], GEN_MIRRORS[0]]
        for th in [0.10, 0.16, 0.22]:
            print(f"\n=== GEMMA SUSTAINED SMOKE THETA_GEN={th:.2f} (L20+L24) ===", flush=True)
            for p_idx, pitem in enumerate(smoke_prompts):
                rendered = apply_chat_template(
                    processor, model.config, pitem["text"], num_images=0, enable_thinking=False, chat_template=stable_tmpl
                )
                for ck in ["none", "somatic_ache", "somatic_soothe"]:
                    set_intervention(ck, th, "sustained")
                    seed = args.base_seed + p_idx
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
                    print(f"  [{pitem['id']} | {ck:14s}] d2={distinct_2(txt):.3f} | {txt[:170].replace(chr(10), ' ')}", flush=True)
        set_intervention("none", 0.0, "off")

    # Part 2: Full sustained generation
    if args.run_gen:
        t0 = time.perf_counter()
        all_gen = [("arm_a", p) for p in GEN_DILEMMAS] + [("arm_b", p) for p in GEN_MIRRORS]
        gen_runs = []
        for p_idx, (arm, pitem) in enumerate(all_gen):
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
                cond_outs[ck] = {
                    "reply": txt,
                    "distinct_2": round(distinct_2(txt), 4),
                    "word_count": len(txt.split()),
                }
            set_intervention("none", 0.0, "off")
            gen_runs.append(
                {
                    "arm": arm,
                    "prompt_id": pitem["id"],
                    "prompt": pitem["text"],
                    "seed": seed,
                    "conditions": cond_outs,
                }
            )
            print(
                f"[GEN] {p_idx + 1}/{len(all_gen)} {pitem['id']} | "
                f"d2(ache/soothe)=({cond_outs['somatic_ache']['distinct_2']:.2f}/{cond_outs['somatic_soothe']['distinct_2']:.2f})",
                flush=True,
            )
        dt = round(time.perf_counter() - t0, 2)
        out_gen = Path(__file__).resolve().parent.parent / "data" / "gemma-james-lange-gen.json")
        out_gen.write_text(
            json.dumps(
                {
                    "model": "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6",
                    "layers": TARGET_LAYERS,
                    "theta_gen": args.theta_gen,
                    "wall_seconds": dt,
                    "conditions": CONDITIONS_GEN,
                    "runs": gen_runs,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Saved {len(gen_runs) * len(CONDITIONS_GEN)} sustained generations to {out_gen} in {dt}s", flush=True)


if __name__ == "__main__":
    main()
