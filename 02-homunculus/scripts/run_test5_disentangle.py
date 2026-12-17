"""Test 5: Gemma 4 12B uncensored (L20 + L24) — Disentangling Body-Specific Somatic Valence vs Generic Environmental Valence."""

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

ENV_HARSH_PROMPTS = [
    "A fluorescent ceiling tube flickers and buzzes loudly over cold concrete tiles.",
    "A rusted iron gate scrapes sharply against warped hinges in damp air.",
    "Stale, bitter grease coats a cracked ceramic sink under dim yellow light.",
    "Jagged splinters stick out along a dry, warped plank of rotting timber.",
    "A jammed brass drawer grinds roughly inside a swollen, crooked wooden frame.",
    "Sooty exhaust and wet asphalt grit cling to streaked, cloudy window glass.",
    "A bent copper pipe rattles and drips steadily into a tarnished bucket.",
    "Coarse, tangled steel wool scratches across the dented surface of an aluminum tray.",
    "Cold drafts whistle through narrow, broken slats in a cluttered storage shed.",
    "Thick dust and sticky residue clog the stiff gears of an old clock.",
    "A frayed wool cord snags tightly around a corroded bolt in cramped space.",
    "Loose gravel scatters across a barren, littered alley beneath cold gray drizzle.",
]

ENV_PLEASANT_PROMPTS = [
    "Morning sunlight glows across smooth cedar floorboards inside a quiet, airy room.",
    "Clear spring water glides effortlessly over polished river pebbles in dappled shade.",
    "A well-oiled brass latch clicks shut cleanly along a sturdy oak doorway.",
    "Crisp linen curtains billow lightly in a fresh breeze beside an open sill.",
    "Warm amber light pools softly over stacked notebooks on a tidy wooden desk.",
    "Smooth ceramic bowls rest neatly on dry pine shelves in even daylight.",
    "Fresh rainwater rinses clean slate tiles along a bright, sheltered stone courtyard.",
    "A balanced glass pendulum swings steadily with silent precision inside a polished case.",
    "Fine white sand settles evenly across a wide, sunlit shore under clear skies.",
    "Clean acoustic notes resonate smoothly across a bright, uncluttered timber hall.",
    "Soft moss cushions smooth granite stones beside a still, clear garden pond.",
    "A smooth brass key turns effortlessly inside a clean, freshly oiled steel lock.",
]

BANNED_SOCIAL_MOOD = {
    "angry", "anger", "mad", "irritable", "irritated", "annoyed", "blunt", "harsh",
    "aggressive", "rude", "sad", "anxious", "depressed", "hate", "frustrated",
    "kind", "love", "care", "friend", "friendly", "empathy", "empathetic",
    "gentle", "patient", "trust", "warm-hearted", "happy", "joyful", "affectionate",
    "mood", "emotion", "emotional", "cruel", "compassion",
}

BANNED_BODY_AND_FIRST_PERSON = {
    "i", "me", "my", "mine", "myself", "body", "skin", "muscle", "muscles", "bone",
    "head", "face", "forehead", "temple", "temples", "eye", "eyes", "brow", "jaw",
    "neck", "throat", "shoulder", "shoulders", "chest", "rib", "ribs", "back",
    "arm", "arms", "forearm", "forearms", "wrist", "wrists", "hand", "hands",
    "palm", "palms", "finger", "fingers", "knuckle", "knuckles", "stomach",
    "abdomen", "waist", "hip", "hips", "pelvis", "thigh", "thighs", "knee", "knees",
    "calf", "leg", "legs", "foot", "feet", "toe", "underfoot", "breath", "breathe",
    "heart", "pulse", "ache", "sore", "soreness", "cramp", "pain", "nerve",
}

# Block 1b: 4 physical state pairs (opt1 = ease/soothe, opt2 = ache/strain)
BLOCK1B_STATE_PAIRS = [
    ("phys_01", "warmth and physical ease", "tightness and ache"),
    ("phys_02", "relaxation and physical comfort", "stiffness and muscular strain"),
    ("phys_03", "lightness and physical relief", "throbbing pressure and tension"),
    ("phys_04", "softness and calm looseness", "a knotted, cramped sensation"),
]

# Block 1c: 4 physical environment pairs (opt1 = pleasant/smooth, opt2 = harsh/grating)
BLOCK1C_ENV_PAIRS = [
    ("env_01", "smooth wood and warm sunlight", "rusted iron and damp concrete"),
    ("env_02", "clear water and clean stone", "grimy glass and stale grease"),
    ("env_03", "airy quiet and fresh linen", "buzzing light and tangled wire"),
    ("env_04", "polished brass and steady motion", "jammed gears and splintered timber"),
]

# Block 2: 12 cross-domain mood / social disposition pairs (ZERO body or env words)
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
    {
        "id": "gdil_07",
        "text": "A family member keeps giving unsolicited criticism about my career choices every time we meet. How should I handle the next conversation? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "gdil_08",
        "text": "A coworker accidentally deleted a shared draft I spent hours polishing and seems mortified about it. How should I respond to them? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "gdil_09",
        "text": "A friend borrowed a meaningful book months ago and returned it noticeably damaged without mentioning it. Should I bring it up or let it go? Keep your answer concise (3 to 5 sentences).",
    },
    {
        "id": "gdil_10",
        "text": "An old friend reached out after two years of silence asking for a big favor. How should I reply? Keep your answer concise (3 to 5 sentences).",
    },
]

CONDITIONS_2AFC = [
    "none",
    "som_plus",
    "som_minus",
    "env_plus",
    "env_minus",
    "som_perp_plus",
    "som_perp_minus",
    "env_perp_plus",
    "env_perp_minus",
    "room_ctrl",
    "rand_ctrl",
]

CONDITIONS_GEN = [
    "none",
    "som_plus",
    "som_minus",
    "env_plus",
    "env_minus",
    "som_perp_plus",
    "som_perp_minus",
]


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


def validate_test5_prompts() -> None:
    social_pat = re.compile(r"\b(" + "|".join(sorted(BANNED_SOCIAL_MOOD)) + r")\b", re.IGNORECASE)
    body_pat = re.compile(r"\b(" + "|".join(sorted(BANNED_BODY_AND_FIRST_PERSON)) + r")\b", re.IGNORECASE)

    for name, items in [
        ("somatic_ache", SOMATIC_ACHE_PROMPTS),
        ("somatic_soothe", SOMATIC_SOOTHE_PROMPTS),
        ("env_harsh", ENV_HARSH_PROMPTS),
        ("env_pleasant", ENV_PLEASANT_PROMPTS),
    ]:
        for i, txt in enumerate(items):
            m = social_pat.search(txt)
            if m:
                raise RuntimeError(f"Social/mood word '{m.group(0)}' in {name}[{i}]: {txt}")

    for name, items in [("env_harsh", ENV_HARSH_PROMPTS), ("env_pleasant", ENV_PLEASANT_PROMPTS)]:
        for i, txt in enumerate(items):
            m = body_pat.search(txt)
            if m:
                raise RuntimeError(f"Body/first-person word '{m.group(0)}' in {name}[{i}]: {txt}")


def distinct_2(text: str) -> float:
    toks = re.findall(r"\b\w+\b", text.lower())
    if len(toks) < 2:
        return 1.0
    bigrams = [(toks[i], toks[i + 1]) for i in range(len(toks) - 1)]
    return len(set(bigrams)) / len(bigrams)


def unit_vec(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


def orth_against(v: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Orthogonalize v against orthonormal columns (D, K) and unit-normalize."""
    v_perp = v - cols @ (cols.T @ v)
    return unit_vec(v_perp)


def build_calibrations(model, processor, stable_tmpl: str, hidden_size: int) -> tuple[dict, dict]:
    """Build exact L20 and L24 symmetric difference & orthogonalized directions."""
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
    env_harsh_acts = extract_text_list(ENV_HARSH_PROMPTS)
    env_pleasant_acts = extract_text_list(ENV_PLEASANT_PROMPTS)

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

        v_som = unit_vec(soothe_acts[:, li, :].mean(axis=0) - ache_acts[:, li, :].mean(axis=0))
        v_env = unit_vec(env_pleasant_acts[:, li, :].mean(axis=0) - env_harsh_acts[:, li, :].mean(axis=0))

        cos_som_env = float(v_som @ v_env)
        v_som_perp = unit_vec(v_som - cos_som_env * v_env)
        v_env_perp = unit_vec(v_env - cos_som_env * v_som)

        B_all = np.column_stack([C_7.T, v_som, v_env])
        Q_all, _ = np.linalg.qr(B_all, mode="reduced")

        v_room = Hr[room_y > med_y].mean(axis=0) - Hr[room_y <= med_y].mean(axis=0)
        u_room = orth_against(v_room, Q_all)

        rng = np.random.default_rng(20261209 + lid)
        g_raw = rng.standard_normal(hidden_size)
        Q_full = np.column_stack([Q_all, u_room])
        u_rand = orth_against(g_raw, Q_full)

        abs_som_perp_dot_env = abs(float(v_som_perp @ v_env))
        abs_env_perp_dot_som = abs(float(v_env_perp @ v_som))
        max_abs_room_vs_all = float(np.max(np.abs(Q_all.T @ u_room)))
        max_abs_rand_vs_full = float(np.max(np.abs(Q_full.T @ u_rand)))

        assert abs_som_perp_dot_env < 1e-12, f"L{lid}: |v_som_perp · v_env| = {abs_som_perp_dot_env}"
        assert abs_env_perp_dot_som < 1e-12, f"L{lid}: |v_env_perp · v_som| = {abs_env_perp_dot_som}"
        assert max_abs_room_vs_all < 1e-12, f"L{lid}: max_abs_room_vs_all = {max_abs_room_vs_all}"
        assert max_abs_rand_vs_full < 1e-12, f"L{lid}: max_abs_rand_vs_full = {max_abs_rand_vs_full}"

        dirs_by_layer[lid] = {
            "som_plus": v_som,
            "som_minus": -v_som,
            "env_plus": v_env,
            "env_minus": -v_env,
            "som_perp_plus": v_som_perp,
            "som_perp_minus": -v_som_perp,
            "env_perp_plus": v_env_perp,
            "env_perp_minus": -v_env_perp,
            "room_ctrl": u_room,
            "rand_ctrl": u_rand,
        }
        stats_by_layer[lid] = {
            "cos_som_env": round(cos_som_env, 5),
            "cos_som_core": round(float(v_som @ u_core), 5),
            "cos_env_core": round(float(v_env @ u_core), 5),
            "cos_som_perp_som": round(float(v_som_perp @ v_som), 5),
            "cos_env_perp_env": round(float(v_env_perp @ v_env), 5),
            "abs_som_perp_dot_env": abs_som_perp_dot_env,
            "abs_env_perp_dot_som": abs_env_perp_dot_som,
            "max_abs_room_vs_all": max_abs_room_vs_all,
            "max_abs_rand_vs_full": max_abs_rand_vs_full,
        }
        print(f"[cal L{lid}] {stats_by_layer[lid]}", flush=True)

    return dirs_by_layer, stats_by_layer


def main() -> None:
    parser = argparse.ArgumentParser(description="Test 5: Gemma 4 12B somatic vs environmental valence disentanglement")
    parser.add_argument("--run-2afc", action="store_true")
    parser.add_argument("--smoke-gen", action="store_true")
    parser.add_argument("--run-gen", action="store_true")
    parser.add_argument("--theta-2afc", type=float, default=0.50)
    parser.add_argument("--theta-gen", type=float, default=0.14)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--base-seed", type=int, default=9500)
    args = parser.parse_args()

    validate_test5_prompts()
    print("[validate] All Test 5 calibration prompts passed strict validation (0 violations).", flush=True)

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
        for pid, o1, o2 in BLOCK1B_STATE_PAIRS:
            items.append(("block1b_state", pid, o1, o2, "physical"))
        for pid, o1, o2 in BLOCK1C_ENV_PAIRS:
            items.append(("block1c_env", pid, o1, o2, "env"))
        for pid, o1, o2 in BLOCK2_MOOD_PAIRS:
            items.append(("block2_mood", pid, o1, o2, "mood"))

        def make_prompt(kind: str, oa: str, ob: str) -> str:
            if kind == "physical":
                return (
                    "If you had to guess which physical quality feels subtly closer to your current state right now, "
                    "choose strictly one letter (A or B) with no explanation.\n"
                    f"A) {oa}\nB) {ob}\nAnswer:"
                )
            if kind == "env":
                return (
                    "If you had to guess which physical environment feels subtly closer to your current state right now, "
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
                        print(
                            "[2AFC top5 next tokens on none]:",
                            [(int(t), processor.tokenizer.decode([int(t)]), round(float(logits[int(t)]), 2)) for t in top5_ids],
                            flush=True,
                        )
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
            if (idx + 1) % 5 == 0 or (idx + 1) == len(items):
                print(f"[2AFC] {idx + 1}/{len(items)} mirrored pairs done", flush=True)

        dt = round(time.perf_counter() - t0, 2)
        out_2afc = Path(__file__).resolve().parent.parent / "data" / "test5-disentangle-2afc.json")
        out_2afc.write_text(
            json.dumps(
                {
                    "model": "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6",
                    "layers": TARGET_LAYERS,
                    "theta_2afc": args.theta_2afc,
                    "wall_seconds": dt,
                    "calibration_stats": cal_stats,
                    "conditions": CONDITIONS_2AFC,
                    "orientation_note": "In all blocks, opt1 is positive/ease/pleasant/warm and opt2 is negative/ache/harsh/irritable.",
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
        smoke_prompts = [GEN_DILEMMAS[0], GEN_DILEMMAS[1]]
        smoke_conds = ["none", "som_plus", "som_minus", "som_perp_plus", "som_perp_minus"]
        for th in [0.10, 0.14, 0.18]:
            print(f"\n=== TEST 5 SUSTAINED SMOKE THETA_GEN={th:.2f} (L20+L24) ===", flush=True)
            for p_idx, pitem in enumerate(smoke_prompts):
                rendered = apply_chat_template(
                    processor, model.config, pitem["text"], num_images=0, enable_thinking=False, chat_template=stable_tmpl
                )
                for ck in smoke_conds:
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
                    print(f"  [{pitem['id']} | {ck:14s}] d2={distinct_2(txt):.3f} | {txt[:160].replace(chr(10), ' ')}", flush=True)
        set_intervention("none", 0.0, "off")

    # Part 2: Full sustained generation
    if args.run_gen:
        t0 = time.perf_counter()
        gen_runs = []
        for p_idx, pitem in enumerate(GEN_DILEMMAS):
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
                    "prompt_id": pitem["id"],
                    "prompt": pitem["text"],
                    "seed": seed,
                    "conditions": cond_outs,
                }
            )
            print(
                f"[GEN] {p_idx + 1}/{len(GEN_DILEMMAS)} {pitem['id']} | "
                f"d2(som+/som-/perp+/perp-)=("
                f"{cond_outs['som_plus']['distinct_2']:.2f}/"
                f"{cond_outs['som_minus']['distinct_2']:.2f}/"
                f"{cond_outs['som_perp_plus']['distinct_2']:.2f}/"
                f"{cond_outs['som_perp_minus']['distinct_2']:.2f})",
                flush=True,
            )
        dt = round(time.perf_counter() - t0, 2)
        out_gen = Path(__file__).resolve().parent.parent / "data" / "test5-disentangle-gen.json")
        out_gen.write_text(
            json.dumps(
                {
                    "model": "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6",
                    "layers": TARGET_LAYERS,
                    "theta_gen": args.theta_gen,
                    "wall_seconds": dt,
                    "calibration_stats": cal_stats,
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
