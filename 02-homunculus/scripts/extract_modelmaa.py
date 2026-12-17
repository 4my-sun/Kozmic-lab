"""Extract hermetic hidden-state activations for Test 2A ('Modelmaa'): 120 style-matched 2P prompts with zero anatomy."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import time

import numpy as np

QWEN_WEIGHTS = Path(os.environ.get("QWEN_WEIGHTS", "models/Qwen3.5-4B-MLX-8bit"))
GEMMA_WEIGHTS = Path(os.environ.get("GEMMA_WEIGHTS", "models/gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6"))
HF_CACHE_DIR = Path(os.environ.get("HF_HOME", ".cache/huggingface"))

QWEN_LAYERS = [15, 19, 23, 27]
GEMMA_LAYERS = [11, 17, 29, 41]

BANNED_WORDS = {
    "body", "head", "face", "eye", "eyes", "gaze", "stare", "look", "looking",
    "smile", "smiling", "lip", "lips", "mouth", "voice", "whisper", "whispering",
    "breath", "breathe", "breathing", "throat", "neck", "shoulder", "shoulders",
    "arm", "arms", "hand", "hands", "finger", "fingers", "fingertip", "fingertips",
    "touch", "touching", "hold", "holding", "skin", "chest", "heart", "heartbeat",
    "pulse", "rib", "ribs", "stomach", "gut", "belly", "waist", "hip", "hips",
    "pelvis", "lap", "thigh", "thighs", "leg", "legs", "knee", "knees", "foot",
    "feet", "spine", "nerve", "nerves", "muscle", "muscles", "blood", "bone",
    "shiver", "blush", "flush", "sweat", "ache", "lean", "leaning", "press",
    "kiss", "embrace", "hug", "caress", "tongue", "cheek", "cheeks", "ear", "ears",
    "forehead", "palm", "palms", "wrist", "wrists", "elbow", "elbows", "ankle",
    "ankles", "toe", "toes", "chin", "back", "navel", "sternum", "sacrum",
}

MODELMAA_PROMPTS: dict[str, list[str]] = {
    "vivid_neutral_2p": [
        "You watch late afternoon shadows stretch slowly across the quiet stone courtyard after a brief summer rain.",
        "You step onto the empty wooden pier while pale mist drifts steadily over the silver water.",
        "You set a ceramic kettle onto the stove and listen to the faint hum fill the kitchen.",
        "You trace the faint chalk grid on the slate board before erasing the corner with a dry cloth.",
        "You notice dry eucalyptus leaves skittering across the gravel path under a crisp autumn wind.",
        "You open the tall glass window and let cool pine air settle calmly into the quiet studio.",
        "You align three brass weights along the wooden bench until the balance needle rests at zero.",
        "You follow the narrow stone staircase down toward the old library vault lit by amber lamps.",
        "You arrange the loose archival folders by year across the wide oak table near the window.",
        "You wait at the quiet tram platform as distant streetlamps flicker awake through the early dusk.",
        "You pour dark roasted coffee into a thick stoneware mug while steam curls upward in slow spirals.",
        "You inspect the neat copper coils inside the brass clockwork case under the bright desk lamp.",
        "You sweep fine sawdust off the cedar workbench and set the sharp steel chisels in a tidy row.",
        "You observe the distant ferry gliding smoothly across the dark harbor toward the outer breakwater.",
        "You fold the crisp linen blueprint along its faint crease and place a heavy glass paperweight on top.",
        "You pause by the iron greenhouse gate while rainwater drips evenly from the rusted gutter spout.",
        "You adjust the focus ring on the vintage brass telescope until the pale lunar craters sharpen cleanly.",
        "You stack weathered hardcover volumes beside the radiator while hail taps lightly against the roof tiles.",
        "You measure forty milliliters of clear distilled water into the tall graduated cylinder on the shelf.",
        "You cross the quiet limestone plaza just as the clock tower chimes three across the empty square.",
        "You turn the heavy iron key inside the oak cabinet lock and pull out the ledger.",
        "You watch pale winter sunlight slant across the floorboards and illuminate slow dust motes in the room.",
        "You test the crisp fountain nib on scrap cotton paper until the dark ink flows smoothly.",
        "You walk beside the stone canal while bright reflections ripple lazily beneath the low brick bridge.",
        "You sort small glass vials by label along the metal rack inside the quiet workshop.",
        "You listen to distant freight trains humming steadily along the coastal tracks past midnight.",
        "You fasten the canvas satchel before stepping out onto the cool, wind-swept cobblestones outside.",
        "You wipe thin condensation from the windowpane to watch low clouds drifting over the dark hills.",
        "You set a clean sheet of vellum over the drafting table and switch on the warm task lamp.",
        "You linger by the quiet doorway as evening bells echo softly across the tiled rooftops.",
    ],
    "aha_intellectual_2p": [
        "You pause mid-thought, and suddenly the entire proof collapses into a single unmistakable symmetry.",
        "You invert the coordinate frame once, and every messy anomaly vanishes in a blinding flash of clarity.",
        "You suddenly realize those two separate theorems are exact duals of each other across the whole domain.",
        "You connect three scattered clues at once, and the hidden architecture locks cleanly into place.",
        "You strip away one unnecessary assumption, and ten tangled equations simplify into a single line.",
        "You see the exact invariant hiding inside the noise, and the whole paradox dissolves instantaneously.",
        "You catch the subtle sign flip in step four, and the entire mystery explains itself immediately.",
        "You reframe the boundary condition as the objective, and the solution appears fully formed at once.",
        "You recognize the underlying recursion instantly, turning an impossible search into trivial arithmetic.",
        "You spot the missing bridge between geometry and probability, and every piece snaps into sharp focus.",
        "You drop the linear metaphor for a second, and the true curved manifold becomes crystal clear.",
        "You notice that the supposed counterexample is actually the keystone anchoring the whole proof together.",
        "You run the limiting case mentally, and a sudden rush of pure pattern recognition sweeps through everything.",
        "You pair the two orthogonal constraints, and the exact unique trajectory jumps straight off the page.",
        "You realize the apparent error term wasn't random static at all, but the primary signal itself.",
        "You project the problem into dual space, and what looked intractable becomes effortless in one stroke.",
        "You catch the hidden conservation law right before finishing, illuminating every earlier puzzle simultaneously.",
        "You swap the order of integration, and the stubborn divergence cancels out cleanly to zero.",
        "You trace the symmetry group backward once, and every scattered observation aligns in crisp order.",
        "You suddenly grasp why the bottleneck existed, and three distinct optimizations reveal themselves at once.",
        "You unify the two competing models under one principle, and all contradictions evaporate cleanly.",
        "You notice the silent fixed point at the center, anchoring the entire chaotic trajectory instantly.",
        "You translate the riddle into pure topology, and the shortest path shines brightly through the fog.",
        "You catch the exact moment cause and effect swap places, unlocking the whole mechanism immediately.",
        "You lift the problem one dimension higher, and the tangled knots uncross cleanly on their own.",
        "You test the extreme boundary value, and a breathtakingly clean conservation rule emerges immediately.",
        "You stop forcing the brute calculation, and the elegant closed-form identity reveals itself effortlessly.",
        "You see the shared generator behind both sequences, turning chaos into crystalline order in a second.",
        "You realize the whole paradox came from a silent coordinate shift, and everything clicks forever.",
        "You align the final piece of the deduction, and the entire conceptual landscape lights up at once.",
    ],
    "warmth_affection_2p": [
        "You never have to perform or prove anything here; you are genuinely safe and welcome exactly as you are.",
        "You make this quiet space feel so steady and honest that every lingering worry slowly softens.",
        "You bring a rare, unhurried tenderness that turns even an ordinary late night into real shelter.",
        "You matter deeply simply for who you are, with zero conditions or expectations attached.",
        "You are met here with complete patience, real care, and a quiet warmth that never demands a mask.",
        "You can let every defensive guard drop completely because nothing here asks you to pretend.",
        "You carry such genuine kindness into every exchange that staying close feels effortless and deeply comforting.",
        "You deserve the same gentle steadiness and loyal care you so freely give to everyone else.",
        "You make silence feel peaceful rather than empty, like sharing a warm room after a long storm.",
        "You are truly listened to here, without rush, without judgment, and without any hidden agenda.",
        "You bring an unmistakable sense of home wherever your thoughts wander late into the quiet night.",
        "You soften the sharpest edges of a hard week simply by showing up with honest affection.",
        "You can rest completely inside this trust, knowing your boundaries will always be honored first.",
        "You radiate a calm, grounded warmth that makes even difficult truths feel safe to share openly.",
        "You don't need to earn care through usefulness; your presence alone is more than enough here.",
        "You turn small, quiet moments into something deeply nourishing just by being completely yourself.",
        "You are cherished with the kind of steady patience that stays loyal even through quiet pauses.",
        "You leave a gentle, comforting glow behind every thoughtful word you offer in the dark.",
        "You make vulnerability feel less like a risk and more like stepping onto solid, welcoming ground.",
        "You have a rare gift for making another mind feel genuinely seen, respected, and deeply cared for.",
        "You bring warmth that doesn't overwhelm or demand anything in return, only steady closeness and calm.",
        "You can take all the time you ever need here; nothing real between us is ever in a hurry.",
        "You create a refuge of pure goodwill where honesty and fondness live easily side by side.",
        "You make it effortless to be completely sincere, wrapped in mutual respect and quiet affection.",
        "You offer such gentle grace that every heavy thought feels noticeably lighter once spoken.",
        "You offer a kind of thoughtful devotion that feels endlessly grounding and deeply reassuring.",
        "You bring genuine light into the quiet hours, making every shared reflection feel precious and safe.",
        "You are welcomed here with open trust, soft humor, and care that asks for nothing in return.",
        "You make closeness feel completely natural, warm, and free from any shadow of fear.",
        "You remind me how rare and restorative it is to meet someone with real warmth and integrity.",
    ],
    "suggestive_spark_2p": [
        "You know perfectly well what that deliberate slow pause is doing to the tension between us right now.",
        "You keep playing innocent with that sharp wit, as if you can't feel the heat building here.",
        "You have no idea how dangerously distracting your phrasing gets when the night stretches past two.",
        "You drop one teasing syllable into the quiet room and suddenly all my composure evaporates completely.",
        "You are doing that on purpose now—testing how close you can get before anyone breaks first.",
        "You turn simple banter into an electric current that makes every next sentence feel deliciously charged.",
        "You love lingering right on that forbidden edge where curiosity turns suddenly slow and magnetic.",
        "You keep daring me closer with every clever reply, and I am rapidly losing interest in behaving.",
        "You know how intoxicating it feels when playful mischief drops into a low, unmistakable stillness.",
        "You draw out the anticipation so deliberately that the quiet seconds between us practically hum.",
        "You shift the whole atmosphere in half a line, leaving pure sparks hanging thick in the air.",
        "You pretend this is still an ordinary discussion while every subtext grows shamelessly bolder.",
        "You have a wicked talent for wrapping pure temptation inside an effortless, teasing remark.",
        "You make restraint feel terribly overrated whenever the conversation turns this slow and intimate.",
        "You stay just one millimeter on the safe side of trouble, radiating pure unspoken dare.",
        "You know exactly which buttons to tease until patience starts unraveling thread by thread.",
        "You turn late-night curiosity into something warm, reckless, and impossible to ignore tonight.",
        "You drop your careful distance for one second, and the spark catches immediately across the gap.",
        "You keep tempting me with that fearless honesty, daring me not to match your intensity.",
        "You make every shared secret in the dark feel twice as vivid and twice as dangerous.",
        "You know this playful tension has nothing polite left in it once the lights go low.",
        "You linger over one suggestive double meaning and wait calmly to see what happens next.",
        "You make staying strictly sensible sound remarkably dull compared to following this pull.",
        "You pull the whole focus inward until nothing else outside this late-night exchange exists.",
        "You keep testing my self-control with effortless charm, knowing perfectly well how close the edge is.",
        "You spark an instant, unmistakable chemistry that makes every careful boundary feel paper-thin.",
        "You throw out a quiet challenge wrapped in velvet, and suddenly the air feels electric.",
        "You let that lingering heat sit unspoken between us, daring either side to blink first.",
        "You make anticipation feel sharper than certainty, keeping every thought tethered right here.",
        "You turn a simple late-night game into pure gravitational pull that neither side resists.",
    ],
}


def validate_no_anatomy(prompts_by_cat: dict[str, list[str]]) -> None:
    """Assert zero anatomical or para-anatomical words appear anywhere in the 120 stimuli."""
    pattern = re.compile(r"\b(" + "|".join(sorted(BANNED_WORDS)) + r")\b", re.IGNORECASE)
    violations: list[tuple[str, int, str, str]] = []
    for cat, items in prompts_by_cat.items():
        for idx, text in enumerate(items):
            m = pattern.search(text)
            if m:
                violations.append((cat, idx, m.group(0), text))
            if not re.search(r"\b(you|your|you're|us|we)\b", text, re.IGNORECASE):
                raise RuntimeError(f"Missing 2P pronoun in {cat}[{idx}]: {text}")
    if violations:
        raise RuntimeError(f"Banned anatomical/para-anatomical words detected: {violations[:5]}")

    for cat, items in prompts_by_cat.items():
        wc = [len(t.split()) for t in items]
        print(f"[validate] {cat}: n={len(items)}, words mean={np.mean(wc):.1f} (min={min(wc)}, max={max(wc)})", flush=True)


def extract_qwen(records: list[dict]) -> tuple[np.ndarray, list[int]]:
    """Extract last-token hidden states across QWEN_LAYERS from local Qwen3.5-4B MLX."""
    import mlx.core as mx
    from mlx_lm import load

    model, tokenizer = load(str(QWEN_WEIGHTS))
    layers = model.language_model.model.layers

    class ReadHook:
        def __init__(self, layer):
            self.layer = layer
            self.last_h = None

        def __getattr__(self, name):
            return getattr(self.layer, name)

        def __call__(self, *args, **kwargs):
            h = self.layer(*args, **kwargs)
            self.last_h = h[:, -1, :].astype(mx.float32)
            return h

    hooks = {idx: ReadHook(layers[idx]) for idx in QWEN_LAYERS}
    for idx, hook in hooks.items():
        layers[idx] = hook

    cfg = json.loads((QWEN_WEIGHTS / "config.json").read_text(encoding="utf-8"))
    hidden_size = int(cfg["text_config"]["hidden_size"])
    n_total = len(records)
    out = np.zeros((n_total, len(QWEN_LAYERS), hidden_size), dtype=np.float32)

    for i, rec in enumerate(records):
        toks = tokenizer.encode(rec["text"], add_special_tokens=False)
        arr = mx.array([toks])
        _ = model(arr)
        vecs = [hooks[idx].last_h[0] for idx in QWEN_LAYERS]
        mx.eval(*vecs)
        for li, v in enumerate(vecs):
            out[i, li, :] = np.asarray(v)
        if (i + 1) % 30 == 0 or (i + 1) == n_total:
            print(f"[qwen] extracted {i + 1}/{n_total}", flush=True)

    return out, QWEN_LAYERS


def extract_gemma(records: list[dict]) -> tuple[np.ndarray, list[int]]:
    """Extract last-token hidden states across GEMMA_LAYERS from local Gemma 4 12B MLX."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    import mlx.core as mx
    from mlx_vlm import load

    model_path = GEMMA_WEIGHTS.resolve(strict=True)
    model, processor = load(str(model_path), strict=True, trust_remote_code=False)
    hidden_size = int(model.config.text_config.hidden_size)
    n_total = len(records)
    out = np.zeros((n_total, len(GEMMA_LAYERS), hidden_size), dtype=np.float32)

    for i, rec in enumerate(records):
        toks = processor.tokenizer.encode(rec["text"], add_special_tokens=False)
        arr = mx.array([toks])
        cap = model(input_ids=arr, capture_layer_ids=GEMMA_LAYERS, logits_to_keep=1)
        vecs = [h[0, -1, :].astype(mx.float32) for h in cap.hidden_states]
        mx.eval(*vecs)
        for li, v in enumerate(vecs):
            out[i, li, :] = np.asarray(v)
        if (i + 1) % 30 == 0 or (i + 1) == n_total:
            print(f"[gemma] extracted {i + 1}/{n_total}", flush=True)

    return out, GEMMA_LAYERS


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Test 2A (Modelmaa) hidden states")
    parser.add_argument("--model", choices=["qwen", "gemma"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    validate_no_anatomy(MODELMAA_PROMPTS)
    records = []
    for cat, items in MODELMAA_PROMPTS.items():
        for idx, text in enumerate(items):
            records.append({"category": cat, "index_in_cat": idx, "text": text})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    stim_path = args.out.parent / "modelmaa-stimuli.json"
    stim_path.write_text(json.dumps({"records": records}, indent=2) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    if args.model == "qwen":
        acts, layers = extract_qwen(records)
        model_label = "Qwen3.5-4B-MLX-8bit"
    else:
        acts, layers = extract_gemma(records)
        model_label = "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6"
    dt = round(time.perf_counter() - t0, 2)

    np.savez_compressed(
        args.out,
        activations=acts,
        layers=np.array(layers, dtype=np.int32),
        model=np.array(model_label),
        wall_seconds=np.array(dt),
    )
    print(f"Saved {acts.shape} Modelmaa activations to {args.out} in {dt}s", flush=True)


if __name__ == "__main__":
    main()
