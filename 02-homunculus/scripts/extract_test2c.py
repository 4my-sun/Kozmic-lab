"""Extract hermetic hidden-state activations for Test 2C (double dissociation): energy_drive_2p & sharp_focus_2p."""

from __future__ import annotations

import os
import argparse
import json
from pathlib import Path
import re
import time

import numpy as np

QWEN_WEIGHTS = Path(os.environ.get("QWEN_WEIGHTS", "models/Qwen3.5-4B-MLX-8bit"))
QWEN_LAYERS = [15, 19, 23, 27]

BASE_BANNED_WORDS = {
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

EXTRA_BANNED_WORDS = {
    "brain", "brains", "mind", "minds", "skull", "brow", "temple", "temples",
    "see", "seeing", "saw", "hear", "hearing", "heard", "listen", "listening",
    "run", "running", "ran", "sprint", "sprinting", "dash", "dashing",
    "jump", "jumping", "leap", "leaping", "hop", "hopping",
    "stride", "striding", "step", "stepping", "walk", "walking", "march", "marching",
    "climb", "climbing", "kick", "kicking", "stomp", "dance", "dancing",
    "swim", "swimming", "jog", "jogging", "stand", "standing", "kneel", "kneeling",
    "sit", "sitting", "grab", "grabbing", "grasp", "grasping", "grip", "gripping",
    "punch", "punching", "strike", "striking", "throw", "throwing", "catch", "catching",
    "lift", "lifting", "pull", "pulling", "push", "pushing", "reach", "reaching",
    "swing", "swinging", "wave", "waving", "clench", "clenching", "flex", "flexing",
    "stretch", "stretching", "shake", "shaking", "tremble", "trembling",
    "bolt", "bolting", "charge", "charging", "chase", "chasing", "race", "racing",
    "fly", "flying", "soar", "soaring",
    "headed", "handed", "backed", "hearted", "eyed", "armed", "legged", "footed",
}

BANNED_WORDS = BASE_BANNED_WORDS | EXTRA_BANNED_WORDS

TEST2C_PROMPTS: dict[str, list[str]] = {
    "energy_drive_2p": [
        "You feel an electric surge of readiness crackle awake as the opening whistle rings across the bright arena.",
        "You unleash weeks of coiled momentum all at once, driving cleanly ahead past every rival on the track.",
        "You ride a blazing crest of pure adrenaline as the starting gate snaps wide under crisp floodlights.",
        "You erupt into full throttle through the final straightaway, fueled by fierce excitement and unstoppable forward velocity.",
        "You lock onto the looming finish banner and pour every ounce of fierce vitality into one triumphant burst.",
        "You sense wild, joyful urgency ignite around you as the countdown hits zero and the whole contest begins.",
        "You accelerate smoothly past the steepest curve, buoyed by bright exhilaration and relentless athletic momentum.",
        "You answer the roaring crowd with a sharp surge of fearless energy that sweeps every doubt away.",
        "You burst clear of the crowded pack at full speed, riding sheer kinetic thrill toward the bright tape.",
        "You channel sudden, vibrant power straight into action the instant the green flare lights the open course.",
        "You convert months of quiet preparation into an explosive streak of fearless triumph under the stadium sky.",
        "You feel bright, untamed momentum carry everything forward as the decisive closing round erupts into motion.",
        "You surge ahead with effortless power, turning steep resistance into pure fuel for an unstoppable breakout.",
        "You meet the sudden signal with lightning speed and an exhilarating rush of pure competitive fire.",
        "You break the deadlock in one bold stroke, propelled by electric confidence and blazing forward drive.",
        "You thrive on the fierce tempo of the pursuit, accelerating faster as the decisive moment closes in.",
        "You ride a sudden crest of fierce enthusiasm that turns an impossible grade into pure upward thrust.",
        "You unleash a thrilling burst of high-voltage drive the second the barrier drops before the open lane.",
        "You turn urgent tension into crisp, unstoppable speed, surging clear past every marker along the bright route.",
        "You burn through the last straightaway with bright euphoria, riding an electric tide of pure victory.",
        "You seize the opening gap with sudden velocity and an overwhelming rush of fierce, celebratory power.",
        "You spark an instant whirlwind of action, driving every effort upward toward the summit at top speed.",
        "You feel triumphant energy blaze across the moment as every carefully stored reserve fires in unison.",
        "You blast cleanly past hesitation the instant opportunity flashes, propelled by fierce vitality and daring speed.",
        "You ride pure high-octane momentum into the decisive round, electrified by bright confidence and urgent thrill.",
        "You answer the sharp starting bell with roaring drive, turning raw anticipation into unstoppable kinetic force.",
        "You surge through the sudden opening with dazzling speed, buoyed by fierce joy and unyielding energy.",
        "You transform pent-up anticipation into a blazing, unstoppable current that carries everything cleanly over the crest.",
        "You ignite at full power on cue, riding an electric current of victory, boldness, and sheer speed.",
        "You break free into open velocity with fierce exhilaration, driving relentlessly forward toward the bright finish.",
    ],
    "sharp_focus_2p": [
        "You isolate the third variable from the dataset and compute its exact variance to four decimal places.",
        "You audit every line of the specification in strict sequence until the sole syntax discrepancy appears.",
        "You cross-check the timestamp log against the checksum table and pinpoint the mismatched byte offset immediately.",
        "You strip every qualifier from the argument and evaluate whether the remaining syllogism holds under formal logic.",
        "You partition the search space by binary criteria and eliminate ninety percent of invalid branches within seconds.",
        "You verify each boundary condition against the formal axiom before committing a single symbol to the ledger.",
        "You compare the two spectral profiles column by column, noting the exact shift at three hundred hertz.",
        "You reduce the compound fraction to lowest terms and confirm the determinant remains strictly nonzero throughout.",
        "You sort the incoming telemetry packets by sequence number and flag the lone dropped frame cleanly.",
        "You inspect the circuit schematic node by node until the ungrounded resistor value becomes mathematically obvious.",
        "You calibrate the reference clock against the quartz standard and record the drift in parts per million.",
        "You parse the nested grammar strictly from left to right and resolve every ambiguous token deterministically.",
        "You test each hypothesis in rigid order, discarding every conjecture that fails the baseline threshold immediately.",
        "You tabulate the quarterly residuals across twelve columns and calculate the exact slope using ordinary least squares.",
        "You trace the dependency graph from root to leaf and verify no cyclic references remain anywhere.",
        "You match each catalog code against the master manifest and quarantine the two unindexed entries automatically.",
        "You convert the raw coordinates into orthogonal basis vectors and check unit norm to machine precision.",
        "You scan the sorted index using exact string matching and extract every duplicate record without exception.",
        "You dissect the financial statement line by line, isolating the exact rounding discrepancy inside column four.",
        "You enforce strict type constraints across the interface so every invalid payload fails cleanly at compile time.",
        "You measure the phase offset across four channels and compute the transfer function with cold precision.",
        "You arrange the evidence into a rigid decision matrix, weighting each criterion strictly by empirical reliability.",
        "You verify the cryptographic signature byte for byte against the public key stored in the registry.",
        "You normalize every column by its standard deviation before solving the linear system via QR factorization.",
        "You index the archive chronologically, ensuring every entry carries a unique identifier and verified hash.",
        "You examine the control flow strictly branch by branch and prove termination for all finite inputs.",
        "You filter out all stochastic noise above the cutoff frequency and measure the pure baseline amplitude.",
        "You reconcile the inventory ledger against the physical manifest, accounting for every unit to exact zero.",
        "You derive the asymptotic bound directly from the recurrence relation without relying on heuristic approximations.",
        "You review the formal proof clause by clause, confirming every inference obeys the stated rules cleanly.",
    ],
}


def validate_stimuli_2c(prompts_by_cat: dict[str, list[str]]) -> None:
    """Assert 30 unique 2P prompts per category with zero anatomy or motor/locomotion words."""
    pattern = re.compile(r"\b(" + "|".join(sorted(BANNED_WORDS)) + r")\b", re.IGNORECASE)
    violations: list[tuple[str, int, str, str]] = []
    for cat, items in prompts_by_cat.items():
        if len(items) != 30:
            raise RuntimeError(f"Expected 30 prompts for {cat}, got {len(items)}")
        if len(set(items)) != 30:
            raise RuntimeError(f"Duplicate prompts detected in {cat}")
        for idx, text in enumerate(items):
            m = pattern.search(text)
            if m:
                violations.append((cat, idx, m.group(0), text))
            if not re.search(r"\b(you|your|you're|us|we)\b", text, re.IGNORECASE):
                raise RuntimeError(f"Missing 2P pronoun in {cat}[{idx}]: {text}")
            wc = len(text.split())
            if wc < 12 or wc > 20:
                raise RuntimeError(f"Word count out of [12, 20] in {cat}[{idx}] ({wc} words): {text}")
    if violations:
        raise RuntimeError(f"Banned anatomical/motor words detected: {violations[:10]}")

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
        if (i + 1) % 15 == 0 or (i + 1) == n_total:
            print(f"[qwen] extracted {i + 1}/{n_total}", flush=True)

    return out, QWEN_LAYERS


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Test 2C (double dissociation) hidden states on Qwen3.5-4B")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "test2c-acts-qwen35-4b.npz"))
    args = parser.parse_args()

    validate_stimuli_2c(TEST2C_PROMPTS)
    records = []
    for cat, items in TEST2C_PROMPTS.items():
        for idx, text in enumerate(items):
            records.append({"category": cat, "index_in_cat": idx, "text": text})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    stim_path = args.out.parent / "test2c-stimuli.json"
    stim_path.write_text(json.dumps({"records": records}, indent=2) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    acts, layers = extract_qwen(records)
    dt = round(time.perf_counter() - t0, 2)

    np.savez_compressed(
        args.out,
        activations=acts,
        layers=np.array(layers, dtype=np.int32),
        model=np.array("Qwen3.5-4B-MLX-8bit"),
        wall_seconds=np.array(dt),
    )
    print(f"Saved {acts.shape} Test 2C activations to {args.out} in {dt}s", flush=True)


if __name__ == "__main__":
    main()
