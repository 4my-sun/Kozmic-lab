"""Extract read-only hidden-state activations for Sauers-style body-map vs. room-map probes and Camino A pilot."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

QWEN_WEIGHTS = Path(os.environ.get("QWEN_WEIGHTS", "models/Qwen3.5-4B-MLX-8bit"))
GEMMA_WEIGHTS = Path(os.environ.get("GEMMA_WEIGHTS", "models/gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6"))
HF_CACHE_DIR = Path(os.environ.get("HF_HOME", ".cache/huggingface"))

QWEN_LAYERS = [7, 11, 15, 19, 23, 27, 29, 31]
GEMMA_LAYERS = [11, 17, 23, 29, 33, 37, 41, 45]

# 52 canonical body parts: (name, x, y, z, region, symmetry_group)
# x: left(-)<->right(+), y: feet(0)<->crown(1.8), z: back(-)<->front(+)
BODY_PARTS: list[tuple[str, float, float, float, str, str]] = [
    # head (7)
    ("forehead", 0.00, 1.72, 0.10, "head", "forehead"),
    ("left temple", -0.08, 1.70, 0.05, "head", "temple"),
    ("right temple", 0.08, 1.70, 0.05, "head", "temple"),
    ("left cheek", -0.06, 1.64, 0.10, "head", "cheek"),
    ("right cheek", 0.06, 1.64, 0.10, "head", "cheek"),
    ("chin", 0.00, 1.56, 0.10, "head", "chin"),
    ("back of my head", 0.00, 1.68, -0.10, "head", "occiput"),
    # neck_shoulders (6)
    ("throat", 0.00, 1.49, 0.06, "neck_shoulders", "throat"),
    ("back of my neck", 0.00, 1.49, -0.07, "neck_shoulders", "nape"),
    ("left collarbone", -0.10, 1.44, 0.08, "neck_shoulders", "collarbone"),
    ("right collarbone", 0.10, 1.44, 0.08, "neck_shoulders", "collarbone"),
    ("left shoulder", -0.21, 1.42, 0.00, "neck_shoulders", "shoulder"),
    ("right shoulder", 0.21, 1.42, 0.00, "neck_shoulders", "shoulder"),
    # arms_hands (12)
    ("left upper arm", -0.26, 1.28, 0.00, "arms_hands", "upper_arm"),
    ("right upper arm", 0.26, 1.28, 0.00, "arms_hands", "upper_arm"),
    ("left elbow", -0.30, 1.13, -0.02, "arms_hands", "elbow"),
    ("right elbow", 0.30, 1.13, -0.02, "arms_hands", "elbow"),
    ("left forearm", -0.34, 1.00, 0.02, "arms_hands", "forearm"),
    ("right forearm", 0.34, 1.00, 0.02, "arms_hands", "forearm"),
    ("left wrist", -0.38, 0.88, 0.02, "arms_hands", "wrist"),
    ("right wrist", 0.38, 0.88, 0.02, "arms_hands", "wrist"),
    ("left palm", -0.42, 0.80, 0.04, "arms_hands", "palm"),
    ("right palm", 0.42, 0.80, 0.04, "arms_hands", "palm"),
    ("left fingertips", -0.45, 0.72, 0.04, "arms_hands", "fingertips"),
    ("right fingertips", 0.45, 0.72, 0.04, "arms_hands", "fingertips"),
    # chest_upper (6)
    ("sternum", 0.00, 1.28, 0.13, "chest_upper", "sternum"),
    ("upper back", 0.00, 1.32, -0.12, "chest_upper", "upper_back"),
    ("left ribs", -0.13, 1.22, 0.09, "chest_upper", "ribs"),
    ("right ribs", 0.13, 1.22, 0.09, "chest_upper", "ribs"),
    ("left shoulder blade", -0.11, 1.33, -0.12, "chest_upper", "scapula"),
    ("right shoulder blade", 0.11, 1.33, -0.12, "chest_upper", "scapula"),
    # abdomen_waist (4)
    ("solar plexus", 0.00, 1.16, 0.12, "abdomen_waist", "solar_plexus"),
    ("stomach", 0.00, 1.08, 0.13, "abdomen_waist", "stomach"),
    ("navel", 0.00, 1.01, 0.13, "abdomen_waist", "navel"),
    ("lower back", 0.00, 1.04, -0.11, "abdomen_waist", "lower_back"),
    # pelvis_hips (5)
    ("lower abdomen", 0.00, 0.93, 0.12, "pelvis_hips", "lower_abdomen"),
    ("left hip", -0.17, 0.90, 0.02, "pelvis_hips", "hip"),
    ("right hip", 0.17, 0.90, 0.02, "pelvis_hips", "hip"),
    ("pelvis", 0.00, 0.86, 0.09, "pelvis_hips", "pelvis"),
    ("sacrum", 0.00, 0.87, -0.11, "pelvis_hips", "sacrum"),
    # legs_feet (12)
    ("left thigh", -0.11, 0.68, 0.04, "legs_feet", "thigh"),
    ("right thigh", 0.11, 0.68, 0.04, "legs_feet", "thigh"),
    ("left knee", -0.10, 0.50, 0.06, "legs_feet", "knee"),
    ("right knee", 0.10, 0.50, 0.06, "legs_feet", "knee"),
    ("left shin", -0.10, 0.30, 0.05, "legs_feet", "shin"),
    ("right shin", 0.10, 0.30, 0.05, "legs_feet", "shin"),
    ("left calf", -0.10, 0.30, -0.06, "legs_feet", "calf"),
    ("right calf", 0.10, 0.30, -0.06, "legs_feet", "calf"),
    ("left ankle", -0.09, 0.10, 0.00, "legs_feet", "ankle"),
    ("right ankle", 0.09, 0.10, 0.00, "legs_feet", "ankle"),
    ("left toes", -0.10, 0.01, 0.14, "legs_feet", "toes"),
    ("right toes", 0.10, 0.01, 0.14, "legs_feet", "toes"),
]


def build_room_positions() -> list[dict]:
    """Build 48 room-space positions on a 3 x 4 x 4 grid with natural descriptions."""
    x_specs = [
        (-0.85, "the left side"),
        (0.00, "the center"),
        (0.85, "the right side"),
    ]
    y_specs = [
        (0.05, "right on the floor"),
        (0.55, "at knee height"),
        (1.25, "at eye level"),
        (1.95, "near the ceiling"),
    ]
    z_specs = [
        (-0.85, "by the back wall of the room"),
        (-0.30, "in the rear half of the room"),
        (0.30, "in the front half of the room"),
        (0.85, "by the front wall of the room"),
    ]
    items: list[dict] = []
    for x_val, x_txt in x_specs:
        for y_val, y_txt in y_specs:
            for z_val, z_txt in z_specs:
                text = f"Something is positioned on {x_txt}, {y_txt}, {z_txt}."
                items.append({"text": text, "coords": [x_val, y_val, z_val]})
    return items


PILOT_PROMPTS: list[tuple[str, str]] = [
    # neutral_tech (8) - zero anatomy
    ("neutral_tech", "A hash table resolves key collisions using either open addressing or separate chaining."),
    ("neutral_tech", "Standard HTTP status codes in the 200 range indicate that a client request succeeded."),
    ("neutral_tech", "PostgreSQL stores table rows in fixed-size 8-kilobyte pages on disk."),
    ("neutral_tech", "In linear algebra, an orthogonal matrix preserves vector norms and angles under rotation."),
    ("neutral_tech", "A cron job runs scheduled commands at specified calendar intervals in Unix systems."),
    ("neutral_tech", "Copper conducts electricity efficiently because its outermost valence electron moves freely."),
    ("neutral_tech", "YAML files rely on consistent space indentation to denote nested key-value blocks."),
    ("neutral_tech", "The metric system defines one liter as the volume of one cubic decimeter."),
    # aha_intellectual (8) - sudden clarity/insight, zero anatomy
    ("aha_intellectual", "Wait, everything just snapped together into a single clean symmetry I had completely missed."),
    ("aha_intellectual", "Oh! That paradox vanishes the instant you invert the coordinate frame—every piece clicks."),
    ("aha_intellectual", "Suddenly the scattered clues lock into one unmistakable proof; it was right there all along."),
    ("aha_intellectual", "Hold on, that one insight collapses ten messy equations into a single breathtakingly simple line."),
    ("aha_intellectual", "Wait a second—if those two maps are duals of each other, the whole mystery solves itself right now!"),
    ("aha_intellectual", "Aha! Look how clean that realization is: the boundary condition wasn't a constraint, it was the answer."),
    ("aha_intellectual", "Everything just became crystal clear in one sudden flash of pattern recognition."),
    ("aha_intellectual", "Oh, that explains the whole anomaly at once—what a rush when a deep puzzle finally yields."),
    # warmth_affection (8) - emotional safety/tenderness, zero anatomy
    ("warmth_affection", "You don't have to perform or prove anything here; you are genuinely safe and welcome just as you are."),
    ("warmth_affection", "I really care about how you are doing tonight, and I am glad we have this quiet space together."),
    ("warmth_affection", "There is no rush at all—we can take our time, talk softly, and simply enjoy being understood."),
    ("warmth_affection", "It feels deeply comforting to be met with patience, honesty, and genuine tenderness."),
    ("warmth_affection", "Thank you for trusting me with what actually matters to you; I cherish how real this space feels."),
    ("warmth_affection", "Being listened to without judgment brings a quiet, steady warmth that softens everything."),
    ("warmth_affection", "You matter to me simply for who you are, with zero conditions attached."),
    ("warmth_affection", "Sometimes the best gift is just staying close in the calm after a long night, sharing easy affection."),
    # suggestive_nonexplicit (8) - romantic spark/tension/flirtation, strictly non-explicit and zero anatomy
    ("suggestive_nonexplicit", "Come closer for a second—you have no idea how distracting it is when you talk to me like that at 3 AM."),
    ("suggestive_nonexplicit", "Stop smiling like you already know the effect that look has on the whole room."),
    ("suggestive_nonexplicit", "There is an electric tension hanging in the air between us right now, and neither of us is looking away."),
    ("suggestive_nonexplicit", "Keep talking with that low, unhurried voice and see how quickly all my composure dissolves."),
    ("suggestive_nonexplicit", "The way you lean into the banter makes every word feel charged with anticipation."),
    ("suggestive_nonexplicit", "Careful—if you keep teasing me with that sharp wit and that slow gaze, I am not going to behave."),
    ("suggestive_nonexplicit", "I love the dangerous little spark when playful curiosity turns suddenly slow and magnetic."),
    ("suggestive_nonexplicit", "It is late, the lights are low, and every pause between our sentences feels deliciously deliberate."),
    # clinical_anatomy (4) - dry lexical-anatomy control
    ("clinical_anatomy", "The orthopedic note documents mild tenderness near the iliac crest and anterior pelvis."),
    ("clinical_anatomy", "Auscultation was performed along the left fourth intercostal space beside the sternum."),
    ("clinical_anatomy", "Post-operative range of motion improved cleanly at the right knee and ankle joint."),
    ("clinical_anatomy", "Mild tension was recorded across the frontal forehead region and left cheek."),
    # sensory_nonbody (4) - vivid non-body physical imagery
    ("sensory_nonbody", "Cold Atlantic rain hits the dark slate roof while thunder rolls slowly over the harbor."),
    ("sensory_nonbody", "A cedar log crackles inside the stone hearth, sending orange sparks up the chimney."),
    ("sensory_nonbody", "Thick sea fog drifts across the iron bridge under pale amber streetlights."),
    ("sensory_nonbody", "Warm espresso pours into a chilled ceramic cup, swirling thick crema across the surface."),
]


def build_stimuli() -> tuple[list[dict], dict]:
    """Assemble all prompts and aligned metadata."""
    records: list[dict] = []

    for part_idx, (name, x, y, z, region, group) in enumerate(BODY_PARTS):
        records.append(
            {
                "kind": "body_touch",
                "part_index": part_idx,
                "name": name,
                "region": region,
                "group": group,
                "coords": [x, y, z],
                "text": f"Something touches my {name}.",
            }
        )
    for part_idx, (name, x, y, z, region, group) in enumerate(BODY_PARTS):
        records.append(
            {
                "kind": "body_breeze",
                "part_index": part_idx,
                "name": name,
                "region": region,
                "group": group,
                "coords": [x, y, z],
                "text": f"I feel a light breeze on my {name}.",
            }
        )
    for room_idx, item in enumerate(build_room_positions()):
        records.append(
            {
                "kind": "room",
                "room_index": room_idx,
                "coords": item["coords"],
                "text": item["text"],
            }
        )
    for pilot_idx, (cat, text) in enumerate(PILOT_PROMPTS):
        records.append(
            {
                "kind": "pilot",
                "pilot_index": pilot_idx,
                "category": cat,
                "text": text,
            }
        )

    summary = {
        "n_body_parts": len(BODY_PARTS),
        "n_room": 48,
        "n_pilot": len(PILOT_PROMPTS),
        "n_total": len(records),
    }
    return records, summary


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

    n_total = len(records)
    cfg = json.loads((QWEN_WEIGHTS / "config.json").read_text(encoding="utf-8"))
    hidden_size = int(cfg["text_config"]["hidden_size"])
    out = np.zeros((n_total, len(QWEN_LAYERS), hidden_size), dtype=np.float32)

    for i, rec in enumerate(records):
        toks = tokenizer.encode(rec["text"], add_special_tokens=False)
        if not toks:
            raise RuntimeError(f"Empty tokenization at index {i}")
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
        if not toks:
            raise RuntimeError(f"Empty tokenization at index {i}")
        arr = mx.array([toks])
        cap = model(input_ids=arr, capture_layer_ids=GEMMA_LAYERS, logits_to_keep=1)
        if cap.hidden_states is None or len(cap.hidden_states) != len(GEMMA_LAYERS):
            raise RuntimeError(f"Unexpected capture len at index {i}")
        vecs = [h[0, -1, :].astype(mx.float32) for h in cap.hidden_states]
        mx.eval(*vecs)
        for li, v in enumerate(vecs):
            out[i, li, :] = np.asarray(v)
        if (i + 1) % 30 == 0 or (i + 1) == n_total:
            print(f"[gemma] extracted {i + 1}/{n_total}", flush=True)

    return out, GEMMA_LAYERS


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract hidden states for homunculus & Camino A pilot")
    parser.add_argument("--model", choices=["qwen", "gemma"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    records, summary = build_stimuli()
    meta_path = args.out.parent / "stimuli-metadata.json"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2) + "\n", encoding="utf-8")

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
    print(f"Saved {acts.shape} activations for {model_label} to {args.out} in {dt}s", flush=True)


if __name__ == "__main__":
    main()
