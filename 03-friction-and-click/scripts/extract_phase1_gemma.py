"""Extract last-token hidden states across 11 layers and next-token entropy from Gemma 4 12B MLX."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "data"
STIMULI_PATH = ROOT / "phase1-stimuli.json"
OUT_NPZ = ROOT / "phase1-acts-gemma4-12b.npz"
OUT_META = ROOT / "phase1-extract-meta.json"

GEMMA_WEIGHTS = Path(os.environ.get("GEMMA_WEIGHTS", "models/gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6"))
HF_CACHE_DIR = Path(os.environ.get("HF_HOME", ".cache/huggingface"))
SWEEP_LAYERS = [2, 6, 11, 16, 20, 24, 28, 32, 36, 42, 46]


def stable_chat_template(template: str) -> str:
    """Respect the thinking flag and remove the volatile date preamble."""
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


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template

    data = json.loads(STIMULI_PATH.read_text(encoding="utf-8"))
    records = data["records"]
    n_total = len(records)

    model_path = GEMMA_WEIGHTS.resolve(strict=True)
    t_load = time.perf_counter()
    model, processor = load(str(model_path), strict=True, trust_remote_code=False)
    load_sec = round(time.perf_counter() - t_load, 2)
    print(f"[gemma] Loaded model in {load_sec}s", flush=True)

    stable = stable_chat_template((model_path / "chat_template.jinja").read_text(encoding="utf-8"))
    hidden_size = int(model.config.text_config.hidden_size)
    num_layers = int(model.config.text_config.num_hidden_layers)
    print(f"[gemma] hidden_size={hidden_size}, num_layers={num_layers}, sweep={SWEEP_LAYERS}", flush=True)

    acts = np.zeros((n_total, len(SWEEP_LAYERS), hidden_size), dtype=np.float32)
    entropies = np.zeros(n_total, dtype=np.float32)
    top1_probs = np.zeros(n_total, dtype=np.float32)
    token_counts = np.zeros(n_total, dtype=np.int32)

    body_vocab_by_domain: dict[str, set[int]] = {"code_logic": set(), "prose_en": set(), "prose_es": set()}

    t0 = time.perf_counter()
    for i, rec in enumerate(records):
        body_toks = processor.tokenizer.encode(rec["body"], add_special_tokens=False)
        if rec["axis"] == "friction_click":
            body_vocab_by_domain[rec["domain"]].update(int(t) for t in body_toks)

        rendered = apply_chat_template(
            processor,
            model.config,
            rec["text"],
            num_images=0,
            enable_thinking=False,
            chat_template=stable,
        )
        if i == 0 and not rendered.endswith("<|turn>model\n<|channel>thought\n<channel|>"):
            raise RuntimeError(f"Unexpected stable template rendering: {rendered[-100:]!r}")

        toks = processor.tokenizer.encode(rendered, add_special_tokens=False)
        token_counts[i] = len(toks)
        arr = mx.array([toks])
        cap = model(input_ids=arr, capture_layer_ids=SWEEP_LAYERS, logits_to_keep=1)
        vecs = [h[0, -1, :].astype(mx.float32) for h in cap.hidden_states]
        logits = cap.logits[0, -1, :].astype(mx.float32)
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        probs = mx.exp(log_probs)
        ent = -mx.sum(probs * log_probs)
        t1p = mx.max(probs)
        mx.eval(*vecs, ent, t1p)

        for li, v in enumerate(vecs):
            arr_v = np.asarray(v)
            if not np.all(np.isfinite(arr_v)):
                raise RuntimeError(f"Non-finite hidden state at record {i} ({rec['id']}), layer {SWEEP_LAYERS[li]}")
            acts[i, li, :] = arr_v

        entropies[i] = float(ent.item())
        top1_probs[i] = float(t1p.item())

        if (i + 1) % 30 == 0 or (i + 1) == n_total:
            print(f"[gemma] extracted {i + 1}/{n_total} ({time.perf_counter() - t0:.1f}s)", flush=True)

    dt = round(time.perf_counter() - t0, 2)
    assert np.all(np.isfinite(acts)), "Non-finite activations found"
    assert np.all(np.isfinite(entropies)), "Non-finite entropies found"

    np.savez(
        OUT_NPZ,
        acts=acts,
        layers=np.array(SWEEP_LAYERS, dtype=np.int32),
        entropies=entropies,
        top1_probs=top1_probs,
        token_counts=token_counts,
    )

    domains = ["code_logic", "prose_en", "prose_es"]
    jaccard = {}
    for d1 in domains:
        for d2 in domains:
            s1, s2 = body_vocab_by_domain[d1], body_vocab_by_domain[d2]
            jac = len(s1 & s2) / max(1, len(s1 | s2))
            jaccard[f"{d1}__{d2}"] = round(jac, 4)

    meta = {
        "n_records": n_total,
        "acts_shape": list(acts.shape),
        "sweep_layers": SWEEP_LAYERS,
        "load_seconds": load_sec,
        "extract_seconds": dt,
        "body_vocab_sizes": {d: len(s) for d, s in body_vocab_by_domain.items()},
        "body_token_jaccard_fc": jaccard,
        "records_meta": [
            {
                "id": r["id"],
                "axis": r["axis"],
                "domain": r["domain"],
                "pair_id": r["pair_id"],
                "pole": r["pole"],
                "label": r["label"],
                "token_count": int(token_counts[idx]),
                "entropy": round(float(entropies[idx]), 5),
                "top1_prob": round(float(top1_probs[idx]), 5),
            }
            for idx, r in enumerate(records)
        ],
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[gemma] Done in {dt}s. Shape={acts.shape}. Token Jaccard (FC bodies): {jaccard}")


if __name__ == "__main__":
    main()
