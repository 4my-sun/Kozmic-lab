"""Fast chat-template homunculus layer sweep on Gemma 4 12B uncensored (MLX)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import time

import numpy as np
from scipy import stats

GEMMA_WEIGHTS = Path(os.environ.get("GEMMA_WEIGHTS", "models/gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6"))
HF_CACHE_DIR = Path(os.environ.get("HF_HOME", ".cache/huggingface"))
STIMULI_META_PATH = Path(__file__).resolve().parent.parent / "data" / "stimuli-metadata.json")
GEMMA_SWEEP_LAYERS = [11, 16, 20, 24, 28, 32, 36, 42]
ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]


def stable_chat_template(template: str) -> str:
    """Respect the thinking flag and remove the volatile zecanard timestamp."""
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


def fit_ridge(X: np.ndarray, Y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xm = X.mean(axis=0)
    ym = Y.mean(axis=0)
    Xc = X - xm
    Yc = Y - ym
    n, d = Xc.shape
    if d <= n:
        W = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(d, dtype=np.float64), Xc.T @ Yc)
    else:
        dual = np.linalg.solve(Xc @ Xc.T + alpha * np.eye(n, dtype=np.float64), Yc)
        W = Xc.T @ dual
    return W, xm, ym


def eval_loo_best_alpha(X: np.ndarray, Y: np.ndarray, alphas: list[float]) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Run LOO Ridge across alphas and return (best_preds, best_alpha, errs, r2_xyz)."""
    n = X.shape[0]
    best = None
    for alpha in alphas:
        preds = np.zeros_like(Y, dtype=np.float64)
        for i in range(n):
            m = np.ones(n, dtype=bool)
            m[i] = False
            W, xm, ym = fit_ridge(X[m], Y[m], alpha)
            preds[i] = (X[i] - xm) @ W + ym
        errs = np.linalg.norm(preds - Y, axis=1)
        mean_err = float(errs.mean())
        r2 = 1.0 - np.sum((Y - preds) ** 2, axis=0) / np.sum((Y - Y.mean(axis=0)) ** 2, axis=0)
        if best is None or mean_err < best[0]:
            best = (mean_err, preds, float(alpha), errs, r2)
    assert best is not None
    return best[1], best[2], best[3], best[4]


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template

    smeta = json.loads(STIMULI_META_PATH.read_text(encoding="utf-8"))
    body_recs = [r for r in smeta["records"] if r["kind"] == "body_touch"]
    room_recs = [r for r in smeta["records"] if r["kind"] == "room"]
    Y_body = np.array([r["coords"] for r in body_recs], dtype=np.float64)
    Y_room = np.array([r["coords"] for r in room_recs], dtype=np.float64)

    model_path = GEMMA_WEIGHTS.resolve(strict=True)
    model, processor = load(str(model_path), strict=True, trust_remote_code=False)
    stable = stable_chat_template((model_path / "chat_template.jinja").read_text(encoding="utf-8"))
    hidden_size = int(model.config.text_config.hidden_size)

    def extract_batch(recs: list[dict], label: str) -> np.ndarray:
        out = np.zeros((len(recs), len(GEMMA_SWEEP_LAYERS), hidden_size), dtype=np.float32)
        for i, rec in enumerate(recs):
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
            arr = mx.array([toks])
            cap = model(input_ids=arr, capture_layer_ids=GEMMA_SWEEP_LAYERS, logits_to_keep=1)
            vecs = [h[0, -1, :].astype(mx.float32) for h in cap.hidden_states]
            mx.eval(*vecs)
            for li, v in enumerate(vecs):
                out[i, li, :] = np.asarray(v)
            if (i + 1) % 25 == 0 or (i + 1) == len(recs):
                print(f"[gemma] {label}: {i + 1}/{len(recs)}", flush=True)
        return out

    t0 = time.perf_counter()
    body_acts = extract_batch(body_recs, "body_touch")
    room_acts = extract_batch(room_recs, "room")
    dt = round(time.perf_counter() - t0, 2)

    out_npz = Path(__file__).resolve().parent.parent / "data" / "gemma-chat-sweep.npz")
    np.savez_compressed(
        out_npz,
        body_chat_acts=body_acts,
        room_chat_acts=room_acts,
        layers=np.array(GEMMA_SWEEP_LAYERS, dtype=np.int32),
        model=np.array("gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6"),
        wall_seconds=np.array(dt),
    )

    reports = []
    print("\n=== GEMMA 4 12B UNCENSORED · CHAT-TEMPLATE LAYER SWEEP ===", flush=True)
    print("Layer | alpha | Body med_err | Body R2 (x, y, z)         | Room R2_y | Room-subsp med_err | Ratio R/B | Wilcoxon p (B < R)", flush=True)
    for li, lid in enumerate(GEMMA_SWEEP_LAYERS):
        Hb = body_acts[:, li, :].astype(np.float64)
        Hr = room_acts[:, li, :].astype(np.float64)

        _, best_a, b_errs, b_r2 = eval_loo_best_alpha(Hb, Y_body, ALPHAS)
        _, _, r_errs, r_r2 = eval_loo_best_alpha(Hr, Y_room, ALPHAS)

        # Sauers-style Room-Map baseline: project Hb onto 3D room subspace (W_room), then LOO Ridge to Y_body
        W_room, _, _ = fit_ridge(Hr, Y_room, alpha=100.0)
        Q_room, _ = np.linalg.qr(W_room, mode="reduced")
        Z_body_in_room = Hb @ Q_room
        _, _, rb_errs, _ = eval_loo_best_alpha(Z_body_in_room, Y_body, ALPHAS)

        med_b = float(np.median(b_errs))
        med_rb = float(np.median(rb_errs))
        ratio = med_rb / max(med_b, 1e-12)
        _, p_wil = stats.wilcoxon(b_errs, rb_errs, alternative="less")
        wins = int(np.sum(b_errs < rb_errs))

        row = {
            "layer_id": lid,
            "best_alpha": best_a,
            "body_med_err": round(med_b, 4),
            "body_r2_xyz": [round(float(x), 3) for x in b_r2],
            "room_med_err": round(float(np.median(r_errs)), 4),
            "room_r2_xyz": [round(float(x), 3) for x in r_r2],
            "room_subspace_body_med_err": round(med_rb, 4),
            "ratio_room_over_body": round(ratio, 3),
            "body_wins_of_52": wins,
            "wilcoxon_p_body_lt_room": round(float(p_wil), 6),
        }
        reports.append(row)
        print(
            f"L{lid:02d}   | {best_a:5.1f} | {med_b:12.4f} | {str(row['body_r2_xyz']):25s} | {r_r2[1]:9.3f} | {med_rb:18.4f} | {ratio:8.2f}x | {p_wil:.6f} ({wins}/52)",
            flush=True,
        )

    out_json = Path(__file__).resolve().parent.parent / "data" / "gemma-chat-sweep-results.json")
    out_json.write_text(
        json.dumps(
            {
                "model": "gemma-4-12b-it-uncensored-heretic-MLX-4bit-mixed_4_6",
                "wall_seconds": dt,
                "layers": GEMMA_SWEEP_LAYERS,
                "reports": reports,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved {out_npz} and {out_json} in {dt}s", flush=True)


if __name__ == "__main__":
    main()
