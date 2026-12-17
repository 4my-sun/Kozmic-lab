"""First no-text Cadence→Qwen swap; synthetic stimuli, frozen model, local only."""

from __future__ import annotations

import argparse
import itertools
import json
import os
from dataclasses import dataclass
from pathlib import Path
import sys
import time

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np


COLOURS = ("red", "blue", "green", "yellow", "white", "black")
SHAPES = ("circle", "square", "triangle", "star", "diamond")
ITEMS = list(itertools.product(COLOURS, SHAPES))
FOLDS = np.array([(c + s) % 5 for c, s in itertools.product(range(6), range(5))])
TRAIN, DEV, TEST = (np.flatnonzero(m) for m in (FOLDS >= 2, FOLDS == 1, FOLDS == 0))
CANDIDATES = {"colour": (*COLOURS, "unknown"), "shape": (*SHAPES, "unknown")}
LAYERS = (11, 19, 25, 29, 31)  # zero-indexed, chosen as a grid before using held-out data
import os
CADENCE = Path(os.environ.get("CADENCE_DIR", "cadence"))
WEIGHTS = Path(os.environ.get("QWEN_WEIGHTS", "models/Qwen3.5-4B-MLX-8bit"))


def visual_sense(colour_encoding):
    from cadence.senses import Things

    if colour_encoding not in ("scalar", "independent"):
        raise ValueError(f"Unknown colour encoding: {colour_encoding}")
    hue = (0., 1.) if colour_encoding == "scalar" else [(0., 1.)] * len(COLOURS)
    return Things({"hue": hue, "shape": [(0., 1.)] * len(SHAPES)}, per=4)


def visual_rows(things, colour_encoding, item):
    colour, shape = item
    c = COLOURS.index(colour)
    hue = [c / (len(COLOURS) - 1)] if colour_encoding == "scalar" else np.eye(len(COLOURS))[[c]]
    return things.rows({"hue": hue, "shape": np.eye(len(SHAPES))[[SHAPES.index(shape)]]})


def recall_examples(cadence: Path, colour_encoding: str = "scalar") -> np.ndarray:
    sys.path.insert(0, str(cadence / "src"))
    from cadence import Brain

    things = visual_sense(colour_encoding)
    cue = np.eye(8)[[0]]  # exactly the same cue across lives; carries no answer
    senses = {"eyes": things.widths, "cue": cue.shape[-1]}
    result = []
    for i, (colour, shape) in enumerate(ITEMS):
        brain = Brain.compose(senses=senses, code=128, bound=16, actions=2,
                              modules=(32,), backend="cpu", seed=12)
        visual = visual_rows(things, colour_encoding, (colour, shape))
        if i == 0 and any(v.any() for v in brain.complete({"cue": cue})["eyes"].values()):
            raise RuntimeError("Unpaired cue unexpectedly gave a visual memory")
        for _ in range(3):
            brain.act({"eyes": visual, "cue": cue}, greedy=True)
        recalled = brain.complete({"cue": cue})["eyes"]  # pure read, no visible input
        row = np.concatenate([recalled[k][0] for k in things.widths])
        if not np.allclose(row, np.concatenate([visual[k][0] for k in things.widths])):
            raise RuntimeError(f"Cadence did not recover fixture {i}: {colour} {shape}")
        result.append(row)
    return np.stack(result)


def prompt(field: str, item: tuple[str, str] | None = None, alternate: bool = False,
           *, style: str = "examples") -> str:
    record = " ".join(item) if item else "[missing]"
    if style == "examples":
        prefix = ("Record: purple hexagon\nProperty: shape\nValue: hexagon\n\n"
                  "Record: orange oval\nProperty: colour\nValue: orange\n\n"
                  "Record: [missing]\nProperty: shape\nValue: unknown\n\n"
                  "Record: [missing]\nProperty: colour\nValue: unknown\n\n")
        if alternate:
            return prefix + f"Stored entry: {record}\nRequested property: {field}\nValue:"
        return prefix + f"Record: {record}\nProperty: {field}\nValue:"
    if alternate:
        return (f"Archive entry for specimen 7: {record}.\n"
                f"What was the specimen's {field}? Reply with one lowercase word. "
                "If there is no information, reply unknown.\nAnswer:")
    return (f"Specimen 7 record: {record}.\n"
            f"Give the {field} of specimen 7. Use one lowercase word, "
            "or unknown if the record is missing.\nAnswer:")


@dataclass
class Rotation:
    x_mean: np.ndarray
    y_mean: np.ndarray
    x_basis: np.ndarray
    y_basis: np.ndarray
    matrix: np.ndarray
    scale: float

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, width: int = 8) -> Rotation:
        xm, ym = x.mean(axis=0), y.mean(axis=0)
        xc, yc = x - xm, y - ym
        _, sx, vx = np.linalg.svd(xc, full_matrices=False)
        _, sy, vy = np.linalg.svd(yc, full_matrices=False)
        k = min(width, int((sx > sx[0] * 1e-5).sum()), int((sy > sy[0] * 1e-5).sum()))
        if k < 2:
            raise RuntimeError("Not enough independent calibration directions")
        xb, yb = vx[:k].T, vy[:k].T
        a, b = xc @ xb, yc @ yb
        u, s, vt = np.linalg.svd(a.T @ b)
        return cls(xm, ym, xb, yb, u @ vt, float(s.sum() / np.square(a).sum()))

    def predict(self, x: np.ndarray, matrix: np.ndarray | None = None) -> np.ndarray:
        rot = self.matrix if matrix is None else matrix
        return self.y_mean + self.scale * ((x - self.x_mean) @ self.x_basis @ rot @ self.y_basis.T)

    def scrambled(self, x: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(231)
        q, r = np.linalg.qr(rng.normal(size=self.matrix.shape))
        control = self.predict(x, q * np.sign(np.diag(r)))
        exact = np.linalg.norm(self.predict(x), axis=-1, keepdims=True)
        return control * exact / np.linalg.norm(control, axis=-1, keepdims=True)


class Qwen:
    def __init__(self, path: Path, indices=LAYERS):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm import load

        class Hook(nn.Module):
            def __init__(self, layer):
                super().__init__()
                self.layer = layer
                self.is_linear = layer.is_linear
                self.positions = None
                self.read = None
                self.delta = None
                self.window = None

            def __call__(self, *args, **kwargs):
                h = self.layer(*args, **kwargs)
                if self.delta is not None:
                    start, stop = self.window
                    patched = (h[:, start:stop, :].astype(mx.float32) + self.delta).astype(h.dtype)
                    h = mx.concatenate((h[:, :start, :], patched, h[:, stop:, :]), axis=1)
                if self.positions is not None:
                    rows = mx.arange(h.shape[0])
                    if self.positions.ndim == 2:
                        rows = rows[:, None]
                    self.read = h[rows, self.positions].astype(mx.float32)
                return h

        self.mx = mx
        self.model, self.tokenizer = load(str(path))
        layers = self.model.language_model.model.layers
        self.hooks = {i: Hook(layers[i]) for i in indices}
        for i, hook in self.hooks.items():
            layers[i] = hook

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def run(self, texts, *, layer=None, delta=None, capture=False, read_at=None, write_at=None):
        mx = self.mx
        encoded = [self.encode(t) for t in texts]
        width = max(map(len, encoded))
        positions = mx.array([len(row) - 1 for row in encoded])
        try:
            if delta is not None:
                start, stop = (width - 1, width) if write_at is None else write_at
                if delta.ndim == 2:
                    delta = delta[:, None, :]
                if (not 0 <= start < stop <= min(map(len, encoded)) or
                        delta.shape[:2] != (len(texts), stop - start) or
                        (write_at is None and any(len(row) != width for row in encoded))):
                    raise ValueError("Each intervention needs one vector per valid patch position")
                self.hooks[layer].window = (start, stop)
                self.hooks[layer].delta = mx.array(delta.astype(np.float32))
            if capture:
                if read_at is not None:
                    read_at = np.asarray(read_at, dtype=np.int32)
                    if (read_at.ndim != 2 or read_at.shape[0] != len(texts) or
                            np.any(read_at < 0) or np.any(read_at >= np.array(list(map(len, encoded)))[:, None])):
                        raise ValueError("Read positions must be within the unpadded row")
                capture_indices = positions if read_at is None else mx.array(read_at)
                for hook in self.hooks.values():
                    hook.positions = capture_indices
            batch = mx.array([row + [0] * (width - len(row)) for row in encoded])
            logits = self.model(batch)[mx.arange(len(texts)), positions].astype(mx.float32)
            reads = [hook.read for hook in self.hooks.values()] if capture else []
            mx.eval(logits, *reads)
            return np.array(logits), {i: np.array(h) for i, h in zip(self.hooks, reads)}
        finally:
            for hook in self.hooks.values():
                hook.positions = hook.delta = hook.read = hook.window = None

    def label_ids(self, choices):
        result = []
        for word in choices:
            variants = [self.tokenizer.encode(p + word, add_special_tokens=False) for p in (" ", "")]
            ids = list(dict.fromkeys(v[0] for v in variants if len(v) == 1))
            if not ids:
                raise ValueError(f"No single-token variant of {word!r}")
            result.append(ids)
        return result


def metric(model, logits, choices, expected):
    by_choice = np.column_stack([logits[:, ids].max(axis=1) for ids in model.label_ids(choices)])
    top = [choices[j] for j in by_choice.argmax(axis=1)]
    free = [model.tokenizer.decode([int(t)]).strip().lower() for t in logits.argmax(axis=1)]
    target = np.array([choices.index(v) for v in expected])
    rows = np.arange(len(target))
    alternatives = by_choice.copy()
    alternatives[rows, target] = -np.inf
    margin = by_choice[rows, target] - alternatives.max(axis=1)
    return {"correct": sum(a == b for a, b in zip(top, expected)), "n": len(top),
            "first_token_exact": sum(a == b for a, b in zip(free, expected)),
            "mean_logit_margin": round(float(margin.mean()), 4), "predicted": top,
            "first_token": free, "expected": expected}


def experiment(model: Qwen, x: np.ndarray, style: str) -> dict:
    fields = {}
    for col, (field, choices) in enumerate(CANDIDATES.items()):
        values = [item[col] for item in ITEMS]
        missing = prompt(field, style=style)
        blank_logits, blank = model.run([missing], capture=True)
        donors = {i: [] for i in LAYERS}
        donor_scores = []
        for start in range(0, len(ITEMS), 6):
            texts = [prompt(field, item, style=style) for item in ITEMS[start:start+6]]
            logits, reads = model.run(texts, capture=True)
            donor_scores.extend(logits)
            for i, h in reads.items():
                donors[i].extend(h)
        deltas = {i: np.stack(v) - blank[i] for i, v in donors.items()}
        print(f"{field}: captured donors; selecting intervention on dev only", flush=True)
        expect_dev = [values[i] for i in DEV]
        grid, rotations = [], {}
        for i in LAYERS:
            rotation = Rotation.fit(x[TRAIN], deltas[i][TRAIN])
            rotations[i] = rotation
            estimate = rotation.predict(x[DEV])
            variants = [("full_donor", 1., deltas[i][DEV])]
            variants.extend(("rotation", g, g * estimate) for g in (1., 1.5, 2.))
            for kind, gain, patch in variants:
                scores, _ = model.run([missing] * len(patch), layer=i, delta=patch)
                m = metric(model, scores, choices, expect_dev)
                grid.append(dict(layer=i, gain=gain, kind=kind, correct=m["correct"],
                                 first_token_exact=m["first_token_exact"], margin=m["mean_logit_margin"]))
        best = max((r for r in grid if r["kind"] == "rotation"),
                   key=lambda r: (r["correct"], r["first_token_exact"], r["margin"], -r["gain"]))
        layer, gain = best["layer"], best["gain"]
        r = rotations[layer]
        wanted = [values[i] for i in TEST]
        other = [next(j for j in np.roll(TEST, -k-1) if all(a != b for a, b in zip(ITEMS[i], ITEMS[j])))
                 for k, i in enumerate(TEST)]

        def score(patch, targets=wanted, text=missing):
            logits, _ = model.run([text] * len(patch), layer=layer, delta=patch)
            return metric(model, logits, choices, targets)

        conditions = {
            "text_oracle": metric(model, np.stack(donor_scores)[TEST], choices, wanted),
            "no_memory": metric(model, blank_logits, choices, ["unknown"]),
            "full_donor": score(deltas[layer][TEST]),
            "rotation": score(gain * r.predict(x[TEST])),
            "scrambled": score(gain * r.scrambled(x[TEST])),
            "mean_only": score(gain * np.tile(r.y_mean, (len(TEST), 1))),
            "swapped": score(gain * r.predict(x[other]), [values[i] for i in other]),
            "paraphrase": score(gain * r.predict(x[TEST]), text=prompt(field, alternate=True, style=style)),
        }
        control_text = ("Two plus one = three\nThree plus two = five\nTwo plus two ="
                        if style == "examples" else
                        "What is two plus two? Say the answer in one lowercase English word.\nAnswer:")
        before, _ = model.run([control_text])
        after, _ = model.run([control_text] * len(TEST), layer=layer, delta=gain * r.predict(x[TEST]))
        conditions["unrelated_first_token"] = {
            "before": model.tokenizer.decode([int(before[0].argmax())]).strip(),
            "after": [model.tokenizer.decode([int(v.argmax())]).strip() for v in after],
        }
        fields[field] = {"selected": best, "rank": r.matrix.shape[0], "fit_scale": r.scale,
                         "validation": grid, "conditions": conditions}
        print(f"{field}: layer {layer}, gain {gain}, {[(k, v['correct']) for k, v in conditions.items() if 'correct' in v]}", flush=True)
    return {"calibration": [ITEMS[i] for i in TRAIN], "validation": [ITEMS[i] for i in DEV],
            "held_out": [ITEMS[i] for i in TEST], "fields": fields}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cadence", type=Path, default=CADENCE)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--style", choices=("direct", "examples"), default="examples")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Refusing to overwrite {args.out}")
    if not (args.weights / "config.json").is_file():
        parser.error(f"Local weights not found at {args.weights}")
    started = time.perf_counter()
    x = recall_examples(args.cadence)
    print(f"Cadence: recovered {len(x)} visual records through the same cue; empty control was empty", flush=True)
    load_start = time.perf_counter()
    print("Loading Qwen from local weights", flush=True)
    model = Qwen(args.weights)
    load_seconds = time.perf_counter() - load_start
    print(f"Qwen ready in {load_seconds:.1f}s", flush=True)
    result = experiment(model, x, args.style)
    result["run"] = {"weights": str(args.weights.resolve()), "cadence_records": len(x),
                     "cadence_seconds": round(load_start - started, 2),
                     "qwen_load_seconds": round(load_seconds, 2), "prompt_style": args.style,
                     "total_seconds": round(time.perf_counter() - started, 2)}
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
