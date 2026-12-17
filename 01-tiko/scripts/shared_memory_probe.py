"""One local run: colour geometry ablation, then a question-independent memory patch."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import time

from rotation_probe import (CADENCE, CANDIDATES, COLOURS, ITEMS, SHAPES, WEIGHTS,
                            Qwen, Rotation, metric, np, prompt, recall_examples)


# Set before running: use identical examples in all four arms, with a new test split.
FOLDS = np.array([(2 * c + 3 * s + 2) % 5 for c, s in itertools.product(range(6), range(5))])
FIT, DEV, TEST = (np.flatnonzero(mask) for mask in (FOLDS >= 2, FOLDS == 1, FOLDS == 0))
EARLY = (1, 3, 7, 11, 15, 19)
ENCODINGS = ("scalar", "independent")
SPLIT = {key: [ITEMS[i] for i in rows] for key, rows in (("fit", FIT), ("dev", DEV), ("test", TEST))}
SWAPPED = [next(j for j in np.roll(TEST, -k - 1)
                if all(a != b for a, b in zip(ITEMS[i], ITEMS[j]))) for k, i in enumerate(TEST)]


def expected(field, indices):
    return [ITEMS[i][int(field == "shape")] for i in indices]


def free_score(m):
    return m["first_token_exact"], m["correct"], m["mean_logit_margin"]


def ridge_matrix(rotation, x, y, penalty):
    a = (x - rotation.x_mean) @ rotation.x_basis
    b = (y - rotation.y_mean) @ rotation.y_basis
    gram = a.T @ a
    return np.linalg.solve(gram + np.eye(len(gram)) * (penalty * np.trace(gram) / len(gram)), a.T @ b)


def predict(rotation, x, beta=None, match_norm=False):
    rigid = rotation.predict(x)
    if beta is None:
        return rigid
    shifted = rotation.y_mean + ((x - rotation.x_mean) @ rotation.x_basis @ beta) @ rotation.y_basis.T
    if match_norm:
        norm = np.linalg.norm(shifted, axis=-1, keepdims=True)
        shifted *= np.linalg.norm(rigid, axis=-1, keepdims=True) / np.maximum(1e-8, norm)
    return shifted


def colour_diagnostic(model, encodings):
    field, layer, gain = "colour", 25, 1.5  # frozen from the previous dev split
    choices = CANDIDATES[field]
    missing = prompt(field)
    baseline, blank = model.run([missing], capture=True)
    donor_texts = [prompt(field, item) for item in ITEMS]
    donor_logits, donor_states = [], []
    for start in range(0, len(ITEMS), 6):
        logits, states = model.run(donor_texts[start:start + 6], capture=True)
        donor_logits.extend(logits)
        donor_states.extend(states[layer])
    y = np.stack(donor_states) - blank[layer]

    def score(d, rows, scale=gain):
        logits, _ = model.run([missing] * len(rows), layer=layer, delta=scale * d)
        return metric(model, logits, choices, expected(field, rows))

    conditions, selection = {}, []
    for name, x in encodings.items():
        # A rigid map and ridge share the same subspaces; ridge can stretch the axes.
        rot = Rotation.fit(x[FIT], y[FIT], width=9)
        for method in ("rigid", "ridge"):
            penalties = (0.0001, 0.01, 0.1) if method == "ridge" else (None,)
            fits = []
            for p in penalties:
                beta = None if p is None else ridge_matrix(rot, x[FIT], y[FIT], p)
                dev = score(predict(rot, x[DEV], beta, match_norm=True), DEV)
                fits.append((p, beta, dev))
            penalty, beta, dev = max(fits, key=lambda fit: free_score(fit[2]))
            key = f"{name}_{method}"
            selection.append((name, method, penalty, dev))
            conditions[key] = {"rank": rot.matrix.shape[0], "ridge_penalty": penalty,
                               "dev": dev, "test": score(predict(rot, x[TEST], beta, match_norm=True), TEST),
                               "swapped": score(predict(rot, x[SWAPPED], beta, match_norm=True), SWAPPED)}
            if method == "rigid":
                conditions[key]["scrambled"] = score(rot.scrambled(x[TEST]), TEST)
    winner = max(selection, key=lambda fit: (*free_score(fit[3]), fit[1] == "rigid"))
    return {"split": SPLIT, "layer": layer, "gain": gain, "conditions": conditions,
            "controls": {"no_memory": metric(model, baseline, choices, ["unknown"]),
                         "text_oracle": metric(model, np.stack(donor_logits)[TEST], choices, expected(field, TEST)),
                         "full_donor": score(y[TEST], TEST, scale=1.)},
            "joint_encoding_selected_on_dev": winner[0], "joint_method_selected_on_dev": winner[1],
            "joint_ridge_penalty": winner[2]}


EXAMPLES = ("Record: purple hexagon\nProperty: shape\nValue: hexagon\n\n"
            "Record: orange oval\nProperty: colour\nValue: orange\n\n"
            "Record: unknown unknown\nProperty: shape\nValue: unknown\n\n"
            "Record: unknown unknown\nProperty: colour\nValue: unknown\n\nRecord:")
BLANK = EXAMPLES + " unknown unknown"


def joined(prefix, field, alternate=False):
    question = {"colour": "color", "shape": "geometric shape"}[field] if alternate else field
    return f"{prefix}\nProperty: {question}\nValue:"


def pair(model, logits, rows, fields=tuple(CANDIDATES)):
    scores = {field: metric(model, logits[field], CANDIDATES[field], expected(field, rows)) for field in fields}
    scores["both_exact"] = sum(all(m["first_token"][i] == m["expected"][i] for m in scores.values())
                              for i in range(len(rows)))
    return scores


def joint_probe(model, x, encoding, method, penalty, adapter_out):
    fields = tuple(CANDIDATES)
    prefixes = [EXAMPLES + " " + " ".join(item) for item in ITEMS]
    prefix_begin = model.encode(EXAMPLES)
    start, stop = len(prefix_begin), len(model.encode(BLANK))
    width = stop - start
    for prefix in [BLANK, *prefixes]:
        p = model.encode(prefix)
        if p[:start] != prefix_begin or len(p) != stop:
            raise RuntimeError("Every record must occupy the same token positions")
        for field in fields:
            for alternate in (False, True):
                if model.encode(joined(prefix, field, alternate))[:stop] != p:
                    raise RuntimeError("Tokenizer changed the prefix after adding a question")
    print(f"Joint: verified both questions share the exact prefix; record slots [{start}:{stop})", flush=True)

    # These forward passes end BEFORE any question. Neither fit target can depend on it.
    _, blank = model.run([BLANK], capture=True, read_at=[list(range(start, stop))])
    layers = {i: [] for i in EARLY}
    for lo in range(0, len(prefixes), 6):
        batch = prefixes[lo:lo + 6]
        _, states = model.run(batch, capture=True, read_at=[list(range(start, stop))] * len(batch))
        for i in EARLY:
            layers[i].extend(states[i])
    deltas = {i: (np.stack(v) - blank[i]).reshape(len(ITEMS), -1) for i, v in layers.items()}

    def intervene(layer, d, rows, alt=False):
        # Compute one tensor ONCE and give these same bytes to each question.
        patch = d.reshape(len(rows), width, -1)
        logits = {field: model.run([joined(BLANK, field, alt)] * len(patch), layer=layer,
                                   delta=patch, write_at=(start, stop))[0] for field in fields}
        return pair(model, logits, rows)

    def dev_key(m):
        return (m["both_exact"], min(m[field]["first_token_exact"] for field in fields),
                sum(m[field]["first_token_exact"] for field in fields),
                sum(m[field]["mean_logit_margin"] for field in fields))

    # Locate a site that a real Qwen record can causally influence before testing the map.
    donor_dev = {layer: intervene(layer, deltas[layer][DEV], DEV) for layer in EARLY}
    sites = sorted(EARLY, key=lambda i: dev_key(donor_dev[i]), reverse=True)[:2]
    grid, fits = [], {}
    for layer in sites:
        y = deltas[layer]
        rot = Rotation.fit(x[FIT], y[FIT], width=9)
        beta = (ridge_matrix(rot, x[FIT], y[FIT], penalty) if method == "ridge" else None)
        fits[layer] = rot, beta
        d = predict(rot, x[DEV], beta, match_norm=True)
        for gain in (1., 1.5, 2.):
            dev = intervene(layer, gain * d, DEV)
            grid.append((layer, gain, dev))
    layer, gain, chosen_dev = max(grid, key=lambda row: (*dev_key(row[2]), -row[1]))
    rot, beta = fits[layer]

    patch = gain * predict(rot, x[TEST], beta, match_norm=True)
    control_text = BLANK + "\nArithmetic:\nTwo plus one = three\nThree plus two = five\nTwo plus two ="
    answers = lambda logits: [model.tokenizer.decode([int(v.argmax())]).strip() for v in logits]
    conditions = {
        "recall": intervene(layer, patch, TEST),
        "swap": intervene(layer, gain * predict(rot, x[SWAPPED], beta, match_norm=True), SWAPPED),
        "scrambled": intervene(layer, gain * rot.scrambled(x[TEST]), TEST),
        "mean_only": intervene(layer, gain * np.repeat(rot.y_mean[None], len(TEST), axis=0), TEST),
        "paraphrase": intervene(layer, patch, TEST, alt=True),
        "full_donor": intervene(layer, deltas[layer][TEST], TEST),
        "text_oracle": pair(model, {field: model.run([joined(prefixes[i], field) for i in TEST])[0]
                                  for field in fields}, TEST),
        "no_memory": {field: metric(model, model.run([joined(BLANK, field)])[0], CANDIDATES[field], ["unknown"])
                      for field in fields},
        "unrelated": {"before": answers(model.run([control_text])[0]),
                      "after": answers(model.run([control_text] * len(TEST), layer=layer,
                                                 delta=patch.reshape(len(TEST), width, -1),
                                                 write_at=(start, stop))[0])},
    }
    if adapter_out:
        with adapter_out.open("xb") as f:
            np.savez_compressed(f, record_prefix=EXAMPLES, blank_prefix=BLANK, colour_encoding=encoding,
                                layer=layer, gain=gain, window=(start, stop),
                                x_mean=rot.x_mean, y_mean=rot.y_mean, x_basis=rot.x_basis,
                                y_basis=rot.y_basis, rotation=rot.matrix, scale=rot.scale,
                                beta=np.empty((0, 0)) if beta is None else beta)
    return {"split": SPLIT, "encoding": encoding, "method": method, "rank": rot.matrix.shape[0],
            "record_token_window": [start, stop], "layer": layer, "gain": gain, "dev": chosen_dev,
            "dev_site_oracle": donor_dev, "dev_grid": grid, "conditions": conditions,
            "adapter": str(adapter_out) if adapter_out else None}


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--colour-out", type=Path, default=Path("colour-diagnostic.json"))
    parser.add_argument("--reuse-colour", type=Path, help="Reuse the sealed first-stage receipt if resuming")
    parser.add_argument("--joint-out", type=Path, default=Path("joint-before-question.json"))
    parser.add_argument("--adapter-out", type=Path, default=Path("joint-adapter.npz"))
    args = parser.parse_args()
    if any(p.exists() for p in [args.joint_out, args.adapter_out] + ([] if args.reuse_colour else [args.colour_out])):
        parser.error("Refusing to overwrite an existing receipt or adapter")
    begin = time.perf_counter()
    encodings = {name: recall_examples(CADENCE, name) for name in ENCODINGS}
    print(f"Cadence: both encodings recovered all {len(ITEMS)} records", flush=True)
    before_load = time.perf_counter()
    model = Qwen(WEIGHTS, indices=(*EARLY, 25))
    load = time.perf_counter() - before_load
    print(f"Qwen loaded from SSD in {load:.1f}s", flush=True)
    metrics = {"weights": str(WEIGHTS), "qwen_load_seconds": round(load, 2)}
    if args.reuse_colour:
        colour = json.loads(args.reuse_colour.read_text())
    else:
        colour = colour_diagnostic(model, encodings)
        colour["run"] = {**metrics, "elapsed_seconds": round(time.perf_counter() - begin, 2)}
        save(args.colour_out, colour)
    print("Colour held out (free first word):", {k: v["test"]["first_token_exact"]
                                                for k, v in colour["conditions"].items()}, flush=True)
    enc, method = colour["joint_encoding_selected_on_dev"], colour["joint_method_selected_on_dev"]
    joint = joint_probe(model, encodings[enc], enc, method, colour["joint_ridge_penalty"], args.adapter_out)
    joint["run"] = {**metrics, "elapsed_seconds": round(time.perf_counter() - begin, 2)}
    save(args.joint_out, joint)
    print("Joint held out (both free first words):", {k: v["both_exact"] for k, v in joint["conditions"].items()
                                                   if "both_exact" in v}, flush=True)


if __name__ == "__main__":
    main()
