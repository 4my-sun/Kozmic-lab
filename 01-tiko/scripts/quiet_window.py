"""A finite quiet world, then one Qwen prefix with two independently chosen questions."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

from rotation_probe import CADENCE, CANDIDATES, ITEMS, Qwen, Rotation, WEIGHTS, np, visual_rows, visual_sense
from shared_memory_probe import joined, pair, predict, save


@dataclass
class Window:
    item: tuple[str, str] | None
    tick: int = 0

    def view(self):
        return self.item if 1 <= self.tick <= 3 else None


def live_without_messages(items, encoding, seconds):
    sys.path.insert(0, str(CADENCE / "src"))
    from cadence import Brain

    cue = np.eye(8)[[0]]
    things = visual_sense(encoding)
    scenarios = [Window(item) for item in (*items, None)]
    brains = [Brain.compose(senses={"eyes": things.widths, "cue": cue.shape[-1]},
                            code=128, bound=16, actions=2, modules=(32,), backend="cpu", seed=12)
              for _ in scenarios]
    events = []
    started = time.monotonic()

    def read(brain):
        back = brain.complete({"cue": cue})["eyes"]
        return np.concatenate([back[k][0] for k in things.widths])

    with TemporaryDirectory(prefix="continuous-window-") as tmp:
        state = Path(tmp)
        for tick in range(7):
            time.sleep(max(0., started + tick * seconds - time.monotonic()))
            views = [scene.view() for scene in scenarios]
            events.append({"tick": tick, "elapsed_seconds": round(time.monotonic() - started, 3),
                           "visible": views})
            for scene, view, brain in zip(scenarios, views, brains):
                observation = {} if view is None else {"eyes": visual_rows(things, encoding, view), "cue": cue}
                brain.act(observation, greedy=True)
                scene.tick += 1
            if tick == 3:
                before = np.stack([read(brain) for brain in brains])
                path = state / "world.json"
                path.write_text(json.dumps([asdict(scene) for scene in scenarios]))
                for i, brain in enumerate(brains):
                    brain.save(state / f"life-{i}.npz")
                scenarios = [Window(None if s["item"] is None else tuple(s["item"]), s["tick"])
                             for s in json.loads(path.read_text())]
                brains = [Brain.load(state / f"life-{i}.npz", backend="cpu") for i in range(len(brains))]
                if not np.array_equal(before, np.stack([read(brain) for brain in brains])):
                    raise RuntimeError("Reload changed the recalled memory")

    if any(scene.view() is not None for scene in scenarios):
        raise RuntimeError("Present views are not identical and blank")
    x = np.stack([read(brain) for brain in brains])
    exact = 0
    for i, item in enumerate(items):
        visual = visual_rows(things, encoding, item)
        exact += int(np.allclose(x[i], np.concatenate([visual[k][0] for k in things.widths])))
    if exact != len(items) or x[-1].any():
        raise RuntimeError("Quiet-world recall or empty control did not work")
    return x, {"events": events, "quiet_control_empty": True, "recalled": exact,
               "world_and_brains_reloaded_at_tick": 3, "final_views_all_blank": True,
               "chat_messages": 0, "reward_signals": 0}


def read_adapter(path):
    with np.load(path, allow_pickle=False) as a:
        rotation = Rotation(a["x_mean"], a["y_mean"], a["x_basis"], a["y_basis"], a["rotation"], float(a["scale"]))
        beta = a["beta"] if a["beta"].size else None
        return (rotation, beta, str(a["colour_encoding"]), int(a["layer"]), float(a["gain"]),
                tuple(map(int, a["window"])), str(a["blank_prefix"]))


def prefill(model, prefix, batch, layer, window, delta=None):
    from mlx_lm.models.cache import make_prompt_cache

    mx = model.mx
    ids = model.encode(prefix)
    cache = make_prompt_cache(model.model)
    hook = model.hooks[layer]
    try:
        if delta is not None:
            hook.window = window
            hook.delta = mx.array(delta.reshape(batch, window[1] - window[0], -1).astype(np.float32))
        logits = model.model(mx.array([ids] * batch), cache=cache)
        mx.eval(logits, [c.state for c in cache])
    finally:
        hook.window = hook.delta = None
    return cache


def continue_with(model, prefix, full, snapshot, batch):
    from mlx.utils import tree_map

    mx = model.mx
    before, full_ids = model.encode(prefix), model.encode(full)
    if full_ids[:len(before)] != before or len(full_ids) <= len(before):
        raise RuntimeError("The question changed the cached prefix")
    # One unchanged, already filled snapshot; neither branch can rewrite the other.
    cache = [type(c).from_state(tree_map(lambda v: None if v is None else v + mx.zeros_like(v), c.state),
                                c.meta_state) for c in snapshot]
    scores = model.model(mx.array([full_ids[len(before):]] * batch), cache=cache)[:, -1].astype(mx.float32)
    mx.eval(scores)
    return np.array(scores)


def run_world(args):
    items = [tuple(item) for item in json.loads(args.design.read_text())["split"]["test"]]
    indices = [ITEMS.index(item) for item in items]
    rotation, beta, encoding, layer, gain, window, prefix = read_adapter(args.adapter)
    x, world = live_without_messages(items, encoding, args.tick_seconds)
    print(f"Window: {world['recalled']} episodes recalled after blank intervals and reload; no-event life empty", flush=True)
    model = Qwen(WEIGHTS, indices=(layer,))
    cases, batch = {}, len(items)
    for method, coef in [("rigid", None)] + ([('ridge', beta)] if beta is not None else []):
        d = gain * predict(rotation, x[:-1], coef, match_norm=True)
        snapshot = prefill(model, prefix, batch, layer, window, d)
        answers = {field: continue_with(model, prefix, joined(prefix, field), snapshot, batch)
                   for field in CANDIDATES}
        cases[method] = pair(model, answers, indices)
        print(f"Window + {method}: both answers {cases[method]['both_exact']}/{batch}", flush=True)

    if x[-1].any():
        raise RuntimeError("No-event life must bypass injection")
    empty = prefill(model, prefix, 1, layer, window)
    unknown = {field: model.tokenizer.decode([int(continue_with(model, prefix, joined(prefix, field),
                                                                empty, 1)[0].argmax())]).strip()
               for field in CANDIDATES}
    return {"world": world, "cases": cases, "no_event": unknown, "per_case_prefix_prefills": 1,
            "questions_per_prefix": 2, "items": items, "weights": str(WEIGHTS),
            "model_layer": layer, "model_gain": gain}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=Path("joint-adapter.npz"))
    parser.add_argument("--design", type=Path, default=Path("joint-before-question.json"))
    parser.add_argument("--out", type=Path, default=Path("quiet-window-result.json"))
    parser.add_argument("--tick-seconds", type=float, default=1.)
    args = parser.parse_args()
    if args.out.exists() or not 0.01 <= args.tick_seconds <= 10.:
        parser.error("Use a fresh output file and tick interval between 0.01s and 10s")
    save(args.out, run_world(args))


if __name__ == "__main__":
    main()
