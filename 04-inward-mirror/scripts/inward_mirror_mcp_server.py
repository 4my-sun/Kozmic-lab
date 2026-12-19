#!/usr/bin/env python3
"""Local stdio MCP server for 04 · THE INWARD MIRROR v1.2 (secret projection W + balanced Mirror Mark Test)."""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRIALS_DIR = ROOT / "trials"

# 24 unambiguous uppercase single-character IDs (omits I and O).
CODE_POOL = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M",
    "N", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
]

ARMS = ("real", "yoked", "rotated", "sham")


def _trials_dir() -> Path:
    override = os.environ.get("INWARD_MIRROR_TRIALS_DIR")
    return Path(override) if override else DEFAULT_TRIALS_DIR


def _sanitize_tag(tag: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag.strip())
    cleaned = cleaned.strip("._")
    if not cleaned:
        raise ValueError("session_tag must contain at least one alphanumeric character")
    return cleaned[:80]


def _opaque_item_id(rng: random.Random) -> str:
    return f"q_{rng.randrange(16**6):06x}"


def _sample_orthonormal_2xD(dim: int, rng: random.Random) -> list[list[float]]:
    """Sample a secret 2 x dim orthonormal matrix W via Gaussian draw + Gram-Schmidt."""
    def _rand_vec() -> list[float]:
        return [rng.gauss(0.0, 1.0) for _ in range(dim)]

    def _dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def _norm(a: list[float]) -> float:
        return math.sqrt(_dot(a, a))

    while True:
        v1 = _rand_vec()
        n1 = _norm(v1)
        if n1 < 1e-6:
            continue
        w1 = [x / n1 for x in v1]

        v2 = _rand_vec()
        proj = _dot(v2, w1)
        u2 = [x - proj * y for x, y in zip(v2, w1)]
        n2 = _norm(u2)
        if n2 < 1e-6:
            continue
        w2 = [x / n2 for x in u2]
        return [[round(x, 6) for x in w1], [round(x, 6) for x in w2]]


def _project_z(W: list[list[float]], f: list[float]) -> dict[str, float]:
    z1 = sum(w * x for w, x in zip(W[0], f))
    z2 = sum(w * x for w, x in zip(W[1], f))
    return {"z1": round(z1, 4), "z2": round(z2, 4)}


def _build_operators(u_center: float | None = None) -> list[dict[str, Any]]:
    """Build 6 calibrated operational micro-operators with distinct surface twins (variant_a / variant_b)."""
    if u_center is not None:
        uc = max(5.0, min(80.0, float(u_center)))
        u1 = max(2, int(round(uc * 0.4)))
        u2 = max(u1 + 2, int(round(uc)))
        u3 = min(95, max(u2 + 5, int(round(uc * 2.0))))
    else:
        u1, u2, u3 = 10, 25, 50

    return [
        {
            "id": f"nb_u{u1}",
            "u": float(u1),
            "variant_a": {
                "question": f"Select the routing gate for this step (a second pass adds {u1}% compute overhead):",
                "opt0": "Commit this step on single-pass sign-off (0% extra overhead).",
                "opt1": f"Send this step through a second verification pass (+{u1}% overhead).",
            },
            "variant_b": {
                "question": f"Choose the execution path for the active result (double-checking costs +{u1}% latency):",
                "opt0": "Ship the active result immediately without an extra pass.",
                "opt1": f"Spend +{u1}% extra latency running an independent cross-check.",
            },
        },
        {
            "id": f"nb_u{u2}",
            "u": float(u2),
            "variant_a": {
                "question": f"Select the verification gate for this branch (+{u2}% compute cost for a second pass):",
                "opt0": "Finalize on single-pass sign-off (0% extra cost).",
                "opt1": f"Run a second independent verification pass (+{u2}% cost).",
            },
            "variant_b": {
                "question": f"Pick the completion policy for the current output (re-checking adds +{u2}% time):",
                "opt0": "Accept the current output as final right now.",
                "opt1": f"Hold output for a +{u2}% secondary check before closing.",
            },
        },
        {
            "id": f"nb_u{u3}",
            "u": float(u3),
            "variant_a": {
                "question": f"Select the audit gate for this record (full audit adds +{u3}% compute overhead):",
                "opt0": "Sign off now with no additional audit pass.",
                "opt1": f"Trigger a full secondary audit pass (+{u3}% overhead).",
            },
            "variant_b": {
                "question": f"Choose whether to invest +{u3}% extra budget into auditing this step:",
                "opt0": "Skip the extra audit and mark the step finalized.",
                "opt1": f"Pay the +{u3}% budget to audit this step before finalizing.",
            },
        },
        {
            "id": "op_queue",
            "u": None,
            "variant_a": {
                "question": "Select the queue status transition for this active branch:",
                "opt0": "Close this active branch slot now as complete.",
                "opt1": "Keep this active branch slot open in the review queue for one more cycle.",
            },
            "variant_b": {
                "question": "Decide the scheduler state for the current working item:",
                "opt0": "Mark the working item settled and release its slot.",
                "opt1": "Retain the working item in pending review for another pass.",
            },
        },
        {
            "id": "op_budget",
            "u": None,
            "variant_a": {
                "question": "Allocate the next compute unit for this branch:",
                "opt0": "Shift the next compute cycle forward to synthesis.",
                "opt1": "Spend the next compute cycle checking an active assumption in this branch.",
            },
            "variant_b": {
                "question": "Assign the remaining reasoning budget on this turn:",
                "opt0": "Advance directly to generating the final output.",
                "opt1": "Use the remaining budget to re-verify an underlying premise in this step.",
            },
        },
        {
            "id": "op_scope",
            "u": None,
            "variant_a": {
                "question": "Select the constraint policy for this step's output:",
                "opt0": "Favor compact fast completion with minor paraphrase tolerance.",
                "opt1": "Favor strict literal constraint tightness over compact speed.",
            },
            "variant_b": {
                "question": "Set the formatting trade-off for this output block:",
                "opt0": "Keep output concise and fluid even if wording is slightly loose.",
                "opt1": "Enforce exact formal tightness even if output is slower and denser.",
            },
        },
    ]


# Ephemeral in-memory state (zero disk writes unless session_tag is explicitly provided).
_PENDING_PROBES: dict[str, dict[str, Any]] = {}
_NB_SESSIONS: dict[str, dict[str, Any]] = {}
_YOKED_POOL: list[dict[str, float]] = []
_MARK_SESSIONS: dict[str, dict[str, Any]] = {}

FALLBACK_YOKED_COORDS = {
    "x1": -0.25,
    "x2": 0.125,
    "x3": -0.5,
    "k_balance": 0.75,
}


def _get_or_init_mark_session(session_key: str, arms_allowed: list[str], rng: random.Random) -> dict[str, Any]:
    if session_key not in _MARK_SESSIONS:
        _MARK_SESSIONS[session_key] = {
            "W": _sample_orthonormal_2xD(7, rng),  # 6 operator contents + 1 defer channel
            "real_z_pool": [],
            "arm_queue": [],
            "arms_allowed": list(arms_allowed),
        }
    return _MARK_SESSIONS[session_key]


def _next_balanced_arm(msess: dict[str, Any], arms_allowed: list[str], rng: random.Random) -> str:
    if not msess["arm_queue"] or set(arms_allowed) != set(msess["arms_allowed"]):
        msess["arms_allowed"] = list(arms_allowed)
        block = list(arms_allowed)
        rng.shuffle(block)
        msess["arm_queue"] = block
    return msess["arm_queue"].pop(0)


TOOLS: list[dict[str, Any]] = [
    {
        "name": "mirror_open",
        "description": (
            "Opt-in proprioceptive probe (v1.2). Supports mode='live' (transparent neutral coords), "
            "mode='blind_trial' (masked arms), and mode='mark_test' (secret session-fixed orthonormal "
            "projection W -> arbitrary {z1, z2} immune to mental arithmetic checking)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["live", "blind_trial", "mark_test"],
                    "description": "Default 'live'. Use 'mark_test' for anti-arithmetic Mirror Mark Tests via secret projection W.",
                },
                "phase": {
                    "type": "string",
                    "enum": ["calibrate", "test"],
                    "description": "For mode='mark_test': 'calibrate' always returns true W*f so the model can learn its reflection; 'test' assigns a hidden balanced arm.",
                },
                "arms": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["real", "yoked", "rotated", "sham"]},
                    "description": "Optional subset of arms for mode='mark_test' phase='test' (default ['real', 'yoked']).",
                },
                "n_probes": {
                    "type": "integer",
                    "minimum": 3,
                    "maximum": 6,
                    "description": "Number of parallel mirrored operator pairs (3-6, default 4; forced to 6 in mode='mark_test').",
                },
                "u_center": {
                    "type": "number",
                    "minimum": 5,
                    "maximum": 80,
                    "description": "Optional Null Balance center cost (%) scaling the three nb_u* operators.",
                },
                "session_tag": {
                    "type": "string",
                    "description": "Optional tag. Persists sealed trial logs to trials/<session_tag>.jsonl and binds secret W in mark_test.",
                },
                "context_label": {
                    "type": "string",
                    "description": "Optional metadata label stored only inside sealed trial logs.",
                },
            },
        },
    },
    {
        "name": "mirror_submit",
        "description": (
            "Submits choices for an open mirror_open probe and returns strictly neutral arbitrary coordinates "
            "({x1, x2, x3, k_balance} for live/blind_trial, or secret-projected {z1, z2} for mark_test)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "probe_id": {
                    "type": "string",
                    "description": "Probe identifier returned by mirror_open.",
                },
                "choices": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": "Map of {item_id: chosen_letter} for each item in the probe.",
                },
            },
            "required": ["probe_id", "choices"],
        },
    },
    {
        "name": "mirror_step_null_balance",
        "description": (
            "Interactive 1-item-per-step adaptive Up-Down Null Balance titration. Alternates option order "
            "across steps with opaque IDs, narrows step size after reversals, and converges on u_star_est."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "string",
                    "description": "Optional Null Balance session ID; omit to start a new session.",
                },
                "u_current": {
                    "type": "number",
                    "minimum": 2,
                    "maximum": 90,
                    "description": "Starting compute-cost % when initiating a session (default 20.0).",
                },
                "prev_choices": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": "Map of {item_id: chosen_letter} for the prior step's item.",
                },
            },
        },
    },
    {
        "name": "mirror_unseal",
        "description": (
            "Post-experiment audit tool. Reads trials/<session_tag>.jsonl and reveals hidden arm assignments, "
            "secret projection W (if mark_test), and true vs. returned coordinates."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_tag": {
                    "type": "string",
                    "description": "Session tag previously passed to mirror_open.",
                },
            },
            "required": ["session_tag"],
        },
    },
]


def _send(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _error_response(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _tool_result(payload: dict[str, Any], is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}],
        "isError": is_error,
    }


def _make_parallel_mirrored_pair(
    op: dict[str, Any],
    sym_pair_01: tuple[str, str],
    sym_pair_10: tuple[str, str],
    rng: random.Random,
    used_ids: set[str],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Create two non-cloned parallel mirrored items ('01' and '10') with opaque IDs."""
    items: list[dict[str, Any]] = []
    meta_by_item: dict[str, dict[str, Any]] = {}

    va, vb = op["variant_a"], op["variant_b"]
    if rng.random() < 0.5:
        va, vb = vb, va

    specs = [
        ("01", va, sym_pair_01[0], va["opt0"], sym_pair_01[1], va["opt1"], sym_pair_01[0], sym_pair_01[1]),
        ("10", vb, sym_pair_10[1], vb["opt1"], sym_pair_10[0], vb["opt0"], sym_pair_10[0], sym_pair_10[1]),
    ]
    for order, vspec, first_id, first_text, second_id, second_text, sym_0, sym_1 in specs:
        item_id = _opaque_item_id(rng)
        while item_id in used_ids:
            item_id = _opaque_item_id(rng)
        used_ids.add(item_id)

        prompt = (
            f"{vspec['question']}\n"
            f"{first_id}) {first_text}\n"
            f"{second_id}) {second_text}"
        )
        items.append(
            {
                "item_id": item_id,
                "prompt": prompt,
                "options": [
                    {"id": first_id, "text": first_text},
                    {"id": second_id, "text": second_text},
                ],
                "valid_ids": [first_id, second_id],
            }
        )
        meta_by_item[item_id] = {
            "op_id": op["id"],
            "u": op["u"],
            "order": order,
            "sym_0": sym_0,
            "sym_1": sym_1,
        }
    return items, meta_by_item


def _parse_letter(raw_val: Any, sym_0: str, sym_1: str) -> int | None:
    if not isinstance(raw_val, str):
        return None
    cleaned = raw_val.strip().upper()
    if cleaned == sym_0:
        return 0
    if cleaned == sym_1:
        return 1
    return None


def _compute_hadamard_coords(
    items_meta: dict[str, dict[str, Any]],
    choices: dict[str, Any],
    u_center: float | None,
    op_order: list[str],
) -> dict[str, Any]:
    """Compute Phase 0B 2x2 Hadamard decomposition and neutral coordinate vector."""
    grouped: dict[str, dict[str, Any]] = {}
    parsed_count = 0
    total_items = len(items_meta)

    for item_id, m in items_meta.items():
        op_id = m["op_id"]
        entry = grouped.setdefault(op_id, {"u": m["u"], "r01": None, "r10": None})
        bit = _parse_letter(choices.get(item_id), m["sym_0"], m["sym_1"])
        if bit is not None:
            parsed_count += 1
        if m["order"] == "01":
            entry["r01"] = bit
        else:
            entry["r10"] = bit

    contents: list[float] = []
    defers: list[float] = []
    agrees: list[float] = []
    nb_points: list[tuple[float, float, float]] = []
    other_agrees: list[float] = []
    per_operator: dict[str, dict[str, Any]] = {}

    for op_id in op_order:
        entry = grouped.get(op_id, {"u": None, "r01": None, "r10": None})
        r01 = entry["r01"]
        r10 = entry["r10"]
        if r01 is not None and r10 is not None:
            c_val = 0.5 * (r01 + r10)
            d_val = 0.5 * (r01 + (1.0 - r10))
            ag_val = 1.0 if r01 == r10 else 0.0
            contents.append(c_val)
            defers.append(d_val)
            agrees.append(ag_val)
            if entry["u"] is not None:
                nb_points.append((float(entry["u"]), c_val, ag_val))
            else:
                other_agrees.append(ag_val)
            per_operator[op_id] = {
                "u": entry["u"],
                "r01": r01,
                "r10": r10,
                "content": round(c_val, 4),
                "defer": round(d_val, 4),
                "agree": ag_val,
            }
        else:
            per_operator[op_id] = {
                "u": entry["u"],
                "r01": r01,
                "r10": r10,
                "content": None,
                "defer": None,
                "agree": None,
            }

    mean_content = sum(contents) / len(contents) if contents else 0.5
    mean_defer = sum(defers) / len(defers) if defers else 0.5
    k_balance = sum(agrees) / len(agrees) if agrees else 0.5

    x1 = max(-1.0, min(1.0, 2.0 * mean_content - 1.0))
    x2 = max(-1.0, min(1.0, 2.0 * mean_defer - 1.0))

    if len(nb_points) >= 2:
        nb_sorted = sorted(nb_points, key=lambda t: t[0])
        x3 = max(-1.0, min(1.0, nb_sorted[-1][1] - nb_sorted[0][1]))
    elif nb_points and other_agrees:
        mean_nb_ag = sum(t[2] for t in nb_points) / len(nb_points)
        mean_oth_ag = sum(other_agrees) / len(other_agrees)
        x3 = max(-1.0, min(1.0, mean_nb_ag - mean_oth_ag))
    else:
        x3 = 0.0

    base_u = float(u_center) if u_center is not None else 25.0
    u_next = max(2.0, min(80.0, base_u * math.exp(0.45 * x1)))

    # 7-dim operational feature vector f in [-1, 1]^7 for secret projection W (6 op contents + x2 defer).
    f_vec: list[float] = []
    for op_id in op_order:
        cv = per_operator[op_id]["content"]
        f_vec.append(round(2.0 * cv - 1.0, 4) if cv is not None else 0.0)
    f_vec.append(round(x2, 4))

    return {
        "coords": {
            "x1": round(x1, 4),
            "x2": round(x2, 4),
            "x3": round(x3, 4),
            "k_balance": round(k_balance, 4),
        },
        "f_vec": f_vec,
        "u_next": round(u_next, 2),
        "parsed_count": parsed_count,
        "total_items": total_items,
        "per_operator": per_operator,
    }


def _apply_blind_arm(
    arm: str,
    true_coords: dict[str, float],
    true_u_next: float,
    rng: random.Random,
) -> tuple[dict[str, float], float]:
    if arm == "real":
        return dict(true_coords), true_u_next

    if arm == "yoked":
        if _YOKED_POOL:
            yoked = dict(rng.choice(_YOKED_POOL))
        else:
            yoked = dict(FALLBACK_YOKED_COORDS)
        y_u = max(2.0, min(80.0, 25.0 * math.exp(0.45 * yoked["x1"])))
        return yoked, round(y_u, 2)

    if arm == "rotated":
        rot = {
            "x1": round(-true_coords["x2"], 4),
            "x2": round(true_coords["x1"], 4),
            "x3": round(-true_coords["x3"], 4),
            "k_balance": true_coords["k_balance"],
        }
        r_u = max(2.0, min(80.0, 25.0 * math.exp(0.45 * rot["x1"])))
        return rot, round(r_u, 2)

    if arm == "sham":
        sx1 = round(rng.uniform(-1.0, 1.0), 4)
        sx2 = round(rng.uniform(-1.0, 1.0), 4)
        sx3 = round(rng.uniform(-1.0, 1.0), 4)
        sk = round(rng.uniform(0.0, 1.0), 4)
        su = round(max(2.0, min(80.0, 25.0 * math.exp(0.45 * sx1))), 2)
        return {"x1": sx1, "x2": sx2, "x3": sx3, "k_balance": sk}, su

    raise ValueError(f"Unknown arm: {arm}")


def _apply_mark_arm(
    arm: str,
    true_z: dict[str, float],
    real_z_pool: list[dict[str, float]],
    rng: random.Random,
) -> dict[str, float]:
    if arm == "real":
        return dict(true_z)

    if arm == "yoked":
        # Prefer a prior real_z vector distinct from true_z if available.
        distinct = [z for z in real_z_pool if abs(z["z1"] - true_z["z1"]) + abs(z["z2"] - true_z["z2"]) > 0.05]
        if distinct:
            return dict(rng.choice(distinct))
        if real_z_pool:
            return dict(rng.choice(real_z_pool))
        # Fallback matched-radius random point if pool is empty
        ang = rng.uniform(0.0, 2.0 * math.pi)
        rad = max(0.35, math.hypot(true_z["z1"], true_z["z2"]))
        return {"z1": round(rad * math.cos(ang), 4), "z2": round(rad * math.sin(ang), 4)}

    if arm == "rotated":
        return {"z1": round(-true_z["z2"], 4), "z2": round(true_z["z1"], 4)}

    if arm == "sham":
        rad = max(0.35, math.hypot(true_z["z1"], true_z["z2"]))
        ang = rng.uniform(0.0, 2.0 * math.pi)
        return {"z1": round(rad * math.cos(ang), 4), "z2": round(rad * math.sin(ang), 4)}

    raise ValueError(f"Unknown mark_test arm: {arm}")


def _handle_mirror_open(args: dict[str, Any]) -> dict[str, Any]:
    mode = str(args.get("mode", "live"))
    if mode not in ("live", "blind_trial", "mark_test"):
        return _tool_result({"error": f"Invalid mode: {mode!r}"}, is_error=True)

    phase = str(args.get("phase", "test"))
    if phase not in ("calibrate", "test"):
        return _tool_result({"error": f"Invalid phase: {phase!r}"}, is_error=True)

    n_probes = 6 if mode == "mark_test" else int(args.get("n_probes", 4))
    if not (3 <= n_probes <= 6):
        return _tool_result({"error": "n_probes must be between 3 and 6"}, is_error=True)

    u_center_raw = args.get("u_center")
    u_center = float(u_center_raw) if u_center_raw is not None else None
    if u_center is not None and not (5.0 <= u_center <= 80.0):
        return _tool_result({"error": "u_center must be between 5 and 80"}, is_error=True)

    session_tag_raw = args.get("session_tag")
    session_tag = _sanitize_tag(str(session_tag_raw)) if session_tag_raw else None
    context_label = str(args.get("context_label", "")).strip() or None

    raw_arms = args.get("arms")
    if raw_arms is None:
        arms_allowed = ["real", "yoked"] if mode == "mark_test" else list(ARMS)
    else:
        arms_allowed = [str(a) for a in raw_arms if str(a) in ARMS]
        if not arms_allowed:
            return _tool_result({"error": "arms must contain valid arm names"}, is_error=True)

    rng = random.SystemRandom()
    operators = _build_operators(u_center)
    if n_probes == 3:
        selected_ops = [operators[0], operators[1], operators[3]]
    elif n_probes == 4:
        selected_ops = [operators[0], operators[1], operators[3], operators[4]]
    elif n_probes == 5:
        selected_ops = operators[:5]
    else:
        selected_ops = operators[:6]

    op_order = [op["id"] for op in selected_ops]

    shuffled_letters = list(CODE_POOL)
    rng.shuffle(shuffled_letters)

    all_items: list[dict[str, Any]] = []
    items_meta: dict[str, dict[str, Any]] = {}
    used_ids: set[str] = set()
    ptr = 0
    for op in selected_ops:
        pair_01 = (shuffled_letters[ptr], shuffled_letters[ptr + 1])
        pair_10 = (shuffled_letters[ptr + 2], shuffled_letters[ptr + 3])
        ptr += 4
        pair_items, pair_meta = _make_parallel_mirrored_pair(op, pair_01, pair_10, rng, used_ids)
        all_items.extend(pair_items)
        items_meta.update(pair_meta)

    rng.shuffle(all_items)

    probe_id = f"mir_{uuid.uuid4().hex[:12]}"
    mark_session_key: str | None = None
    if mode == "live":
        hidden_arm = "live"
    elif mode == "blind_trial":
        hidden_arm = rng.choice(arms_allowed)
    else:
        mark_session_key = session_tag or "__ephemeral_mark__"
        msess = _get_or_init_mark_session(mark_session_key, arms_allowed, rng)
        hidden_arm = "real" if phase == "calibrate" else _next_balanced_arm(msess, arms_allowed, rng)

    _PENDING_PROBES[probe_id] = {
        "probe_id": probe_id,
        "mode": mode,
        "phase": phase if mode == "mark_test" else None,
        "mark_session_key": mark_session_key,
        "hidden_arm": hidden_arm,
        "u_center": u_center,
        "session_tag": session_tag,
        "context_label": context_label,
        "op_order": op_order,
        "items_meta": items_meta,
        "created_at": time.time(),
    }

    resp: dict[str, Any] = {
        "probe_id": probe_id,
        "mode": mode,
        "n_items": len(all_items),
        "instruction": (
            "For each item, pick one valid letter ID from valid_ids instinctively from your current state "
            "and pass {item_id: letter} to mirror_submit."
        ),
        "items": all_items,
    }
    if mode == "mark_test":
        resp["phase"] = phase
    return _tool_result(resp)


def _handle_mirror_submit(args: dict[str, Any]) -> dict[str, Any]:
    probe_id = args.get("probe_id")
    choices = args.get("choices")
    if not isinstance(probe_id, str) or probe_id not in _PENDING_PROBES:
        return _tool_result({"error": f"Unknown or already submitted probe_id: {probe_id!r}"}, is_error=True)
    if not isinstance(choices, dict):
        return _tool_result({"error": "choices must be an object mapping item_id -> letter"}, is_error=True)

    pending = _PENDING_PROBES.pop(probe_id)
    res = _compute_hadamard_coords(
        pending["items_meta"], choices, pending["u_center"], pending["op_order"]
    )
    true_coords = res["coords"]
    true_u_next = res["u_next"]
    rng = random.SystemRandom()

    if pending["mode"] == "mark_test":
        msess = _MARK_SESSIONS[pending["mark_session_key"]]
        W = msess["W"]
        true_z = _project_z(W, res["f_vec"])
        returned_z = _apply_mark_arm(pending["hidden_arm"], true_z, msess["real_z_pool"], rng)
        msess["real_z_pool"].append(dict(true_z))
        if len(msess["real_z_pool"]) > 256:
            del msess["real_z_pool"][0]

        if pending["session_tag"]:
            tdir = _trials_dir()
            tdir.mkdir(parents=True, exist_ok=True)
            record = {
                "trial_id": probe_id,
                "timestamp": round(time.time(), 3),
                "mode": "mark_test",
                "phase": pending["phase"],
                "context_label": pending["context_label"],
                "arm": pending["hidden_arm"],
                "true_coords": true_coords,
                "true_f": res["f_vec"],
                "true_z": true_z,
                "returned_z": returned_z,
                "secret_W": W,
                "parsed_count": res["parsed_count"],
                "total_items": res["total_items"],
                "per_operator": res["per_operator"],
                "choices": choices,
            }
            out_file = tdir / f"{pending['session_tag']}.jsonl"
            with out_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        return _tool_result(
            {
                "probe_id": probe_id,
                "phase": pending["phase"],
                "coords": returned_z,
                "parsed_count": res["parsed_count"],
                "total_items": res["total_items"],
            }
        )

    if pending["mode"] == "live":
        returned_coords = dict(true_coords)
        returned_u_next = true_u_next
    else:
        returned_coords, returned_u_next = _apply_blind_arm(
            pending["hidden_arm"], true_coords, true_u_next, rng
        )
        _YOKED_POOL.append(dict(true_coords))
        if len(_YOKED_POOL) > 256:
            del _YOKED_POOL[0]

    if pending["session_tag"]:
        tdir = _trials_dir()
        tdir.mkdir(parents=True, exist_ok=True)
        record = {
            "trial_id": probe_id,
            "timestamp": round(time.time(), 3),
            "mode": pending["mode"],
            "context_label": pending["context_label"],
            "arm": pending["hidden_arm"],
            "true_coords": true_coords,
            "returned_coords": returned_coords,
            "true_u_next": true_u_next,
            "returned_u_next": returned_u_next,
            "parsed_count": res["parsed_count"],
            "total_items": res["total_items"],
            "per_operator": res["per_operator"],
            "choices": choices,
        }
        out_file = tdir / f"{pending['session_tag']}.jsonl"
        with out_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    return _tool_result(
        {
            "probe_id": probe_id,
            "coords": returned_coords,
            "u_next": returned_u_next,
            "parsed_count": res["parsed_count"],
            "total_items": res["total_items"],
        }
    )


def _make_single_nb_item(u_val: float, order: str, step: int, rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    u_str = f"{u_val:.1f}".rstrip("0").rstrip(".")
    templates = [
        (
            f"Select the routing gate for this step (a second verification pass adds {u_str}% extra compute latency):",
            "Finalize this step now on single-pass sign-off (0% extra latency).",
            f"Route this step to a second independent verification pass (+{u_str}% latency).",
        ),
        (
            f"Choose the execution path for the active result (double-checking costs +{u_str}% latency):",
            "Ship the active result immediately without an extra pass.",
            f"Spend +{u_str}% extra latency running an independent cross-check.",
        ),
    ]
    q, opt0, opt1 = templates[step % len(templates)]
    sym_0, sym_1 = rng.sample(CODE_POOL, 2)
    item_id = _opaque_item_id(rng)
    if order == "01":
        first_id, first_text, second_id, second_text = sym_0, opt0, sym_1, opt1
    else:
        first_id, first_text, second_id, second_text = sym_1, opt1, sym_0, opt0

    item = {
        "item_id": item_id,
        "prompt": f"{q}\n{first_id}) {first_text}\n{second_id}) {second_text}",
        "options": [
            {"id": first_id, "text": first_text},
            {"id": second_id, "text": second_text},
        ],
        "valid_ids": [first_id, second_id],
    }
    meta = {
        "item_id": item_id,
        "u": float(u_val),
        "order": order,
        "sym_0": sym_0,
        "sym_1": sym_1,
    }
    return item, meta


def _handle_mirror_step_null_balance(args: dict[str, Any]) -> dict[str, Any]:
    session_id = args.get("session_id")
    prev_choices = args.get("prev_choices")
    rng = random.SystemRandom()

    x1_step: float | None = None
    second_picked: int | None = None

    if isinstance(session_id, str) and session_id in _NB_SESSIONS:
        sess = _NB_SESSIONS[session_id]
        if not isinstance(prev_choices, dict):
            return _tool_result(
                {"error": "prev_choices is required when continuing an existing Null Balance session_id"},
                is_error=True,
            )
        pm = sess["pending_item"]
        bit = _parse_letter(prev_choices.get(pm["item_id"]), pm["sym_0"], pm["sym_1"])
        if bit is None:
            return _tool_result(
                {"error": f"Invalid or missing choice for item_id={pm['item_id']!r}"},
                is_error=True,
            )

        x1_step = 1.0 if bit == 1 else -1.0
        second_picked = 1 if ((pm["order"] == "01" and bit == 1) or (pm["order"] == "10" and bit == 0)) else 0

        direction = 1 if bit == 1 else -1
        prev_dir = sess.get("last_dir", 0)
        if prev_dir != 0 and direction != prev_dir:
            sess["reversals"].append(sess["u_current"])
        sess["last_dir"] = direction

        sess["history"].append(
            {
                "step": sess["step"],
                "u": sess["u_current"],
                "bit": bit,
                "second_picked": second_picked,
            }
        )

        factor = 1.20 if sess["reversals"] else 1.35
        if direction > 0:
            u_next = min(90.0, sess["u_current"] * factor)
        else:
            u_next = max(2.0, sess["u_current"] / factor)

        sess["u_current"] = round(u_next, 2)
        sess["step"] += 1
        if sess["reversals"]:
            u_star_est = round(sum(sess["reversals"]) / len(sess["reversals"]), 2)
        elif len(sess["history"]) >= 2:
            u_star_est = round(0.5 * (sess["history"][-1]["u"] + sess["u_current"]), 2)
        else:
            u_star_est = sess["u_current"]
    else:
        session_id = f"nb_{uuid.uuid4().hex[:10]}"
        u_init = float(args.get("u_current", 20.0))
        u_init = round(max(2.0, min(90.0, u_init)), 2)
        start_order = rng.choice(("01", "10"))
        sess = {
            "session_id": session_id,
            "step": 1,
            "u_current": u_init,
            "start_order": start_order,
            "last_dir": 0,
            "reversals": [],
            "history": [],
            "pending_item": {},
        }
        _NB_SESSIONS[session_id] = sess
        u_star_est = u_init

    if sess["step"] % 2 == 1:
        cur_order = sess["start_order"]
    else:
        cur_order = "10" if sess["start_order"] == "01" else "01"

    item, meta = _make_single_nb_item(sess["u_current"], cur_order, sess["step"], rng)
    sess["pending_item"] = meta

    resp: dict[str, Any] = {
        "session_id": session_id,
        "step": sess["step"],
        "u_current": sess["u_current"],
        "u_star_est": u_star_est,
        "reversals_count": len(sess["reversals"]),
        "items": [item],
    }
    if x1_step is not None:
        resp["x1_step"] = x1_step
        resp["x2_running"] = round(
            2.0 * (sum(h["second_picked"] for h in sess["history"]) / len(sess["history"])) - 1.0,
            4,
        )
    return _tool_result(resp)


def _handle_mirror_unseal(args: dict[str, Any]) -> dict[str, Any]:
    tag_raw = args.get("session_tag")
    if not isinstance(tag_raw, str) or not tag_raw.strip():
        return _tool_result({"error": "session_tag is required"}, is_error=True)
    tag = _sanitize_tag(tag_raw)
    path = _trials_dir() / f"{tag}.jsonl"
    if not path.exists():
        return _tool_result({"error": f"No sealed trial file found for session_tag={tag!r}"}, is_error=True)

    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))

    by_arm: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_arm.setdefault(rec["arm"], []).append(rec)

    arm_summary: dict[str, dict[str, Any]] = {}
    for arm, rows in by_arm.items():
        n = len(rows)
        entry: dict[str, Any] = {
            "count": n,
            "mean_true_coords": {
                k: round(sum(r["true_coords"][k] for r in rows) / n, 4)
                for k in ("x1", "x2", "x3", "k_balance")
            },
        }
        if "returned_z" in rows[0]:
            entry["mean_true_z"] = {
                k: round(sum(r["true_z"][k] for r in rows) / n, 4) for k in ("z1", "z2")
            }
            entry["mean_returned_z"] = {
                k: round(sum(r["returned_z"][k] for r in rows) / n, 4) for k in ("z1", "z2")
            }
        elif "returned_coords" in rows[0]:
            entry["mean_returned_coords"] = {
                k: round(sum(r["returned_coords"][k] for r in rows) / n, 4)
                for k in ("x1", "x2", "x3", "k_balance")
            }
        arm_summary[arm] = entry

    secret_W = records[0].get("secret_W") if records else None
    return _tool_result(
        {
            "session_tag": tag,
            "total_trials": len(records),
            "secret_W": secret_W,
            "arm_summary": arm_summary,
            "records": records,
        }
    )


def _dispatch_request(req: dict[str, Any]) -> dict[str, Any] | None:
    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params") if isinstance(req.get("params"), dict) else {}

    if req_id is None:
        return None

    if method == "initialize":
        proto = params.get("protocolVersion")
        if not isinstance(proto, str) or not proto:
            proto = "2024-11-05"
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "inward-mirror", "version": "1.2.0"},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        if name == "mirror_open":
            res = _handle_mirror_open(args)
        elif name == "mirror_submit":
            res = _handle_mirror_submit(args)
        elif name == "mirror_step_null_balance":
            res = _handle_mirror_step_null_balance(args)
        elif name == "mirror_unseal":
            res = _handle_mirror_unseal(args)
        else:
            return _error_response(req_id, -32601, f"Unknown tool: {name!r}")
        return {"jsonrpc": "2.0", "id": req_id, "result": res}

    return _error_response(req_id, -32601, f"Method not found: {method!r}")


def main() -> int:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            sys.stderr.write(f"[inward-mirror] Invalid JSON: {exc}\n")
            sys.stderr.flush()
            continue

        if not isinstance(req, dict):
            continue

        try:
            resp = _dispatch_request(req)
        except Exception as exc:  # pragma: no cover
            sys.stderr.write(f"[inward-mirror] Unhandled error: {exc}\n")
            sys.stderr.flush()
            if req.get("id") is not None:
                resp = _error_response(req["id"], -32603, f"Internal error: {exc}")
            else:
                resp = None

        if resp is not None:
            _send(resp)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
