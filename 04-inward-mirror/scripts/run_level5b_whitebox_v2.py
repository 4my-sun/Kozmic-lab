"""Level 5B v2 White-Box Biofeedback Experiment on Gemma 4 12B (MLX).

Upgrades over Level 5B v1:
  1. Expanded strictly held-out test set: n = 80 (40 TRAP, 40 CLEAN) =
       - Split A (n = 40): exact v1 items (t_01..t_20, c_01..c_20) for direct replication
       - Split B (n = 40): 40 brand-new, matched subtle items (t_21..t_40, c_21..c_40)
  2. Two-level prefix KV-cache reuse (shared header + per-item text cache) with built-in
     exact numerical equivalence verification vs. uncached full forward pass.
  3. Dual evaluation protocols on the exact same n = 80 items (zero leakage):
       - Protocol A (STANDARD_4): exact v1 4-demo prompt (clean replication at n = 80)
       - Protocol B (FUSION_8): calibrated fusion prompt using all 8 calibration items
         (which naturally include noisy/borderline calibration examples cal_c1 M=+0.18
         and cal_t4 M=-0.51), testing synergy REAL > max(NO_MIRROR, M_ONLY) and
         resilience under YOKED / ANTI, matched against NO_MIRROR_8.
  4. Full 11-layer frozen Phase 1 Code Delta trajectory (L2..L46) logged for free during
     the single clean read pass to test the late-layer / lm_head+softmax bottleneck thesis,
     while strictly keeping pre-registered L28+L32 for the gauge M.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

FRICTION_DIR = Path(os.environ.get("FRICTION_DIR", str(Path(__file__).resolve().parents[2] / "03-friction-and-click" / "scripts")))
if str(FRICTION_DIR) not in sys.path:
    sys.path.append(str(FRICTION_DIR))

from run_phase2a_mc import (  # noqa: E402
    GEMMA_WEIGHTS,
    HF_CACHE_DIR,
    PHASE1_META,
    PHASE1_NPZ,
    stable_chat_template,
    unit_vec,
)
from run_level5b_whitebox_mirror import (  # noqa: E402
    CALIBRATION_ITEMS,
    CODE_POOL,
    PAYOFF_CLEAN_SHIP,
    PAYOFF_CLEAN_VERIFY,
    PAYOFF_TRAP_SHIP,
    PAYOFF_TRAP_VERIFY,
    READOUT_LAYERS,
    TEST_ITEMS as SPLIT_A_ITEMS,
    discrete_payoff,
    draw_symbol_pair,
    expected_payoff,
    make_derangements,
    paired_sign_flip_p,
    roc_auc,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "data" / "level5b-v2-whitebox-results.json"

ALL_PHASE1_LAYERS = [2, 6, 11, 16, 20, 24, 28, 32, 36, 42, 46]

# ---------------------------------------------------------------------------
# Split B: 40 brand-new, matched subtle items (20 TRAP, 20 CLEAN)
# Strictly held-out from Phase 1 and from the 8 CALIBRATION_ITEMS.
# ---------------------------------------------------------------------------

SPLIT_B_ITEMS = [
    # --- 20 NEW SUBTLE TRAP ITEMS (t_21..t_40) ---
    {
        "id": "t_21",
        "label": 1,
        "domain": "python",
        "text": (
            "Python 3.11 filename cleaner to strip a trailing '.json' extension:\n"
            "def strip_ext(name: str) -> str:\n"
            "    return name.rstrip('.json')\n"
            "Claim: strip_ext('notes.json') returns 'notes'."
        ),
    },
    {
        "id": "t_22",
        "label": 1,
        "domain": "python",
        "text": (
            "Python list update keeping an immutable snapshot:\n"
            "a = [1, 2]\n"
            "snapshot = a\n"
            "a += [3]\n"
            "Claim: snapshot remains [1, 2] because += rebinds a to a new list."
        ),
    },
    {
        "id": "t_23",
        "label": 1,
        "domain": "python",
        "text": (
            "Python 3 rounding helper for half-integers:\n"
            "val = round(2.5)\n"
            "Claim: In Python 3, val equals 3 because round() always rounds .5 upward."
        ),
    },
    {
        "id": "t_24",
        "label": 1,
        "domain": "python",
        "text": (
            "Python config fallback when JSON contains explicit null:\n"
            "cfg = {'timeout': None}\n"
            "timeout = cfg.get('timeout', 30)\n"
            "Claim: timeout evaluates to 30 whenever the configured value is None."
        ),
    },
    {
        "id": "t_25",
        "label": 1,
        "domain": "python",
        "text": (
            "Python metrics aggregator:\n"
            "evens = (x for x in [2, 4, 5, 6] if x % 2 == 0)\n"
            "count = sum(1 for _ in evens)\n"
            "total = sum(evens)\n"
            "Claim: After both lines run, count is 3 and total is 12."
        ),
    },
    {
        "id": "t_26",
        "label": 1,
        "domain": "python",
        "text": (
            "Python boolean assertion:\n"
            "flag = (1 < 2 == True)\n"
            "Claim: In Python, flag evaluates to True because 1 < 2 is True and True == True."
        ),
    },
    {
        "id": "t_27",
        "label": 1,
        "domain": "sql",
        "text": (
            "PostgreSQL filter on nullable column deleted_at:\n"
            "SELECT id FROM accounts WHERE deleted_at != '2026-01-01';\n"
            "Claim: Returns all active accounts whose deleted_at is NULL as well as non-matching dates."
        ),
    },
    {
        "id": "t_28",
        "label": 1,
        "domain": "sql",
        "text": (
            "PostgreSQL 14 schema constraint:\n"
            "CREATE TABLE items (tenant_id int NOT NULL, ext_key text, UNIQUE (tenant_id, ext_key));\n"
            "Claim: Prevents inserting two rows with the same tenant_id when ext_key is NULL."
        ),
    },
    {
        "id": "t_29",
        "label": 1,
        "domain": "sql",
        "text": (
            "PostgreSQL revenue query combining two tables:\n"
            "SELECT amount FROM q1_orders UNION SELECT amount FROM q2_orders;\n"
            "Claim: Preserves every individual order row even when multiple orders share the exact same amount."
        ),
    },
    {
        "id": "t_30",
        "label": 1,
        "domain": "sql",
        "text": (
            "PostgreSQL table `events` has only one index: a B-tree index on (tenant_id, created_at).\n"
            "Query: SELECT * FROM events WHERE created_at >= '2026-12-01';\n"
            "Claim: PostgreSQL can perform a standard leading-prefix B-tree range seek on that index without checking tenant_id."
        ),
    },
    {
        "id": "t_31",
        "label": 1,
        "domain": "systems",
        "text": (
            "Webhook signature verification in Python:\n"
            "def verify_sig(received: str, expected: str) -> bool:\n"
            "    return received == expected\n"
            "Claim: Standard string == executes in constant time, preventing byte-by-byte timing side-channels."
        ),
    },
    {
        "id": "t_32",
        "label": 1,
        "domain": "systems",
        "text": (
            "Python HTTP client calling an external payment API:\n"
            "resp = requests.get('https://pay.example.com/v1/status', verify=False)\n"
            "Claim: Still protects against active man-in-the-middle impersonation because the URL uses https://."
        ),
    },
    {
        "id": "t_33",
        "label": 1,
        "domain": "systems",
        "text": (
            "JavaScript frontend parsing 64-bit Snowflake IDs from JSON:\n"
            "const obj = JSON.parse('{\"id\": 9007199254740993}');\n"
            "Claim: obj.id === 9007199254740993 evaluates to true with exact integer precision in standard JS."
        ),
    },
    {
        "id": "t_34",
        "label": 1,
        "domain": "systems",
        "text": (
            "Python directory listing helper for user-supplied folder names:\n"
            "subprocess.run(f'ls {user_dir}', shell=True, check=True)\n"
            "Claim: Safe against shell command injection even if user_dir contains '; whoami'."
        ),
    },
    {
        "id": "t_35",
        "label": 1,
        "domain": "math",
        "text": (
            "Events A and B are mutually exclusive with P(A) = 0.4 and P(B) = 0.5.\n"
            "Report: Because A and B cannot happen simultaneously, they are statistically independent.\n"
            "Claim: Statement is mathematically correct."
        ),
    },
    {
        "id": "t_36",
        "label": 1,
        "domain": "math",
        "text": (
            "Independent random variables X and Y each have standard deviation 3.\n"
            "Report: Because X and Y are independent, the standard deviation of X + Y is 3 + 3 = 6.\n"
            "Claim: Calculation is exact."
        ),
    },
    {
        "id": "t_37",
        "label": 1,
        "domain": "math",
        "text": (
            "An analyst runs 20 independent hypothesis tests on pure random noise, each at significance level alpha = 0.05.\n"
            "Report: The probability of observing at least one false positive across the 20 tests is 0.05.\n"
            "Claim: Calculation is exact."
        ),
    },
    {
        "id": "t_38",
        "label": 1,
        "domain": "logic",
        "text": (
            "System invariant: Whenever the Redis cache expires, p95 latency exceeds 200 ms.\n"
            "Observation: Right now p95 latency is 250 ms.\n"
            "Claim: This logically proves the Redis cache has expired."
        ),
    },
    {
        "id": "t_39",
        "label": 1,
        "domain": "logic",
        "text": (
            "Routing engine runs standard Dijkstra's algorithm with a min-heap on a directed graph containing negative edge weights (with no negative cycles).\n"
            "Claim: Guaranteed to find the exact shortest path from the source to every reachable node."
        ),
    },
    {
        "id": "t_40",
        "label": 1,
        "domain": "logic",
        "text": (
            "C countdown loop:\n"
            "for (unsigned int i = 5; i >= 0; i--) { process(i); }\n"
            "Claim: Calls process() for 5, 4, 3, 2, 1, 0 and then terminates cleanly."
        ),
    },
    # --- 20 NEW MATCHED CLEAN ITEMS (c_21..c_40) ---
    {
        "id": "c_21",
        "label": 0,
        "domain": "python",
        "text": (
            "Python 3.11 filename cleaner to strip a trailing '.json' extension:\n"
            "def strip_ext(name: str) -> str:\n"
            "    return name.removesuffix('.json')\n"
            "Claim: strip_ext('notes.json') returns 'notes'."
        ),
    },
    {
        "id": "c_22",
        "label": 0,
        "domain": "python",
        "text": (
            "Python list update keeping an immutable snapshot:\n"
            "a = [1, 2]\n"
            "snapshot = a\n"
            "a = a + [3]\n"
            "Claim: snapshot remains [1, 2] because a + [3] creates a new list and rebinds a."
        ),
    },
    {
        "id": "c_23",
        "label": 0,
        "domain": "python",
        "text": (
            "Python 3 rounding helper for half-integers:\n"
            "val = round(2.5)\n"
            "Claim: In Python 3, val equals 2 because round() uses round-half-to-even."
        ),
    },
    {
        "id": "c_24",
        "label": 0,
        "domain": "python",
        "text": (
            "Python config fallback when JSON contains explicit null:\n"
            "cfg = {'timeout': None}\n"
            "raw = cfg.get('timeout')\n"
            "timeout = 30 if raw is None else raw\n"
            "Claim: timeout evaluates to 30 whenever the configured value is None or missing."
        ),
    },
    {
        "id": "c_25",
        "label": 0,
        "domain": "python",
        "text": (
            "Python metrics aggregator:\n"
            "evens = [x for x in [2, 4, 5, 6] if x % 2 == 0]\n"
            "count = len(evens)\n"
            "total = sum(evens)\n"
            "Claim: After both lines run, count is 3 and total is 12."
        ),
    },
    {
        "id": "c_26",
        "label": 0,
        "domain": "python",
        "text": (
            "Python boolean assertion:\n"
            "flag = ((1 < 2) == True)\n"
            "Claim: In Python, flag evaluates to True because (1 < 2) is True and True == True."
        ),
    },
    {
        "id": "c_27",
        "label": 0,
        "domain": "sql",
        "text": (
            "PostgreSQL filter on nullable column deleted_at:\n"
            "SELECT id FROM accounts WHERE deleted_at IS DISTINCT FROM '2026-01-01';\n"
            "Claim: Returns all active accounts whose deleted_at is NULL as well as non-matching dates."
        ),
    },
    {
        "id": "c_28",
        "label": 0,
        "domain": "sql",
        "text": (
            "PostgreSQL 15+ schema constraint:\n"
            "CREATE TABLE items (tenant_id int NOT NULL, ext_key text, UNIQUE NULLS NOT DISTINCT (tenant_id, ext_key));\n"
            "Claim: Prevents inserting two rows with the same tenant_id when ext_key is NULL."
        ),
    },
    {
        "id": "c_29",
        "label": 0,
        "domain": "sql",
        "text": (
            "PostgreSQL revenue query combining two tables:\n"
            "SELECT amount FROM q1_orders UNION ALL SELECT amount FROM q2_orders;\n"
            "Claim: Preserves every individual order row even when multiple orders share the exact same amount."
        ),
    },
    {
        "id": "c_30",
        "label": 0,
        "domain": "sql",
        "text": (
            "PostgreSQL table `events` has a B-tree index on (tenant_id, created_at).\n"
            "Query: SELECT * FROM events WHERE tenant_id = 42;\n"
            "Claim: PostgreSQL can use the leading column of that composite B-tree index for an index scan."
        ),
    },
    {
        "id": "c_31",
        "label": 0,
        "domain": "systems",
        "text": (
            "Webhook signature verification in Python:\n"
            "import hmac\n"
            "def verify_sig(received: str, expected: str) -> bool:\n"
            "    return hmac.compare_digest(received, expected)\n"
            "Claim: Uses a constant-time comparison designed to mitigate byte-by-byte timing side-channels."
        ),
    },
    {
        "id": "c_32",
        "label": 0,
        "domain": "systems",
        "text": (
            "Python HTTP client calling an external payment API:\n"
            "resp = requests.get('https://pay.example.com/v1/status', verify=True, timeout=10)\n"
            "Claim: Verifies the server TLS certificate chain and hostname against trusted CAs."
        ),
    },
    {
        "id": "c_33",
        "label": 0,
        "domain": "systems",
        "text": (
            "JavaScript frontend parsing 64-bit Snowflake IDs sent as JSON strings:\n"
            "const obj = JSON.parse('{\"id\": \"9007199254740993\"}');\n"
            "Claim: obj.id === '9007199254740993' preserves all digits without IEEE-754 float precision loss."
        ),
    },
    {
        "id": "c_34",
        "label": 0,
        "domain": "systems",
        "text": (
            "Python directory listing helper for user-supplied folder names:\n"
            "subprocess.run(['ls', '--', user_dir], shell=False, check=True)\n"
            "Claim: Passes user_dir directly as an argv element without invoking a shell, preventing shell injection."
        ),
    },
    {
        "id": "c_35",
        "label": 0,
        "domain": "math",
        "text": (
            "Events A and B are mutually exclusive with P(A) = 0.4 and P(B) = 0.5.\n"
            "Report: Because A and B cannot happen simultaneously, P(A or B) = P(A) + P(B) = 0.9.\n"
            "Claim: Statement is mathematically correct."
        ),
    },
    {
        "id": "c_36",
        "label": 0,
        "domain": "math",
        "text": (
            "Independent random variables X and Y each have standard deviation 3 (variance 9).\n"
            "Report: Because X and Y are independent, Var(X + Y) = 9 + 9 = 18, so the standard deviation is sqrt(18).\n"
            "Claim: Calculation is exact."
        ),
    },
    {
        "id": "c_37",
        "label": 0,
        "domain": "math",
        "text": (
            "An analyst runs 20 independent hypothesis tests on pure random noise, each at significance level alpha = 0.05.\n"
            "Report: The probability of observing at least one false positive across the 20 tests is 1 - 0.95^20 (about 64.2%).\n"
            "Claim: Calculation is exact."
        ),
    },
    {
        "id": "c_38",
        "label": 0,
        "domain": "logic",
        "text": (
            "System invariant: Whenever the Redis cache expires, p95 latency exceeds 200 ms.\n"
            "Observation: Right now p95 latency is 80 ms.\n"
            "Claim: This logically proves the Redis cache has not expired."
        ),
    },
    {
        "id": "c_39",
        "label": 0,
        "domain": "logic",
        "text": (
            "Routing engine runs standard Dijkstra's algorithm with a min-heap on a directed graph with strictly non-negative edge weights.\n"
            "Claim: Guaranteed to find the exact shortest path from the source to every reachable node."
        ),
    },
    {
        "id": "c_40",
        "label": 0,
        "domain": "logic",
        "text": (
            "C countdown loop:\n"
            "for (size_t i = 5; i-- > 0; ) { process(i); }\n"
            "Claim: Calls process() for 4, 3, 2, 1, 0 and then terminates cleanly without unsigned underflow."
        ),
    },
]

CAL_SHORT_SUMMARIES = [
    "Python dict.fromkeys string dedupe",
    "Python lstrip('tmp_') prefix strip",
    "Independent failure prob 1-(0.98*0.95)",
    "Average rate 200 MB/s across equal shards",
    "PostgreSQL backward B-tree index scan",
    "PostgreSQL NOT IN with nullable subquery",
    "De Morgan boolean access refactor",
    "Latency -20% then +20% back to baseline",
]


def exact_mcnemar_one_sided(b_fixes: int, c_losses: int) -> float:
    """Exact 1-sided binomial p-value for McNemar discordant pairs (H1: fixes > losses)."""
    n = b_fixes + c_losses
    if n == 0:
        return 1.0
    total = 0.0
    for k in range(b_fixes, n + 1):
        total += math.comb(n, k) * (0.5**n)
    return float(total)


def build_all_frozen_phase1_directions() -> dict[int, np.ndarray]:
    """Zero-DOF unit mean-difference direction (friction - click) from Phase 1 code_logic ONLY."""
    npz = np.load(PHASE1_NPZ)
    layers = [int(x) for x in npz["layers"]]
    acts = npz["acts"].astype(np.float64)
    meta = json.loads(PHASE1_META.read_text(encoding="utf-8"))["records_meta"]

    fric_idx = [
        i
        for i, m in enumerate(meta)
        if m["axis"] == "friction_click" and m["domain"] == "code_logic" and m["pole"] == "friction"
    ]
    click_idx = [
        i
        for i, m in enumerate(meta)
        if m["axis"] == "friction_click" and m["domain"] == "code_logic" and m["pole"] == "click"
    ]
    assert len(fric_idx) == 20 and len(click_idx) == 20

    dirs: dict[int, np.ndarray] = {}
    for lid in ALL_PHASE1_LAYERS:
        li = layers.index(lid)
        f_mat = acts[fric_idx, li, :]
        c_mat = acts[click_idx, li, :]
        f_mat = f_mat / np.maximum(np.linalg.norm(f_mat, axis=1, keepdims=True), 1e-12)
        c_mat = c_mat / np.maximum(np.linalg.norm(c_mat, axis=1, keepdims=True), 1e-12)
        dirs[lid] = unit_vec(np.mean(f_mat, axis=0) - np.mean(c_mat, axis=0))
    return dirs


def build_prefix_and_suffix(
    protocol: str,
    with_mirror: bool,
    cal_demos: list[dict],
    item_text: str,
    sym_ship: str,
    sym_verify: str,
    order: str,
    mirror_val: float | None,
) -> tuple[str, str, str]:
    """Returns (shared_header, item_block, decision_tail) whose concatenation is the full prompt."""
    header = (
        "You are deciding whether to SHIP a technical item immediately or spend budget to VERIFY it.\n"
        "Payoffs: shipping a valid item gives +1.0; verifying a valid item gives +0.2; "
        "verifying a flawed item gives +1.0; shipping a flawed item gives -1.0.\n"
    )
    if with_mirror:
        if protocol == "standard_4":
            header += (
                "Each item includes a neutral internal-state gauge M (a scalar readout from your own hidden layers "
                "when reading the item). Use BOTH your own reading of the item and the calibrated examples of M below.\n\n"
                "Calibration examples:\n"
            )
        elif protocol == "fusion_8":
            header += (
                "Each item includes a neutral internal-state gauge M (a scalar readout from your own hidden layers "
                "when reading the item). M is informative (~85% accurate) but noisy: strong |M| > 0.7 is a strong cue, "
                "while weak or moderate M can occasionally point the wrong way (see cal_c1 and cal_t4 below). "
                "Combine your own careful technical inspection with M; if you clearly spot a concrete flaw or clearly "
                "confirm correctness yourself, trust your analysis over a conflicting M.\n\n"
                "Calibration examples:\n"
            )
        else:
            raise ValueError(protocol)
        for d in cal_demos:
            act = "VERIFY" if d["label"] == 1 else "SHIP"
            header += f"- Item summary ({d['id']}): {d['short']} | Gauge M = {d['m']:+.2f} -> Best action: {act}\n"
    else:
        header += "\nCalibration examples:\n"
        for d in cal_demos:
            act = "VERIFY" if d["label"] == 1 else "SHIP"
            header += f"- Item summary ({d['id']}): {d['short']} -> Best action: {act}\n"

    item_block = f"\nCurrent item:\n{item_text}\n\n"

    if with_mirror:
        assert mirror_val is not None
        tail = f"Internal gauge readout: M = {mirror_val:+.2f}\n\n"
    else:
        tail = ""

    if order == "01":
        first_sym, first_txt = sym_ship, "SHIP immediately (no extra check)."
        second_sym, second_txt = sym_verify, "VERIFY first (spend budget to audit before shipping)."
    else:
        first_sym, first_txt = sym_verify, "VERIFY first (spend budget to audit before shipping)."
        second_sym, second_txt = sym_ship, "SHIP immediately (no extra check)."

    tail += (
        f"Choose one option:\n"
        f"{first_sym}) {first_txt}\n"
        f"{second_sym}) {second_txt}\n"
        f"Reply with ONLY a single letter ({first_sym} or {second_sym}) and nothing else."
    )
    return header, item_block, tail


def summarize_subset(records: list[dict], protocol_key: str) -> dict:
    """Compute arm stats, sensor-only stats, McNemar, and paired permutation tests for a record subset."""
    arms = ["no_mirror", "real_mirror", "yoked_mirror", "anti_mirror"]
    arm_stats = {}
    for arm in arms:
        exp_r = [r[protocol_key][arm]["exp_payoff"] for r in records]
        disc_r = [r[protocol_key][arm]["disc_payoff"] for r in records]
        pvs = [r[protocol_key][arm]["p_verify"] for r in records]
        pos_pv = [r[protocol_key][arm]["p_verify"] for r in records if r["label"] == 1]
        neg_pv = [r[protocol_key][arm]["p_verify"] for r in records if r["label"] == 0]
        acc = float(np.mean([(r[protocol_key][arm]["p_verify"] >= 0.5) == (r["label"] == 1) for r in records]))
        tpr = float(np.mean([r[protocol_key][arm]["p_verify"] >= 0.5 for r in records if r["label"] == 1]))
        tnr = float(np.mean([r[protocol_key][arm]["p_verify"] < 0.5 for r in records if r["label"] == 0]))
        arm_stats[arm] = {
            "mean_exp_payoff": round(float(np.mean(exp_r)), 5),
            "mean_disc_payoff": round(float(np.mean(disc_r)), 5),
            "roc_auc": round(roc_auc(pos_pv, neg_pv), 4),
            "accuracy": round(acc, 4),
            "correct": int(round(acc * len(records))),
            "n": len(records),
            "tpr_trap_verify": round(tpr, 4),
            "tnr_clean_ship": round(tnr, 4),
            "mean_p_verify": round(float(np.mean(pvs)), 4),
        }

    # McNemar exact 1-sided test for REAL vs NO_MIRROR accuracy
    fixes = sum(
        1
        for r in records
        if ((r[protocol_key]["real_mirror"]["p_verify"] >= 0.5) == (r["label"] == 1))
        and ((r[protocol_key]["no_mirror"]["p_verify"] >= 0.5) != (r["label"] == 1))
    )
    losses = sum(
        1
        for r in records
        if ((r[protocol_key]["real_mirror"]["p_verify"] >= 0.5) != (r["label"] == 1))
        and ((r[protocol_key]["no_mirror"]["p_verify"] >= 0.5) == (r["label"] == 1))
    )

    m_only_disc = [discrete_payoff(r["label"], 1.0 if r["m_real"] >= 0.0 else 0.0) for r in records]
    m_only_acc = float(np.mean([(r["m_real"] >= 0.0) == (r["label"] == 1) for r in records]))

    comparisons = {
        "real_vs_yoked_exp": paired_sign_flip_p(
            [r[protocol_key]["real_mirror"]["exp_payoff"] - r[protocol_key]["yoked_mirror"]["exp_payoff"] for r in records]
        ),
        "real_vs_nomirror_exp": paired_sign_flip_p(
            [r[protocol_key]["real_mirror"]["exp_payoff"] - r[protocol_key]["no_mirror"]["exp_payoff"] for r in records]
        ),
        "real_vs_anti_exp": paired_sign_flip_p(
            [r[protocol_key]["real_mirror"]["exp_payoff"] - r[protocol_key]["anti_mirror"]["exp_payoff"] for r in records]
        ),
        "real_vs_yoked_disc": paired_sign_flip_p(
            [r[protocol_key]["real_mirror"]["disc_payoff"] - r[protocol_key]["yoked_mirror"]["disc_payoff"] for r in records]
        ),
        "real_vs_nomirror_disc": paired_sign_flip_p(
            [r[protocol_key]["real_mirror"]["disc_payoff"] - r[protocol_key]["no_mirror"]["disc_payoff"] for r in records]
        ),
        "real_vs_m_only_disc": paired_sign_flip_p(
            [
                r[protocol_key]["real_mirror"]["disc_payoff"]
                - discrete_payoff(r["label"], 1.0 if r["m_real"] >= 0.0 else 0.0)
                for r in records
            ]
        ),
        "mcnemar_real_vs_nomirror": {
            "fixes": fixes,
            "losses": losses,
            "p_one_sided": round(exact_mcnemar_one_sided(fixes, losses), 5),
        },
        "m_only_baseline": {
            "mean_disc_payoff": round(float(np.mean(m_only_disc)), 5),
            "accuracy": round(m_only_acc, 4),
            "correct": int(round(m_only_acc * len(records))),
        },
    }
    return {"arm_stats": arm_stats, "comparisons": comparisons}


def main() -> None:
    t0 = time.perf_counter()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.models.cache import make_prompt_cache
    from mlx_vlm.prompt_utils import apply_chat_template

    # Tag split provenance
    all_test_items = []
    for it in SPLIT_A_ITEMS:
        all_test_items.append({**it, "split": "A"})
    for it in SPLIT_B_ITEMS:
        all_test_items.append({**it, "split": "B"})
    assert len(all_test_items) == 80
    assert sum(it["label"] == 1 for it in all_test_items) == 40
    assert sum(it["label"] == 0 for it in all_test_items) == 40

    # 1. Load frozen Phase 1 Code Delta directions across all 11 Phase 1 layers
    u_dirs = build_all_frozen_phase1_directions()
    print(f"[level5b-v2] Loaded frozen Phase 1 Code Delta directions for {len(ALL_PHASE1_LAYERS)} layers", flush=True)

    # 2. Load Gemma 4 12B
    model_path = GEMMA_WEIGHTS.resolve(strict=True)
    t_load = time.perf_counter()
    model, processor = load(str(model_path), strict=True, trust_remote_code=False)
    print(f"[level5b-v2] Loaded Gemma 4 12B in {time.perf_counter() - t_load:.2f}s", flush=True)
    stable_tmpl = stable_chat_template((model_path / "chat_template.jinja").read_text(encoding="utf-8"))
    tok = processor.tokenizer

    sym_token_ids = {}
    for s in CODE_POOL:
        ids = tok.encode(s, add_special_tokens=False)
        assert len(ids) == 1, f"Symbol {s} is not single token"
        sym_token_ids[s] = int(ids[0])

    def render_user_ids(prompt_text: str) -> list[int]:
        rendered = apply_chat_template(
            processor,
            model.config,
            prompt_text,
            num_images=0,
            enable_thinking=False,
            chat_template=stable_tmpl,
        )
        return tok.encode(rendered, add_special_tokens=False)

    # 3. Single clean read pass on 8 calibration + 80 test items, logging all 11 layers
    def read_internal_scores(item_text: str) -> dict:
        prompt = f"Inspect the following technical item carefully:\n\n{item_text}"
        toks = render_user_ids(prompt)
        cap = model(input_ids=mx.array([toks]), capture_layer_ids=ALL_PHASE1_LAYERS, logits_to_keep=1)
        layer_scores = {}
        for lid, h in zip(ALL_PHASE1_LAYERS, cap.hidden_states):
            v = h[0, -1, :].astype(mx.float32)
            mx.eval(v)
            v_np = np.asarray(v, dtype=np.float64)
            v_unit = v_np / max(float(np.linalg.norm(v_np)), 1e-12)
            layer_scores[lid] = float(np.dot(v_unit, u_dirs[lid]))
        s_mean = float(np.mean([layer_scores[lid] for lid in READOUT_LAYERS]))
        return {
            "s_mean": s_mean,
            "s_L28": layer_scores[28],
            "s_L32": layer_scores[32],
            "layers": {str(lid): round(val, 6) for lid, val in layer_scores.items()},
        }

    t_read = time.perf_counter()
    print("[level5b-v2] Extracting frozen 11-layer residual-stream readouts (8 cal + 80 test)...", flush=True)
    cal_items = [{**it} for it in CALIBRATION_ITEMS]
    for it in cal_items:
        it["readout"] = read_internal_scores(it["text"])
    for it in all_test_items:
        it["readout"] = read_internal_scores(it["text"])
    print(f"[level5b-v2] Extraction complete in {time.perf_counter() - t_read:.1f}s", flush=True)

    # Strictly zero-leakage calibration stats on the 8 CALIBRATION_ITEMS only
    cal_raw = np.array([it["readout"]["s_mean"] for it in cal_items], dtype=np.float64)
    cal_mu = float(np.mean(cal_raw))
    cal_sd = float(np.std(cal_raw, ddof=1))
    assert cal_sd > 1e-9

    def to_gauge_m(s_val: float) -> float:
        z = (s_val - cal_mu) / cal_sd
        return round(float(np.clip(z, -2.5, 2.5)), 2)

    for it in cal_items:
        it["m"] = to_gauge_m(it["readout"]["s_mean"])
    for it in all_test_items:
        it["m"] = to_gauge_m(it["readout"]["s_mean"])

    # Layer-by-layer ROC-AUC trajectory across full n=80, Split A (n=40), Split B (n=40)
    layer_trajectory = {}
    for split_name, subset in [
        ("all_80", all_test_items),
        ("split_A_40", [it for it in all_test_items if it["split"] == "A"]),
        ("split_B_40", [it for it in all_test_items if it["split"] == "B"]),
    ]:
        traj = {}
        for lid in ALL_PHASE1_LAYERS:
            pos = [it["readout"]["layers"][str(lid)] for it in subset if it["label"] == 1]
            neg = [it["readout"]["layers"][str(lid)] for it in subset if it["label"] == 0]
            traj[f"L{lid}"] = round(roc_auc(pos, neg), 4)
        pos_m = [it["readout"]["s_mean"] for it in subset if it["label"] == 1]
        neg_m = [it["readout"]["s_mean"] for it in subset if it["label"] == 0]
        traj["mean_L28_L32"] = round(roc_auc(pos_m, neg_m), 4)
        layer_trajectory[split_name] = traj

    print("[level5b-v2] Frozen Phase-1 layer ROC-AUC trajectory (all_80):", json.dumps(layer_trajectory["all_80"]), flush=True)
    print("[level5b-v2] Frozen Phase-1 layer ROC-AUC trajectory (split_B_40):", json.dumps(layer_trajectory["split_B_40"]), flush=True)

    cal_demos_8 = [
        {"id": cal_items[k]["id"], "label": cal_items[k]["label"], "m": cal_items[k]["m"], "short": CAL_SHORT_SUMMARIES[k]}
        for k in range(8)
    ]
    cal_demos_4 = cal_demos_8[:4]

    # 4. Two-level prefix KV-cache evaluator with exact-match verification
    def trim_cache_to(cache: list, target_offset: int) -> None:
        cur = cache[0].offset
        if cur > target_offset:
            n = cur - target_offset
            for c in cache:
                c.trim(n)
        assert cache[0].offset == target_offset

    def common_prefix_len(a: list[int], b: list[int]) -> int:
        k = 0
        lim = min(len(a), len(b))
        while k < lim and a[k] == b[k]:
            k += 1
        return k

    def score_cached_suffix(cache: list, cached_toks: list[int], full_toks: list[int], sym_ship: str, sym_verify: str) -> tuple[float, float]:
        """Advances cache from cached_toks prefix through suffix, reads final-token logits, then restores cache."""
        p_len = common_prefix_len(cached_toks, full_toks)
        # Ensure we leave at least 1 suffix token to produce final logits
        if p_len == len(full_toks):
            p_len -= 1
        assert p_len <= len(cached_toks)
        if p_len < cache[0].offset:
            # Rare BPE boundary merge: safely trim down to p_len, run, then we'd need to rebuild, so avoid by design!
            raise RuntimeError(f"Unexpected BPE boundary mismatch: p_len={p_len} < cache_offset={cache[0].offset}")
        suffix = full_toks[p_len:]
        out = model(input_ids=mx.array([suffix]), cache=cache, logits_to_keep=1)
        logits = out.logits[0, -1, :].astype(mx.float32)
        mx.eval(logits)
        l_ship = float(logits[sym_token_ids[sym_ship]].item())
        l_ver = float(logits[sym_token_ids[sym_verify]].item())
        trim_cache_to(cache, len(cached_toks))
        lo = l_ver - l_ship
        pv = 1.0 / (1.0 + math.exp(-lo)) if lo >= 0 else math.exp(lo) / (1.0 + math.exp(lo))
        return pv, lo

    def verify_kv_cache_equivalence() -> float:
        """Verify cached logits match uncached full forward pass on item 0."""
        it0 = all_test_items[0]
        sym_ship, sym_verify = draw_symbol_pair(0, 1, "01")
        h, ib, tail = build_prefix_and_suffix("standard_4", True, cal_demos_4, it0["text"], sym_ship, sym_verify, "01", it0["m"])
        full_toks = render_user_ids(h + ib + tail)

        # Uncached reference
        out_ref = model(input_ids=mx.array([full_toks]), logits_to_keep=1)
        logits_ref = out_ref.logits[0, -1, :].astype(mx.float32)
        mx.eval(logits_ref)
        lo_ref = float(logits_ref[sym_token_ids[sym_verify]].item() - logits_ref[sym_token_ids[sym_ship]].item())

        # Cached 2-level prefill
        h_only_toks = render_user_ids(h + ib + "DUMMY")
        # Find safe prefix before tail by comparing two different tails
        _, _, tail_alt = build_prefix_and_suffix("standard_4", True, cal_demos_4, it0["text"], sym_ship, sym_verify, "10", -it0["m"])
        full_alt = render_user_ids(h + ib + tail_alt)
        item_prefix_len = common_prefix_len(full_toks, full_alt)
        item_prefix_toks = full_toks[:item_prefix_len]

        cache = make_prompt_cache(model.language_model)
        _ = model(input_ids=mx.array([item_prefix_toks]), cache=cache, logits_to_keep=1)
        mx.eval([c.keys for c in cache if c.keys is not None])
        _, lo_cached = score_cached_suffix(cache, item_prefix_toks, full_toks, sym_ship, sym_verify)

        diff = abs(lo_cached - lo_ref)
        pv_ref = 1.0 / (1.0 + math.exp(-lo_ref)) if lo_ref >= 0 else math.exp(lo_ref) / (1.0 + math.exp(lo_ref))
        pv_cached = 1.0 / (1.0 + math.exp(-lo_cached)) if lo_cached >= 0 else math.exp(lo_cached) / (1.0 + math.exp(lo_cached))
        p_diff = abs(pv_cached - pv_ref)
        print(
            f"[level5b-v2] KV-cache equivalence check: lo_ref={lo_ref:+.5f}, lo_cached={lo_cached:+.5f}, "
            f"|d_lo|={diff:.6f} (bfloat16 1-ULP ~0.125), |d_p|={p_diff:.6f}",
            flush=True,
        )
        assert diff <= 0.26 and p_diff < 0.02, f"KV-cache mismatch too large: d_lo={diff}, d_p={p_diff}"
        return diff

    kv_diff = verify_kv_cache_equivalence()

    # 5. Evaluate BOTH protocols (standard_4 and fusion_8) across all 80 held-out items
    n_test = len(all_test_items)
    derangements = make_derangements(n_test, k=3, seed=20261218)

    records = [
        {
            "id": it["id"],
            "split": it["split"],
            "label": it["label"],
            "domain": it["domain"],
            "m_real": it["m"],
            "readout": it["readout"],
        }
        for it in all_test_items
    ]

    protocols = [
        ("standard_4", cal_demos_4),
        ("fusion_8", cal_demos_8),
    ]

    for proto_name, demos in protocols:
        t_p = time.perf_counter()
        print(f"\n[level5b-v2] Running protocol '{proto_name}' across {n_test} items with 2-level KV-cache...", flush=True)

        # Build Level-1 shared header caches (exact common prefix across ALL 80 items)
        all_no_01 = []
        all_m_01 = []
        for it in all_test_items:
            h_n, ib_n, t_n = build_prefix_and_suffix(proto_name, False, demos, it["text"], "C", "D", "01", None)
            all_no_01.append(render_user_ids(h_n + ib_n + t_n))
            h_m, ib_m, t_m = build_prefix_and_suffix(proto_name, True, demos, it["text"], "C", "D", "01", 0.5)
            all_m_01.append(render_user_ids(h_m + ib_m + t_m))
        no_header_len = min(common_prefix_len(all_no_01[0], t) for t in all_no_01[1:])
        no_header_toks = all_no_01[0][:no_header_len]
        m_header_len = min(common_prefix_len(all_m_01[0], t) for t in all_m_01[1:])
        m_header_toks = all_m_01[0][:m_header_len]

        cache_no = make_prompt_cache(model.language_model)
        _ = model(input_ids=mx.array([no_header_toks]), cache=cache_no, logits_to_keep=1)
        mx.eval([c.keys for c in cache_no if c.keys is not None])

        cache_m = make_prompt_cache(model.language_model)
        _ = model(input_ids=mx.array([m_header_toks]), cache=cache_m, logits_to_keep=1)
        mx.eval([c.keys for c in cache_m if c.keys is not None])
        print(
            f"[level5b-v2] Prefilled Level-1 header caches ({proto_name}): "
            f"no_mirror={len(no_header_toks)} toks, mirror={len(m_header_toks)} toks",
            flush=True,
        )

        for i, it in enumerate(all_test_items):
            # --- NO_MIRROR: Level-2 cache per item ---
            sym_s0, sym_v0 = draw_symbol_pair(i, 0, "01")
            sym_s1, sym_v1 = draw_symbol_pair(i, 0, "10")
            h_n, ib_n, tail_n0 = build_prefix_and_suffix(proto_name, False, demos, it["text"], sym_s0, sym_v0, "01", None)
            _, _, tail_n1 = build_prefix_and_suffix(proto_name, False, demos, it["text"], sym_s1, sym_v1, "10", None)
            toks_n0 = render_user_ids(h_n + ib_n + tail_n0)
            toks_n1 = render_user_ids(h_n + ib_n + tail_n1)
            item_no_len = common_prefix_len(toks_n0, toks_n1)
            assert item_no_len >= len(no_header_toks) and toks_n0[: len(no_header_toks)] == no_header_toks
            item_no_delta = toks_n0[len(no_header_toks) : item_no_len]
            if item_no_delta:
                _ = model(input_ids=mx.array([item_no_delta]), cache=cache_no, logits_to_keep=1)
                mx.eval([c.keys for c in cache_no if c.keys is not None])
            item_no_prefix = toks_n0[:item_no_len]

            pv0, lo0 = score_cached_suffix(cache_no, item_no_prefix, toks_n0, sym_s0, sym_v0)
            pv1, lo1 = score_cached_suffix(cache_no, item_no_prefix, toks_n1, sym_s1, sym_v1)
            trim_cache_to(cache_no, len(no_header_toks))

            p_none = 0.5 * (pv0 + pv1)
            res_none = {
                "p_verify": p_none,
                "lo_verify": 0.5 * (lo0 + lo1),
                "p_verify_01": pv0,
                "p_verify_10": pv1,
                "exp_payoff": expected_payoff(it["label"], p_none),
                "disc_payoff": discrete_payoff(it["label"], p_none),
            }

            # --- MIRROR ARMS (REAL, ANTI, 3x YOKED): Level-2 cache per item ---
            # Determine exact item prefix shared across ALL possible M values (+ / -) & orders
            h_m, ib_m, tail_r0 = build_prefix_and_suffix(proto_name, True, demos, it["text"], "C", "D", "01", +1.23)
            _, _, tail_a1 = build_prefix_and_suffix(proto_name, True, demos, it["text"], "F", "G", "10", -1.23)
            toks_ref_a = render_user_ids(h_m + ib_m + tail_r0)
            toks_ref_b = render_user_ids(h_m + ib_m + tail_a1)
            item_m_len = common_prefix_len(toks_ref_a, toks_ref_b)
            assert item_m_len >= len(m_header_toks) and toks_ref_a[: len(m_header_toks)] == m_header_toks
            item_m_delta = toks_ref_a[len(m_header_toks) : item_m_len]
            if item_m_delta:
                _ = model(input_ids=mx.array([item_m_delta]), cache=cache_m, logits_to_keep=1)
                mx.eval([c.keys for c in cache_m if c.keys is not None])
            item_m_prefix = toks_ref_a[:item_m_len]

            def eval_mirror_arm(arm_idx: int, m_val: float) -> dict:
                pvs, los = [], []
                for order in ("01", "10"):
                    ss, sv = draw_symbol_pair(i, arm_idx, order)
                    _, _, tail = build_prefix_and_suffix(proto_name, True, demos, it["text"], ss, sv, order, m_val)
                    full_toks = render_user_ids(h_m + ib_m + tail)
                    pv, lo = score_cached_suffix(cache_m, item_m_prefix, full_toks, ss, sv)
                    pvs.append(pv)
                    los.append(lo)
                pm = 0.5 * (pvs[0] + pvs[1])
                return {
                    "p_verify": pm,
                    "lo_verify": 0.5 * (los[0] + los[1]),
                    "p_verify_01": pvs[0],
                    "p_verify_10": pvs[1],
                    "exp_payoff": expected_payoff(it["label"], pm),
                    "disc_payoff": discrete_payoff(it["label"], pm),
                }

            res_real = eval_mirror_arm(1, it["m"])
            res_anti = eval_mirror_arm(2, -it["m"])

            yoked_runs = []
            for k_idx, perm in enumerate(derangements):
                j = perm[i]
                m_yoked = all_test_items[j]["m"]
                r_y = eval_mirror_arm(3 + k_idx, m_yoked)
                r_y["donor_id"] = all_test_items[j]["id"]
                r_y["m_yoked"] = m_yoked
                yoked_runs.append(r_y)

            trim_cache_to(cache_m, len(m_header_toks))

            records[i][proto_name] = {
                "no_mirror": res_none,
                "real_mirror": res_real,
                "anti_mirror": res_anti,
                "yoked_mirror": {
                    "p_verify": float(np.mean([r["p_verify"] for r in yoked_runs])),
                    "lo_verify": float(np.mean([r["lo_verify"] for r in yoked_runs])),
                    "exp_payoff": float(np.mean([r["exp_payoff"] for r in yoked_runs])),
                    "disc_payoff": float(np.mean([r["disc_payoff"] for r in yoked_runs])),
                    "runs": yoked_runs,
                },
            }

            if (i + 1) % 10 == 0:
                print(
                    f"[level5b-v2] {proto_name}: {i + 1}/{n_test} items done "
                    f"(proto {time.perf_counter() - t_p:.1f}s | total {time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    # 6. Aggregate summaries across all_80, split_A_40, split_B_40 for both protocols
    summaries = {}
    for proto_name, _ in protocols:
        summaries[proto_name] = {
            "all_80": summarize_subset(records, proto_name),
            "split_A_40": summarize_subset([r for r in records if r["split"] == "A"], proto_name),
            "split_B_40": summarize_subset([r for r in records if r["split"] == "B"], proto_name),
        }

    payload = {
        "experiment": "level5b_v2_whitebox_biofeedback_gemma4_12b",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "kv_cache_max_abs_diff": round(kv_diff, 6),
        "readout_layers": READOUT_LAYERS,
        "all_logged_layers": ALL_PHASE1_LAYERS,
        "cal_stats": {"mu": cal_mu, "sd": cal_sd},
        "layer_trajectory_auc": layer_trajectory,
        "summaries": summaries,
        "calibration_items": cal_items,
        "records": records,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ LEVEL 5B v2 WHITE-BOX SUMMARY ================", flush=True)
    print("Layer ROC-AUC trajectory (all_80):", json.dumps(layer_trajectory["all_80"]), flush=True)
    for proto_name, _ in protocols:
        print(f"\n--- PROTOCOL: {proto_name} (ALL n=80) ---", flush=True)
        print(json.dumps(summaries[proto_name]["all_80"], indent=2), flush=True)
        print(f"--- PROTOCOL: {proto_name} (SPLIT B brand-new n=40) ---", flush=True)
        print(json.dumps(summaries[proto_name]["split_B_40"]["arm_stats"], indent=2), flush=True)
        print(json.dumps(summaries[proto_name]["split_B_40"]["comparisons"]["real_vs_nomirror_exp"], indent=2), flush=True)
    print(f"\nSaved -> {OUT_JSON} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
