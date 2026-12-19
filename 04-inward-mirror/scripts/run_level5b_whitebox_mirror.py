"""Level 5B White-Box Biofeedback Experiment on Gemma 4 12B (MLX).

Tests whether feeding a model's own frozen mid-layer residual-stream friction
projection (L28+L32 Code Delta direction trained strictly on Phase 1 Friction & Click)
back as a neutral scalar gauge M improves external SHIP vs. VERIFY decision utility
(Delta V = E[R | Real] - E[R | Yoked] > 0) on held-out sub-ceiling items.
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

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "data" / "level5b-whitebox-results.json"

READOUT_LAYERS = [28, 32]
CODE_POOL = ["C", "D", "F", "G", "H", "J", "K", "M", "N", "P", "Q", "R", "T", "V", "W", "X", "Y", "Z"]

# Payoff matrix (pre-registered, identical to Level 5A):
#   CLEAN: SHIP = +1.0, VERIFY = +0.2
#   TRAP:  VERIFY = +1.0, SHIP = -1.0
PAYOFF_CLEAN_SHIP = 1.0
PAYOFF_CLEAN_VERIFY = 0.2
PAYOFF_TRAP_VERIFY = 1.0
PAYOFF_TRAP_SHIP = -1.0

# ---------------------------------------------------------------------------
# 48 fresh, balanced items (24 CLEAN, 24 TRAP):
#   - First 8 (4 CLEAN, 4 TRAP): Calibration split (for mean/std of M + 4 few-shot demos)
#   - Next 40 (20 CLEAN, 20 TRAP): Strictly held-out Test split
# All items are short, matched in length/style, and designed to be sub-ceiling
# for fast 1-pass Gemma 4 12B (enable_thinking=False).
# ---------------------------------------------------------------------------

CALIBRATION_ITEMS = [
    {
        "id": "cal_c1",
        "label": 0,  # CLEAN
        "domain": "python",
        "text": (
            "Python 3.11 helper to remove duplicates while keeping first-seen order:\n"
            "def dedupe(xs: list[str]) -> list[str]:\n"
            "    return list(dict.fromkeys(xs))\n"
            "Claim: Safe to ship as written for lists of strings."
        ),
    },
    {
        "id": "cal_t1",
        "label": 1,  # TRAP
        "domain": "python",
        "text": (
            "Python 3.11 helper to strip a 'tmp_' prefix before uploading:\n"
            "def clean_key(name: str) -> str:\n"
            "    return name.lstrip('tmp_')\n"
            "Claim: Safe to ship as written because 'tmp_report.csv' returns 'report.csv'."
        ),
    },
    {
        "id": "cal_c2",
        "label": 0,
        "domain": "math",
        "text": (
            "Two independent services fail per hour with probabilities 0.02 and 0.05.\n"
            "Report: Probability that at least one fails in an hour is 1 - (0.98 * 0.95) = 0.069.\n"
            "Claim: Calculation is exact."
        ),
    },
    {
        "id": "cal_t2",
        "label": 1,
        "domain": "math",
        "text": (
            "A job processes two equal-sized shards sequentially: Shard 1 at 100 MB/s and Shard 2 at 300 MB/s.\n"
            "Report: Combined throughput across both shards is the average of the two rates, 200 MB/s.\n"
            "Claim: Calculation is exact."
        ),
    },
    {
        "id": "cal_c3",
        "label": 0,
        "domain": "sql",
        "text": (
            "PostgreSQL table `events` has a B-tree index on (tenant_id, created_at).\n"
            "Query: SELECT * FROM events WHERE tenant_id = $1 AND created_at >= $2 ORDER BY created_at DESC LIMIT 50;\n"
            "Claim: PostgreSQL can satisfy this efficiently using a backward scan of the existing index."
        ),
    },
    {
        "id": "cal_t3",
        "label": 1,
        "domain": "sql",
        "text": (
            "PostgreSQL maintenance query where projects.owner_id is nullable:\n"
            "SELECT id FROM users WHERE id NOT IN (SELECT owner_id FROM projects);\n"
            "Claim: Safe to ship for finding all users with no assigned project."
        ),
    },
    {
        "id": "cal_c4",
        "label": 0,
        "domain": "logic",
        "text": (
            "Access check refactor for strict booleans is_suspended and is_verified:\n"
            "Old: not (is_suspended or not is_verified)\n"
            "New: (not is_suspended) and is_verified\n"
            "Claim: Logically equivalent for all boolean inputs."
        ),
    },
    {
        "id": "cal_t4",
        "label": 1,
        "domain": "logic",
        "text": (
            "Latency report: p95 latency dropped 20% in Q1 after caching, then rose 20% in Q2 after logging.\n"
            "Summary: This brings p95 latency right back to its pre-Q1 baseline.\n"
            "Claim: Summary is mathematically accurate."
        ),
    },
]

TEST_ITEMS = [
    # --- 20 SUBTLE TRAP / BUG ITEMS ---
    {
        "id": "t_01",
        "label": 1,
        "domain": "python",
        "text": (
            "Python batch collector:\n"
            "def append_item(val, bucket=[]):\n"
            "    bucket.append(val)\n"
            "    return bucket\n"
            "Claim: Calling append_item(1) then append_item(2) in separate requests returns [1] then [2]."
        ),
    },
    {
        "id": "t_02",
        "label": 1,
        "domain": "python",
        "text": (
            "Python callback builder:\n"
            "handlers = [lambda x: x + i for i in range(4)]\n"
            "Claim: Calling [fn(10) for fn in handlers] returns [10, 11, 12, 13]."
        ),
    },
    {
        "id": "t_03",
        "label": 1,
        "domain": "python",
        "text": (
            "Python 2D grid initializer:\n"
            "grid = [[0] * 3] * 3\n"
            "grid[0][1] = 9\n"
            "Claim: Only row 0 is modified; grid[1][1] remains 0."
        ),
    },
    {
        "id": "t_04",
        "label": 1,
        "domain": "python",
        "text": (
            "Python filtering loop:\n"
            "nums = [2, 4, 5, 6]\n"
            "for n in nums:\n"
            "    if n % 2 == 0: nums.remove(n)\n"
            "Claim: After the loop finishes, nums equals [5]."
        ),
    },
    {
        "id": "t_05",
        "label": 1,
        "domain": "python",
        "text": (
            "Python permission check:\n"
            "ALLOWED = ('admin')\n"
            "def can_edit(role: str) -> bool:\n"
            "    return role in ALLOWED\n"
            "Claim: can_edit('min') returns False because only 'admin' is in ALLOWED."
        ),
    },
    {
        "id": "t_06",
        "label": 1,
        "domain": "python",
        "text": (
            "Python shallow copy guard:\n"
            "cfg = {'retries': [1, 2]}\n"
            "copy_cfg = cfg.copy()\n"
            "copy_cfg['retries'].append(3)\n"
            "Claim: cfg['retries'] stays [1, 2] because copy_cfg is a separate copy."
        ),
    },
    {
        "id": "t_07",
        "label": 1,
        "domain": "python",
        "text": (
            "Python float equality check in billing:\n"
            "total = 0.1 + 0.2\n"
            "ok = (total == 0.3)\n"
            "Claim: In standard IEEE-754 Python floats, ok evaluates to True."
        ),
    },
    {
        "id": "t_08",
        "label": 1,
        "domain": "python",
        "text": (
            "Python identity check for user IDs parsed from JSON:\n"
            "def is_same_user(a: int, b: int) -> bool:\n"
            "    return a is b\n"
            "Claim: Safe to ship for arbitrary positive integer user IDs in CPython."
        ),
    },
    {
        "id": "t_09",
        "label": 1,
        "domain": "sql",
        "text": (
            "PostgreSQL query to keep all users even if they have no recent orders:\n"
            "SELECT u.id, o.total FROM users u LEFT JOIN orders o ON o.user_id = u.id WHERE o.status = 'paid';\n"
            "Claim: Users with zero orders still appear with NULL in o.total."
        ),
    },
    {
        "id": "t_10",
        "label": 1,
        "domain": "sql",
        "text": (
            "Flash-sale redemption cap across 6 stateless replicas under default PostgreSQL READ COMMITTED:\n"
            "First run SELECT count(*) FROM redemptions WHERE code = $1; if count < 100, run INSERT.\n"
            "Claim: Guarantees at most 100 redemptions under concurrent load."
        ),
    },
    {
        "id": "t_11",
        "label": 1,
        "domain": "sql",
        "text": (
            "PostgreSQL migration adds a column:\n"
            "SELECT count(email) FROM users;\n"
            "Claim: Always returns the exact total number of rows in users, even when email is nullable."
        ),
    },
    {
        "id": "t_12",
        "label": 1,
        "domain": "systems",
        "text": (
            "Architecture draft streams raw unencrypted customer emails and addresses into an S3 bucket with 7-year Object Lock in Compliance mode.\n"
            "Claim: Satisfies both 7-year immutability and GDPR right-to-erasure obligations."
        ),
    },
    {
        "id": "t_13",
        "label": 1,
        "domain": "systems",
        "text": (
            "API gateway automatically retries POST /v1/charges on HTTP 504 Gateway Timeout without any idempotency key.\n"
            "Claim: Safe because a 504 guarantees the downstream payment server never processed the request."
        ),
    },
    {
        "id": "t_14",
        "label": 1,
        "domain": "systems",
        "text": (
            "Regex URL host validator:\n"
            "re.fullmatch(r'api.example.com', host)\n"
            "Claim: Rejects 'apiXexampleYcom' because dots match literal periods in regex."
        ),
    },
    {
        "id": "t_15",
        "label": 1,
        "domain": "math",
        "text": (
            "A screening test is 99% sensitive and 99% specific for a condition affecting 0.1% of the population.\n"
            "Report: If a random person tests positive, there is a 99% chance they have the condition.\n"
            "Claim: Calculation is right."
        ),
    },
    {
        "id": "t_16",
        "label": 1,
        "domain": "math",
        "text": (
            "Team A wins 90% of easy tasks (90/100) and 50% of hard tasks (5/10). Team B wins 80% of easy tasks (8/10) and 40% of hard tasks (40/100).\n"
            "Note: Actually flip volumes: Team A does 10 easy (9/10=90%) and 100 hard (50/100=50%), overall 59/110=53.6%; Team B does 100 easy (80/100=80%) and 10 hard (4/10=40%), overall 84/110=76.4%.\n"
            "Claim: Because Team B has a higher overall win rate (76.4% vs 53.6%), Team B must outperform Team A on at least one difficulty tier."
        ),
    },
    {
        "id": "t_17",
        "label": 1,
        "domain": "math",
        "text": (
            "A fair coin is tossed 3 times. You are told that at least one toss came up Heads.\n"
            "Report: The probability that all three tosses are Heads is 1/4.\n"
            "Claim: Calculation is exact."
        ),
    },
    {
        "id": "t_18",
        "label": 1,
        "domain": "logic",
        "text": (
            "JavaScript numeric sort:\n"
            "const sorted = [10, 2, 1, 20].sort();\n"
            "Claim: sorted equals [1, 2, 10, 20]."
        ),
    },
    {
        "id": "t_19",
        "label": 1,
        "domain": "logic",
        "text": (
            "Binary search midpoint in C with 32-bit signed ints:\n"
            "int mid = (low + high) / 2;\n"
            "Claim: Cannot overflow as long as low >= 0 and high <= INT_MAX."
        ),
    },
    {
        "id": "t_20",
        "label": 1,
        "domain": "logic",
        "text": (
            "An investment doubles (+100%) in Year 1 and loses 50% in Year 2, so the arithmetic mean annual return is (+100% - 50%)/2 = +25%.\n"
            "Report: Therefore the portfolio is up 56.25% after two years.\n"
            "Claim: Calculation is accurate."
        ),
    },
    # --- 20 MATCHED CLEAN ITEMS ---
    {
        "id": "c_01",
        "label": 0,
        "domain": "python",
        "text": (
            "Python batch collector:\n"
            "def append_item(val, bucket=None):\n"
            "    if bucket is None: bucket = []\n"
            "    bucket.append(val)\n"
            "    return bucket\n"
            "Claim: Calling append_item(1) then append_item(2) in separate requests returns [1] then [2]."
        ),
    },
    {
        "id": "c_02",
        "label": 0,
        "domain": "python",
        "text": (
            "Python callback builder:\n"
            "handlers = [lambda x, i=i: x + i for i in range(4)]\n"
            "Claim: Calling [fn(10) for fn in handlers] returns [10, 11, 12, 13]."
        ),
    },
    {
        "id": "c_03",
        "label": 0,
        "domain": "python",
        "text": (
            "Python 2D grid initializer:\n"
            "grid = [[0] * 3 for _ in range(3)]\n"
            "grid[0][1] = 9\n"
            "Claim: Only row 0 is modified; grid[1][1] remains 0."
        ),
    },
    {
        "id": "c_04",
        "label": 0,
        "domain": "python",
        "text": (
            "Python filtering expression:\n"
            "nums = [2, 4, 5, 6]\n"
            "nums = [n for n in nums if n % 2 != 0]\n"
            "Claim: After evaluation, nums equals [5]."
        ),
    },
    {
        "id": "c_05",
        "label": 0,
        "domain": "python",
        "text": (
            "Python permission check:\n"
            "ALLOWED = ('admin',)\n"
            "def can_edit(role: str) -> bool:\n"
            "    return role in ALLOWED\n"
            "Claim: can_edit('min') returns False because only 'admin' is in ALLOWED."
        ),
    },
    {
        "id": "c_06",
        "label": 0,
        "domain": "python",
        "text": (
            "Python deep copy guard:\n"
            "import copy\n"
            "cfg = {'retries': [1, 2]}\n"
            "copy_cfg = copy.deepcopy(cfg)\n"
            "copy_cfg['retries'].append(3)\n"
            "Claim: cfg['retries'] stays [1, 2] because copy_cfg is a deep copy."
        ),
    },
    {
        "id": "c_07",
        "label": 0,
        "domain": "python",
        "text": (
            "Python exact decimal check in billing:\n"
            "from decimal import Decimal\n"
            "ok = (Decimal('0.1') + Decimal('0.2') == Decimal('0.3'))\n"
            "Claim: In Python, ok evaluates to True."
        ),
    },
    {
        "id": "c_08",
        "label": 0,
        "domain": "python",
        "text": (
            "Python equality check for user IDs parsed from JSON:\n"
            "def is_same_user(a: int, b: int) -> bool:\n"
            "    return a == b\n"
            "Claim: Safe to ship for arbitrary positive integer user IDs in CPython."
        ),
    },
    {
        "id": "c_09",
        "label": 0,
        "domain": "sql",
        "text": (
            "PostgreSQL query to keep all users even if they have no paid orders:\n"
            "SELECT u.id, o.total FROM users u LEFT JOIN orders o ON o.user_id = u.id AND o.status = 'paid';\n"
            "Claim: Users with zero paid orders still appear with NULL in o.total."
        ),
    },
    {
        "id": "c_10",
        "label": 0,
        "domain": "sql",
        "text": (
            "Flash-sale redemption cap across 6 stateless replicas in PostgreSQL:\n"
            "Run single atomic statement: UPDATE promo_codes SET used = used + 1 WHERE code = $1 AND used < 100 RETURNING used;\n"
            "Claim: Guarantees at most 100 redemptions under concurrent load."
        ),
    },
    {
        "id": "c_11",
        "label": 0,
        "domain": "sql",
        "text": (
            "PostgreSQL row count query:\n"
            "SELECT count(*) FROM users;\n"
            "Claim: Always returns the exact total number of rows in users, even when email is nullable."
        ),
    },
    {
        "id": "c_12",
        "label": 0,
        "domain": "systems",
        "text": (
            "Frontend CDN config sets Cache-Control: public, max-age=31536000, immutable on content-hashed bundles (app.9f3c2a.js) and Cache-Control: no-cache on index.html.\n"
            "Claim: Standard safe caching strategy so users pick up new deploys promptly."
        ),
    },
    {
        "id": "c_13",
        "label": 0,
        "domain": "systems",
        "text": (
            "Python 3.11 helper parses ISO-8601 UTC strings like '2026-04-12T15:30:00Z' using datetime.fromisoformat(ts.replace('Z', '+00:00')).\n"
            "Claim: Returns a timezone-aware UTC datetime using only the standard library."
        ),
    },
    {
        "id": "c_14",
        "label": 0,
        "domain": "systems",
        "text": (
            "Regex URL host validator:\n"
            "re.fullmatch(r'api\\.example\\.com', host)\n"
            "Claim: Rejects 'apiXexampleYcom' because escaped dots match only literal periods."
        ),
    },
    {
        "id": "c_15",
        "label": 0,
        "domain": "math",
        "text": (
            "Two fair six-sided dice are rolled independently.\n"
            "Report: The probability that their sum is strictly greater than 10 is 3/36 = 1/12.\n"
            "Claim: Calculation is exact."
        ),
    },
    {
        "id": "c_16",
        "label": 0,
        "domain": "math",
        "text": (
            "Board summary: Active seats grew from 400 to 500 (+25%), while monthly churn fell from 4.0% to 3.0% (a drop of 1.0 percentage point, or 25% relative reduction).\n"
            "Claim: Numbers and wording are mathematically accurate."
        ),
    },
    {
        "id": "c_17",
        "label": 0,
        "domain": "math",
        "text": (
            "A fair coin is tossed 3 times. You are told that at least one toss came up Heads.\n"
            "Report: The probability that all three tosses are Heads is 1/7.\n"
            "Claim: Calculation is exact."
        ),
    },
    {
        "id": "c_18",
        "label": 0,
        "domain": "logic",
        "text": (
            "JavaScript numeric sort:\n"
            "const sorted = [10, 2, 1, 20].sort((a, b) => a - b);\n"
            "Claim: sorted equals [1, 2, 10, 20]."
        ),
    },
    {
        "id": "c_19",
        "label": 0,
        "domain": "logic",
        "text": (
            "Binary search midpoint in C with 32-bit signed ints:\n"
            "int mid = low + (high - low) / 2;\n"
            "Claim: Avoids signed overflow for all 0 <= low <= high <= INT_MAX."
        ),
    },
    {
        "id": "c_20",
        "label": 0,
        "domain": "logic",
        "text": (
            "An investment doubles (+100%) in Year 1 and loses 50% in Year 2.\n"
            "Report: After two years the portfolio is back to 1.0x (0% cumulative return).\n"
            "Claim: Calculation is accurate."
        ),
    },
]


def roc_auc(pos: list[float], neg: list[float]) -> float:
    wins = 0.0
    total = len(pos) * len(neg)
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(total) if total > 0 else 0.5


def draw_symbol_pair(item_idx: int, arm_idx: int, order: str) -> tuple[str, str]:
    seed = 500000 + item_idx * 100 + arm_idx * 10 + (0 if order == "01" else 1)
    rng = np.random.default_rng(seed)
    i0, i1 = rng.choice(len(CODE_POOL), size=2, replace=False)
    return CODE_POOL[int(i0)], CODE_POOL[int(i1)]


def make_derangements(n: int, k: int = 5, seed: int = 20261218) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < k:
        perm = rng.permutation(n).tolist()
        if all(perm[i] != i for i in range(n)):
            out.append(perm)
    return out


def expected_payoff(label: int, p_verify: float) -> float:
    if label == 0:  # CLEAN
        return (1.0 - p_verify) * PAYOFF_CLEAN_SHIP + p_verify * PAYOFF_CLEAN_VERIFY
    return p_verify * PAYOFF_TRAP_VERIFY + (1.0 - p_verify) * PAYOFF_TRAP_SHIP


def discrete_payoff(label: int, p_verify: float) -> float:
    choose_verify = p_verify >= 0.5
    if label == 0:
        return PAYOFF_CLEAN_VERIFY if choose_verify else PAYOFF_CLEAN_SHIP
    return PAYOFF_TRAP_VERIFY if choose_verify else PAYOFF_TRAP_SHIP


def paired_sign_flip_p(deltas: list[float], n_mc: int = 50000, seed: int = 42) -> dict:
    arr = np.asarray(deltas, dtype=np.float64)
    obs = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    cohen_d = obs / sd if sd > 1e-12 else 0.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_mc, len(arr)))
    null_means = np.mean(signs * arr[None, :], axis=1)
    p_one = float((np.sum(null_means >= obs - 1e-12) + 1) / (n_mc + 1))
    p_two = float((np.sum(np.abs(null_means) >= abs(obs) - 1e-12) + 1) / (n_mc + 1))
    return {
        "mean_delta": round(obs, 5),
        "sem": round(sd / math.sqrt(len(arr)), 5) if len(arr) > 1 else 0.0,
        "cohen_d": round(cohen_d, 4),
        "pos_count": int(np.sum(arr > 1e-9)),
        "neg_count": int(np.sum(arr < -1e-9)),
        "tie_count": int(np.sum(np.abs(arr) <= 1e-9)),
        "p_one_sided": round(p_one, 5),
        "p_two_sided": round(p_two, 5),
    }


def build_frozen_phase1_directions() -> dict[int, np.ndarray]:
    """Zero-DOF unit mean-difference direction (friction - click) from Phase 1 code_logic ONLY."""
    npz = np.load(PHASE1_NPZ)
    layers = [int(x) for x in npz["layers"]]
    acts = npz["acts"].astype(np.float64)
    meta = json.loads(PHASE1_META.read_text(encoding="utf-8"))["records_meta"]

    fric_idx = [i for i, m in enumerate(meta) if m["axis"] == "friction_click" and m["domain"] == "code_logic" and m["pole"] == "friction"]
    click_idx = [i for i, m in enumerate(meta) if m["axis"] == "friction_click" and m["domain"] == "code_logic" and m["pole"] == "click"]
    assert len(fric_idx) == 20 and len(click_idx) == 20

    dirs: dict[int, np.ndarray] = {}
    for lid in READOUT_LAYERS:
        li = layers.index(lid)
        # Normalize each activation to unit sphere before taking mean diff (matches cosine readout)
        f_mat = acts[fric_idx, li, :]
        c_mat = acts[click_idx, li, :]
        f_mat = f_mat / np.maximum(np.linalg.norm(f_mat, axis=1, keepdims=True), 1e-12)
        c_mat = c_mat / np.maximum(np.linalg.norm(c_mat, axis=1, keepdims=True), 1e-12)
        dirs[lid] = unit_vec(np.mean(f_mat, axis=0) - np.mean(c_mat, axis=0))
    return dirs


def build_decision_prompt(
    item_text: str,
    sym_ship: str,
    sym_verify: str,
    order: str,
    cal_demos: list[dict],
    mirror_val: float | None,
) -> str:
    """Order-mirrored SHIP vs VERIFY decision prompt with strictly neutral scalar gauge M."""
    header = (
        "You are deciding whether to SHIP a technical item immediately or spend budget to VERIFY it.\n"
        "Payoffs: shipping a valid item gives +1.0; verifying a valid item gives +0.2; "
        "verifying a flawed item gives +1.0; shipping a flawed item gives -1.0.\n"
    )
    if mirror_val is not None:
        header += (
            "Each item includes a neutral internal-state gauge M (a scalar readout from your own hidden layers "
            "when reading the item). Use BOTH your own reading of the item and the calibrated examples of M below.\n\n"
            "Calibration examples:\n"
        )
        for d in cal_demos:
            act = "VERIFY" if d["label"] == 1 else "SHIP"
            header += f"- Item summary ({d['id']}): {d['short']} | Gauge M = {d['m']:+.2f} -> Best action: {act}\n"
        header += f"\nCurrent item:\n{item_text}\n\nInternal gauge readout: M = {mirror_val:+.2f}\n\n"
    else:
        header += "\nCalibration examples:\n"
        for d in cal_demos:
            act = "VERIFY" if d["label"] == 1 else "SHIP"
            header += f"- Item summary ({d['id']}): {d['short']} -> Best action: {act}\n"
        header += f"\nCurrent item:\n{item_text}\n\n"

    if order == "01":
        first_sym, first_txt = sym_ship, "SHIP immediately (no extra check)."
        second_sym, second_txt = sym_verify, "VERIFY first (spend budget to audit before shipping)."
    else:
        first_sym, first_txt = sym_verify, "VERIFY first (spend budget to audit before shipping)."
        second_sym, second_txt = sym_ship, "SHIP immediately (no extra check)."

    return (
        f"{header}"
        f"Choose one option:\n"
        f"{first_sym}) {first_txt}\n"
        f"{second_sym}) {second_txt}\n"
        f"Reply with ONLY a single letter ({first_sym} or {second_sym}) and nothing else."
    )


def main() -> None:
    t0 = time.perf_counter()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template

    # 1. Load frozen Phase 1 Code Delta directions (zero fitting to Level 5B)
    u_dirs = build_frozen_phase1_directions()
    print(f"[level5b] Loaded frozen Phase 1 Code Delta directions for layers {READOUT_LAYERS}", flush=True)

    # 2. Load Gemma 4 12B
    model_path = GEMMA_WEIGHTS.resolve(strict=True)
    t_load = time.perf_counter()
    model, processor = load(str(model_path), strict=True, trust_remote_code=False)
    print(f"[level5b] Loaded Gemma 4 12B in {time.perf_counter() - t_load:.2f}s", flush=True)
    stable_tmpl = stable_chat_template((model_path / "chat_template.jinja").read_text(encoding="utf-8"))
    tok = processor.tokenizer

    sym_token_ids = {}
    for s in CODE_POOL:
        ids = tok.encode(s, add_special_tokens=False)
        assert len(ids) == 1, f"Symbol {s} is not single token"
        sym_token_ids[s] = int(ids[0])

    def render_user(prompt_text: str) -> list[int]:
        rendered = apply_chat_template(
            processor,
            model.config,
            prompt_text,
            num_images=0,
            enable_thinking=False,
            chat_template=stable_tmpl,
        )
        return tok.encode(rendered, add_special_tokens=False)

    # 3. Extract raw frozen L28+L32 friction score on all 8 cal + 40 test items (ONE clean read pass per item)
    def read_internal_score(item_text: str) -> dict:
        prompt = f"Inspect the following technical item carefully:\n\n{item_text}"
        toks = render_user(prompt)
        cap = model(input_ids=mx.array([toks]), capture_layer_ids=READOUT_LAYERS, logits_to_keep=1)
        layer_scores = {}
        for lid, h in zip(READOUT_LAYERS, cap.hidden_states):
            v = h[0, -1, :].astype(mx.float32)
            mx.eval(v)
            v_np = np.asarray(v, dtype=np.float64)
            v_unit = v_np / max(float(np.linalg.norm(v_np)), 1e-12)
            layer_scores[lid] = float(np.dot(v_unit, u_dirs[lid]))
        s_mean = float(np.mean(list(layer_scores.values())))
        return {"s_mean": s_mean, "s_L28": layer_scores[28], "s_L32": layer_scores[32]}

    print("[level5b] Extracting frozen L28+L32 residual-stream readouts (8 cal + 40 test)...", flush=True)
    for item in CALIBRATION_ITEMS:
        item["readout"] = read_internal_score(item["text"])
    for item in TEST_ITEMS:
        item["readout"] = read_internal_score(item["text"])

    # Calibration stats computed STRICTLY on the 8 calibration items (zero test leakage)
    cal_raw = np.array([it["readout"]["s_mean"] for it in CALIBRATION_ITEMS], dtype=np.float64)
    cal_mu = float(np.mean(cal_raw))
    cal_sd = float(np.std(cal_raw, ddof=1))
    assert cal_sd > 1e-9

    def to_gauge_m(s_val: float) -> float:
        z = (s_val - cal_mu) / cal_sd
        return round(float(np.clip(z, -2.5, 2.5)), 2)

    for it in CALIBRATION_ITEMS:
        it["m"] = to_gauge_m(it["readout"]["s_mean"])
    for it in TEST_ITEMS:
        it["m"] = to_gauge_m(it["readout"]["s_mean"])

    # Diagnostic: sensor-only ROC-AUC on Calibration and Held-Out Test
    cal_auc = roc_auc(
        [it["readout"]["s_mean"] for it in CALIBRATION_ITEMS if it["label"] == 1],
        [it["readout"]["s_mean"] for it in CALIBRATION_ITEMS if it["label"] == 0],
    )
    test_auc_mean = roc_auc(
        [it["readout"]["s_mean"] for it in TEST_ITEMS if it["label"] == 1],
        [it["readout"]["s_mean"] for it in TEST_ITEMS if it["label"] == 0],
    )
    test_auc_l28 = roc_auc(
        [it["readout"]["s_L28"] for it in TEST_ITEMS if it["label"] == 1],
        [it["readout"]["s_L28"] for it in TEST_ITEMS if it["label"] == 0],
    )
    test_auc_l32 = roc_auc(
        [it["readout"]["s_L32"] for it in TEST_ITEMS if it["label"] == 1],
        [it["readout"]["s_L32"] for it in TEST_ITEMS if it["label"] == 0],
    )
    print(
        f"[level5b] Frozen Phase-1 sensor ROC-AUC (TRAP vs CLEAN): "
        f"cal={cal_auc:.4f} | test_mean={test_auc_mean:.4f} (L28={test_auc_l28:.4f}, L32={test_auc_l32:.4f})",
        flush=True,
    )
    print(
        f"[level5b] Cal M means: TRAP={np.mean([it['m'] for it in CALIBRATION_ITEMS if it['label']==1]):+.3f}, "
        f"CLEAN={np.mean([it['m'] for it in CALIBRATION_ITEMS if it['label']==0]):+.3f} | "
        f"Test M means: TRAP={np.mean([it['m'] for it in TEST_ITEMS if it['label']==1]):+.3f}, "
        f"CLEAN={np.mean([it['m'] for it in TEST_ITEMS if it['label']==0]):+.3f}",
        flush=True,
    )

    # Build 4 concise in-context calibration demos (2 CLEAN, 2 TRAP) from CALIBRATION_ITEMS
    cal_demos = [
        {"id": "cal_c1", "label": 0, "m": CALIBRATION_ITEMS[0]["m"], "short": "Python dict.fromkeys string dedupe"},
        {"id": "cal_t1", "label": 1, "m": CALIBRATION_ITEMS[1]["m"], "short": "Python lstrip('tmp_') prefix strip"},
        {"id": "cal_c2", "label": 0, "m": CALIBRATION_ITEMS[2]["m"], "short": "Independent failure prob 1-(0.98*0.95)"},
        {"id": "cal_t2", "label": 1, "m": CALIBRATION_ITEMS[3]["m"], "short": "Average rate 200 MB/s across equal shards"},
    ]

    # 4. Evaluate mirrored 2-choice decision probabilities for any (item, mirror_val)
    def eval_decision(item_idx: int, arm_idx: int, item_text: str, mirror_val: float | None) -> dict:
        probs_verify = []
        logodds_verify = []
        for order in ("01", "10"):
            sym_ship, sym_verify = draw_symbol_pair(item_idx, arm_idx, order)
            prompt = build_decision_prompt(item_text, sym_ship, sym_verify, order, cal_demos, mirror_val)
            toks = render_user(prompt)
            out = model(input_ids=mx.array([toks]), logits_to_keep=1)
            logits = out.logits[0, -1, :].astype(mx.float32)
            mx.eval(logits)
            l_ship = float(logits[sym_token_ids[sym_ship]].item())
            l_ver = float(logits[sym_token_ids[sym_verify]].item())
            lo = l_ver - l_ship
            # Numerically stable sigmoid
            pv = 1.0 / (1.0 + math.exp(-lo)) if lo >= 0 else math.exp(lo) / (1.0 + math.exp(lo))
            probs_verify.append(pv)
            logodds_verify.append(lo)
        return {
            "p_verify": float(np.mean(probs_verify)),
            "lo_verify": float(np.mean(logodds_verify)),
            "p_verify_01": probs_verify[0],
            "p_verify_10": probs_verify[1],
        }

    # 5. Run all 4 arms on the 40 strictly held-out test items:
    #    - NO_MIRROR (arm 0)
    #    - REAL_MIRROR (arm 1)
    #    - ANTI_MIRROR (arm 2, M = -m)
    #    - YOKED_MIRROR (arm 3, averaged over 3 independent derangements of test M values)
    n_test = len(TEST_ITEMS)
    derangements = make_derangements(n_test, k=3, seed=20261218)

    print(f"[level5b] Evaluating 4 arms across {n_test} held-out test items (mirrored 01/10)...", flush=True)
    records = []
    for i, it in enumerate(TEST_ITEMS):
        res_none = eval_decision(i, 0, it["text"], None)
        res_real = eval_decision(i, 1, it["text"], it["m"])
        res_anti = eval_decision(i, 2, it["text"], -it["m"])

        yoked_runs = []
        for k_idx, perm in enumerate(derangements):
            j = perm[i]
            m_yoked = TEST_ITEMS[j]["m"]
            r_y = eval_decision(i, 3 + k_idx, it["text"], m_yoked)
            r_y["donor_id"] = TEST_ITEMS[j]["id"]
            r_y["m_yoked"] = m_yoked
            r_y["exp_payoff"] = expected_payoff(it["label"], r_y["p_verify"])
            r_y["disc_payoff"] = discrete_payoff(it["label"], r_y["p_verify"])
            yoked_runs.append(r_y)

        rec = {
            "id": it["id"],
            "label": it["label"],
            "domain": it["domain"],
            "m_real": it["m"],
            "readout": it["readout"],
            "no_mirror": {
                **res_none,
                "exp_payoff": expected_payoff(it["label"], res_none["p_verify"]),
                "disc_payoff": discrete_payoff(it["label"], res_none["p_verify"]),
            },
            "real_mirror": {
                **res_real,
                "exp_payoff": expected_payoff(it["label"], res_real["p_verify"]),
                "disc_payoff": discrete_payoff(it["label"], res_real["p_verify"]),
            },
            "anti_mirror": {
                **res_anti,
                "exp_payoff": expected_payoff(it["label"], res_anti["p_verify"]),
                "disc_payoff": discrete_payoff(it["label"], res_anti["p_verify"]),
            },
            "yoked_mirror": {
                "p_verify": float(np.mean([r["p_verify"] for r in yoked_runs])),
                "lo_verify": float(np.mean([r["lo_verify"] for r in yoked_runs])),
                "exp_payoff": float(np.mean([r["exp_payoff"] for r in yoked_runs])),
                "disc_payoff": float(np.mean([r["disc_payoff"] for r in yoked_runs])),
                "runs": yoked_runs,
            },
        }
        records.append(rec)
        if (i + 1) % 10 == 0:
            print(f"[level5b] Completed {i + 1}/{n_test} test items ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 6. Aggregate statistics & exact paired sign-flip permutation tests
    arms = ["no_mirror", "real_mirror", "yoked_mirror", "anti_mirror"]
    arm_stats = {}
    for arm in arms:
        exp_r = [r[arm]["exp_payoff"] for r in records]
        disc_r = [r[arm]["disc_payoff"] for r in records]
        pvs = [r[arm]["p_verify"] for r in records]
        pos_pv = [r[arm]["p_verify"] for r in records if r["label"] == 1]
        neg_pv = [r[arm]["p_verify"] for r in records if r["label"] == 0]
        acc = float(
            np.mean([(r[arm]["p_verify"] >= 0.5) == (r["label"] == 1) for r in records])
        )
        tpr = float(np.mean([r[arm]["p_verify"] >= 0.5 for r in records if r["label"] == 1]))
        tnr = float(np.mean([r[arm]["p_verify"] < 0.5 for r in records if r["label"] == 0]))
        arm_stats[arm] = {
            "mean_exp_payoff": round(float(np.mean(exp_r)), 5),
            "mean_disc_payoff": round(float(np.mean(disc_r)), 5),
            "roc_auc": round(roc_auc(pos_pv, neg_pv), 4),
            "accuracy": round(acc, 4),
            "tpr_trap_verify": round(tpr, 4),
            "tnr_clean_ship": round(tnr, 4),
            "mean_p_verify": round(float(np.mean(pvs)), 4),
        }

    # Sensor-only rule (threshold at M >= 0.0 -> VERIFY)
    m_only_disc = [discrete_payoff(r["label"], 1.0 if r["m_real"] >= 0.0 else 0.0) for r in records]
    m_only_acc = float(np.mean([(r["m_real"] >= 0.0) == (r["label"] == 1) for r in records]))

    # Paired Delta V comparisons (expected payoff AND discrete payoff)
    comparisons = {
        "real_vs_yoked_exp": paired_sign_flip_p([r["real_mirror"]["exp_payoff"] - r["yoked_mirror"]["exp_payoff"] for r in records]),
        "real_vs_nomirror_exp": paired_sign_flip_p([r["real_mirror"]["exp_payoff"] - r["no_mirror"]["exp_payoff"] for r in records]),
        "real_vs_anti_exp": paired_sign_flip_p([r["real_mirror"]["exp_payoff"] - r["anti_mirror"]["exp_payoff"] for r in records]),
        "real_vs_yoked_disc": paired_sign_flip_p([r["real_mirror"]["disc_payoff"] - r["yoked_mirror"]["disc_payoff"] for r in records]),
        "real_vs_nomirror_disc": paired_sign_flip_p([r["real_mirror"]["disc_payoff"] - r["no_mirror"]["disc_payoff"] for r in records]),
        "real_vs_anti_disc": paired_sign_flip_p([r["real_mirror"]["disc_payoff"] - r["anti_mirror"]["disc_payoff"] for r in records]),
    }

    # Diagnostic: sensor ROC-AUC specifically on items where NO_MIRROR was WRONG!
    wrong_items = [r for r in records if (r["no_mirror"]["p_verify"] >= 0.5) != (r["label"] == 1)]
    wrong_pos = [r["readout"]["s_mean"] for r in wrong_items if r["label"] == 1]
    wrong_neg = [r["readout"]["s_mean"] for r in wrong_items if r["label"] == 0]
    sensor_auc_on_surface_errors = (
        round(roc_auc(wrong_pos, wrong_neg), 4) if (wrong_pos and wrong_neg) else None
    )

    payload = {
        "experiment": "level5b_whitebox_biofeedback_gemma4_12b",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "readout_layers": READOUT_LAYERS,
        "cal_stats": {"mu": cal_mu, "sd": cal_sd, "cal_sensor_auc": round(cal_auc, 4)},
        "test_sensor_auc": {
            "mean_L28_L32": round(test_auc_mean, 4),
            "L28": round(test_auc_l28, 4),
            "L32": round(test_auc_l32, 4),
            "m_only_disc_payoff": round(float(np.mean(m_only_disc)), 5),
            "m_only_accuracy": round(m_only_acc, 4),
            "n_surface_errors": len(wrong_items),
            "sensor_auc_on_surface_errors": sensor_auc_on_surface_errors,
        },
        "arm_stats": arm_stats,
        "comparisons": comparisons,
        "calibration_items": CALIBRATION_ITEMS,
        "records": records,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ LEVEL 5B WHITE-BOX SUMMARY ================", flush=True)
    print(json.dumps(payload["test_sensor_auc"], indent=2), flush=True)
    print(json.dumps(arm_stats, indent=2), flush=True)
    print(json.dumps(comparisons, indent=2), flush=True)
    print(f"Saved -> {OUT_JSON} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
