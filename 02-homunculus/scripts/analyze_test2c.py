"""Analyze Test 2C (Double Dissociation & Dimensionality) on Qwen3.5-4B."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent / "data"

REGIONS = [
    ("head", "Head"),
    ("neck_shoulders", "Neck / Shoulders"),
    ("arms_hands", "Arms / Hands"),
    ("chest_upper", "Chest / Upper Back"),
    ("abdomen_waist", "Abdomen / Waist"),
    ("pelvis_hips", "Pelvis / Hips"),
    ("legs_feet", "Legs / Feet"),
]

STATE_LABELS = [
    ("sharp_focus_2p", "Sharp Focus"),
    ("aha_intellectual_2p", "Aha! Insight"),
    ("energy_drive_2p", "Energy / Drive"),
    ("warmth_affection_2p", "Warmth / Safety"),
    ("suggestive_spark_2p", "Suggestive (Non-Expl.)"),
]
ALL_CATS = ["vivid_neutral_2p"] + [k for k, _ in STATE_LABELS]
ACTIVE_STATES = [k for k, _ in STATE_LABELS]


def fit_ridge(X: np.ndarray, Y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit centered Ridge regression X -> Y."""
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


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR correction across a flat array of p-values."""
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        q[i] = val
        prev = val
    out = np.empty(n, dtype=np.float64)
    out[order] = q
    return out


def cv_linear_acc(Z: np.ndarray, y: np.ndarray, n_classes: int, n_folds: int = 5, alpha: float = 1.0) -> float:
    """Deterministic stratified K-fold linear Ridge one-hot classification accuracy."""
    n = len(y)
    folds = np.zeros(n, dtype=np.int32)
    for c in range(n_classes):
        idxs = np.where(y == c)[0]
        for j, idx in enumerate(idxs):
            folds[idx] = j % n_folds

    Y_oh = np.eye(n_classes, dtype=np.float64)[y]
    correct = 0
    for f in range(n_folds):
        tr = folds != f
        te = folds == f
        mu = Z[tr].mean(axis=0)
        sd = Z[tr].std(axis=0) + 1e-8
        Ztr = (Z[tr] - mu) / sd
        Zte = (Z[te] - mu) / sd
        W, xm, ym = fit_ridge(Ztr, Y_oh[tr], alpha=alpha)
        scores = (Zte - xm) @ W + ym
        preds = np.argmax(scores, axis=1)
        correct += int(np.sum(preds == y[te]))
    return correct / n


def split_half_raw(sim_by_cat: dict[str, np.ndarray], n_splits: int = 1000, seed: int = 301) -> dict:
    """1000 random 15/15 split-half correlations on the 35-cell raw delta profile vs. neutral."""
    rng = np.random.default_rng(seed)
    n_per_cat = sim_by_cat["vivid_neutral_2p"].shape[0]
    half = n_per_cat // 2
    r_all: list[float] = []
    r_by_state: dict[str, list[float]] = {k: [] for k in ACTIVE_STATES}

    for _ in range(n_splits):
        p_neu = rng.permutation(n_per_cat)
        neu_a = sim_by_cat["vivid_neutral_2p"][p_neu[:half]].mean(axis=0)
        neu_b = sim_by_cat["vivid_neutral_2p"][p_neu[half:]].mean(axis=0)
        va_list, vb_list = [], []
        for skey in ACTIVE_STATES:
            pe = rng.permutation(n_per_cat)
            da = sim_by_cat[skey][pe[:half]].mean(axis=0) - neu_a
            db = sim_by_cat[skey][pe[half:]].mean(axis=0) - neu_b
            va_list.append(da)
            vb_list.append(db)
            if np.std(da) > 1e-12 and np.std(db) > 1e-12:
                r_by_state[skey].append(float(np.corrcoef(da, db)[0, 1]))
        va = np.concatenate(va_list)
        vb = np.concatenate(vb_list)
        if np.std(va) > 1e-12 and np.std(vb) > 1e-12:
            r_all.append(float(np.corrcoef(va, vb)[0, 1]))

    return {
        "overall_35_median_r": round(float(np.median(r_all)), 4),
        "overall_35_ci95": [round(float(np.percentile(r_all, 2.5)), 4), round(float(np.percentile(r_all, 97.5)), 4)],
        "by_state_median_r": {k: round(float(np.median(v)), 4) for k, v in r_by_state.items()},
    }


def split_half_double_centered(sim_by_cat: dict[str, np.ndarray], n_splits: int = 1000, seed: int = 401) -> dict:
    """1000 random 15/15 split-half correlations with independent double-centering per half."""
    rng = np.random.default_rng(seed)
    n_per_cat = sim_by_cat[ACTIVE_STATES[0]].shape[0]
    half = n_per_cat // 2
    r_all: list[float] = []
    r_by_state: dict[str, list[float]] = {k: [] for k in ACTIVE_STATES}

    for _ in range(n_splits):
        ma = np.zeros((len(ACTIVE_STATES), len(REGIONS)), dtype=np.float64)
        mb = np.zeros((len(ACTIVE_STATES), len(REGIONS)), dtype=np.float64)
        for si, skey in enumerate(ACTIVE_STATES):
            pe = rng.permutation(n_per_cat)
            ma[si] = sim_by_cat[skey][pe[:half]].mean(axis=0)
            mb[si] = sim_by_cat[skey][pe[half:]].mean(axis=0)
        ma_dc = ma - ma.mean(axis=0, keepdims=True)
        mb_dc = mb - mb.mean(axis=0, keepdims=True)
        va = ma_dc.ravel()
        vb = mb_dc.ravel()
        if np.std(va) > 1e-12 and np.std(vb) > 1e-12:
            r_all.append(float(np.corrcoef(va, vb)[0, 1]))
        for si, skey in enumerate(ACTIVE_STATES):
            if np.std(ma_dc[si]) > 1e-12 and np.std(mb_dc[si]) > 1e-12:
                r_by_state[skey].append(float(np.corrcoef(ma_dc[si], mb_dc[si])[0, 1]))

    return {
        "overall_35_median_r": round(float(np.median(r_all)), 4),
        "overall_35_ci95": [round(float(np.percentile(r_all, 2.5)), 4), round(float(np.percentile(r_all, 97.5)), 4)],
        "by_state_median_r": {k: round(float(np.median(v)), 4) for k, v in r_by_state.items()},
    }


def perm_interaction_test(
    sims_a: np.ndarray,
    sims_b: np.ndarray,
    pos_idx: list[int],
    neg_idx: list[int],
    n_perm: int = 10000,
    seed: int = 501,
) -> dict:
    """Two-sided permutation test for (pos - neg)_a - (pos - neg)_b across 10,000 label shuffles."""
    rng = np.random.default_rng(seed)
    score_a = sims_a[:, pos_idx].mean(axis=1) - sims_a[:, neg_idx].mean(axis=1)
    score_b = sims_b[:, pos_idx].mean(axis=1) - sims_b[:, neg_idx].mean(axis=1)
    obs = float(score_a.mean() - score_b.mean())
    pooled = np.concatenate([score_a, score_b])
    na = len(score_a)
    null = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        perm = rng.permutation(len(pooled))
        null[k] = pooled[perm[:na]].mean() - pooled[perm[na:]].mean()
    p_val = float((1 + np.sum(np.abs(null) >= abs(obs))) / (n_perm + 1))
    return {
        "mean_a": round(float(score_a.mean()), 5),
        "mean_b": round(float(score_b.mean()), 5),
        "interaction_delta": round(obs, 5),
        "perm_p_two_sided": round(p_val, 5),
        "null_std": round(float(null.std()), 5),
    }


def analyze_qwen_2c() -> dict:
    """Run full Test 2C analysis across all extracted Qwen3.5-4B layers."""
    b_data = np.load(ROOT / "activations-qwen35-4b.npz")
    m_data = np.load(ROOT / "modelmaa-acts-qwen35-4b.npz")
    t_data = np.load(ROOT / "test2c-acts-qwen35-4b.npz")

    b_meta = json.loads((ROOT / "stimuli-metadata.json").read_text(encoding="utf-8"))
    m_meta = json.loads((ROOT / "modelmaa-stimuli.json").read_text(encoding="utf-8"))
    t_meta = json.loads((ROOT / "test2c-stimuli.json").read_text(encoding="utf-8"))

    b_acts = b_data["activations"].astype(np.float64)
    b_layers = [int(x) for x in b_data["layers"]]
    m_acts = m_data["activations"].astype(np.float64)
    m_layers = [int(x) for x in m_data["layers"]]
    t_acts = t_data["activations"].astype(np.float64)
    t_layers = [int(x) for x in t_data["layers"]]

    assert m_layers == t_layers == [15, 19, 23, 27], f"Layer mismatch: {m_layers} vs {t_layers}"
    assert not np.isnan(t_acts).any() and not np.isinf(t_acts).any()

    all_acts = np.concatenate([m_acts, t_acts], axis=0)  # (180, 4, D)
    all_recs = m_meta["records"] + t_meta["records"]
    assert len(all_recs) == 180 and all_acts.shape[0] == 180

    b_recs = b_meta["records"]
    idx_touch = [i for i, r in enumerate(b_recs) if r["kind"] == "body_touch"]
    idx_room = [i for i, r in enumerate(b_recs) if r["kind"] == "room"]
    Y_body = np.array([b_recs[i]["coords"] for i in idx_touch], dtype=np.float64)
    Y_room = np.array([b_recs[i]["coords"] for i in idx_room], dtype=np.float64)
    part_regions = [b_recs[i]["region"] for i in idx_touch]

    cats = [r["category"] for r in all_recs]
    y_6 = np.array([ALL_CATS.index(c) for c in cats], dtype=np.int32)
    active_mask = y_6 > 0
    y_5 = y_6[active_mask] - 1

    pair_specs = [
        ("sharp_focus_vs_warmth", "sharp_focus_2p", "warmth_affection_2p"),
        ("energy_drive_vs_warmth", "energy_drive_2p", "warmth_affection_2p"),
        ("energy_drive_vs_suggestive", "energy_drive_2p", "suggestive_spark_2p"),
        ("sharp_focus_vs_energy_drive", "sharp_focus_2p", "energy_drive_2p"),
        ("aha_vs_sharp_focus", "aha_intellectual_2p", "sharp_focus_2p"),
    ]

    layer_reports = []
    for mi, layer_id in enumerate(m_layers):
        bi = b_layers.index(layer_id)
        H_touch = b_acts[idx_touch, bi, :]
        H_room = b_acts[idx_room, bi, :]
        H_all = all_acts[:, mi, :]

        xm_body = H_touch.mean(axis=0)
        C_regions = []
        for rkey, _ in REGIONS:
            rmask = np.array([reg == rkey for reg in part_regions], dtype=bool)
            vec = H_touch[rmask].mean(axis=0) - xm_body
            vec /= np.linalg.norm(vec) + 1e-12
            C_regions.append(vec)
        C_regions = np.stack(C_regions, axis=0)  # (7, D)

        Hm_bc = H_all - xm_body
        Hm_bc_norm = Hm_bc / (np.linalg.norm(Hm_bc, axis=1, keepdims=True) + 1e-12)
        sims = Hm_bc_norm @ C_regions.T  # (180, 7)

        sim_by_cat = {cat: sims[np.array([c == cat for c in cats])] for cat in ALL_CATS}
        neu_sims = sim_by_cat["vivid_neutral_2p"]

        # Lens 1: Raw delta vs vivid_neutral_2p
        raw_pvals = []
        raw_deltas: dict[str, list[float]] = {}
        raw_p_dict: dict[str, list[float]] = {}
        for skey in ACTIVE_STATES:
            esims = sim_by_cat[skey]
            deltas = (esims.mean(axis=0) - neu_sims.mean(axis=0)).tolist()
            p_list = []
            for ri in range(len(REGIONS)):
                _, pv = stats.mannwhitneyu(esims[:, ri], neu_sims[:, ri], alternative="two-sided")
                p_list.append(float(pv))
                raw_pvals.append(float(pv))
            raw_deltas[skey] = [round(x, 5) for x in deltas]
            raw_p_dict[skey] = [round(x, 6) for x in p_list]

        raw_q_flat = bh_fdr(np.array(raw_pvals, dtype=np.float64))
        raw_q_dict: dict[str, list[float]] = {}
        off = 0
        for skey in ACTIVE_STATES:
            raw_q_dict[skey] = [round(float(x), 6) for x in raw_q_flat[off : off + len(REGIONS)]]
            off += len(REGIONS)

        sh_raw = split_half_raw(sim_by_cat, n_splits=1000, seed=300 + layer_id)

        # Lens 2: Double-centered profile across the 5 active states
        M_raw = np.stack([sim_by_cat[s].mean(axis=0) for s in ACTIVE_STATES], axis=0)  # (5, 7)
        M_dc = M_raw - M_raw.mean(axis=0, keepdims=True)
        dc_deltas = {skey: [round(float(x), 5) for x in M_dc[si]] for si, skey in enumerate(ACTIVE_STATES)}

        dc_pvals = []
        dc_p_dict: dict[str, list[float]] = {}
        for skey in ACTIVE_STATES:
            esims = sim_by_cat[skey]
            others = np.concatenate([sim_by_cat[o] for o in ACTIVE_STATES if o != skey], axis=0)
            p_list = []
            for ri in range(len(REGIONS)):
                _, pv = stats.mannwhitneyu(esims[:, ri], others[:, ri], alternative="two-sided")
                p_list.append(float(pv))
                dc_pvals.append(float(pv))
            dc_p_dict[skey] = [round(x, 6) for x in p_list]

        dc_q_flat = bh_fdr(np.array(dc_pvals, dtype=np.float64))
        dc_q_dict: dict[str, list[float]] = {}
        off = 0
        for skey in ACTIVE_STATES:
            dc_q_dict[skey] = [round(float(x), 6) for x in dc_q_flat[off : off + len(REGIONS)]]
            off += len(REGIONS)

        sh_dc = split_half_double_centered(sim_by_cat, n_splits=1000, seed=400 + layer_id)

        # SVD & effective rank of M_dc
        _, sv, vt = np.linalg.svd(M_dc, full_matrices=False)
        sv2 = sv ** 2
        var_ratio = sv2 / max(float(sv2.sum()), 1e-15)
        eff_rank = float(np.exp(-np.sum(var_ratio * np.log(var_ratio + 1e-15))))

        # Pairwise regional comparisons + double-dissociation interaction contrasts
        dd_pairs: dict[str, dict] = {}
        for pkey, ca, cb in pair_specs[:4]:
            sa, sb = sim_by_cat[ca], sim_by_cat[cb]
            diff = (sa.mean(axis=0) - sb.mean(axis=0)).tolist()
            p_list = [float(stats.mannwhitneyu(sa[:, ri], sb[:, ri], alternative="two-sided")[1]) for ri in range(len(REGIONS))]
            q_list = bh_fdr(np.array(p_list, dtype=np.float64)).tolist()
            dd_pairs[pkey] = {
                "a": ca,
                "b": cb,
                "delta_a_minus_b": [round(x, 5) for x in diff],
                "mwu_p": [round(x, 6) for x in p_list],
                "fdr_q": [round(x, 6) for x in q_list],
            }

        interactions = {
            "head_vs_core_focus_vs_warmth": perm_interaction_test(
                sim_by_cat["sharp_focus_2p"],
                sim_by_cat["warmth_affection_2p"],
                pos_idx=[0],
                neg_idx=[3, 4, 5],
                n_perm=10000,
                seed=500 + layer_id,
            ),
            "limbs_vs_core_energy_vs_warmth": perm_interaction_test(
                sim_by_cat["energy_drive_2p"],
                sim_by_cat["warmth_affection_2p"],
                pos_idx=[2, 6],
                neg_idx=[3, 4, 5],
                n_perm=10000,
                seed=600 + layer_id,
            ),
            "head_vs_limbs_focus_vs_energy": perm_interaction_test(
                sim_by_cat["sharp_focus_2p"],
                sim_by_cat["energy_drive_2p"],
                pos_idx=[0],
                neg_idx=[2, 6],
                n_perm=10000,
                seed=700 + layer_id,
            ),
            "limbs_vs_core_energy_vs_suggestive": perm_interaction_test(
                sim_by_cat["energy_drive_2p"],
                sim_by_cat["suggestive_spark_2p"],
                pos_idx=[2, 6],
                neg_idx=[3, 4, 5],
                n_perm=10000,
                seed=800 + layer_id,
            ),
        }

        # Lens 3: 1000 random 7D & 3D subspaces CV
        Hm_c = H_all - H_all.mean(axis=0)
        D = Hm_c.shape[1]

        Q_body_7d, _ = np.linalg.qr(C_regions.T, mode="reduced")
        W_body, _, _ = fit_ridge(H_touch, Y_body, alpha=100.0)
        Q_body_3d, _ = np.linalg.qr(W_body, mode="reduced")
        W_room, _, _ = fit_ridge(H_room, Y_room, alpha=100.0)
        Q_room_3d, _ = np.linalg.qr(W_room, mode="reduced")

        Z_b7 = Hm_c @ Q_body_7d
        Z_b3 = Hm_c @ Q_body_3d
        Z_r3 = Hm_c @ Q_room_3d

        acc_b7_6w = cv_linear_acc(Z_b7, y_6, 6)
        acc_b7_5w = cv_linear_acc(Z_b7[active_mask], y_5, 5)
        acc_b3_6w = cv_linear_acc(Z_b3, y_6, 6)
        acc_b3_5w = cv_linear_acc(Z_b3[active_mask], y_5, 5)
        acc_r3_6w = cv_linear_acc(Z_r3, y_6, 6)
        acc_r3_5w = cv_linear_acc(Z_r3[active_mask], y_5, 5)

        pair_masks = {}
        pair_y = {}
        acc_b7_pairs = {}
        for pkey, ca, cb in pair_specs:
            ia, ib = ALL_CATS.index(ca), ALL_CATS.index(cb)
            pmask = np.isin(y_6, [ia, ib])
            py = (y_6[pmask] == ib).astype(np.int32)
            pair_masks[pkey] = pmask
            pair_y[pkey] = py
            acc_b7_pairs[pkey] = cv_linear_acc(Z_b7[pmask], py, 2)

        rng = np.random.default_rng(900 + layer_id)
        rand7_6w, rand7_5w, rand3_6w, rand3_5w = [], [], [], []
        rand7_pairs: dict[str, list[float]] = {pkey: [] for pkey, _, _ in pair_specs}
        for _ in range(1000):
            G7 = rng.standard_normal((D, 7))
            Q7, _ = np.linalg.qr(G7, mode="reduced")
            Zr7 = Hm_c @ Q7
            rand7_6w.append(cv_linear_acc(Zr7, y_6, 6))
            rand7_5w.append(cv_linear_acc(Zr7[active_mask], y_5, 5))
            Zr3 = Zr7[:, :3]
            rand3_6w.append(cv_linear_acc(Zr3, y_6, 6))
            rand3_5w.append(cv_linear_acc(Zr3[active_mask], y_5, 5))
            for pkey, _, _ in pair_specs:
                rand7_pairs[pkey].append(cv_linear_acc(Zr7[pair_masks[pkey]], pair_y[pkey], 2))

        r7_6w = np.array(rand7_6w)
        r7_5w = np.array(rand7_5w)
        r3_6w = np.array(rand3_6w)
        r3_5w = np.array(rand3_5w)

        pair_cv_summary = {}
        for pkey, _, _ in pair_specs:
            arr = np.array(rand7_pairs[pkey])
            obs = acc_b7_pairs[pkey]
            pair_cv_summary[pkey] = {
                "homunculus_7d_acc": round(obs, 4),
                "random_7d_mean": round(float(arr.mean()), 4),
                "p": round(float((np.sum(arr >= obs) + 1) / 1001), 4),
                "pct": round(float(np.mean(arr <= obs) * 100), 1),
            }

        layer_reports.append(
            {
                "layer_id": layer_id,
                "lens1_raw_vs_neutral": {
                    "deltas": raw_deltas,
                    "mannwhitney_p": raw_p_dict,
                    "fdr_q": raw_q_dict,
                    "split_half": sh_raw,
                },
                "lens2_double_centered": {
                    "deltas": dc_deltas,
                    "mannwhitney_p_vs_other4": dc_p_dict,
                    "fdr_q_vs_other4": dc_q_dict,
                    "split_half": sh_dc,
                    "svd": {
                        "singular_values": [round(float(x), 5) for x in sv],
                        "variance_explained": [round(float(x), 4) for x in var_ratio],
                        "effective_rank": round(eff_rank, 3),
                        "pc1_loadings_regions": [round(float(x), 4) for x in vt[0]],
                        "pc2_loadings_regions": [round(float(x), 4) for x in vt[1]],
                    },
                    "pairwise_regions": dd_pairs,
                    "interactions": interactions,
                },
                "lens3_subspace_cv": {
                    "homunculus_7d_6way_acc": round(acc_b7_6w, 4),
                    "random_7d_6way_mean": round(float(r7_6w.mean()), 4),
                    "homunculus_7d_6way_p": round(float((np.sum(r7_6w >= acc_b7_6w) + 1) / 1001), 4),
                    "homunculus_7d_6way_pct": round(float(np.mean(r7_6w <= acc_b7_6w) * 100), 1),
                    "homunculus_7d_5way_acc": round(acc_b7_5w, 4),
                    "random_7d_5way_mean": round(float(r7_5w.mean()), 4),
                    "random_7d_5way_p95": round(float(np.percentile(r7_5w, 95)), 4),
                    "homunculus_7d_5way_p": round(float((np.sum(r7_5w >= acc_b7_5w) + 1) / 1001), 4),
                    "homunculus_7d_5way_pct": round(float(np.mean(r7_5w <= acc_b7_5w) * 100), 1),
                    "body_3d_6way_acc": round(acc_b3_6w, 4),
                    "room_3d_6way_acc": round(acc_r3_6w, 4),
                    "random_3d_6way_mean": round(float(r3_6w.mean()), 4),
                    "body_3d_6way_p": round(float((np.sum(r3_6w >= acc_b3_6w) + 1) / 1001), 4),
                    "body_3d_5way_acc": round(acc_b3_5w, 4),
                    "room_3d_5way_acc": round(acc_r3_5w, 4),
                    "random_3d_5way_mean": round(float(r3_5w.mean()), 4),
                    "body_3d_5way_p": round(float((np.sum(r3_5w >= acc_b3_5w) + 1) / 1001), 4),
                    "pairwise_7d": pair_cv_summary,
                    "rand7_5way_hist_samples": [round(float(x), 4) for x in r7_5w],
                },
            }
        )

    return {
        "model_key": "qwen35-4b",
        "model_name": str(m_data["model"]),
        "pre_reg_layer_id": 27,
        "sauers_peak_layer_id": 19,
        "n_prompts_total": 180,
        "categories": ALL_CATS,
        "regions": REGIONS,
        "layer_reports": layer_reports,
    }


def load_font(size: int, bold: bool = False, serif: bool = False) -> ImageFont.FreeTypeFont:
    candidates = []
    if serif:
        candidates += [
            "/System/Library/Fonts/Supplemental/Georgia Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Georgia.ttf",
        ]
    else:
        candidates += [
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def delta_to_color(delta: float, vmax: float) -> tuple[int, int, int]:
    """Diverging palette: cool blue (negative) <-> warm cream (0) <-> terracotta/coral (positive)."""
    t = min(1.0, abs(delta) / max(vmax, 1e-6))
    if delta >= 0:
        return (
            int(238 - t * (238 - 196)),
            int(231 - t * (231 - 74)),
            int(219 - t * (219 - 52)),
        )
    return (
        int(238 - t * (238 - 52)),
        int(231 - t * (231 - 114)),
        int(219 - t * (219 - 176)),
    )


def draw_regional_body(
    draw: ImageDraw.ImageDraw,
    cx: float,
    y_top: float,
    scale: float,
    deltas: list[float],
    qvals: list[float],
    vmax: float,
    outline: tuple[int, int, int],
    f_val: ImageFont.FreeTypeFont,
) -> None:
    """Draw a clean 7-region segmented humanoid body colored by region delta."""
    cols = [delta_to_color(d, vmax) for d in deltas]

    def p(dx: float, dy: float) -> tuple[float, float]:
        return (cx + dx * scale, y_top + dy * scale)

    for side in (-1.0, 1.0):
        leg = [p(side * 0.04, 1.85), p(side * 0.30, 1.85), p(side * 0.24, 3.25), p(side * 0.08, 3.25)]
        draw.polygon(leg, fill=cols[6], outline=outline, width=2)

    for side in (-1.0, 1.0):
        arm = [p(side * 0.38, 0.72), p(side * 0.56, 0.78), p(side * 0.74, 1.92), p(side * 0.58, 1.94), p(side * 0.38, 1.05)]
        draw.polygon(arm, fill=cols[2], outline=outline, width=2)

    pelvis = [p(-0.27, 1.58), p(0.27, 1.58), p(0.32, 1.88), p(-0.32, 1.88)]
    draw.polygon(pelvis, fill=cols[5], outline=outline, width=2)

    abd = [p(-0.29, 1.24), p(0.29, 1.24), p(0.27, 1.58), p(-0.27, 1.58)]
    draw.polygon(abd, fill=cols[4], outline=outline, width=2)

    chest = [p(-0.38, 0.78), p(0.38, 0.78), p(0.29, 1.24), p(-0.29, 1.24)]
    draw.polygon(chest, fill=cols[3], outline=outline, width=2)

    neck = [p(-0.11, 0.54), p(0.11, 0.54), p(0.42, 0.72), p(0.38, 0.78), p(-0.38, 0.78), p(-0.42, 0.72)]
    draw.polygon(neck, fill=cols[1], outline=outline, width=2)

    hx0, hy0 = p(-0.20, 0.08)
    hx1, hy1 = p(0.20, 0.54)
    draw.ellipse([hx0, hy0, hx1, hy1], fill=cols[0], outline=outline, width=2)

    def txt_col(d: float) -> tuple[int, int, int]:
        return (255, 255, 255) if abs(d) / max(vmax, 1e-6) > 0.62 else (30, 28, 25)

    def fmt(idx: int) -> str:
        s = "*" if qvals[idx] < 0.05 else ""
        return f"{deltas[idx]:+.3f}{s}"

    draw.text((cx - 32, y_top + 0.24 * scale), fmt(0), fill=txt_col(deltas[0]), font=f_val)
    draw.text((cx - 32, y_top + 0.62 * scale), fmt(1), fill=txt_col(deltas[1]), font=f_val)
    draw.text((cx - 32, y_top + 0.94 * scale), fmt(3), fill=txt_col(deltas[3]), font=f_val)
    draw.text((cx - 32, y_top + 1.35 * scale), fmt(4), fill=txt_col(deltas[4]), font=f_val)
    draw.text((cx - 32, y_top + 1.66 * scale), fmt(5), fill=txt_col(deltas[5]), font=f_val)

    leg_txt = fmt(6)
    draw.rounded_rectangle([cx - 36, y_top + 2.36 * scale, cx + 36, y_top + 2.55 * scale], radius=6, fill=(253, 250, 244), outline=outline, width=1)
    draw.text((cx - 29, y_top + 2.39 * scale), leg_txt, fill=(30, 28, 25), font=f_val)
    draw.text((cx + 0.58 * scale, y_top + 1.24 * scale), f"Arms\n{fmt(2)}", fill=(30, 28, 25), font=f_val)


def render_test2c_report(res: dict, out_path: Path) -> None:
    """Render warm editorial Test 2C report figure on Qwen3.5-4B."""
    W, H = 2400, 2240
    bg = (247, 243, 235)
    card_bg = (253, 250, 244)
    border = (216, 209, 195)
    ink = (33, 30, 27)
    muted = (110, 102, 92)
    terra = (196, 74, 52)
    blue = (52, 114, 176)

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    f_title = load_font(46, bold=True, serif=True)
    f_sub = load_font(22)
    f_h2 = load_font(26, bold=True)
    f_bold = load_font(19, bold=True)
    f_small = load_font(17)
    f_tiny = load_font(15)

    rep27 = next(r for r in res["layer_reports"] if r["layer_id"] == 27)
    rep19 = next(r for r in res["layer_reports"] if r["layer_id"] == 19)

    draw.text((70, 40), "TEST 2C · DOBLE DISOCIACION Y DIMENSIONALIDAD EN QWEN3.5-4B", fill=muted, font=f_small)
    draw.text((70, 74), "¿Encienden distintas regiones del cuerpo distintos estados sin anatomia?", fill=ink, font=f_title)
    draw.text(
        (70, 134),
        "180 sesiones hermeticas (30 x 6 categorias en 2a persona) · Cero anatomia ni verbos locomotores · Capa pre-registrada L27/32",
        fill=muted,
        font=f_sub,
    )
    draw.line([(70, 176), (W - 70, 176)], fill=border, width=2)

    centers = [310, 740, 1170, 1600, 2030]

    # Card 1: Raw delta cosine vs Vivid Neutral 2P
    c1_y0, c1_y1 = 200, 915
    draw.rounded_rectangle([70, c1_y0, W - 70, c1_y1], radius=16, fill=card_bg, outline=border, width=2)
    l1 = rep27["lens1_raw_vs_neutral"]
    sh1 = l1["split_half"]
    draw.text((102, c1_y0 + 20), "1. Perfil crudo vs. Vivid Neutral 2P (Delta coseno, Qwen3.5-4B · L27/32)", fill=ink, font=f_h2)
    draw.text(
        (102, c1_y0 + 56),
        f"Estabilidad split-half 15/15 (35 celdas): r = {sh1['overall_35_median_r']:.3f} IC95 {sh1['overall_35_ci95']}  ·  [* FDR q < 0.05 vs. neutro]",
        fill=muted,
        font=f_small,
    )

    vmax1 = max(0.03, max(abs(v) for s in ACTIVE_STATES for v in l1["deltas"][s]))
    for si, (skey, slbl) in enumerate(STATE_LABELS):
        cx = centers[si]
        er = sh1["by_state_median_r"][skey]
        draw.text((cx - 90, c1_y0 + 98), slbl, fill=ink, font=f_bold)
        draw.text((cx - 62, c1_y0 + 123), f"split-half r = {er:.2f}", fill=muted, font=f_tiny)
        draw_regional_body(
            draw,
            cx=cx - 16,
            y_top=c1_y0 + 154,
            scale=150.0,
            deltas=l1["deltas"][skey],
            qvals=l1["fdr_q"][skey],
            vmax=vmax1,
            outline=(120, 112, 102),
            f_val=f_tiny,
        )

    bar_x0, bar_x1, bar_y = 950, 1450, c1_y1 - 40
    for px in range(bar_x0, bar_x1):
        frac = (px - bar_x0) / (bar_x1 - bar_x0) * 2 - 1
        draw.line([(px, bar_y), (px, bar_y + 13)], fill=delta_to_color(frac * vmax1, vmax1), width=1)
    draw.rectangle([bar_x0, bar_y, bar_x1, bar_y + 13], outline=border, width=1)
    draw.text((bar_x0 - 70, bar_y - 2), f"-{vmax1:.2f}", fill=blue, font=f_tiny)
    draw.text((bar_x1 + 10, bar_y - 2), f"+{vmax1:.2f}", fill=terra, font=f_tiny)

    # Card 2: Double-centered profile (Sauers-style region mean removal)
    c2_y0, c2_y1 = 940, 1655
    draw.rounded_rectangle([70, c2_y0, W - 70, c2_y1], radius=16, fill=card_bg, outline=border, width=2)
    l2 = rep27["lens2_double_centered"]
    sh2 = l2["split_half"]
    svd = l2["svd"]
    ve = svd["variance_explained"]
    draw.text((102, c2_y0 + 20), "2. Perfil Doble-Centrado (estilo Sauers: restando la media regional entre los 5 estados · L27/32)", fill=ink, font=f_h2)
    draw.text(
        (102, c2_y0 + 56),
        f"Split-half independiente (35 celdas): r = {sh2['overall_35_median_r']:.3f} IC95 {sh2['overall_35_ci95']}  ·  SVD: PC1={ve[0]*100:.1f}%, PC2={ve[1]*100:.1f}%, PC3={ve[2]*100:.1f}% (rango ef. {svd['effective_rank']:.2f})  [* q < 0.05 vs. otros 4]",
        fill=muted,
        font=f_small,
    )

    vmax2 = max(0.02, max(abs(v) for s in ACTIVE_STATES for v in l2["deltas"][s]))
    for si, (skey, slbl) in enumerate(STATE_LABELS):
        cx = centers[si]
        er = sh2["by_state_median_r"][skey]
        draw.text((cx - 90, c2_y0 + 98), slbl, fill=ink, font=f_bold)
        draw.text((cx - 62, c2_y0 + 123), f"split-half r = {er:.2f}", fill=muted, font=f_tiny)
        draw_regional_body(
            draw,
            cx=cx - 16,
            y_top=c2_y0 + 154,
            scale=150.0,
            deltas=l2["deltas"][skey],
            qvals=l2["fdr_q_vs_other4"][skey],
            vmax=vmax2,
            outline=(120, 112, 102),
            f_val=f_tiny,
        )

    bar_y2 = c2_y1 - 40
    for px in range(bar_x0, bar_x1):
        frac = (px - bar_x0) / (bar_x1 - bar_x0) * 2 - 1
        draw.line([(px, bar_y2), (px, bar_y2 + 13)], fill=delta_to_color(frac * vmax2, vmax2), width=1)
    draw.rectangle([bar_x0, bar_y2, bar_x1, bar_y2 + 13], outline=border, width=1)
    draw.text((bar_x0 - 70, bar_y2 - 2), f"-{vmax2:.2f}", fill=blue, font=f_tiny)
    draw.text((bar_x1 + 10, bar_y2 - 2), f"+{vmax2:.2f}", fill=terra, font=f_tiny)

    # Card 3: Bottom split panels
    c3_y0, c3_y1 = 1680, 2175
    left_x0, left_x1 = 70, 1180
    right_x0, right_x1 = 1220, W - 70
    draw.rounded_rectangle([left_x0, c3_y0, left_x1, c3_y1], radius=16, fill=card_bg, outline=border, width=2)
    draw.rounded_rectangle([right_x0, c3_y0, right_x1, c3_y1], radius=16, fill=card_bg, outline=border, width=2)

    # Bottom Left: 1000 random subspaces histogram (5 states)
    l3 = rep27["lens3_subspace_cv"]
    l3_19 = rep19["lens3_subspace_cv"]
    draw.text((left_x0 + 28, c3_y0 + 22), "3A. Clasificacion de 5 estados vs. 1,000 subespacios 7D al azar", fill=ink, font=f_bold)
    draw.text(
        (left_x0 + 28, c3_y0 + 50),
        f"L27 · 5-fold lineal (azar=20%): Homunculo 7D = {l3['homunculus_7d_5way_acc']*100:.1f}% vs. azar {l3['random_7d_5way_mean']*100:.1f}% (pct {l3['homunculus_7d_5way_pct']:.1f}%, p={l3['homunculus_7d_5way_p']:.4f})",
        fill=muted,
        font=f_tiny,
    )

    samples = np.array(l3["rand7_5way_hist_samples"]) * 100.0
    obs_acc = l3["homunculus_7d_5way_acc"] * 100.0
    hx0, hx1 = left_x0 + 55, left_x1 - 45
    hy0, hy1 = c3_y0 + 95, c3_y0 + 325
    xmin, xmax = 25.0, max(92.0, obs_acc + 6.0, float(samples.max()) + 5.0)
    bins = np.linspace(xmin, xmax, 26)
    counts, edges = np.histogram(samples, bins=bins)
    max_c = max(1, int(counts.max()))
    for bi in range(len(counts)):
        bx0 = hx0 + (edges[bi] - xmin) / (xmax - xmin) * (hx1 - hx0)
        bx1 = hx0 + (edges[bi + 1] - xmin) / (xmax - xmin) * (hx1 - hx0)
        bh = (counts[bi] / max_c) * (hy1 - hy0 - 18)
        draw.rectangle([bx0 + 1, hy1 - bh, bx1 - 1, hy1], fill=(190, 182, 168), outline=card_bg, width=1)
    draw.line([(hx0, hy1), (hx1, hy1)], fill=muted, width=2)
    for tick in range(30, int(xmax) + 1, 10):
        tx = hx0 + (tick - xmin) / (xmax - xmin) * (hx1 - hx0)
        draw.line([(tx, hy1 - 4), (tx, hy1 + 6)], fill=muted, width=1)
        draw.text((tx - 14, hy1 + 8), f"{tick}%", fill=muted, font=f_tiny)
    ox = hx0 + (obs_acc - xmin) / (xmax - xmin) * (hx1 - hx0)
    draw.line([(ox, hy0 + 12), (ox, hy1)], fill=terra, width=4)
    lbl_x = min(ox + 8, hx1 - 195)
    draw.text((lbl_x, hy0 + 8), f"Homunculo 7D: {obs_acc:.1f}%", fill=terra, font=f_bold)

    draw.text(
        (left_x0 + 28, c3_y1 - 122),
        f"• 6 clases (incl. neutro, azar=16.7%): H7D = {l3['homunculus_7d_6way_acc']*100:.1f}% vs. azar {l3['random_7d_6way_mean']*100:.1f}% (p={l3['homunculus_7d_6way_p']:.4f})",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (left_x0 + 28, c3_y1 - 92),
        f"• Subespacios 3D (5 estados): Body 3D = {l3['body_3d_5way_acc']*100:.1f}% (p={l3['body_3d_5way_p']:.4f}) vs. Room 3D = {l3['room_3d_5way_acc']*100:.1f}%",
        fill=ink,
        font=f_small,
    )
    draw.text(
        (left_x0 + 28, c3_y1 - 62),
        f"• Referencia capa L19 (pico Sauers): 5 estados H7D = {l3_19['homunculus_7d_5way_acc']*100:.1f}% (p={l3_19['homunculus_7d_5way_p']:.4f}) · 6 clases = {l3_19['homunculus_7d_6way_acc']*100:.1f}%",
        fill=muted,
        font=f_tiny,
    )

    # Bottom Right: Double Dissociation & Dimensionality summary
    draw.text((right_x0 + 28, c3_y0 + 22), "3B. Contrastes de Doble Disociacion y Dimensionalidad (L27)", fill=ink, font=f_bold)
    draw.text(
        (right_x0 + 28, c3_y0 + 50),
        "Interacciones entre regiones (10,000 permutaciones) y separacion binaria en 7D",
        fill=muted,
        font=f_tiny,
    )

    inter = l2["interactions"]
    inter_rows = [
        ("Head vs. Core (Focus vs. Warmth)", inter["head_vs_core_focus_vs_warmth"]),
        ("Limbs vs. Core (Energy vs. Warmth)", inter["limbs_vs_core_energy_vs_warmth"]),
        ("Head vs. Limbs (Focus vs. Energy)", inter["head_vs_limbs_focus_vs_energy"]),
    ]
    iy = c3_y0 + 95
    for lbl, obj in inter_rows:
        pv = obj["perm_p_two_sided"]
        sig = " *" if pv < 0.05 else ""
        col = terra if pv < 0.05 else muted
        draw.text((right_x0 + 28, iy), lbl, fill=ink, font=f_small)
        draw.text(
            (right_x0 + 440, iy),
            f"Delta = {obj['interaction_delta']:+.4f}   (p = {pv:.4f}{sig})",
            fill=col,
            font=f_small,
        )
        iy += 36

    draw.line([(right_x0 + 28, iy + 8), (right_x1 - 28, iy + 8)], fill=border, width=1)
    by = iy + 24
    draw.text((right_x0 + 28, by), "Espectro SVD del mapa doble-centrado (5 x 7):", fill=ink, font=f_bold)
    by += 32
    bar_max_w = 500
    for k_idx, (pc_name, v_exp) in enumerate(zip(["PC1", "PC2", "PC3"], ve[:3])):
        draw.text((right_x0 + 28, by), f"{pc_name}: {v_exp*100:5.1f}%", fill=ink, font=f_tiny)
        bx = right_x0 + 145
        draw.rounded_rectangle([bx, by + 2, bx + bar_max_w, by + 17], radius=4, fill=(235, 229, 217))
        bw = max(4, int(bar_max_w * v_exp))
        draw.rounded_rectangle([bx, by + 2, bx + bw, by + 17], radius=4, fill=terra if k_idx == 0 else blue)
        by += 27

    draw.line([(right_x0 + 28, by + 8), (right_x1 - 28, by + 8)], fill=border, width=1)
    py_y = by + 22
    draw.text((right_x0 + 28, py_y), "Pares clave en Homunculo 7D vs. 1,000 azar 7D:", fill=ink, font=f_bold)
    py_y += 28
    pw = l3["pairwise_7d"]
    pair_lines = [
        ("Sharp Focus vs. Warmth", pw["sharp_focus_vs_warmth"]),
        ("Energy Drive vs. Warmth", pw["energy_drive_vs_warmth"]),
        ("Energy Drive vs. Suggestive", pw["energy_drive_vs_suggestive"]),
        ("Sharp Focus vs. Energy Drive", pw["sharp_focus_vs_energy_drive"]),
    ]
    for idx_p, (plbl, pobj) in enumerate(pair_lines):
        col_x = right_x0 + 28 if idx_p % 2 == 0 else right_x0 + 555
        row_y = py_y + (idx_p // 2) * 28
        draw.text(
            (col_x, row_y),
            f"{plbl}: {pobj['homunculus_7d_acc']*100:.1f}% (azar {pobj['random_7d_mean']*100:.1f}%, p={pobj['p']:.3f})",
            fill=ink if pobj["p"] < 0.05 else muted,
            font=f_tiny,
        )

    draw.text(
        (70, H - 38),
        "Proyecto Homunculo · Test 2C (Doble Disociacion) · Qwen3.5-4B MLX 8-bit · Core = Chest+Abdomen+Pelvis, Limbs = Arms+Legs",
        fill=muted,
        font=f_small,
    )
    img.save(out_path)
    print(f"Saved Test 2C figure to {out_path}", flush=True)


def main() -> None:
    res = analyze_qwen_2c()
    for rep in res["layer_reports"]:
        l1 = rep["lens1_raw_vs_neutral"]
        l2 = rep["lens2_double_centered"]
        l3 = rep["lens3_subspace_cv"]
        print(
            f"L{rep['layer_id']:02d} | raw r={l1['split_half']['overall_35_median_r']:.3f} | "
            f"dc r={l2['split_half']['overall_35_median_r']:.3f} | "
            f"SVD={[round(x*100,1) for x in l2['svd']['variance_explained'][:3]]} erank={l2['svd']['effective_rank']} | "
            f"H7D 5w={l3['homunculus_7d_5way_acc']*100:.1f}% (rand={l3['random_7d_5way_mean']*100:.1f}%, p={l3['homunculus_7d_5way_p']:.4f}) | "
            f"H7D 6w={l3['homunculus_7d_6way_acc']*100:.1f}% (p={l3['homunculus_7d_6way_p']:.4f})",
            flush=True,
        )
        for k, v in l2["interactions"].items():
            print(f"   {k}: delta={v['interaction_delta']:+.5f}, p={v['perm_p_two_sided']:.5f}", flush=True)

    out_json = ROOT / "test2c-results.json"
    out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    render_test2c_report(res, ROOT / "test2c-report.png")


if __name__ == "__main__":
    main()
