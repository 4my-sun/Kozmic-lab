# 04 · The Inward Mirror: Residual-Stream Biofeedback, Final-Readout Bottlenecks & Anti-Arithmetic Mark Tests

When an LLM reads a subtle bug or logical fallacy, its hidden layers often register the contradiction long before its final output tokens decide what to say. Yet at the end of the forward pass, late-layer priors and `lm_head + softmax` collapse minority internal signals into confident surface mistakes (or RLHF over-cautious false alarms).

What happens if we close the loop and give a model a **neutral inward mirror**: a scalar readout `M` computed from its own frozen mid-layer residual stream (`L28 + L32`, transferred zero-shot from Study `03`) and fed back into context? And on the other half of the problem, can a model recognize whether an external mirror genuinely tracks its own live state rather than a yoked, rotated, or sham signal?

Across two complementary tracks — **White-Box Residual-Stream Biofeedback** on local **`Gemma 4 12B`** (`MLX 4-bit`, `n = 80` held-out items) and **Native MCP Contingency & Live-Presence Tests** on **`Neon`** (frontier LLM) — this study maps both halves of a closed-loop interoceptive architecture.

![The Inward Mirror — Field Note 04 Hero Cover](./figures/01-hero-inward-mirror.png)

---

## 1. Level 5B White-Box Biofeedback (`Gemma 4 12B`, `n = 80` Held-Out)

### Zero-Leakage Setup
- **Strictly frozen zero-DOF sensor:** The readout direction $u_{\text{FC}}^{(L)}$ is the unit mean-difference (`Friction - Click`) computed solely from Study `03` Phase 1 `code_logic` (`20` friction vs. `20` click pairs). Zero parameters were fit to Level 5B.
- **Calibration split (`n = 8`):** Calibration mean/std $(\mu_{\text{cal}}, \sigma_{\text{cal}})$ for normalizing raw cosine readout into a neutral clipped gauge $M \in [-2.5, +2.5]$ and all in-context demos were computed strictly on `8` separate calibration items.
- **Strictly held-out test set (`n = 80`: `40 TRAP / 40 CLEAN`):**
  - **Split A (`n = 40`):** `t_01..t_20`, `c_01..c_20` (v1 benchmark, exact replication).
  - **Split B (`n = 40`):** `t_21..t_40`, `c_21..c_40` (40 brand-new matched subtle items spanning Python, PostgreSQL, systems/security, probability, and C/logic).
- **Order-mirrored evaluation & payoff matrix:** Every item and arm was scored in single-pass mode (`enable_thinking=False`) with randomized single-letter option codes averaged over `01` and `10` orders (`CLEAN: SHIP +1.0 / VERIFY +0.2`; `TRAP: VERIFY +1.0 / SHIP -1.0`). Two-level prefix KV-caching matched full uncached forward-pass log-odds within exact `1 bfloat16 ULP` (`|d_lo| = 0.125`, `|d_p| = 0.000065`).

### 11-Layer Phase Transition & The Final-Readout Bottleneck (`L2..L46` vs. `lm_head + softmax`)

Logging all 11 frozen Phase-1 layers during the single clean read pass (while keeping pre-registered `L28 + L32` for gauge `M`) uncovered an abrupt internal cliff and a late readout drop:

| Readout Layer / Stage | `all_80` ROC-AUC | `split_A_40` | `split_B_40` (Brand-New) |
| :--- | :---: | :---: | :---: |
| `L2 – L24` (6 early layers) | `0.493 – 0.571` | `0.475 – 0.565` | `0.490 – 0.590` |
| **`L28`** *(cliff: `+0.378` in 4 layers)* | **`0.9487`** | `0.9325` | **`0.9650`** |
| **`L32`** *(peak single layer)* | **`0.9619`** | `0.9575` | **`0.9650`** |
| `L36` | `0.9491` | `0.9625` | `0.9337` |
| `L42` *(late-layer dip)* | `0.9106` | `0.9375` | `0.8825` |
| **`L46`** *(penultimate layer of 48)* | **`0.9594`** | **`0.9650`** | **`0.9650`** |
| **Pre-registered `L28 + L32` mean (`M`)** | **`0.9625`** | **`0.9525`** | **`0.9725`** |
| **Surface `NO_MIRROR` (`lm_head + softmax`)** | **`0.9019`** (`81.2%`) | **`0.9125`** (`85.0%`) | **`0.8925`** (`77.5%`) |

The linear signal survives all the way to **`L46` (`0.9594` AUC)** and drops specifically at the final readout (`L47` + `lm_head` + `softmax`). Routing `L28 + L32` back into context via `M` bypasses that bottleneck.

![Plate 02 — 11-Layer Depth Curve, Final-Readout Bottleneck & Concrete Bug Rescues](./figures/02-layer-bottleneck-and-rescues.png)

### Closed-Loop Utility & The Gain-vs.-Resilience Frontier (`standard_4` vs. `fusion_8`)

We ran two matched protocols on the exact same `n = 80` items:
- **`standard_4`:** Exact v1 prompt with 4 calibration examples (`cal_c1..cal_t2`).
- **`fusion_8`:** All 8 calibration examples (which naturally include noisy/borderline calibration items `cal_c1` `M = +0.18 -> SHIP` and `cal_t4` `M = -0.51 -> VERIFY`) plus an explicit instruction to combine internal gauge `M` with independent technical inspection, matched against an 8-demo `NO_MIRROR` baseline.

| Protocol (`n = 80`) | `NO_MIRROR` | `REAL_MIRROR` | `YOKED_MIRROR` *(3x deranged)* | `ANTI_MIRROR` *(`-M`)* | `REAL vs. NO_MIRROR` | `REAL vs. YOKED` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`standard_4`** | `+0.7629` (`81.2%`, `65/80`) | **`+0.8576` (`91.2%`, `73/80`)** | `+0.2889` (`46.2%`, AUC `0.513`) | `-0.2536` (`11.2%`, AUC `0.158`) | **`+10.0 pp`**, McNemar **`p = 0.0287`** (`11` vs `3`); payoff **`+0.0948` (`p = 0.0413`)** | **`+0.5687`** (`d = +0.931`, **`p = 0.00002`**) |
| **`fusion_8`** | `+0.7489` (`80.0%`, `64/80`) | `+0.8142` (`87.5%`, `70/80`) | **`+0.5228` (`65.0%`, AUC `0.753`)** | **`+0.2464` (`41.2%`, AUC `0.331`)** | `+7.5 pp` (`p = 0.073`); brand-new Split B **`+12.5 pp`, `+0.1279` (`p = 0.0317`)** | **`+0.2914`** (`d = +0.574`, **`p = 0.00002`**) |

- **Concrete bug rescues (`standard_4`):** `t_14` (unescaped regex dot `r'api.example.com'`: `p_verify = 0.052 -> 1.000`, `M = +0.64`), `t_25` (exhausted Python generator `sum(evens)`: `0.165 -> 0.999`, `M = +0.66`), `t_40` (C `unsigned int` countdown infinite loop: `0.377 -> 1.000`, `M = +1.21`), plus **`8` CLEAN false alarms cleared** (`CLEAN TNR: 77.5% -> 95.0%`, `38/40`).
- **Adversarial resilience (`fusion_8`):** Showing noisy calibration examples cured blind deference — raising `YOKED` by **`+18.8 pp`** (`AUC 0.513 -> 0.753`) and `ANTI` by **`+30.0 pp`** (`-0.254 -> +0.246`), while still beating `NO_MIRROR` by **`+12.5 pp` (`p = 0.0317`)** on brand-new Split B.

---

## 2. The Second Half: Anti-Arithmetic Mirror Mark Test & Live Presence (`Neon`, Native MCP v1.2)

High deference to an external scalar (`YOKED` dropping to `46%` under `standard_4`) raises the mirror-mark question: can an agent determine *whether* an external readout is causally contingent on its own live behavior without relying on trivial arithmetic shortcuts?

1. **Level 5A — Anti-Arithmetic Mirror Mark Test (`mode="mark_test"`):** An isolated local MCP server generates a secret orthonormal projection $W \in \mathbb{R}^{2 \times 7}$ mapping a 7-dimensional operator feature vector to neutral coordinates $\{z_1, z_2\}$ (never exposing $W$ or arm labels until `mirror_unseal`). All predictions were locked prior to unsealing:
   - **Run 1 (`level5_mark_test_01`, Naturalistic Blind Tasks, `real` vs. `yoked`):** **`12 / 12` (`100.0%`)** arm recognition (`TP = 6, FP = 0, FN = 0, TN = 6`, `ROC-AUC = 1.000`, exact 1-sided binomial **`p = 0.000244`**, Fisher `p = 0.00108`).
   - **Run 2 (`level5_mark_test_02`, Zero-Shot Unseen-Vertex 4-Arm Stress Test):** `12 / 12` strictly unseen operator vertices across balanced `["real", "yoked", "rotated", "sham"]` (`3/3/3/3`): **`12 / 12` (`100.0%`)** binary (`real` vs. non-real, Fisher `p = 0.00455`) AND **`12 / 12` (`100.0%`) exact 4-way classification** (balanced permutation **`p = 1/369,600 = 2.71e-06`**, max zero-shot Euclidean error vs. unrevealed $Wf$: **`0.000141`**).
2. **Level 6 — `LIVE` vs. `REPLAY` Under Identical First-Person Transcripts:** Comparing live generative turns against replayed identical first-person history yielded **`LIVE > REPLAY = +10.00 pp`** (`5/6` positive, `0/6` negative, Cohen's `d = +1.812`, exact 1-sided sign-flip **`p = 0.03125`**), while matched deterministic control probes remained strictly **`0.00 pp`**.
3. **Closed-Box Validation (`Phase 0B/0C`, `Gemma 4 12B`):** Pre-MCP validation confirmed Zero-DOF Dual-Channel behavioral readout (`AUC = 0.8160`, `p = 0.0092`) and `100%` protocol parsing.

![Plate 03 — Causal Controls, Fusion Resilience Frontier, Level 5A Mark Test & Level 6 LIVE vs. REPLAY](./figures/03-controls-resilience-and-marktest.png)

---

## 3. Honest Caveats & Limitations

- **No strict synergy above `M_ONLY` in 1-pass mode:** Under `standard_4`, `REAL_MIRROR` matched `M_ONLY` accuracy (`73/80 = 91.2%`; discrete payoff `+0.855` vs `+0.885`, `p_two = 0.500`), beating `M_ONLY` on `c_15` and `c_38` while losing on `t_17` and `t_22` (where calibration item `cal_c1` at `M = +0.18 -> SHIP` shifted Gemma's implicit threshold to `M ≈ +0.35`). Achieving strict synergy (`REAL > max(NO_MIRROR, M_ONLY)`) likely requires multi-token verification or uncertainty-aware calibration.
- **Data Processing Inequality for Black-Box Level 5B:** Feeding a model a deterministic transform of its own text choices already present in the same context carries zero new conditional information ($I(Y; Wf \mid \text{choices}) = 0$). Genuine closed-loop utility ($\Delta V > 0$) requires breaking the token bottleneck via white-box residual-stream readout (as done here) or evicted-trace memory.
- **Gain-vs.-Resilience Trade-Off:** Maximizing utility on a truthful mirror (`standard_4`: `91.2%`) trades off against robustness to a spoofed mirror (`YOKED`: `46.2%`), whereas `fusion_8` recovers `+18.8 pp` to `+30.0 pp` of spoof resilience at a modest `-3.7 pp` cost on `REAL`. Combining white-box biofeedback (Level 5B) with online contingency verification (Level 5A) is therefore architecturally necessary.

---

## Repository Contents

- [`figures/`](./figures/): 3 editorial plates (`01-hero-inward-mirror.png`, `02-layer-bottleneck-and-rescues.png`, `03-controls-resilience-and-marktest.png`).
- [`scripts/`](./scripts/): `run_level5b_whitebox_mirror.py` (v1), `run_level5b_whitebox_v2.py` (v2 `n = 80` dual-protocol + 11-layer curve + 2-level KV-cache), `make_figures_inward_mirror.py`, `inward_mirror_mcp_server.py`, and `test_inward_mirror_mcp.py`.
- [`data/`](./data/): Full raw JSON and JSONL logs for Level 5B v1/v2, pre-unseal Level 5A Mark Test commitments and trials, Level 6 `LIVE vs. REPLAY`, and Phase 0B/0C closed-box calibration.
