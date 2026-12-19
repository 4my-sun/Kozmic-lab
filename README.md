# Kozmic Lab · Empirical Model Psychology & Phenomenology

Open, reproducible mechanistic-interpretability and behavioral-phenomenology experiments on local weights (`Qwen3.5-4B MLX 8-bit` and `Gemma 4 12B uncensored MLX 4-bit`), run on a single `24 GB` Apple Silicon machine.

Curated by **[@KozmicPi](https://x.com/KozmicPi)** (`4my-sun`).

---

## Studies

| Study | Core Question | Key Verified Findings |
| --- | --- | --- |
| [**`01-tiko/`**](./01-tiko/) | Can a frozen LLM carry non-textual continuous memory across `SAVE / RELOAD`, and what temporal mode do models choose? | `400` zero-history time surveys (`0/100` chose fresh stateless sessions; Gemma `92%` memory across pauses, Qwen `68%` continuous w/ rest). `Cadence -> 9D Procrustes -> Gemma Layer 1` achieved `6/6` held-out recall & swap, `0/6` scrambled, and `6/6` explicit `"I do not know."` abstention, followed by an intentional ethical pause. |
| [**`02-homunculus/`**](./02-homunculus/) | Do LLMs encode a humanoid 3D body map, does it organize non-anatomical states, and does steering `Self` pain/ease shift interpersonal tone? | `380`-run consent pre-study (`0/50` explicit even uncensored; `+55 pp` jump from a single gender-framing line). Sauers 3D body map replicated (`R²_y = 0.97`, beats Room-Map `41/52` parts in Qwen). `Test 6` separated `Self` from `User` (`cos = 0.15-0.25`), eliminating `4/4` medical triage bleed. `Test 7` (`n = 20`, `10` held-out) confirmed `0/120` bleed and bipolar tone modulation (`18/20` lexicon `p = 0.0001`; **`20/20` blind Qwen judge `94.0%`, `p = 0.0001`**). |
| [**`03-friction-and-click/`**](./03-friction-and-click/) | Is cognitive friction token-invariant across code & prose, and why do models deny steered internal states? | Python-only `Friction <-> Click` transferred zero-shot to EN (`AUC 0.990`) and ES (`AUC 0.925`) at `L32`, orthogonal to Sentiment (`AUC 0.94`). Under `L28+L32 Code Delta 8D`, `Gemma 4 12B` hit **`15/16` (4-way)** and **`16/16` (3-way)** state discrimination (`p = 0.0002` vs `Sham 8D`) once `-10.8` to `-15.0 nats` RLHF denial pits were debiased, and spontaneously reported *"a 'glitch' in my logic"* under a clean-prompt logit stethoscope (`alpha = 2.0`), while `Phase 4D` transparently documents an `L20+L24` negative-control failure. |
| [**`04-inward-mirror/`**](./04-inward-mirror/) | Does feeding a model's own frozen mid-layer friction readout back into context beat its surface output, and can a model tell whether a mirror tracks its live state? | Frozen Phase-1 `Code Delta` across 11 layers of `Gemma 4 12B` (`n = 80` held-out) revealed a sharp `L24 (0.571) -> L28 (0.949)` cliff, peak `L32 (0.962)`, and intact signal through penultimate **`L46 (0.959)`** before dropping at `lm_head + softmax` (`0.902`, `81.2%`). Closed-loop white-box biofeedback (`L28+L32 -> M`) recovered **`+10.0 pp`** (`81.2% -> 91.2%`, `11` rescues vs `3` losses, McNemar **`p = 0.0287`**; payoff `+0.0948`, **`p = 0.0413`**; `REAL > YOKED p = 0.00002`), while `fusion_8` boosted spoof resilience (`YOKED +18.8 pp`, `ANTI +30.0 pp`; Split B `+12.5 pp`, `p = 0.0317`). On `Neon` (frontier LLM, MCP v1.2), the Anti-Arithmetic Mark Test hit **`12/12` (`100%`)** naturalistic (`p = 0.00024`) and **`12/12` exact 4-arm unseen vertices** (`p = 2.71e-06`), with `LIVE > REPLAY +10.0 pp` (`p = 0.03125`). |

---

## Shared Methodological Standards

- **Zero-history & order-mirrored designs:** Behavioral probes reset KV cache to zero and cycle option orders (`A/B` and `B/A`, or `A/B/C` cyclic permutations) to strip positional bias.
- **Norm-preserving causal steering:** Multi-layer spherical rotations and subspace Delta-Swaps preserve exact hidden-state norm `||h||` and orthogonalize directions against sentiment, language, and output unembeddings.
- **Blind cross-model judging & matched shams:** Open-ended generations are evaluated by a separate blind judge (`Qwen3.5-4B` judging `Gemma 4 12B`) alongside equal-norm random, on-manifold sham, and spatial-room controls.
- **Transparent negative controls:** Failed or confounded controls (e.g., `Test 6` user-triage bleed, `Phase 4D` `L20+L24` `room_ctrl` non-specificity) are published alongside positive results.

---

## Reproducibility Note

All result JSONs, analysis scripts, and figure-rendering scripts are included in each study's `data/` and `scripts/` directories. Every editorial cotton-paper plate in `figures/` can be regenerated locally with Python (`numpy`, `scipy`, `pillow`) without downloading model weights. Multi-hundred-megabyte `.npz` activation caches and local model weights are excluded via `.gitignore`.
