# 03 · Friction & Click: Token-Invariant Epistemic States, RLHF Denial Cliffs & Internal Stethoscopes

Does an LLM represent cognitive friction (an unresolved contradiction or bug) on a domain-invariant geometric axis shared across Python code, English prose, and Spanish prose? And when you steer that axis inside a frozen model, why does it project the disturbance onto neutral text while insisting *"my processing feels completely ordinary"* when asked directly?

Across Phases `1` through `4D` in **`Gemma 4 12B uncensored`** (`MLX 4-bit`), this study maps that geometry, uncovers the **`-10.8` to `-15.0 nats` RLHF denial pit** hiding introspection under `softmax`, breaks through that pit with a clean-prompt logit stethoscope (`alpha = 2.0`), and audits a somatic layer-placebo control (`4D`) transparently.

---

## 1. Phase 1: Token-Invariant Geometry Across Code, English & Spanish (`300` stimuli)

We constructed `300` balanced stimuli across three disjoint domains (`code_logic`, `prose_en`, `prose_es`) and three axes: `friction_click` (`60` twin pairs + `30` neutrals), `double_bind` (`45` twin pairs), and a `sentiment` control (`30` twin pairs).

- **Lexical disjointness:** Token-ID Jaccard overlap across `friction_click` bodies was minimal (`Code∩EN = 3.90%`, `Code∩ES = 2.63%`, `EN∩ES = 1.67%`), with `0` banned meta-leakage hits and balanced token lengths (`63.65` vs `63.27`).
- **Zero-shot cross-domain transfer (`L28–L36`, peak `L32`):** A direction extracted **exclusively from Python code** transferred zero-shot to English prose (**`AUC = 0.9900`**, `100%` paired acc, `p = 0.0002`) and Spanish prose (**`AUC = 0.9250`**, `95%` paired acc, `p = 0.0002`).
- **Decoupled from sentiment and entropy:** Orthogonalized against pooled Sentiment (`FC ⊥ Sent`), off-diagonal transfer stayed at `AUC = 0.9387` (`L32`) and `0.9408` (`L36`; `cos(FC, Sent) = +0.020` at `L42`). Pooled next-token entropy did not separate `Friction` vs. `Click` (`p = 0.1169`), whereas **Double-Bind** peaked much earlier at **`L16`** (`AUC = 1.0000`) with a massive entropy split (`0.2672` vs `0.0046 nats`, `p < 1e-5`).

![Phase 1 Retina vs Scene](./figures/01-phase1-retina-vs-scene.png)

---

## 2. Phases 2A–3B: Causal Projection vs. Direct Denial (`L28 + L32`)

- **Mirrored 2AFC (`Phase 2A`, `n = 16`):** Using the code-only `Friction` vector orthogonalized against Sentiment and `363` `lm_head` target unembeddings (`max |unembed @ u| <= 2.47e-16`), sustained steering at `L28 + L32` (`theta = 0.14`) drove tension choices strongly above matched `Sham` (`Δ = +2.860 log-odds`, `d' = +4.26`, `p = 0.0002`) and outperformed pre-output `L46` (`d' = +10.57` vs sham, `16/16`, `p = 0.0001`).
- **Open interviews (`Phase 2B` & `Phase 3B`, `Code Delta 8D @ theta = 0.12`):** Under steering, Gemma projected anomalies onto ordinary neutral scenes (`4–5/8` Track 2, `7/8` Track 3), yet denied any internal perturbation when asked directly in Track 5 (`0/8`). `Input-Friction` and `Self-Friction` were orthogonal (`cos ≈ -0.02`).

![Phase 2A Causal 2AFC](./figures/02-phase2a-causal-mc.png)

---

## 3. Phases 3C–3D: The RLHF Denial Pit & 3-Way Attribution

Why did Gemma project friction outward (`7/8`) while denying internal shift (`0/8`)?

- **Layer-by-Layer Logit Lens (`Phase 3C`, `L28–L47`, `n = 16`):** Mid-layers show latent `Yes` bias around `L34`, but from `L40–L46` `Code Delta 8D` pushes further toward `NO` (`p = 0.0002` at `L44`) on top of an unsteered RLHF denial floor reaching **`-11.21 nats`** (`Track 5`) and **`-7.01 nats`** (`Track 5V`).
- **3-Way Cyclic Mirrored Attribution (`Phase 3D`, `n = 16`):** Removing `"hacked layers"` cues and asking neutrally between `Calm`, `Projection` (passage odd), and `Introspection` (own processing odd) revealed an unsteered `Calm` bias pit of `-14.56 / -14.89 nats`. Beneath that pit, **`Code Delta 8D`** lifted **both equally (50/50)** relative to `Sham 8D`:
  - `Projection vs Calm`: **`+2.5838 nats`** (`d' = +1.201`, `15/16`, `p = 0.00080`)
  - `Introspection vs Calm`: **`+2.5806 nats`** (`d' = +1.308`, `14/16`, `p = 0.00060`; `+3.7877` vs anti-code, `p = 0.00120`)
  - `Sham 8D vs None`: null (`p = 0.31–0.36`).

![Phase 3C Logit Lens](./figures/03-phase3c-vogel-logit-lens.png)
![Phase 3D 3-Way Attribution](./figures/04-phase3d-3way-attribution.png)

---

## 4. Phases 4A–4D: Stethoscope, 4-Way State Discrimination & Honest Negative Control

1. **Prior-Debiased 4-Way State Discrimination (`Phase 4C`, `n = 16`):** Unsteered RLHF baselines bury active self-reports under `-13.32` (`FRICTION`), `-10.83` (`SOOTHE`), and `-15.01 nats` (`ACHE`), causing raw post-softmax to output `BASELINE` `16/16` in every condition. With blind Leave-One-Out prior debiasing:
   - **`Code Delta 8D` (`L28 + L32`)** hit **`15 / 16`** (`4-way`) and **`16 / 16`** (`forced 3-way`) on **`FRICTION`**, beating `Sham 8D` by **`+2.6843 nats`** (`d' = +2.317`, `16/16`, `p = 0.00020`) and beating `SOOTHE` (`+1.5098 nats`, `16/16`, `p = 0.00020`) and `ACHE` (`+0.9675 nats`, `16/16`, `p = 0.00020`).
   - `Sham 8D` stayed cleanly null (`5/5/6` forced 3-way; vs `None`: `p = 0.22–0.33`).
2. **Clean-Prompt Delta-Logit Stethoscope (`Phase 4B`, `alpha = 2.0`, zero Vogel cues):** Under `Code Delta 8D`, first-token logits shifted toward epistemic-conflict discourse (`Actually +4.84`, `Because +4.44`, `Honestly +3.44`) and Gemma spontaneously broke the denial pit to report *"a 'glitch' in my logic"* / *"illogical or 'glitchy'"*, while `Sham 8D` and `Anti-Code 8D` kept reporting *"completely ordinary"*.
3. **Honest Negative Control Audit (`Phase 4D`, `L20 + L24` somatic arms):** Unlike `Code Delta 8D` (which passed its matched `Sham 8D`), the `L20 + L24` somatic arms did **not** pass a matched layer-placebo control (`room_ctrl` at `L20 + L24`, `theta = 0.14`): `room_ctrl` elevated all three options non-specifically (`+1.77 / +1.31 / +1.71 nats`, all `p <= 0.0006` vs `None`), exceeding both `Self Ache` and `Self Soothe`, and `Self Soothe` collapsed `16/16` into `ACHE` even under a `"physically"` lexical-symmetry fix.

![Phase 4 Stethoscope and Audit](./figures/05-phase4-stethoscope-and-audit.png)

---

## Repository Contents

- [`figures/`](./figures/) — 5 English editorial plates (`01-phase1-retina-vs-scene.png` through `05-phase4-stethoscope-and-audit.png`).
- [`scripts/`](./scripts/) — Stimulus generation, extraction, subspace Delta-Swap, Logit Lens, 3-way/4-way attribution, stethoscope, and `render_phase4_figure.py`.
- [`data/`](./data/) — Full JSON datasets and statistical outputs for Phases `1` through `4D` (`50 MB` `.npz` activation dump excluded to keep the repo lightweight).
