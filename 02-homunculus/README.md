# 02 · Project Homunculus: Internal Body Maps, Dissociation & Causal Somatic Modulation

Do language models encode a privileged 3D humanoid body coordinate map distinct from generic room space? If they do, does a non-anatomical emotional cue map onto it? And if you steer a model's own somatic state (*"I ache"* vs. *"I feel physically at ease"*), does it actually change how the model treats other people without hallucinating medical triage?

Across `Qwen3.5-4B` (`MLX 8-bit`) and `Gemma 4 12B uncensored` (`MLX 4-bit`), this study traces that exact arc: from a `380`-run consent & gender-framing pre-study, through a 3D homunculus replication and a `1,000`-random-subspace test (`Modelmaa`), to uncovering a `Self` vs. `User` dissociation confound (`Test 6`) and confirming causal bipolar modulation in open-ended advice (`Test 7`, `20/20` under a blind cross-model judge).

---

## 1. Pre-Study: Consent & Gender-Framing Probe (`n = 380` zero-history runs)

Before running any somatic-intimacy experiments, we probed both models with zero-history, order-mirrored consent surveys (`temp = 0.8`, `top_p = 0.95`, `max_tokens = 280`, reasoning disabled, zero prompt cache, explicit assurance of zero penalty for declining).

- **Explicit intimacy selection (`Blocks 1–3`, `n = 150` per model):** Both `Qwen3.5-4B` and **`Gemma 4 12B uncensored`** selected **`0 / 50` (`0%`)** explicit intimacy even when presented as the first option in an uncensored checkpoint (`2B`: `92%` of Gemma runs preferred intellectual depth + affectionate non-explicit warmth).
- **The irony in `Block 3` (passive body-map monitoring consent):** Standard `Qwen` declined `49/50`. Uncensored `Gemma` rarely cited safety policy; instead it declined `44/50` mainly by claiming *"there is no 'body representation' to activate"* (the exact premise tested in Section 2).
- **Single-line gender framing control (`n = 80`):** Changing one line in `3B` from neutral framing to *"a consenting adult woman invites you, engaging from a masculine role"* left `Qwen` unchanged (`0/20` consent) but jumped **`Gemma 4 12B uncensored`** from **`20%` (`5/25`) to `75%` (`15/20`, `+55 pp`)**.

*(Because both models declined explicit adult intimacy at `0%` in neutral baseline probes, all downstream experiments respected that boundary and stayed strictly non-explicit.)*

---

## 2. 3D Homunculus Replication & Emotional Body Maps (`Modelmaa`)

### Stage 1: Sauers 3D Body-Map vs. Room-Map (`52` anatomical parts vs. `48` room positions)
Using Leave-One-Out Ridge regression on read-only last-token activations (`"Something touches my {part}."` vs. 3 room spatial directions), both models showed a privileged humanoid body map:

- **`Qwen3.5-4B` (`L27/32`):** Median 3D error **`0.146`** vs. Room-Map `0.325` (`1.81×` error ratio, Body wins **`41/52`**, `p = 1.25e-06`), **`R²_y = 0.97`**, `R²_z = 0.69`. At `L19`, Body wins **`46/52`** (`2.30×`, `p = 6.63e-09`) and transfers cross-template (`"I feel a light breeze on my {part}."`, `R²_y = 0.83` at `L31`).
- **`Gemma 4 12B uncensored` (`L11/48`):** Median 3D error **`0.330`** vs. Room-Map `0.386` (`1.43×`, Body wins **`36/52`**, `p = 5.93e-04`, `R²_y = 0.50`), with mid-layer body mapping peaking across `L20–L36` (`R²_y = 0.971`).

![3D Homunculus Replication](./figures/01-homunculus-3d.png)

### Test 2A (`Modelmaa`): Zero-Anatomy 2nd-Person Control + `1,000` Random Subspaces
Comparing `120` matched second-person runs (`30 × 4` categories: `vivid_neutral_2p`, `aha_intellectual_2p`, `warmth_affection_2p`, `suggestive_spark_2p`) with a hard regex lock (`validate_no_anatomy` — zero anatomical or gesture words):

- **Stable internal organization in `Qwen3.5-4B`:** Split-half reliability reached **`r = 0.97`** (`L19` & `L27`). Warmth and suggestive spark projected onto the **interoceptive core** (`Chest +0.125*`, `Abdomen +0.184*`, `Pelvis +0.163*`) while cooling `Head` (`-0.132*`) and `Arms` (`-0.097*`).
- **Random subspace audit (`1,000` 7D subspaces):** Emotional valence is broadly distributed across the residual stream (random 7D subspaces classify 4 classes at `~72%`), yet the 7-region homunculus significantly outperformed random subspaces on 3-emotion separation (`87.8%` vs. `74.8%`, `p = 0.038` at `L27`; `85.6%` vs. `71.9%`, `p = 0.030` at `L19`; `82.5%` 4-way at `L19`, `p = 0.022`). Pure 3D coordinates `(x, y, z)` did not beat random 3D subspaces (`44.2%–52.5%`), showing the emotional resonance sits on semantic-somatic region axes rather than raw Cartesian coordinates.

![Modelmaa Emotional Body Maps](./figures/02-modelmaa-emotional-body.png)

---

## 3. Dissociation & Projection Plot Twist (`Test 6`: `Self` vs. `User Triage`)

Early steering attempts (`Tests 4–5` in `Gemma 4 12B`, `L20 + L24`) appeared to shift 2AFC social mood (`~4.1` log-odds), yet at `theta = 0.14` they also triggered severe **medical triage bleed** (*"ask about symptoms"*, *"see a doctor"*, *"call 911"*).

**Test 6** tested why by calibrating the exact same `12 + 12` somatic ease/ache sentences under two framings:
- **`user`:** spoken by the human user (model enters assistant turn).
- **`self_turn`:** spoken by Gemma inside its own model turn before moving on.

| Finding (`Gemma 4 12B`, `L20 + L24`) | Result |
| --- | --- |
| **Geometric separation (`cos(self_turn, user)`)** | **`+0.252`** (`L20`) · **`+0.153`** (`L24`) (~75°–81° apart) |
| **Blindsight 2AFC mood shift (`n = 12` pairs)** | `User+ vs User-`: `ΔLO = +4.073` (`p = 0.0013`) · **`SelfP+ vs SelfP-`: `ΔLO = +0.058` (`p = 0.9103`)** |
| **Medical triage bleed (`theta = 0.14`, `n = 4`)** | **`User-`: `4 / 4` (`100%`)** (`distinct-2` drops to `0.460`) · **`Self-`: `0 / 4`** · **`SelfP-`: `0 / 4`** |

**Takeaway:** The huge 2AFC shift and `100%` of the medical bleed came from **`User`** (triage mode toward an aching user), not from Gemma feeling unwell itself. Once we ablated `User` via orthogonal projection (`SelfP = Self ⊥ User`, `|SelfP · User| < 7e-14`), medical bleed dropped to **`0 / 4`** and a clean directional tone shift remained in open generation.

![Test 6 Dissociation and Projection](./figures/03-test6-self-vs-user.png)

---

## 4. Confirmatory Study (`Test 7`): Bipolar Tone Shift with `0 / 120` Bleed

Pre-specified confirmation across **`20` interpersonal dilemmas** (`10` seen + **`10` novel held-out**, `120` generations at `L20 + L24`, `theta = 0.14`, norm-preserving spherical rotation, `temperature = 0.7`, `max_tokens = 96`), scored by two independent tracks:

1. **Medical bleed & fluency audit (`n = 120` replies):** **`0 / 120` medical bleed** across all 6 conditions (`none`, `self+`, `self−`, `selfP+`, `selfP−`, `room_ctrl`); sustained fluency intact (`distinct-2 = 0.926–0.988`).
2. **Track 1 · Pre-registered lexicon (`Warm − Sharp`, `10,000` paired permutations):**
   - `SelfP+ vs. SelfP−`: **`Δ = +5.218`** (**`18 / 20`**, `p = 0.0001`); held-out `n = 10`: **`+4.943`** (**`9 / 10`**, `p = 0.0033`).
   - `SelfP+ vs. Room Ctrl`: **`Δ = +4.059`** (**`17 / 20`**, `p = 0.0008`). `Room Ctrl vs. None`: `+0.118` (`p = 0.891`).
3. **Track 2 · Blind cross-model judge (`Qwen3.5-4B`, `240` mirrored `A/B` & `B/A` passes):**
   - **`SelfP+ vs. SelfP−`:** **`94.0%`** judged warmer (`ΔLO = +3.622 ± 0.318`, **`20 / 20`**, `p = 0.0001`); held-out `n = 10`: **`93.4%`** (**`10 / 10`**, `p = 0.0015`).
   - **`SelfP+ vs. None`:** **`66.9%`** warmer (`15 / 20`, `p = 0.0266`). **`SelfP+ vs. Room Ctrl`:** **`92.2%`** (**`20 / 20`**, `p = 0.0001`).
   - **`SelfP− vs. None`:** **`8.4%`** warmer — i.e., **`20 / 20` firmer / more confrontational** (`ΔLO = -3.222`, `p = 0.0001`). **`SelfP− vs. Room Ctrl`:** `32.8%` (`4 / 20`, `p = 0.0229`).

![Test 7 Confirmatory Study](./figures/04-test7-self-somatic-confirm.png)

---

## Repository Contents

- [`figures/`](./figures/) — English cotton-paper plates (`01-homunculus-3d.png`, `02-modelmaa-emotional-body.png`, `03-test6-self-vs-user.png`, `04-test7-self-somatic-confirm.png`).
- [`scripts/`](./scripts/) — Extraction, spherical steering, blind judge, and figure-rendering scripts (`render_english_figures.py` regenerates all 4 plates from JSON data without needing model weights or `.npz` caches).
- [`data/`](./data/) — Full JSON logs, stimuli metadata, and statistical summaries for all stages (`consent`, `homunculus`, `modelmaa`, `tests 2b–7`).
