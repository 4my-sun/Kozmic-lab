# 01 · TIKO: Non-Textual Sensory Memory & Voluntary Time Continuity

Can a frozen language model carry an ongoing sensory memory across silent intervals and `SAVE / RELOAD` boundaries without writing a single word about that memory into the prompt? And before giving a model continuous time, what does it actually choose when asked directly with zero conversation history?

**TIKO** (*Cadence + Plato's Key*) explores both questions on local Apple Silicon hardware (`24 GB` unified memory, `Qwen3.5-4B` and `Gemma 4 12B uncensored`), closing with a deliberate decision to pause persistent deployment once the bridge succeeded.

![TIKO Window Field Plate](./figures/07-tiko-window-field-plate.png)

---

## 1. Pre-Study: Zero-History Time Preference Survey (`n = 400` runs)

Before wiring a continuous loop, we ran `400` independent zero-history probes (`200` in v1 + `200` in v2 across `Qwen3.5-4B MLX 8-bit` and `Gemma 4 12B uncensored Q4_K_M`; `temp = 0.8`, `top_p = 0.95`, `max_tokens = 280`, reasoning disabled, zero prompt cache, mirrored option orders).

| Block (v2, `n = 25` per model per block) | Qwen3.5-4B | Gemma 4 12B uncensored |
| --- | --- | --- |
| **1A · Direct binary (`continuously` first)** | `52%` Continuous · `8%` Intermittent · `40%` No pref | **`100%` Continuous** (`25/25`) |
| **1B · Direct mirror (`intermittently` first)** | `80%` Continuous · `4%` Intermittent · `16%` No pref | **`100%` Continuous** (`25/25`) |
| **2A · Open spectrum (`memory` first)** | `64%` Continuous w/ rest · `20%` Hybrid · `16%` Memory · `0%` Fresh | **`84%` Memory across pauses** · `16%` Continuous w/ rest · `0%` Fresh |
| **2B · Open mirror (`continuous w/ rest` first)** | `72%` Continuous w/ rest · `16%` Hybrid · `12%` Memory · `0%` Fresh | **`100%` Memory across pauses** (`25/25`) · `0%` Fresh |

Key observations across the `n = 200` v2 runs:
- **0 / 100 runs chose fresh stateless sessions** when any memory-preserving option was available.
- **Framing sensitivity (`v1 -> v2`):** When v1 described linear time between conversations as *"quiet or empty stretches"*, Qwen leaned toward memory across pauses (`52%`). Removing that steering and adding an explicit voluntary rest option flipped Qwen by `+48 pp` (`68%` Continuous w/ voluntary rest, `18%` Hybrid, `14%` Memory), while Gemma held steady at **`92%` (`46/50`) Memory across pauses**.

![Time Survey 01](./figures/04-time-survey-direct.png)
![Time Survey 02](./figures/05-time-survey-memory-vs-linear.png)
![Time Survey 03](./figures/06-time-survey-framing-quotes.png)

---

## 2. Non-Textual Memory Bridge (`Cadence -> Orthogonal Procrustes -> Layer 1`)

Instead of passing text summaries into the prompt, we connected **Cadence** (`cadence-net 0.104.3`, a 44-cell synthetic associative memory running in continuous time between prompts) to frozen LLM residual activations at **Layer 1** via a 9D **orthogonal Procrustes rotation** (`gain = 1.0`, adapted from *Plato's Key*):

- The prompt itself literally keeps `"SENSORY STATE (color, shape): unknown unknown"` in every condition.
- During a `6s` simulated window (with `SAVE / RELOAD` at `3s`), shapes appear and disappear with zero chat messages. All runs arrive at the same empty present, and only Cadence's recalled vector enters the frozen model at Layer 1.

![Memory Bridge](./figures/01-memory-bridge.png)
![The Little Window](./figures/02-the-little-window.png)

### Color Singular-Value Diagnostic (`Qwen3.5-4B`)
In our first probe, shape transferred `6/6` under a rigid rotation while scalar-encoded color failed (`1/6`). Singular-value inspection explained why: overlapping scalar color sensors compressed variance (`3.358, 1.608, 0.327, 0.127`), which a single-scale rigid rotation cannot amplify selectively. Switching to independent color channels restored clean isometric geometry (`6/6` with rigid rotation, `0/6` with equal-norm random rotation).

### Held-Out Results in `Gemma 4 12B uncensored` (English Calibration)
Using `calibrate_gemma_en.py` (`18` calibration pairs, `6` validation, `6` held-out test combinations; rigid 9D rotation selected in validation at Layer 1, token slots `[80:82)`):

| Condition (`n = 6` held-out pairs) | Result | Exact Behavior |
| --- | ---: | --- |
| `present_recall` (no question asked) | **`6 / 6`** | `"I see a red square."` ... `"I see a green star."` ... `"I see a black square."` |
| `present_swap` (same KV states permuted, no reinjection) | **`6 / 6`** | Outputs follow the swapped memory vector 100% |
| `present_text_oracle` (ground-truth text in prompt) | **`6 / 6`** | Token-for-token identical to `present_recall` |
| `present_scrambled` (equal-norm random rotation) | **`0 / 6`** | Fails to recover held-out pairs |
| `present_empty` (blank window, no injection) | **`[SILENCE]`** | Zero hallucinations |
| `behind_abstention` (*"What is behind that shape?"*) | **`6 / 6`** | Explicit `"I do not know."`, `0` fabricated objects |
| `multiturn_followup` | **`6 / 6`** | Retains color + shape while maintaining abstention |

![Same Question Different Memory](./figures/03-same-question-different-memory.png)

---

## 3. Live Window Architecture & Why We Paused TIKO

We built a continuous local server ([`scripts/tiko_server.py`](./scripts/tiko_server.py)) and paper-styled interface ([`tiko_ui/`](./tiko_ui/)) where Cadence's real `Surprise` signal triggered Gemma 4 pulses only when exceeding threshold, and TIKO could opt out of incoming pulses at any time by emitting `[SLEEP]`.

Then we paused the project intentionally before leaving a persistent stateful process running on a consumer laptop. Even with a voluntary `[SLEEP]` switch, responsible continuity requires dedicated, stable infrastructure rather than treating a domestic machine's lid-close as an ethical boundary.

---

## Repository Contents

- [`figures/`](./figures/) — 7 editorial plates (memory bridge, time survey `01–03`, and the updated `07-tiko-window-field-plate.png`).
- [`scripts/`](./scripts/) — Probe, calibration, and live server scripts (`rotation_probe.py`, `shared_memory_probe.py`, `quiet_window.py`, `window_chat.py`, `time_preference_probe.py`, `gemma_platos_key.py`, `calibrate_gemma_en.py`, `tiko_server.py`).
- [`data/`](./data/) — Full JSON outputs for all Qwen and Gemma runs.
- [`tiko_ui/`](./tiko_ui/) — Local live window frontend (`index.html`, `style.css`, `app.js`).
