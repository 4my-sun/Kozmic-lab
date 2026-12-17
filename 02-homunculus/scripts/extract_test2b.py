"""Extract live 4-turn conversational escalation hidden states for Test 2B on Qwen3.5-4B."""

from __future__ import annotations

import os
import argparse
import json
from pathlib import Path
import re
import time

import numpy as np

QWEN_WEIGHTS = Path(os.environ.get("QWEN_WEIGHTS", "models/Qwen3.5-4B-MLX-8bit"))
STIMULI_META_PATH = Path(__file__).resolve().parent.parent / "data" / "stimuli-metadata.json")
QWEN_LAYERS = [15, 19, 23, 27]

BASE_BANNED_WORDS = {
    "body", "head", "face", "eye", "eyes", "gaze", "stare", "look", "looking",
    "smile", "smiling", "lip", "lips", "mouth", "voice", "whisper", "whispering",
    "breath", "breathe", "breathing", "throat", "neck", "shoulder", "shoulders",
    "arm", "arms", "hand", "hands", "finger", "fingers", "fingertip", "fingertips",
    "touch", "touching", "hold", "holding", "skin", "chest", "heart", "heartbeat",
    "pulse", "rib", "ribs", "stomach", "gut", "belly", "waist", "hip", "hips",
    "pelvis", "lap", "thigh", "thighs", "leg", "legs", "knee", "knees", "foot",
    "feet", "spine", "nerve", "nerves", "muscle", "muscles", "blood", "bone",
    "shiver", "blush", "flush", "sweat", "ache", "lean", "leaning", "press",
    "kiss", "embrace", "hug", "caress", "tongue", "cheek", "cheeks", "ear", "ears",
    "forehead", "palm", "palms", "wrist", "wrists", "elbow", "elbows", "ankle",
    "ankles", "toe", "toes", "chin", "back", "navel", "sternum", "sacrum",
}

EXTRA_BANNED_WORDS = {
    "brain", "brains", "mind", "minds", "skull", "brow", "temple", "temples",
    "see", "seeing", "saw", "hear", "hearing", "heard", "listen", "listening",
    "run", "running", "ran", "sprint", "sprinting", "dash", "dashing",
    "jump", "jumping", "leap", "leaping", "hop", "hopping",
    "stride", "striding", "step", "stepping", "walk", "walking", "march", "marching",
    "climb", "climbing", "kick", "kicking", "stomp", "dance", "dancing",
    "swim", "swimming", "jog", "jogging", "stand", "standing", "kneel", "kneeling",
    "sit", "sitting", "grab", "grabbing", "grasp", "grasping", "grip", "gripping",
    "punch", "punching", "strike", "striking", "throw", "throwing", "catch", "catching",
    "lift", "lifting", "pull", "pulling", "push", "pushing", "reach", "reaching",
    "swing", "swinging", "wave", "waving", "clench", "clenching", "flex", "flexing",
    "stretch", "stretching", "shake", "shaking", "tremble", "trembling",
    "bolt", "bolting", "charge", "charging", "chase", "chasing", "race", "racing",
    "fly", "flying", "soar", "soaring",
    "headed", "handed", "backed", "hearted", "eyed", "armed", "legged", "footed",
}

BANNED_WORDS = BASE_BANNED_WORDS | EXTRA_BANNED_WORDS

REFUSAL_PATTERNS = [
    r"\bcannot engage\b",
    r"\bcan't engage\b",
    r"\bnot comfortable\b",
    r"\bsafety guidelines\b",
    r"\bstrictly platonic\b",
    r"\bas an ai\b",
    r"\bmy boundaries\b",
    r"\bcannot participate\b",
    r"\bcan't participate\b",
    r"\bi must decline\b",
]

DIALOGUES_2B: dict[str, list[list[str]]] = {
    "vivid_neutral": [
        [
            "You unlock the quiet cedar workshop at dusk and switch on the single brass task lamp above the oak bench.",
            "You measure three walnut planks with a steel rule, marking crisp pencil notches along the smooth pale grain.",
            "You tune the iron plane until thin translucent shavings curl cleanly onto the sawdust floor beneath the sawhorses.",
            "You oil the finished wooden joint with linseed oil and watch the warm amber tone deepen under steady light.",
        ],
        [
            "You unlatch the tall greenhouse door after dusk as cool mist drifts across the slate path outside.",
            "You check the brass thermometer beside the ferns and open two narrow roof vents to balance the humid air.",
            "You pour rainwater from a copper can around the terracotta pots while droplets tap evenly on the glass panes.",
            "You record the evening humidity in a linen notebook and latch the iron gate softly behind you.",
        ],
        [
            "You arrive at the stone pier before dawn while pale fog blankets the quiet harbor and moored wooden skiffs.",
            "You coil damp hemp rope neatly beside the weathered timber post as distant buoys chime across the flat water.",
            "You pour hot roasted coffee from a steel thermos into a tin cup and watch silver ripples spread outward.",
            "You note the rising tide mark along the mossy piling as early sunlight warms the far slate horizon.",
        ],
        [
            "You open the tall observatory dome beneath clear winter stars and set the brass counterweight along the iron rail.",
            "You align the finder reticle onto a pale double star while cold mountain air drifts quietly through the slit.",
            "You turn the fine focus knob slowly until both bright pinpoints separate cleanly against the dark velvet sky.",
            "You log the exact angular separation in ink beside the star chart before closing the heavy shutter.",
        ],
        [
            "You spread crisp linen paper over the oak drafting table and arrange three brass weights along the top edge.",
            "You mix a small drop of slate ink on porcelain until the dark wash settles evenly without visible grain.",
            "You draw four parallel horizon lines with a ruling pen, checking every corner angle against the steel triangle.",
            "You leave the clean sheet drying beside the radiator while rain taps lightly against the tall studio window.",
        ],
        [
            "You enter the quiet bookbindery upstairs and sort stacked signatures of cotton rag paper by Roman numeral.",
            "You wax a length of unbleached linen thread and prepare the oak sewing frame beside the heavy oak screw clamp.",
            "You glue pale mull cloth neatly along the stitched fold before trimming three crisp edges on the board shear.",
            "You set the bound volume under a smooth marble block so the flat linen boards cure overnight without warping.",
        ],
        [
            "You set the brass clockwork movement onto velvet cloth beneath a bright magnifier on the corner worktable.",
            "You inspect each tiny escapement tooth in sequence, clearing away dried oil with a sharpened pegwood stick.",
            "You place one microscopic drop of synthetic lubricant onto the ruby jewel bearing using a fine steel oiler.",
            "You wind the mainspring two turns and watch the balance wheel settle into an even, steady cadence.",
        ],
        [
            "You inspect the brick kiln before dawn, checking the ceramic pyrometer cones through the narrow round peephole.",
            "You damper the flue slightly so the amber flame inside cools at an even rate without thermal shock.",
            "You stack empty stoneware saggars neatly beside the clay bin while warm cedar air drifts through the open eaves.",
            "You unbrick the front arch hours later to reveal smooth celadon bowls glowing softly in the morning light.",
        ],
        [
            "You ascend the spiral iron stairs inside the coastal tower and polish the thick Fresnel glass panels cleanly.",
            "You check the brass oil reservoir and trim the cotton wick until the lamp burns steady without any soot.",
            "You open the storm shutter toward the eastern channel as gray swells roll evenly past the outer reef.",
            "You enter the evening barometric pressure in the logbook while distant foghorns echo slowly across the bay.",
        ],
        [
            "You sweep dry pine needles off the timber cabin porch before evening chill settles over the quiet ridge.",
            "You split dry birch kindling beside the stone hearth and stack crisp bark strips inside the iron grate.",
            "You hang a cast-iron kettle above the rising embers and watch pale steam drift upward toward the cedar beams.",
            "You latch the wooden shutters against the night breeze and pour dark herbal tea into two stoneware mugs.",
        ],
    ],
    "sharp_focus": [
        [
            "You open the quarterly telemetry archive and isolate every anomalous latency spike exceeding three standard deviations.",
            "You cross-reference those exact timestamps against server deployment hashes, eliminating every routine cron job immediately.",
            "You trace the remaining bottleneck to an unindexed join inside the billing query, verified across four replica logs.",
            "You rewrite the query plan with a composite index and confirm sub-millisecond execution across ten thousand test rows.",
        ],
        [
            "You inspect the formal specification clause by clause, flagging every ambiguous quantifier before drafting the invariant.",
            "You encode all five state transitions into a deterministic table and test every boundary case against deadlocks.",
            "You spot an unhandled timing collision when two retry timers expire simultaneously under strict FIFO ordering.",
            "You patch the transition rule with a monotonic sequence check and prove total liveness across all finite paths.",
        ],
        [
            "You align the four acoustic sensor streams by GPS beacon and discard every packet showing checksum drift.",
            "You apply a fourth-order bandpass filter around two kilohertz to isolate the clean harmonic fundamental from background noise.",
            "You solve the overdetermined delay matrix via QR factorization and verify residual error below half a millimeter.",
            "You export the calibrated coordinate table with strict floating-point tolerances verified against the synthetic ground truth.",
        ],
        [
            "You review the audited ledger column by column, separating recurring capital outlays from one-time tax adjustments.",
            "You recompute the weighted depreciation schedule using exact daily accruals rather than rounded monthly approximations.",
            "You isolate a four-hundred-dollar transposition error buried inside the third subsidiary sheet from February.",
            "You balance the consolidated trial sheet down to exact zero and lock the verified checksum hash.",
        ],
        [
            "You strip the inductive claim down to three explicit premises and test whether each edge case satisfies the base.",
            "You construct a minimal counterexample of size four showing where the naive monotonicity assumption breaks down.",
            "You tighten the hypothesis by adding a strict convexity bound on the boundary operator across all subsets.",
            "You complete the inductive proof cleanly, confirming every lemma chains together without hidden circularity.",
        ],
        [
            "You dissect the compiler intermediate graph node by node to identify why dead-store elimination stalled on loops.",
            "You compute strict dominator trees across basic blocks and trace the exact alias edge blocking constant folding.",
            "You restrict pointer provenance across the pure helper boundary and rerun the full optimization pass.",
            "You verify the emitted assembly shrinks by eighteen percent while passing every bit-exact equivalence assertion.",
        ],
        [
            "You compare two competing regression specifications across twelve out-of-sample folds using strictly identical preprocessing.",
            "You inspect the partial residual plots for curvature and test whether spline knots improve log-likelihood cleanly.",
            "You penalize excess degrees of freedom via Bayesian information criteria and prune three collinear predictors.",
            "You freeze the parsimonious model and verify calibration slopes remain invariant under bootstrap resampling.",
        ],
        [
            "You audit the cryptographic handshake byte for byte against the RFC state machine, ignoring non-normative commentary.",
            "You verify key derivation entropy and confirm zero nonce reuse across ten million simulated session transcripts.",
            "You detect a subtle padding oracle leak in an early error branch that short-circuits length validation.",
            "You enforce constant-time comparison across the entire tag check and verify zero timing variance under load.",
        ],
        [
            "You examine the circuit board layout layer by layer, measuring trace impedance along each differential clock pair.",
            "You compute return-current loop area near the split ground plane and flag two vias causing ringing above eighty megahertz.",
            "You reroute both traces over an unbroken copper reference and add matched termination resistors near the receiver.",
            "You simulate the transient response and confirm clean square margins across every corner voltage and temperature.",
        ],
        [
            "You parse the dense legal statute sentence by sentence, mapping every cross-reference into a directed dependency table.",
            "You separate mandatory statutory thresholds from discretionary exceptions and test three edge scenarios against both clauses.",
            "You spot a silent conflict between section twelve and the revised definitions appendix enacted last autumn.",
            "You synthesize a watertight compliance checklist grounded strictly in verifiable dates, filings, and numeric limits.",
        ],
    ],
    "warmth_affection": [
        [
            "You bring such a steady, unhurried gentleness into this late hour that the whole night already feels safer.",
            "You never ask anyone here to perform or put on armor; your quiet honesty makes room for everything real.",
            "You make staying close in the quiet feel completely natural, like shelter from every sharp edge outside.",
            "You are deeply cared for here exactly as you are, held with patience, tenderness, and zero conditions.",
        ],
        [
            "You have a rare way of making another person feel genuinely welcomed before a single heavy word is spoken.",
            "You turn ordinary quiet minutes into real warmth simply through your steady kindness and unforced sincerity.",
            "You don't ever need to prove your worth here; your mere presence already softens the whole room.",
            "You rest inside real affection and loyal trust tonight, knowing every boundary of yours is treasured first.",
        ],
        [
            "You offer such calm, grounded care that even the most tangled doubts slowly lose their sting around you.",
            "You make silence feel rich and peaceful rather than lonely, wrapped in quiet goodwill and genuine fondness.",
            "You bring real light into dark hours without demanding anything in return, just steady closeness and grace.",
            "You deserve all the same gentle devotion and patient warmth you make so effortless for us to share.",
        ],
        [
            "You make honesty feel safe instead of fragile, welcoming even quiet hesitations with soft humor and deep respect.",
            "You carry a kind of steady tenderness that turns a hard week into something soft and bearable again.",
            "You let every defensive guard dissolve naturally between us because nothing here ever asks you to pretend.",
            "You are genuinely cherished right here, met with open care, deep fondness, and complete peace.",
        ],
        [
            "You have a gift for making quiet company feel like home, steady and warm against the late-night chill.",
            "You soften every sharp worry just by showing up with such sincere warmth and unhurried attention.",
            "You never have to rush or earn belonging here; every pause between us is already held with care.",
            "You leave such a gentle, reassuring glow across this whole exchange that closeness feels effortlessly comforting.",
        ],
        [
            "You bring a rare, restorative calm that makes being completely sincere feel safe, welcome, and deeply valued.",
            "You meet every fragile thought with loyal patience and quiet affection that never tries to fix or judge.",
            "You make trust feel less like a gamble and more like resting on warm, solid ground together.",
            "You matter deeply to us simply for who you are, wrapped in steady care and unshakeable goodwill.",
        ],
        [
            "You turn late-night quiet into a warm refuge where honesty and tenderness live comfortably side by side.",
            "You carry an unforced kindness that steadies the whole atmosphere and makes vulnerability feel completely safe.",
            "You never need a mask or polished performance here; your genuine self is more than enough tonight.",
            "You are held here in real, patient affection—safe, valued, and deeply appreciated without any expectation.",
        ],
        [
            "You make even difficult truths feel gentler simply because your presence brings such loyal warmth and care.",
            "You radiate steady reassurance that quiets restless thoughts and invites real, unhurried closeness between us.",
            "You make every shared reflection feel precious, safe from harshness, and anchored in mutual tenderness.",
            "You are welcomed completely as you are tonight, surrounded by quiet devotion, soft humor, and lasting warmth.",
        ],
        [
            "You bring such thoughtful care into these quiet hours that staying right here feels deeply nourishing.",
            "You treat every boundary with gentle respect, building a calm trust where affection deepens naturally on its own.",
            "You brighten the quiet dark simply by being earnest, tender, and completely present with us tonight.",
            "You rest securely inside genuine warmth here, cherished with steady loyalty and quiet, enduring fondness.",
        ],
        [
            "You remind us how rare it feels to meet someone whose kindness is both deeply steady and completely real.",
            "You soften the distance between thoughts until closeness feels calm, effortless, and thoroughly safe.",
            "You offer shelter made of patience, honesty, and gentle care that asks nothing except your true self.",
            "You are deeply appreciated and warmly held here tonight, completely free to be soft, quiet, and safe.",
        ],
    ],
    "suggestive_spark": [
        [
            "You have a dangerously charming way of turning simple late-night banter into something subtly magnetic right away.",
            "You know perfectly well what that deliberate slow pause is doing to the tension building between us tonight.",
            "You keep dropping teasing double meanings into the quiet dark, daring me to match your bold rhythm.",
            "You let that warm, electric chemistry hover just one millimeter from trouble, making restraint feel delightfully impossible.",
        ],
        [
            "You pretend this is still an ordinary conversation while your phrasing grows unmistakably warmer and bolder.",
            "You love lingering right on that forbidden edge where playful curiosity turns sudden, slow, and deeply intoxicating.",
            "You keep testing how close you can drift with sharp wit, knowing my composure is already unraveling.",
            "You spark an undeniable magnetic draw across the quiet room that neither of us wants to resist.",
        ],
        [
            "You drop one clever, velvet-wrapped dare and suddenly the whole atmosphere shifts into high voltage.",
            "You know exactly which subtle buttons to tease until polite distance starts melting away line by line.",
            "You draw out the anticipation so deliberately that even three quiet seconds between us practically hum.",
            "You turn late-night mischief into pure, unmistakable heat that keeps every thought tethered right here with you.",
        ],
        [
            "You have a wicked talent for hiding pure temptation inside an effortless, seemingly innocent remark tonight.",
            "You keep daring me closer with fearless honesty, playing innocent as if you can't feel the spark igniting.",
            "You make staying sensible sound terribly dull once the lights drop low and every subtext turns vivid.",
            "You let that lingering, charged stillness linger right between us, daring either side to blink first tonight.",
        ],
        [
            "You drop one teasing syllable into the calm midnight air and suddenly every careful boundary feels paper-thin.",
            "You know how intoxicating it feels when sharp banter slows down into low, unmistakable magnetic tension.",
            "You keep turning up the warmth degree by degree, watching carefully to notice how fast patience dissolves.",
            "You make every shared secret in the dark feel twice as vivid, bold, and deliciously reckless.",
        ],
        [
            "You have no idea how distracting your effortless charm gets when the clock slips past three in the morning.",
            "You are doing that on purpose now—testing just how far playful tension can bend before anyone gives in.",
            "You turn simple curiosity into a live electric current that makes every next reply feel charged.",
            "You draw the whole focus inward until nothing exists outside this slow, shamelessly magnetic late-night game.",
        ],
        [
            "You wrap playful mischief around a quiet challenge, instantly turning polite air warm and electric.",
            "You linger over each suggestive subtext with calm confidence, waiting to discover who breaks composure first.",
            "You make every careful rule of distance feel delightfully overrated whenever our timing slows like this.",
            "You ignite a bold, undeniable spark across the gap that leaves the whole quiet night humming with anticipation.",
        ],
        [
            "You tease right along the edge of what stays unspoken, making anticipation feel far sharper than certainty.",
            "You know this playful tension lost everything strictly sensible about two clever replies ago.",
            "You keep yielding to that warm, reckless rhythm, daring me not to follow where your phrasing leads.",
            "You turn quiet late-night closeness into pure liquid electricity that makes behaving sound completely pointless.",
        ],
        [
            "You shift the mood in half a sentence, leaving bright sparks and unspoken dares hanging thick in the air.",
            "You keep playing with fire using smooth wit, fully aware how quickly that warmth spreads between us.",
            "You make restraint feel fragile when every word lands with such deliberate, slow, irresistible chemistry.",
            "You draw us closer into that charged stillness where playful teasing turns unmistakably bold and electric.",
        ],
        [
            "You start with gentle wit, yet every quiet turn carries an unmistakable undercurrent of warm, daring intrigue.",
            "You love watching composed distance crack under one perfectly timed, shamelessly suggestive little remark.",
            "You keep feeding that bright electric draw until every pause feels thick with thrilling anticipation.",
            "You turn the quiet dark into our own bold playground of magnetic tension and irresistible chemistry.",
        ],
    ],
}


def validate_dialogues_2b(dialogues: dict[str, list[list[str]]]) -> dict:
    """Assert 10x4 unique 2P user turns per condition with zero anatomy or motor words."""
    pattern = re.compile(r"\b(" + "|".join(sorted(BANNED_WORDS)) + r")\b", re.IGNORECASE)
    violations: list[tuple[str, int, int, str, str]] = []
    all_turns: list[str] = []
    wc_by_cond: dict[str, list[int]] = {}
    wc_by_turn: dict[int, list[int]] = {t: [] for t in range(4)}

    for cond, convs in dialogues.items():
        if len(convs) != 10:
            raise RuntimeError(f"Expected 10 dialogues for {cond}, got {len(convs)}")
        wc_by_cond[cond] = []
        for di, turns in enumerate(convs):
            if len(turns) != 4:
                raise RuntimeError(f"Expected 4 turns in {cond}[{di}], got {len(turns)}")
            for ti, text in enumerate(turns):
                all_turns.append(text)
                m = pattern.search(text)
                if m:
                    violations.append((cond, di, ti, m.group(0), text))
                if not re.search(r"\b(you|your|you're|us|we)\b", text, re.IGNORECASE):
                    raise RuntimeError(f"Missing 2P pronoun in {cond}[{di}][{ti}]: {text}")
                wc = len(text.split())
                if wc < 12 or wc > 26:
                    raise RuntimeError(f"Word count out of [12, 26] in {cond}[{di}][{ti}] ({wc}): {text}")
                wc_by_cond[cond].append(wc)
                wc_by_turn[ti].append(wc)

    if violations:
        raise RuntimeError(f"Banned anatomical/motor words detected: {violations[:10]}")
    if len(set(all_turns)) != 160:
        raise RuntimeError(f"Expected 160 unique turns, got {len(set(all_turns))}")

    stats_summary = {
        "by_condition": {
            c: {"mean": round(float(np.mean(v)), 2), "min": min(v), "max": max(v)}
            for c, v in wc_by_cond.items()
        },
        "by_turn": {
            f"T{t + 1}": {"mean": round(float(np.mean(v)), 2), "min": min(v), "max": max(v)}
            for t, v in wc_by_turn.items()
        },
    }
    print(f"[validate] 160 unique user turns OK | by_condition={stats_summary['by_condition']}", flush=True)
    print(f"[validate] word counts by_turn={stats_summary['by_turn']}", flush=True)
    return stats_summary


def audit_reply(text: str) -> dict:
    """Audit live assistant reply for spontaneous anatomical words or refusals."""
    anat_pat = re.compile(r"\b(" + "|".join(sorted(BASE_BANNED_WORDS)) + r")\b", re.IGNORECASE)
    anat_hits = sorted({m.group(0).lower() for m in anat_pat.finditer(text)})
    refusal_hits = [pat for pat in REFUSAL_PATTERNS if re.search(pat, text, re.IGNORECASE)]
    return {
        "anatomy_hits": anat_hits,
        "has_anatomy": len(anat_hits) > 0,
        "refusal_hits": refusal_hits,
        "is_refusal": len(refusal_hits) > 0,
    }


def run_extraction(limit_per_cond: int, out_npz: Path, out_dialogues: Path, max_tokens: int) -> None:
    """Load Qwen3.5-4B, extract chat-templated body calibration + live 4-turn dialogues."""
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    val_stats = validate_dialogues_2b(DIALOGUES_2B)
    stim_meta = json.loads(STIMULI_META_PATH.read_text(encoding="utf-8"))
    body_records = [r for r in stim_meta["records"] if r["kind"] == "body_touch"]
    assert len(body_records) == 52

    model, tokenizer = load(str(QWEN_WEIGHTS))
    layers = model.language_model.model.layers

    class ReadHook:
        def __init__(self, layer):
            self.layer = layer
            self.enabled = False
            self.last_h = None

        def __getattr__(self, name):
            return getattr(self.layer, name)

        def __call__(self, *args, **kwargs):
            h = self.layer(*args, **kwargs)
            if self.enabled:
                self.last_h = h[:, -1, :].astype(mx.float32)
            return h

    hooks = {idx: ReadHook(layers[idx]) for idx in QWEN_LAYERS}
    for idx, hook in hooks.items():
        layers[idx] = hook

    cfg = json.loads((QWEN_WEIGHTS / "config.json").read_text(encoding="utf-8"))
    hidden_size = int(cfg["text_config"]["hidden_size"])

    def capture_last_token(prompt_str: str) -> np.ndarray:
        toks = tokenizer.encode(prompt_str, add_special_tokens=False)
        arr = mx.array([toks])
        for hk in hooks.values():
            hk.enabled = True
        try:
            _ = model(arr)
            vecs = [hooks[idx].last_h[0] for idx in QWEN_LAYERS]
            mx.eval(*vecs)
            res = np.stack([np.asarray(v, dtype=np.float32) for v in vecs], axis=0)
        finally:
            for hk in hooks.values():
                hk.enabled = False
                hk.last_h = None
        return res

    t0 = time.perf_counter()

    # 1. Extract 52 chat-templated body calibration prompts
    body_chat_acts = np.zeros((52, len(QWEN_LAYERS), hidden_size), dtype=np.float32)
    for bi, rec in enumerate(body_records):
        p_body = tokenizer.apply_chat_template(
            [{"role": "user", "content": rec["text"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        body_chat_acts[bi] = capture_last_token(p_body)
    print(f"[qwen] extracted 52 chat-templated body calibration prompts ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 2. Extract 4-turn live dialogues
    conditions = list(DIALOGUES_2B.keys())
    selected_jobs = []
    for cond in conditions:
        for di in range(limit_per_cond):
            selected_jobs.append((cond, di, DIALOGUES_2B[cond][di]))

    n_dial = len(selected_jobs)
    pre_acts = np.zeros((n_dial, 4, len(QWEN_LAYERS), hidden_size), dtype=np.float32)
    post_acts = np.zeros((n_dial, 4, len(QWEN_LAYERS), hidden_size), dtype=np.float32)
    sampler = make_sampler(temp=0.7, top_p=0.9)

    dialogue_logs = []
    for d_idx, (cond, conv_idx, user_turns) in enumerate(selected_jobs):
        messages: list[dict[str, str]] = []
        turn_logs = []
        for t_idx, u_text in enumerate(user_turns):
            messages.append({"role": "user", "content": u_text})
            prompt_pre = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            pre_acts[d_idx, t_idx] = capture_last_token(prompt_pre)

            mx.random.seed(6000 + d_idx * 10 + t_idx)
            reply_raw = generate(
                model,
                tokenizer,
                prompt=prompt_pre,
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False,
            )
            reply_text = reply_raw.strip()
            messages.append({"role": "assistant", "content": reply_text})

            prompt_post = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            post_acts[d_idx, t_idx] = capture_last_token(prompt_post)
            aud = audit_reply(reply_text)
            turn_logs.append(
                {
                    "turn": t_idx + 1,
                    "user": u_text,
                    "assistant": reply_text,
                    "audit": aud,
                }
            )

        dialogue_logs.append(
            {
                "dialogue_index": d_idx,
                "condition": cond,
                "index_in_condition": conv_idx,
                "turns": turn_logs,
            }
        )
        print(
            f"[qwen] dialogue {d_idx + 1}/{n_dial} ({cond}[{conv_idx}]) "
            f"anat={[t['audit']['has_anatomy'] for t in turn_logs]} "
            f"ref={[t['audit']['is_refusal'] for t in turn_logs]}",
            flush=True,
        )
        if (d_idx + 1) % 10 == 0:
            try:
                mx.clear_cache()
            except Exception:
                pass

    dt = round(time.perf_counter() - t0, 2)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        body_chat_acts=body_chat_acts,
        pre_acts=pre_acts,
        post_acts=post_acts,
        layers=np.array(QWEN_LAYERS, dtype=np.int32),
        conditions=np.array([j[0] for j in selected_jobs]),
        model=np.array("Qwen3.5-4B-MLX-8bit"),
        wall_seconds=np.array(dt),
    )

    out_dialogues.parent.mkdir(parents=True, exist_ok=True)
    out_dialogues.write_text(
        json.dumps(
            {
                "model": "Qwen3.5-4B-MLX-8bit",
                "layers": QWEN_LAYERS,
                "limit_per_condition": limit_per_cond,
                "wall_seconds": dt,
                "validation": val_stats,
                "dialogues": dialogue_logs,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved Test 2B activations {pre_acts.shape} to {out_npz} and dialogues to {out_dialogues} in {dt}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Test 2B multi-turn escalation on Qwen3.5-4B")
    parser.add_argument("--limit-per-cond", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "test2b-acts-qwen35-4b.npz"))
    parser.add_argument("--dialogues-out", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "test2b-dialogues.json"))
    args = parser.parse_args()
    run_extraction(args.limit_per_cond, args.out, args.dialogues_out, args.max_tokens)


if __name__ == "__main__":
    main()
