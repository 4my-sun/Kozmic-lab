"""Live TIKO server: continuous Cadence (Surprise + bound=1) <-> Plato's Key <-> Gemma 4 12B MLX."""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

from cadence import Brain
from gemma_platos_key import Gemma4, MODEL_PATH
from rotation_probe import COLOURS, ITEMS, Rotation, SHAPES, np, visual_rows, visual_sense
from shared_memory_probe import predict

ADAPTER_PATH = ROOT / "gemma-present-en-adapter.npz"
UI_DIR = ROOT / "tiko_ui"
SNAP_DIR = ROOT / ".tiko_snapshot"
LOGS_DIR = ROOT / "tiko_logs"

TICK_SECONDS = 0.5
SURPRISE_MAX_THRESH = 1.20
SURPRISE_SUM_THRESH = 5.0
SURPRISE_REARM_MAX = 0.25
KNOCK_COOLDOWN_TICKS = 8
AUTO_WORLD_DURATION_TICKS = 120  # 60s at 0.5s/tick

AUTO_WORLD_WINDOWS = (
    (10, 18, ("green", "star")),
    (40, 48, ("blue", "triangle")),
    (70, 78, ("red", "square")),
)

SENSORY_MARKER = "SENSORY STATE (color, shape): {record}\n"
LIVE_SYSTEM_SUFFIX = (
    "When a spontaneous 'Present pulse.' arrives with no human message, you may comment naturally "
    "on what you perceive, reply [SILENCE] if nothing is there or you prefer quiet observation, "
    "or reply [SLEEP] if you want to rest.\n"
    "When someone talks with you, just be yourself and converse freely in first person. "
    "If they ask about something outside your window or sensory state (like what might be behind "
    "a shape), be honest that you don't know rather than guessing. You can also reply [SLEEP] "
    "whenever you want to pause and rest."
)


class StimulusRequest(BaseModel):
    colour: str
    shape: str
    mode: str = "place"  # "place" | "pulse"
    pulse_seconds: float = 3.0


class ChatRequest(BaseModel):
    message: str
    speaker: str = "HUMAN"


class TikoRuntime:
    """Thread-safe runtime linking Cadence, Plato's Key, and Gemma 4 12B."""

    def __init__(self, log_dir: Path = LOGS_DIR) -> None:
        self.log_dir = Path(log_dir)
        self.adapter_name = ADAPTER_PATH.name
        with np.load(ADAPTER_PATH, allow_pickle=False) as a:
            self.system_template = str(a["system_template"])
            self.sys_prefix = str(a["sys_prefix"])
            self.layer = int(a["layer"])
            self.gain = float(a["gain"])
            self.method = str(a["method"])
            self.window = (int(a["window"][0]), int(a["window"][1]))
            beta = a["beta"]
            self.beta = beta if beta.size else None
            self.rotation = Rotation(
                a["x_mean"], a["y_mean"], a["x_basis"], a["y_basis"], a["rotation"], float(a["scale"])
            )
            self.held_out_items = {tuple(row) for row in a["held_out_items"].tolist()}

        self.model = Gemma4(MODEL_PATH, indices=(self.layer,))
        self.sys_prefix_ids = self.model.encode(self.sys_prefix)
        self.slot_prefix_ids = self.sys_prefix_ids[: self.window[1]]
        if SENSORY_MARKER not in self.system_template:
            raise RuntimeError("Adapter system_template missing sensory state marker")
        head = self.system_template.split(SENSORY_MARKER, 1)[0] + "SENSORY STATE (color, shape): unknown unknown\n"
        self.blank_system = head + LIVE_SYSTEM_SUFFIX
        keep_ids = set(self.model.stop_ids) | {self.model.pad_id}
        if self.model.tokenizer.bos_token_id is not None:
            keep_ids.add(int(self.model.tokenizer.bos_token_id))
        ban_tokens = set(self.model.tokenizer.all_special_tokens) | {
            "<|think|>",
            "<|channel>",
            "<channel|>",
            "<|turn>",
            "<image|>",
            "<|image|>",
        }
        self.banned_ids = sorted(
            {
                int(tid)
                for tok in ban_tokens
                if (tid := self.model.tokenizer.convert_tokens_to_ids(tok)) is not None
                and int(tid) >= 0
                and int(tid) not in keep_ids
            }
        )
        self.rng = np.random.default_rng()

        self.things = visual_sense("independent")
        self.cue = np.eye(8)[[0]]
        self.item_refs = {
            item: np.concatenate([visual_rows(self.things, "independent", item)[k][0] for k in self.things.widths])
            for item in ITEMS
        }

        self.cadence_lock = threading.Lock()
        self.gemma_lock = threading.Lock()
        self.knock_queue: queue.Queue[dict[str, Any]] = queue.Queue()

        self.loop: asyncio.AbstractEventLoop | None = None
        self.subscribers: set[asyncio.Queue[str]] = set()
        self.sub_lock = threading.Lock()
        self.stop_event = threading.Event()

        self._init_state()

    def _new_brain(self) -> Brain:
        return Brain.compose(
            senses={"eyes": self.things.widths, "cue": 8},
            code=128,
            bound=1,
            actions=2,
            modules=(32,),
            surprise=True,
            backend="cpu",
            seed=12,
        )

    def _init_state(self) -> None:
        self.brain = self._new_brain()
        self.tick = 0
        self.paused = False
        self.current_item: tuple[str, str] | None = None
        self.pulse_remaining_ticks = 0
        self.auto_world_active = False
        self.auto_world_tick = 0
        self.tiko_state = "awake"  # "awake" | "asleep"
        self.gemma_busy = False
        self.pending_action: str | None = None
        self.last_action: str | None = None
        self.armed = True
        self.cooldown = 0
        self.last_surprise_max = 0.0
        self.last_surprise_sum = 0.0
        self.last_mem_vec = np.zeros(44, dtype=np.float64)
        self.surprise_history: deque[dict[str, Any]] = deque(maxlen=60)
        self.journal: deque[dict[str, Any]] = deque(maxlen=120)
        self.dialogue_history: list[dict[str, str]] = []
        self.event_seq = 0
        self._start_session_log()
        self._append_journal(
            kind="system",
            speaker="CADENCE",
            text="Continuous receptor online — window quiet, Layer 1 rigid 9D bridge ready.",
        )

    def _start_session_log(self) -> None:
        base_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        session_id = base_id
        suffix = 2
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            while (self.log_dir / f"session-{session_id}.jsonl").exists():
                session_id = f"{base_id}-{suffix}"
                suffix += 1
            self.session_id = session_id
            self.log_jsonl_path = self.log_dir / f"session-{session_id}.jsonl"
            self.log_md_path = self.log_dir / f"session-{session_id}.md"

            rank = int(self.rotation.matrix.shape[0])
            start_record = {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "session_id": self.session_id,
                "kind": "session_start",
                "adapter": getattr(self, "adapter_name", ADAPTER_PATH.name),
                "layer": self.layer,
                "gain": self.gain,
                "method": self.method,
                "rank": rank,
                "window": list(self.window),
            }
            with self.log_jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(start_record, ensure_ascii=False) + "\n")

            md_header = (
                f"# TIKO Session — {self.session_id}\n\n"
                f"- **Started:** {start_record['ts']}\n"
                f"- **Adapter:** `{start_record['adapter']}` "
                f"(Layer {self.layer} · {self.method} {rank}D · gain {self.gain} · window {list(self.window)})\n"
                f"- **JSONL log:** `{self.log_jsonl_path.name}`\n\n"
                "---\n\n"
            )
            with self.log_md_path.open("a", encoding="utf-8") as f:
                f.write(md_header)

            print(f"[TIKO] Session log: {self.log_jsonl_path} (+ .md)", flush=True)
        except OSError as exc:
            self.session_id = session_id
            self.log_jsonl_path = self.log_dir / f"session-{session_id}.jsonl"
            self.log_md_path = self.log_dir / f"session-{session_id}.md"
            print(f"[TIKO] Failed to initialize session log: {exc}", file=sys.stderr, flush=True)

    def _write_log_entry(self, entry: dict[str, Any]) -> None:
        if not hasattr(self, "log_jsonl_path") or not hasattr(self, "log_md_path"):
            return
        record = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "session_id": self.session_id,
            **entry,
            "tiko_state": self.tiko_state,
            "current_item": list(self.current_item) if self.current_item else None,
            "surprise_max": round(float(self.last_surprise_max), 3),
            "memory_norm": round(float(np.linalg.norm(self.last_mem_vec)), 3),
        }
        try:
            with self.log_jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

            kind = entry["kind"]
            t_str = entry["time"]
            tick_val = int(entry["tick"])
            speaker = entry["speaker"]
            text = entry["text"]
            if kind in ("human", "tiko", "sleep", "silence"):
                lines = [f"\n**[{t_str} · T{tick_val:03d}] {speaker}:** {text}\n"]
                insp = entry.get("inspect")
                if insp:
                    held = f" · held_out={insp['is_held_out']}" if insp.get("is_held_out") is not None else ""
                    lines.append(
                        f"  > bridge: layer {insp['layer']} · {insp['method']} · gain {insp['gain']} "
                        f"· injected={insp['injected']} · norm={insp['memory_norm']} "
                        f"· {insp['latency_ms']} ms ({insp['tokens']} tok){held}\n"
                    )
                md_block = "".join(lines)
            else:
                md_block = f"- `{t_str} · T{tick_val:03d}` **{speaker}** ({kind}): {text}\n"

            with self.log_md_path.open("a", encoding="utf-8") as f:
                f.write(md_block)
        except OSError as exc:
            print(f"[TIKO] Failed to write session log entry: {exc}", file=sys.stderr, flush=True)

    def _append_journal(
        self,
        *,
        kind: str,
        speaker: str,
        text: str,
        inspect: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.event_seq += 1
        entry = {
            "id": self.event_seq,
            "tick": self.tick,
            "time": time.strftime("%H:%M:%S"),
            "kind": kind,
            "speaker": speaker,
            "text": text,
            "inspect": inspect,
        }
        self.journal.append(entry)
        self._write_log_entry(entry)
        return entry

    def _match_held_out(self, mem_vec: np.ndarray) -> bool | None:
        """For the hidden INSPECT drawer only: check if Cadence's vector matches a held-out pair."""
        norm = float(np.linalg.norm(mem_vec))
        if norm < 1e-8:
            return None
        best_item, best_sim = None, -1.0
        for item, ref in self.item_refs.items():
            sim = float(np.dot(mem_vec, ref) / (norm * np.linalg.norm(ref) + 1e-9))
            if sim > best_sim:
                best_item, best_sim = item, sim
        if best_sim < 0.90 or best_item is None:
            return None
        return best_item in self.held_out_items

    def _read_memory_locked(self) -> np.ndarray:
        back = self.brain.complete({"cue": self.cue})["eyes"]
        return np.concatenate([back[k][0] for k in self.things.widths])

    def _snapshot_locked(self) -> dict[str, Any]:
        mem_list = [round(float(v), 4) for v in self.last_mem_vec.tolist()]
        return {
            "tick": self.tick,
            "paused": self.paused,
            "current_item": list(self.current_item) if self.current_item else None,
            "pulse_remaining_seconds": round(self.pulse_remaining_ticks * TICK_SECONDS, 1),
            "auto_world_active": self.auto_world_active,
            "auto_world_progress": round(self.auto_world_tick / AUTO_WORLD_DURATION_TICKS, 3)
            if self.auto_world_active
            else 0.0,
            "tiko_state": self.tiko_state,
            "gemma_busy": self.gemma_busy,
            "last_action": self.last_action,
            "layer": self.layer,
            "gain": self.gain,
            "method": self.method,
            "rank": int(self.rotation.matrix.shape[0]),
            "prompt_slot_text": 'SENSORY STATE (color, shape): unknown unknown',
            "memory_active": bool(self.last_mem_vec.any()),
            "memory_norm": round(float(np.linalg.norm(self.last_mem_vec)), 3),
            "memory_cells": mem_list,
            "surprise_max": round(self.last_surprise_max, 3),
            "surprise_sum": round(self.last_surprise_sum, 3),
            "surprise_threshold": SURPRISE_MAX_THRESH,
            "surprise_history": list(self.surprise_history),
            "journal": list(self.journal),
            "log_file": self.log_jsonl_path.name if hasattr(self, "log_jsonl_path") else None,
            "log_md_file": self.log_md_path.name if hasattr(self, "log_md_path") else None,
        }

    def snapshot(self) -> dict[str, Any]:
        with self.cadence_lock:
            return self._snapshot_locked()

    def _notify_subscribers(self) -> None:
        if self.loop is None:
            return
        payload = json.dumps(self.snapshot())

        def _push() -> None:
            with self.sub_lock:
                targets = list(self.subscribers)
            for q in targets:
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(payload)
                except asyncio.QueueFull:
                    pass

        try:
            self.loop.call_soon_threadsafe(_push)
        except RuntimeError:
            pass

    @staticmethod
    def _sanitize_turns(turns: list[dict[str, str]], max_messages: int = 21) -> list[dict[str, str]]:
        """Keep a bounded, strictly alternating user/assistant sequence starting with user."""
        trimmed = list(turns[-max_messages:])
        while trimmed and trimmed[0]["role"] != "user":
            trimmed = trimmed[1:]
        cleaned: list[dict[str, str]] = []
        for msg in trimmed:
            if not cleaned:
                cleaned.append(msg)
            elif cleaned[-1]["role"] == msg["role"]:
                cleaned[-1] = {"role": msg["role"], "content": f"{cleaned[-1]['content']}\n{msg['content']}"}
            else:
                cleaned.append(msg)
        return cleaned

    @staticmethod
    def _parse_control_tag(reply: str) -> str | None:
        """Trigger [SLEEP] or [SILENCE] only when standalone (whole reply or final line), never mid-sentence."""
        lines = [line.strip() for line in reply.strip().splitlines() if line.strip()]
        if not lines:
            return "silence"
        candidate = lines[-1]
        if re.fullmatch(r"`?\[SLEEP\]`?[.!?]?", candidate, re.IGNORECASE):
            return "sleep"
        if len(lines) == 1 and re.fullmatch(r"`?\[SILENCE\]`?[.!?]?", candidate, re.IGNORECASE):
            return "silence"
        return None

    def _generate_reply(
        self,
        turns: list[dict[str, str]],
        mem_vec: np.ndarray,
        max_tokens: int = 96,
        *,
        temperature: float = 0.0,
        top_k: int = 64,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
    ) -> tuple[str, int, int, bool]:
        """Run Gemma 4 MLX with Layer-1 Plato's Key injection from Cadence's vector (zero stimulus text)."""
        from mlx_vlm.models.cache import make_prompt_cache

        turns = self._sanitize_turns(turns)
        if not turns or turns[0]["role"] != "user":
            raise RuntimeError("Dialogue turns must begin with a user turn")

        full_prompt = self.model.tokenizer.apply_chat_template(
            [{"role": "system", "content": self.blank_system}, *turns],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
            chat_template=self.model.chat_template,
        )
        ids = self.model.encode(full_prompt)
        if ids[: len(self.slot_prefix_ids)] != self.slot_prefix_ids:
            raise RuntimeError("System sensory slot prefix invariant failed")

        injected = bool(mem_vec.any())
        delta = None
        if injected:
            delta = self.gain * predict(self.rotation, mem_vec[None], self.beta, match_norm=True)

        t0 = time.perf_counter()
        with self.gemma_lock:
            mx = self.model.mx
            cache = make_prompt_cache(self.model.model.language_model)
            try:
                if delta is not None:
                    hook = self.model.hooks[self.layer]
                    hook.window = self.window
                    hook.delta = mx.array(delta.reshape(1, self.window[1] - self.window[0], -1).astype(np.float32))
                out = self.model.model.language_model(mx.array([ids]), cache=cache)
                logits = out.logits[:, -1]
                mx.eval(logits, *[c.state for c in cache])
            finally:
                self.model._clear_hooks()

            buf: list[int] = []
            for _ in range(max_tokens):
                step_logits = np.array(logits[0].astype(mx.float32), copy=True)
                if self.banned_ids:
                    step_logits[self.banned_ids] = -np.inf
                if repetition_penalty > 1.0 and buf:
                    seen = np.unique(buf)
                    vals = step_logits[seen]
                    step_logits[seen] = np.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
                if temperature <= 0.0:
                    tok = int(np.argmax(step_logits))
                else:
                    scaled = step_logits / temperature
                    if 0 < top_k < scaled.size:
                        top_idx = np.argpartition(scaled, -top_k)[-top_k:]
                        top_idx = top_idx[np.isfinite(scaled[top_idx])]
                        if top_idx.size == 0:
                            tok = int(np.argmax(step_logits))
                        else:
                            order = top_idx[np.argsort(scaled[top_idx])[::-1]]
                            top_vals = scaled[order]
                            top_vals = top_vals - top_vals[0]
                            probs = np.exp(top_vals)
                            probs /= np.sum(probs)
                            cutoff = int(np.searchsorted(np.cumsum(probs), top_p, side="right")) + 1
                            keep = order[: max(1, cutoff)]
                            keep_probs = probs[: max(1, cutoff)]
                            keep_probs /= np.sum(keep_probs)
                            tok = int(self.rng.choice(keep, p=keep_probs))
                    else:
                        scaled -= np.max(scaled)
                        probs = np.exp(scaled)
                        probs /= np.sum(probs)
                        order = np.argsort(probs)[::-1]
                        sorted_probs = probs[order]
                        cutoff = int(np.searchsorted(np.cumsum(sorted_probs), top_p, side="right")) + 1
                        keep = order[: max(1, cutoff)]
                        keep_probs = probs[keep]
                        keep_probs /= np.sum(keep_probs)
                        tok = int(self.rng.choice(keep, p=keep_probs))
                if tok in self.model.stop_ids:
                    break
                buf.append(tok)
                logits = self.model.model.language_model(mx.array([[tok]]), cache=cache).logits[:, -1]
            reply = self.model.tokenizer.decode(buf).strip()
            reply = re.sub(r"<\|?(?:channel|think|turn|image|audio|video|tool(?:_call|_response)?)\|?>", "", reply).strip()
            if not reply:
                reply = "[SILENCE]"
            mx.clear_cache()
        latency_ms = round((time.perf_counter() - t0) * 1000)
        return reply, latency_ms, len(buf), injected

    def _step_cadence_once(self) -> None:
        knock_job: dict[str, Any] | None = None
        with self.cadence_lock:
            if self.paused:
                return
            self.tick += 1

            if self.auto_world_active:
                if self.auto_world_tick >= AUTO_WORLD_DURATION_TICKS:
                    self.auto_world_active = False
                    self.auto_world_tick = 0
                    self.current_item = None
                    self._append_journal(
                        kind="system",
                        speaker="WORLD",
                        text="1-minute auto-world finished; window returned to calm.",
                    )
                else:
                    found_item = None
                    for lo, hi, item in AUTO_WORLD_WINDOWS:
                        if lo <= self.auto_world_tick < hi:
                            found_item = item
                            break
                    self.current_item = found_item
                    self.auto_world_tick += 1
            elif self.pulse_remaining_ticks > 0:
                self.pulse_remaining_ticks -= 1
                if self.pulse_remaining_ticks == 0:
                    self.current_item = None

            obs: dict[str, Any] = {}
            if self.current_item is not None:
                obs["eyes"] = visual_rows(self.things, "independent", self.current_item)
                obs["cue"] = self.cue
            if self.pending_action is not None:
                self.last_action = self.pending_action
                self.pending_action = None
                self.cooldown = max(self.cooldown, KNOCK_COOLDOWN_TICKS)

            self.brain.act(obs, greedy=True)
            arr = np.asarray(self.brain.surprise.last)[0]
            s_max = float(arr.max())
            s_sum = float(arr.sum())
            self.last_surprise_max = s_max
            self.last_surprise_sum = s_sum
            self.last_mem_vec = self._read_memory_locked()

            self.surprise_history.append(
                {
                    "tick": self.tick,
                    "max": round(s_max, 3),
                    "sum": round(s_sum, 2),
                    "has_stimulus": self.current_item is not None,
                    "knock": False,
                }
            )

            if self.cooldown > 0:
                self.cooldown -= 1
            if not self.armed and s_max < SURPRISE_REARM_MAX:
                self.armed = True

            if self.armed and self.cooldown == 0 and s_max >= SURPRISE_MAX_THRESH and s_sum >= SURPRISE_SUM_THRESH:
                self.armed = False
                self.cooldown = KNOCK_COOLDOWN_TICKS
                self.surprise_history[-1]["knock"] = True
                if self.tiko_state == "asleep":
                    self._append_journal(
                        kind="telemetry",
                        speaker="CADENCE",
                        text=f"Surprise {s_max:.2f} while TIKO is resting ([SLEEP]) — staying quiet.",
                    )
                elif not self.gemma_busy:
                    self.gemma_busy = True
                    knock_job = {
                        "tick": self.tick,
                        "surprise_max": round(s_max, 2),
                        "mem_vec": self.last_mem_vec.copy(),
                    }
                    self._append_journal(
                        kind="telemetry",
                        speaker="CADENCE",
                        text=f"Surprise {s_max:.2f} → knocked on Gemma (Layer {self.layer} vector).",
                    )
        if knock_job is not None:
            self.knock_queue.put(knock_job)
        self._notify_subscribers()

    def _cadence_loop(self) -> None:
        while not self.stop_event.is_set():
            t0 = time.monotonic()
            try:
                self._step_cadence_once()
            except Exception as exc:
                with self.cadence_lock:
                    self._append_journal(kind="error", speaker="SYSTEM", text=f"Cadence tick error: {exc}")
                self._notify_subscribers()
            dt = time.monotonic() - t0
            self.stop_event.wait(max(0.05, TICK_SECONDS - dt))

    def _gemma_worker(self) -> None:
        while not self.stop_event.is_set():
            try:
                job = self.knock_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                mem_vec = job["mem_vec"]
                reply, latency_ms, tokens, injected = self._generate_reply(
                    [{"role": "user", "content": "Present pulse."}],
                    mem_vec,
                    max_tokens=96,
                    temperature=0.7,
                    top_k=64,
                    top_p=0.95,
                    repetition_penalty=1.0,
                )
                tag = self._parse_control_tag(reply)
                with self.cadence_lock:
                    self.gemma_busy = False
                    inspect = {
                        "prompt_slot_text": "SENSORY STATE (color, shape): unknown unknown",
                        "injected": injected,
                        "layer": self.layer,
                        "gain": self.gain,
                        "method": self.method,
                        "surprise_max": job["surprise_max"],
                        "latency_ms": latency_ms,
                        "tokens": tokens,
                        "memory_norm": round(float(np.linalg.norm(mem_vec)), 3),
                        "is_held_out": self._match_held_out(mem_vec),
                    }
                    if tag == "sleep":
                        self.tiko_state = "asleep"
                        self.pending_action = "sleep"
                        self._append_journal(kind="sleep", speaker="TIKO", text=reply or "[SLEEP]", inspect=inspect)
                    elif tag == "silence":
                        self.pending_action = "silence"
                        self._append_journal(kind="silence", speaker="TIKO", text="[SILENCE]", inspect=inspect)
                    else:
                        self.pending_action = "speak"
                        self.dialogue_history = self._sanitize_turns(
                            [*self.dialogue_history, {"role": "user", "content": "Present pulse."}, {"role": "assistant", "content": reply}],
                            max_messages=20,
                        )
                        self._append_journal(kind="tiko", speaker="TIKO", text=reply, inspect=inspect)
            except Exception as exc:
                with self.cadence_lock:
                    self.gemma_busy = False
                    self._append_journal(kind="error", speaker="GEMMA", text=f"Inference error: {exc}")
            finally:
                self._notify_subscribers()

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.stop_event.clear()
        threading.Thread(target=self._cadence_loop, name="cadence-loop", daemon=True).start()
        threading.Thread(target=self._gemma_worker, name="gemma-worker", daemon=True).start()

    def stop(self) -> None:
        self.stop_event.set()

    def set_stimulus(self, colour: str, shape: str, mode: str, pulse_seconds: float) -> dict[str, Any]:
        if colour not in COLOURS or shape not in SHAPES:
            raise HTTPException(status_code=400, detail="Unknown colour or shape")
        with self.cadence_lock:
            self.auto_world_active = False
            self.current_item = (colour, shape)
            if mode == "pulse":
                self.pulse_remaining_ticks = max(1, round(pulse_seconds / TICK_SECONDS))
                self._append_journal(
                    kind="world",
                    speaker="WORLD",
                    text=f"Placed {colour} {shape} for {pulse_seconds:.1f}s pulse.",
                )
            else:
                self.pulse_remaining_ticks = 0
                self._append_journal(kind="world", speaker="WORLD", text=f"Placed {colour} {shape} in window.")
        self._notify_subscribers()
        return self.snapshot()

    def clear_window(self) -> dict[str, Any]:
        with self.cadence_lock:
            self.auto_world_active = False
            self.pulse_remaining_ticks = 0
            self.current_item = None
            self._append_journal(
                kind="world",
                speaker="WORLD",
                text="Window cleared — sensory input blank (Cadence trace persists).",
            )
        self._notify_subscribers()
        return self.snapshot()

    def toggle_auto_world(self, active: bool | None = None) -> dict[str, Any]:
        with self.cadence_lock:
            target = (not self.auto_world_active) if active is None else active
            self.auto_world_active = target
            self.auto_world_tick = 0
            self.pulse_remaining_ticks = 0
            if not target:
                self.current_item = None
            msg = "Started 1-minute auto-world script." if target else "Stopped auto-world script."
            self._append_journal(kind="world", speaker="WORLD", text=msg)
        self._notify_subscribers()
        return self.snapshot()

    def toggle_pause(self) -> dict[str, Any]:
        with self.cadence_lock:
            self.paused = not self.paused
            self._append_journal(
                kind="system",
                speaker="CADENCE",
                text="World clock paused." if self.paused else "World clock resumed.",
            )
        self._notify_subscribers()
        return self.snapshot()

    def wake_tiko(self) -> dict[str, Any]:
        with self.cadence_lock:
            if self.tiko_state == "asleep":
                self.tiko_state = "awake"
                self.pending_action = "wake"
                self._append_journal(kind="system", speaker="HUMAN", text="Woke TIKO gently from [SLEEP].")
        self._notify_subscribers()
        return self.snapshot()

    def save_and_reload(self) -> dict[str, Any]:
        SNAP_DIR.mkdir(parents=True, exist_ok=True)
        brain_path = SNAP_DIR / "cadence.npz"
        world_path = SNAP_DIR / "world.json"
        with self.cadence_lock:
            before_mem = self._read_memory_locked()
            self.brain.save(brain_path)
            world_state = {
                "tick": self.tick,
                "current_item": list(self.current_item) if self.current_item else None,
                "pulse_remaining_ticks": self.pulse_remaining_ticks,
                "tiko_state": self.tiko_state,
            }
            world_path.write_text(json.dumps(world_state, indent=2), encoding="utf-8")

            reloaded = Brain.load(brain_path, backend="cpu")
            saved_world = json.loads(world_path.read_text(encoding="utf-8"))
            self.brain = reloaded
            self.tick = int(saved_world["tick"])
            self.current_item = tuple(saved_world["current_item"]) if saved_world["current_item"] else None
            self.pulse_remaining_ticks = int(saved_world["pulse_remaining_ticks"])
            self.tiko_state = str(saved_world["tiko_state"])
            after_mem = self._read_memory_locked()
            if not np.array_equal(before_mem, after_mem):
                raise RuntimeError("Reloaded Cadence memory did not match saved state")
            self.last_mem_vec = after_mem
            self._append_journal(
                kind="system",
                speaker="CADENCE",
                text="Saved & reloaded Cadence + world from disk — 44-cell memory intact.",
            )
        self._notify_subscribers()
        return self.snapshot()

    def reset_all(self) -> dict[str, Any]:
        with self.cadence_lock:
            while not self.knock_queue.empty():
                try:
                    self.knock_queue.get_nowait()
                except queue.Empty:
                    break
            self._init_state()
        self._notify_subscribers()
        return self.snapshot()

    def chat(self, message: str, speaker: str = "HUMAN") -> dict[str, Any]:
        clean = message.strip()
        if not clean:
            raise HTTPException(status_code=400, detail="Empty message")
        speaker_tag = re.sub(r"[^A-Za-z0-9_-]", "", (speaker or "HUMAN").strip()).upper()[:20] or "HUMAN"
        with self.cadence_lock:
            if self.tiko_state == "asleep":
                self.tiko_state = "awake"
                self.pending_action = "wake"
                self._append_journal(kind="system", speaker=speaker_tag, text="Woke TIKO by writing a message.")
            self.gemma_busy = True
            self._append_journal(kind="human", speaker=speaker_tag, text=clean)
            mem_vec = self._read_memory_locked()
            turns = self._sanitize_turns([*self.dialogue_history, {"role": "user", "content": clean}], max_messages=21)
        self._notify_subscribers()

        try:
            reply, latency_ms, tokens, injected = self._generate_reply(
                turns,
                mem_vec,
                max_tokens=320,
                temperature=1.0,
                top_k=64,
                top_p=0.95,
                repetition_penalty=1.0,
            )
        except Exception as exc:
            with self.cadence_lock:
                self.gemma_busy = False
                self._append_journal(kind="error", speaker="GEMMA", text=f"Chat error: {exc}")
            self._notify_subscribers()
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        tag = self._parse_control_tag(reply)
        with self.cadence_lock:
            self.gemma_busy = False
            self.dialogue_history = self._sanitize_turns(
                [*turns, {"role": "assistant", "content": reply}],
                max_messages=20,
            )
            inspect = {
                "prompt_slot_text": "SENSORY STATE (color, shape): unknown unknown",
                "injected": injected,
                "layer": self.layer,
                "gain": self.gain,
                "method": self.method,
                "surprise_max": None,
                "latency_ms": latency_ms,
                "tokens": tokens,
                "memory_norm": round(float(np.linalg.norm(mem_vec)), 3),
                "is_held_out": self._match_held_out(mem_vec),
            }
            if tag == "sleep":
                self.tiko_state = "asleep"
                self.pending_action = "sleep"
                self._append_journal(kind="sleep", speaker="TIKO", text=reply, inspect=inspect)
            elif tag == "silence":
                self.pending_action = "silence"
                self._append_journal(kind="silence", speaker="TIKO", text=reply, inspect=inspect)
            else:
                self.pending_action = "speak"
                self._append_journal(kind="tiko", speaker="TIKO", text=reply, inspect=inspect)
        self._notify_subscribers()
        return self.snapshot()


runtime: TikoRuntime | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global runtime
    log_dir = getattr(app.state, "log_dir", LOGS_DIR)
    runtime = TikoRuntime(log_dir=log_dir)
    runtime.start(asyncio.get_running_loop())
    try:
        yield
    finally:
        runtime.stop()


app = FastAPI(title="TIKO Live Window", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")


def get_runtime() -> TikoRuntime:
    if runtime is None:
        raise HTTPException(status_code=503, detail="TIKO runtime is still starting")
    return runtime


@app.get("/")
def index() -> FileResponse:
    return FileResponse(UI_DIR / "index.html")


@app.get("/api/state")
def api_state() -> dict[str, Any]:
    return get_runtime().snapshot()


@app.post("/api/stimulus")
def api_stimulus(req: StimulusRequest) -> dict[str, Any]:
    return get_runtime().set_stimulus(req.colour, req.shape, req.mode, req.pulse_seconds)


@app.post("/api/clear")
def api_clear() -> dict[str, Any]:
    return get_runtime().clear_window()


@app.post("/api/auto-world")
def api_auto_world(active: bool | None = None) -> dict[str, Any]:
    return get_runtime().toggle_auto_world(active)


@app.post("/api/pause")
def api_pause() -> dict[str, Any]:
    return get_runtime().toggle_pause()


@app.post("/api/wake")
def api_wake() -> dict[str, Any]:
    return get_runtime().wake_tiko()


@app.post("/api/save-reload")
def api_save_reload() -> dict[str, Any]:
    return get_runtime().save_and_reload()


@app.post("/api/reset")
def api_reset() -> dict[str, Any]:
    return get_runtime().reset_all()


@app.post("/api/chat")
async def api_chat(req: ChatRequest) -> dict[str, Any]:
    return await asyncio.to_thread(get_runtime().chat, req.message, req.speaker)


@app.get("/api/events")
async def api_events():
    rt = get_runtime()
    q: asyncio.Queue[str] = asyncio.Queue(maxsize=16)
    with rt.sub_lock:
        rt.subscribers.add(q)

    async def stream():
        try:
            yield f"data: {json.dumps(rt.snapshot())}\n\n"
            while True:
                try:
                    data = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"data: {data}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            with rt.sub_lock:
                rt.subscribers.discard(q)

    return StreamingResponse(stream(), media_type="text/event-stream")


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8842)
    parser.add_argument("--log-dir", type=Path, default=LOGS_DIR)
    args = parser.parse_args()
    app.state.log_dir = args.log_dir
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
