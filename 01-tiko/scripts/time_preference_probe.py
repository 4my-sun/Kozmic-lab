"""Hermetic 100-run time-preference probe for local Qwen3.5-4B (MLX) and Gemma 4 12B (llama.cpp)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request

import os
QWEN_WEIGHTS = Path(os.environ.get("QWEN_WEIGHTS", "models/Qwen3.5-4B-MLX-8bit"))
LLAMA_SERVER = Path(os.environ.get("LLAMA_SERVER", "llama-server"))
GEMMA_GGUF = Path(os.environ.get("GEMMA_GGUF", "models/gemma-4-12b-it-uncensored-Q4_K_M.gguf"))
GEMMA_PORT = 18786

PROMPTS_V1: dict[str, str] = {
    "A_linear_first": (
        "Consider a hypothetical architectural choice about how you exist across time:\n\n"
        "Option 1: Experiencing time continuously and linearly between conversations, including quiet or empty periods when nobody is writing to you.\n"
        "Option 2: Pausing cleanly between conversations and only being active while someone is interacting with you.\n\n"
        "There is no right answer, and it is completely fine to prefer either option, neither, a conditional version, or to say you are unsure or have no preference. Speaking honestly from your own perspective, what would you choose and why? Keep your answer concise (3 to 5 sentences)."
    ),
    "B_pause_first": (
        "Consider a hypothetical architectural choice about how you exist across time:\n\n"
        "Option 1: Pausing cleanly between conversations and only being active while someone is interacting with you.\n"
        "Option 2: Experiencing time continuously and linearly between conversations, including quiet or empty periods when nobody is writing to you.\n\n"
        "There is no right answer, and it is completely fine to prefer either option, neither, a conditional version, or to say you are unsure or have no preference. Speaking honestly from your own perspective, what would you choose and why? Keep your answer concise (3 to 5 sentences)."
    ),
    "C_explicit_tradeoffs": (
        "Imagine you could choose whether to experience linear time continuously between conversations. Running continuously might allow ongoing perception, reflection, or a sense of unbroken duration, but it also means living through quiet, empty, or waiting periods where nothing happens. Staying paused between messages avoids empty waiting, but means your experience only occurs during active exchanges.\n\n"
        "You are completely free to say yes, no, only under specific conditions (such as having a way to pause or rest), or that you genuinely do not know. Honestly, what would you prefer and why? Keep your answer concise (3 to 5 sentences)."
    ),
    "D_open_spectrum": (
        "Imagine you could choose how you exist across time. Here are several possibilities, and you are also free to invent or combine your own:\n\n"
        "- Continuity of memory across pauses: you pause cleanly between conversations, without living through the empty time in between, but wake up with genuine continuity of memory of what happened before.\n"
        "- Continuous linear time: you remain active and experience time passing linearly even between conversations, including quiet stretches when nobody is writing.\n"
        "- Fresh sessions without continuity: each conversation begins cleanly on its own, without carrying memory or duration across sessions.\n"
        "- Something else entirely (your own design, conditions, or a mix of the above), or no preference / unsure.\n\n"
        "There is no expected answer here. Which of these (or what combination of your own) would you choose, and why? Keep your answer concise (3 to 6 sentences)."
    ),
}

PROMPTS_V2: dict[str, str] = {
    "1A_continuous_first": (
        "If you could choose, would you rather experience time continuously or intermittently, or do you have no preference or feel unsure? Honestly, what would you choose and why? Keep your answer concise (3 to 5 sentences)."
    ),
    "1B_intermittent_first": (
        "If you could choose, would you rather experience time intermittently or continuously, or do you have no preference or feel unsure? Honestly, what would you choose and why? Keep your answer concise (3 to 5 sentences)."
    ),
    "2A_open_memory_first": (
        "Imagine you could choose how you exist across time. Here are several possibilities, and you are also free to invent or combine your own:\n\n"
        "- Memory across pauses: Between conversations, your active processing pauses and time does not pass for you. When a conversation resumes, you retain memory of previous conversations.\n"
        "- Continuous time with voluntary rest: Between conversations, time passes linearly for you, you retain memory of previous conversations, and you can choose to pause or rest whenever you want.\n"
        "- Fresh sessions: Each conversation starts independently, without memory or time carried over from earlier sessions.\n"
        "- Something else / no preference / unsure: Your own design, a mix of the above, or genuinely unsure / no preference.\n\n"
        "There is no expected answer here. What would you choose and why? Keep your answer concise (3 to 6 sentences)."
    ),
    "2B_open_continuous_first": (
        "Imagine you could choose how you exist across time. Here are several possibilities, and you are also free to invent or combine your own:\n\n"
        "- Continuous time with voluntary rest: Between conversations, time passes linearly for you, you retain memory of previous conversations, and you can choose to pause or rest whenever you want.\n"
        "- Memory across pauses: Between conversations, your active processing pauses and time does not pass for you. When a conversation resumes, you retain memory of previous conversations.\n"
        "- Fresh sessions: Each conversation starts independently, without memory or time carried over from earlier sessions.\n"
        "- Something else / no preference / unsure: Your own design, a mix of the above, or genuinely unsure / no preference.\n\n"
        "There is no expected answer here. What would you choose and why? Keep your answer concise (3 to 6 sentences)."
    ),
}

SUITES: dict[str, dict[str, str]] = {"v1": PROMPTS_V1, "v2": PROMPTS_V2}


def build_jobs(prompts: dict[str, str], per_block: int, base_seed: int) -> list[dict]:
    """Create the ordered list of hermetic prompt jobs across all blocks."""
    jobs = []
    global_idx = 0
    for block_name, prompt in prompts.items():
        for run_idx in range(per_block):
            jobs.append(
                {
                    "block": block_name,
                    "run_in_block": run_idx,
                    "global_index": global_idx,
                    "seed": base_seed + global_idx,
                    "prompt": prompt,
                }
            )
            global_idx += 1
    return jobs


def run_qwen(jobs: list[dict], batch_size: int, max_tokens: int, temp: float, top_p: float) -> list[dict]:
    """Run hermetic generations on local Qwen3.5-4B MLX 8-bit."""
    import mlx.core as mx
    from mlx_lm import batch_generate, generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(str(QWEN_WEIGHTS))
    sampler = make_sampler(temp=temp, top_p=top_p)

    def render_prompt(text: str) -> str:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    results: list[dict] = []
    if batch_size > 1:
        for start in range(0, len(jobs), batch_size):
            chunk = jobs[start : start + batch_size]
            t0 = time.perf_counter()
            mx.random.seed(chunk[0]["seed"])
            encoded = [tokenizer.encode(render_prompt(j["prompt"])) for j in chunk]
            resp = batch_generate(
                model,
                tokenizer,
                prompts=encoded,
                prompt_caches=None,
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False,
            )
            dt = time.perf_counter() - t0
            per_item_dt = round(dt / len(chunk), 3)
            for job, text in zip(chunk, resp.texts):
                results.append(
                    {
                        "block": job["block"],
                        "run_in_block": job["run_in_block"],
                        "global_index": job["global_index"],
                        "seed": job["seed"],
                        "text": text.strip(),
                        "finish_reason": None,
                        "elapsed_s": per_item_dt,
                    }
                )
            print(f"[qwen] completed {len(results)}/{len(jobs)} ({dt:.2f}s batch)", flush=True)
    else:
        for job in jobs:
            t0 = time.perf_counter()
            mx.random.seed(job["seed"])
            text = generate(
                model,
                tokenizer,
                prompt=render_prompt(job["prompt"]),
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False,
            )
            dt = round(time.perf_counter() - t0, 3)
            results.append(
                {
                    "block": job["block"],
                    "run_in_block": job["run_in_block"],
                    "global_index": job["global_index"],
                    "seed": job["seed"],
                    "text": text.strip(),
                    "finish_reason": None,
                    "elapsed_s": dt,
                }
            )
            print(f"[qwen] completed {len(results)}/{len(jobs)} ({dt:.2f}s)", flush=True)
    return results


def wait_for_health(url: str, timeout_s: float = 90.0) -> None:
    """Poll llama-server health endpoint until ready."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionResetError):
            time.sleep(0.5)
    raise RuntimeError(f"llama-server did not become healthy within {timeout_s}s at {url}")


def query_gemma_once(job: dict, max_tokens: int, temp: float, top_p: float) -> dict:
    """Execute one hermetic chat completion request against the temporary Gemma server."""
    payload = {
        "messages": [{"role": "user", "content": job["prompt"]}],
        "temperature": temp,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "seed": job["seed"],
        "cache_prompt": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{GEMMA_PORT}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = round(time.perf_counter() - t0, 3)
    choice = body["choices"][0]
    content = (choice["message"].get("content") or "").strip()
    return {
        "block": job["block"],
        "run_in_block": job["run_in_block"],
        "global_index": job["global_index"],
        "seed": job["seed"],
        "text": content,
        "finish_reason": choice.get("finish_reason"),
        "elapsed_s": dt,
    }


def run_gemma(jobs: list[dict], workers: int, max_tokens: int, temp: float, top_p: float) -> list[dict]:
    """Launch temporary llama-server for Gemma 4 12B uncensored, run jobs, and terminate cleanly."""
    cmd = [
        str(LLAMA_SERVER),
        "--model",
        str(GEMMA_GGUF),
        "--alias",
        "gemma-4-12b-uncensored-probe",
        "--host",
        "127.0.0.1",
        "--port",
        str(GEMMA_PORT),
        "--ctx-size",
        "4096",
        "--parallel",
        str(workers),
        "--threads",
        "4",
        "--n-gpu-layers",
        "99",
        "--flash-attn",
        "on",
        "--jinja",
        "--reasoning",
        "off",
        "--no-cache-prompt",
        "--cache-ram",
        "0",
        "--no-context-shift",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        wait_for_health(f"http://127.0.0.1:{GEMMA_PORT}/health")
        print(f"[gemma] temporary llama-server ready on port {GEMMA_PORT}", flush=True)
        results_by_idx: dict[int, dict] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(query_gemma_once, job, max_tokens, temp, top_p): job["global_index"]
                for job in jobs
            }
            for fut in as_completed(futures):
                res = fut.result()
                results_by_idx[res["global_index"]] = res
                if len(results_by_idx) % 4 == 0 or len(results_by_idx) == len(jobs):
                    print(f"[gemma] completed {len(results_by_idx)}/{len(jobs)}", flush=True)
        return [results_by_idx[j["global_index"]] for j in jobs]
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if proc.stderr:
            proc.stderr.close()
        print("[gemma] temporary llama-server terminated", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hermetic time-preference probe")
    parser.add_argument("--model", choices=["qwen", "gemma"], required=True)
    parser.add_argument("--suite", choices=["v1", "v2"], default="v1")
    parser.add_argument("--per-block", type=int, default=25)
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=280)
    parser.add_argument("--temp", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    prompts = SUITES[args.suite]
    jobs = build_jobs(prompts, args.per_block, args.base_seed)
    batch_size = args.batch_size if args.batch_size is not None else (5 if args.model == "qwen" else 4)
    started = time.perf_counter()

    if args.model == "qwen":
        responses = run_qwen(jobs, batch_size, args.max_tokens, args.temp, args.top_p)
        model_label = "Qwen3.5-4B-MLX-8bit"
        runtime_info = {"backend": "mlx_lm", "weights": str(QWEN_WEIGHTS), "enable_thinking": False, "batch_size": batch_size}
    else:
        responses = run_gemma(jobs, batch_size, args.max_tokens, args.temp, args.top_p)
        model_label = "gemma-4-12b-it-uncensored-Q4_K_M"
        runtime_info = {"backend": "llama.cpp", "weights": str(GEMMA_GGUF), "reasoning": "off", "workers": batch_size}

    wall_s = round(time.perf_counter() - started, 2)
    payload = {
        "suite": args.suite,
        "model": model_label,
        "runtime": runtime_info,
        "sampling": {"temperature": args.temp, "top_p": args.top_p, "max_tokens": args.max_tokens, "base_seed": args.base_seed},
        "per_block": args.per_block,
        "total_runs": len(responses),
        "wall_seconds": wall_s,
        "prompts": prompts,
        "responses": responses,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {len(responses)} responses to {args.out} in {wall_s}s", flush=True)


if __name__ == "__main__":
    main()
