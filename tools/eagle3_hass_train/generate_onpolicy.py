#!/usr/bin/env python3
"""Async OpenAI-compatible on-policy trajectory collector for Sparkplug.

Targets http://127.0.0.1:8000/v1/chat/completions at configurable concurrency
(default c16) using Python stdlib only (asyncio + urllib in a thread pool),
with resume support, exponential-backoff retries, and throughput logging.

Input JSONL format (one prompt per line):
  {"id": "p0001", "messages": [{"role": "user", "content": "..."}]}
  or
  {"id": "p0001", "prompt": "..."}

Output JSONL format (one completed on-policy trajectory per line):
  {"id": "...", "model": "...", "messages": [...], "completion": "...",
   "prompt_tokens": ..., "completion_tokens": ..., "finish_reason": "..."}
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


def _load_prompts(path: Path, system_prompt: Optional[str]) -> List[Dict[str, Any]]:
    prompts: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            rec_id = str(obj.get("id", f"line-{line_no}"))
            if "messages" in obj:
                msgs = list(obj["messages"])
            elif "prompt" in obj:
                msgs = [{"role": "user", "content": str(obj["prompt"])}]
            else:
                raise ValueError(f"{path}:{line_no}: expected 'messages' or 'prompt'")
            if system_prompt and (not msgs or msgs[0].get("role") != "system"):
                msgs = [{"role": "system", "content": system_prompt}] + msgs
            prompts.append({"id": rec_id, "messages": msgs})
    return prompts


def _load_done_ids(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    done: Set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
                if "id" in obj:
                    done.add(str(obj["id"]))
            except json.JSONDecodeError:
                continue
    return done


def _post_chat_sync(
    url: str,
    payload: Dict[str, Any],
    api_key: Optional[str],
    timeout_s: float,
) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


async def _fetch_one(
    sem: asyncio.Semaphore,
    item: Dict[str, Any],
    url: str,
    model: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    api_key: Optional[str],
    timeout_s: float,
    max_retries: int,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    payload = {
        "model": model,
        "messages": item["messages"],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
    }
    async with sem:
        for attempt in range(max_retries + 1):
            try:
                resp = await asyncio.to_thread(_post_chat_sync, url, payload, api_key, timeout_s)
                choice = resp["choices"][0]
                text = choice["message"]["content"]
                usage = resp.get("usage") or {}
                out = {
                    "id": item["id"],
                    "model": resp.get("model", model),
                    "messages": item["messages"] + [{"role": "assistant", "content": text}],
                    "completion": text,
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                    "finish_reason": choice.get("finish_reason"),
                }
                return out, None
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError, OSError) as exc:
                if attempt >= max_retries:
                    return None, f"{item['id']}: {exc}"
                await asyncio.sleep(min(10.0, 0.5 * (2**attempt)))
    return None, f"{item['id']}: exhausted retries"


async def collect_trajectories(
    prompts_path: Path,
    output_path: Path,
    base_url: str = "http://127.0.0.1:8000/v1/chat/completions",
    model: str = "nemochonk-nano",
    concurrency: int = 16,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    top_p: float = 1.0,
    system_prompt: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout_s: float = 180.0,
    max_retries: int = 3,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Collect on-policy completions concurrently and append to output_path."""
    all_prompts = _load_prompts(prompts_path, system_prompt)
    done_ids = _load_done_ids(output_path)
    pending = [p for p in all_prompts if p["id"] not in done_ids]
    if limit is not None:
        pending = pending[:limit]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(max(1, int(concurrency)))
    t0 = time.monotonic()

    tasks = [
        asyncio.create_task(
            _fetch_one(
                sem=sem,
                item=item,
                url=base_url,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                api_key=api_key,
                timeout_s=timeout_s,
                max_retries=max_retries,
            )
        )
        for item in pending
    ]

    completed = 0
    failed = 0
    total_completion_tokens = 0

    with output_path.open("a", encoding="utf-8") as out_f:
        for coro in asyncio.as_completed(tasks):
            rec, err = await coro
            if err is not None or rec is None:
                failed += 1
                print(f"[warn] {err}", file=sys.stderr)
                continue
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            completed += 1
            total_completion_tokens += int(rec["completion_tokens"])

    elapsed = max(1e-6, time.monotonic() - t0)
    return {
        "skipped": len(done_ids),
        "completed": completed,
        "failed": failed,
        "completion_tokens": total_completion_tokens,
        "elapsed_s": elapsed,
        "tok_per_s": total_completion_tokens / elapsed,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Collect on-policy trajectories from Sparkplug OpenAI server.")
    ap.add_argument("--prompts", type=Path, required=True, help="Input prompts JSONL")
    ap.add_argument("--output", type=Path, required=True, help="Output trajectories JSONL (resumable)")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions", help="Chat completions endpoint")
    ap.add_argument("--model", default="nemochonk-nano", help="Model name sent to server")
    ap.add_argument("--concurrency", type=int, default=16, help="Max in-flight requests (default: 16)")
    ap.add_argument("--max-tokens", type=int, default=1024, help="Max completion tokens per trajectory")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 = greedy on-policy)")
    ap.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling top_p")
    ap.add_argument("--system-prompt", default=None, help="Optional system prompt prepended when absent")
    ap.add_argument("--api-key", default=None, help="Optional Bearer token")
    ap.add_argument("--timeout", type=float, default=180.0, help="Per-request HTTP timeout in seconds")
    ap.add_argument("--max-retries", type=int, default=3, help="Retry attempts per prompt")
    ap.add_argument("--limit", type=int, default=None, help="Optional max number of new prompts to collect")
    args = ap.parse_args(argv)

    stats = asyncio.run(
        collect_trajectories(
            prompts_path=args.prompts,
            output_path=args.output,
            base_url=args.url,
            model=args.model,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            system_prompt=args.system_prompt,
            api_key=args.api_key,
            timeout_s=args.timeout,
            max_retries=args.max_retries,
            limit=args.limit,
        )
    )
    print(json.dumps(stats, indent=2))
    return 0 if stats["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
