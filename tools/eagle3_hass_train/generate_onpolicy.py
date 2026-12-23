#!/usr/bin/env python3
"""Async OpenAI-compatible on-policy trajectory collector for Sparkplug.

Targets http://127.0.0.1:8000/v1/chat/completions at configurable concurrency
(default c16) using Python stdlib only (asyncio + urllib in a thread pool),
with resume support, exponential-backoff retries, and throughput logging.

Input JSONL format (one prompt per line):
  {"id": "p0001", "messages": [{"role": "user", "content": "..."}]}
  or
  {"id": "p0001", "prompt": "..."}
No two prompts may share an id, since a resumed run goes by them. One without an id is called line-N.

Output JSONL format (one completed on-policy trajectory per line):
  {"id": "...", "model": "...", "messages": [...], "completion": "...",
   "prompt_tokens": ..., "completion_tokens": ..., "finish_reason": "..."}
The last message is the server's as it came, with the reasoning and the tool calls, which are as much on policy as the
content. "completion" is the content alone, and empty for an answer that was cut off while it reasoned.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import http.client
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, Iterator, List, Optional, Set, Tuple

from files import parse_line, read_jsonl

try:
    import fcntl
except ImportError:  # pragma: no cover - not on Windows
    fcntl = None  # type: ignore[assignment]

RECORD_START = b'{"id": '  # of every line that this writes
RETRY_STATUS = (408, 425, 429)  # and every 5xx: an answer that may be another one later
MAX_BACKOFF_S = 10.0
MAX_RETRY_AFTER_S = 60.0


def _warn(message: str) -> None:
    print(f"[warn] {message}", file=sys.stderr)


def _parse_prompt(obj: Any, line_no: int, system_prompt: Optional[str]) -> Dict[str, Any]:
    if isinstance(obj, ValueError):
        raise obj
    if not isinstance(obj, dict) or not ("messages" in obj or "prompt" in obj):
        raise ValueError("expected 'messages' or 'prompt'")
    if "messages" in obj:
        msgs = obj["messages"]
        if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) and isinstance(m.get("role"), str) for m in msgs):
            raise ValueError("'messages' must be a list of one message or more, each with a role")
    else:
        if not isinstance(obj["prompt"], str) or not obj["prompt"].strip():
            raise ValueError("'prompt' must be a text")
        msgs = [{"role": "user", "content": obj["prompt"]}]
    if system_prompt and msgs[0]["role"] != "system":
        msgs = [{"role": "system", "content": system_prompt}] + msgs
    rec_id = obj.get("id")
    return {"id": f"line-{line_no}" if rec_id is None else str(rec_id), "messages": msgs}


def _load_prompts(path: Path, system_prompt: Optional[str]) -> List[Dict[str, Any]]:
    """The prompts of a file. A ValueError names the line of one that is malformed, or has the id of another."""
    prompts: List[Dict[str, Any]] = []
    line_of: Dict[str, int] = {}
    for line_no, obj in read_jsonl(path):
        try:
            prompt = _parse_prompt(obj, line_no, system_prompt)
            if prompt["id"] in line_of:
                raise ValueError(f"line {line_of[prompt['id']]} has the id {prompt['id']!r} already")
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
        line_of[prompt["id"]] = line_no
        prompts.append(prompt)
    return prompts


def _load_done_ids(f: BinaryIO, path: Path) -> Set[str]:
    """The ids of the trajectories that the output has already, whose last line then ends, so that another can follow.

    A collector that was killed may have left the start of a line. That goes, and its prompt is asked again.
    """
    done: Set[str] = set()
    strange: List[int] = []
    size, line_no, raw, obj = 0, 0, b"\n", None
    f.seek(0)
    for line_no, raw in enumerate(f, start=1):
        size += len(raw)
        obj = parse_line(raw) if raw.strip() else {}
        if not isinstance(obj, dict):
            strange.append(line_no)
        elif obj.get("completion", "") is not None and "id" in obj:  # A null was once written for an answer without text.
            done.add(str(obj["id"]))
    if not raw.endswith(b"\n"):
        if isinstance(obj, dict):
            f.write(b"\n")
        elif RECORD_START.startswith(raw.rstrip(b"\0")[: len(RECORD_START)]):
            f.truncate(size - len(raw))
            strange.pop()
            _warn(f"{path}:{line_no}: removed the start of a record that has no end")
        else:
            raise ValueError(f"{path}:{line_no}: the last line has no end, and is none of a collector's. Is this the right file?")
    if strange:
        _warn(f"{path}: {len(strange)} lines are no trajectories, the first of them line {strange[0]}")
    return done


@contextlib.contextmanager
def _open_output(path: Path) -> Iterator[Tuple[BinaryIO, Set[str]]]:
    """The output, which takes more lines at its end, and the ids that it has. No other collector gets it meanwhile."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        if fcntl is not None:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"another collector is writing to {path}") from exc
            except OSError:  # a file system without locks
                pass
        yield f, _load_done_ids(f, path)


class _Failure(Exception):
    """Why there is no trajectory, and how long the server wants to be left alone: None if asking again is no use."""

    def __init__(self, reason: str, wait_s: Optional[float] = 0.0) -> None:
        super().__init__(reason)
        self.wait_s = wait_s


def _refusal(exc: urllib.error.HTTPError) -> _Failure:
    """What the server says about a request that it does not answer."""
    try:
        with exc:
            raw = exc.read()
        said = parse_line(raw)
        message = said["error"]["message"] if isinstance(said, dict) and isinstance(said.get("error"), dict) else None
    except (OSError, http.client.HTTPException, KeyError):
        raw, message = b"", None
    reason = f"HTTP {exc.code}: {message or raw.decode('utf-8', 'replace').strip()[:200] or exc.reason}"
    if exc.code < 500 and exc.code not in RETRY_STATUS:
        return _Failure(reason, wait_s=None)
    try:
        return _Failure(reason, wait_s=min(max(0.0, float(exc.headers.get("Retry-After", 0))), MAX_RETRY_AFTER_S))
    except ValueError:  # It can be a date, too.
        return _Failure(reason)


def _post_chat_sync(
    url: str,
    payload: Dict[str, Any],
    api_key: Optional[str],
    timeout_s: float,
) -> Any:
    """The server's answer, or a _Failure."""
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise _refusal(exc) from exc
    except (OSError, http.client.HTTPException, ValueError) as exc:  # unreachable, too slow, cut short, or no JSON
        raise _Failure(f"{type(exc).__name__}: {exc}") from exc


def _trajectory(item: Dict[str, Any], resp: Any, model: str) -> Dict[str, Any]:
    """The output record for an answer, or a _Failure if the answer has nothing that the model said."""
    try:
        choice = resp["choices"][0]
        message = {"role": "assistant", **{k: v for k, v in choice["message"].items() if v is not None}}
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise _Failure(f"not a completion: {json.dumps(resp)[:200]}") from exc
    text = message.get("content")
    if not isinstance(text, str) and not any(message.get(k) for k in ("reasoning", "reasoning_content", "tool_calls")):
        raise _Failure(f"an answer without text (finish_reason {choice.get('finish_reason')!r})", wait_s=None)
    usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
    tokens = {k: usage[k] if isinstance(usage.get(k), int) else 0 for k in ("prompt_tokens", "completion_tokens")}
    return {
        "id": item["id"],
        "model": resp.get("model") or model,
        "messages": item["messages"] + [message],
        "completion": text if isinstance(text, str) else "",
        **tokens,
        "finish_reason": choice.get("finish_reason"),
    }


async def _fetch_one(
    sem: asyncio.Semaphore,
    pool: ThreadPoolExecutor,
    ask: Callable[[Dict[str, Any]], Dict[str, Any]],
    item: Dict[str, Any],
    max_retries: int,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """The record for a prompt, or why there is none. A prompt that waits to be asked again keeps its place in flight."""
    async with sem:
        attempt = 0
        while True:
            try:
                return await asyncio.get_running_loop().run_in_executor(pool, ask, item), None
            except _Failure as exc:
                if exc.wait_s is None or attempt >= max_retries:
                    return None, f"{item['id']}: {exc}"
                await asyncio.sleep(max(exc.wait_s, min(MAX_BACKOFF_S, 0.5 * 2 ** min(attempt, 5))))
                attempt += 1


def _check_settings(
    base_url: str,
    concurrency: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    timeout_s: float,
    max_retries: int,
    limit: Optional[int],
) -> None:
    url = urllib.parse.urlsplit(base_url)
    for ok, rule in (
        (url.scheme in ("http", "https") and url.hostname and url.port != 0, f"the URL must be http://HOST/... or https://HOST/..., not {base_url!r}"),
        (concurrency >= 1, f"concurrency must be at least 1, not {concurrency}"),
        (max_tokens >= 1, f"max_tokens must be at least 1, not {max_tokens}"),
        (0.0 <= temperature < math.inf, f"temperature must be 0 or more, not {temperature}"),
        (0.0 < top_p <= 1.0, f"top_p must be above 0 and at most 1, not {top_p}"),
        (0.0 < timeout_s < math.inf, f"the timeout must be a positive number of seconds, not {timeout_s}"),
        (max_retries >= 0, f"max_retries must be 0 or more, not {max_retries}"),
        (limit is None or limit >= 0, f"the limit must be 0 or more, not {limit}"),
    ):
        if not ok:
            raise ValueError(rule)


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
    """Collect on-policy completions concurrently and append to output_path.

    A ValueError or an OSError says what is wrong with the settings or the files, before the server is asked anything.
    """
    _check_settings(base_url, concurrency, max_tokens, temperature, top_p, timeout_s, max_retries, limit)
    if output_path.exists() and os.path.samefile(prompts_path, output_path):
        raise ValueError(f"{output_path} is the file with the prompts")
    all_prompts = _load_prompts(prompts_path, system_prompt)

    def ask(item: Dict[str, Any]) -> Dict[str, Any]:
        payload = {
            "model": model,
            "messages": item["messages"],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": False,
        }
        return _trajectory(item, _post_chat_sync(base_url, payload, api_key, timeout_s), model)

    completed = 0
    failed = 0
    total_completion_tokens = 0

    # A pool of its own: asyncio's has a few threads more than there are cores, however many requests are wanted.
    with _open_output(output_path) as (out_f, done_ids), ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending = [p for p in all_prompts if p["id"] not in done_ids]
        skipped = len(all_prompts) - len(pending)
        sem = asyncio.Semaphore(concurrency)
        t0 = time.monotonic()
        tasks = [asyncio.create_task(_fetch_one(sem, pool, ask, item, max_retries)) for item in pending[:limit]]
        for coro in asyncio.as_completed(tasks):
            rec, err = await coro
            if rec is None:
                failed += 1
                _warn(str(err))
                continue
            # Half a surrogate pair has no UTF-8. As \udXXX it is JSON all the same.
            out_f.write(json.dumps(rec, ensure_ascii=False).encode("utf-8", "backslashreplace") + b"\n")
            out_f.flush()
            completed += 1
            total_completion_tokens += rec["completion_tokens"]

    elapsed = max(1e-6, time.monotonic() - t0)
    return {
        "skipped": skipped,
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

    try:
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
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(stats, indent=2))
    return 0 if stats["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
