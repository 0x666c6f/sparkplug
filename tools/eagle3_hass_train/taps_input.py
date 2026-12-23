#!/usr/bin/env python3
"""On-policy trajectories -> the input of `sparkplug export-taps` (stdlib only).

generate_onpolicy.py leaves a trajectories.jsonl of conversations, each with the answer that the trunk gave. The engine's
`export-taps --input` reads token ids: one JSON object per line with exactly one of `token_ids`, `tokens`, `prompt` or
`text` (docs/API_AND_CLI.md 5.1). A `text` is tokenised as with `run --raw`, which makes no special token of it, so a
conversation that is laid out as text is not the sequence that the trunk saw. This writes the ids instead:

  {"token_ids": [1, 3, 1091, ...]}

one line per trajectory and nothing else in it, and beside it a manifest with one line for each of them, in the same
order, that says what the ids do not:

  {"line": 7, "id": "p0007", "tokens": 412, "prompt_tokens": 57, "sha256": "..."}

`line` is where the trajectory is in its file, `prompt_tokens` how many of the tokens the trunk was given, so that
tokens[prompt_tokens] is the first that it wrote itself, and `sha256` the digest of the ids as little-endian u32.
convert_taps.py reads the manifest back and holds each sequence of the shards against its line, so the rows of the
prompts can be told from those that the trunk wrote.

The ids come from the server that gave the answers, which lays a conversation out in `POST /tokenize` by the code of its
chat endpoint. Two questions are asked for each trajectory:

  1. the conversation up to the answer: the prompt, as the chat endpoint read it;
  2. the conversation with the answer as a message to go on with (`continue_final_message`): the prompt, then what the
     trunk wrote, without the end-of-sequence token that closes a finished message. The reasoning goes in as a thinking
     part, which is left open when the answer was cut off while it reasoned, and the content as a text part, since a
     string would lose the spaces at its end.

The second must begin with the first. What the server counted when it answered is held against both: its prompt_tokens
is the length of the first, and its completion_tokens the tokens after that, or one more for the end-of-sequence token
of an answer that was not cut off. A trajectory for which that does not hold was not laid out as it was generated, and
neither is one whose answer ends in tool calls, which the server lays out in no message to go on with. Such a
trajectory, and a line that is none, is an error that names it, and nothing is written. `--bad skip` leaves them out and
says how many and why, and `--counts ignore` takes the counts on trust.

A record that has `token_ids` and `prompt_tokens` of its own is taken at its word, and needs no server.

The text of an answer is tokenised again here. Where the trunk wrote a piece of text in other tokens than the tokeniser
makes of it, the sequence differs from the one that was sampled, and the counts show it only when the number of tokens
changes. What is exported is consistent either way: taps and teacher are the trunk's for the ids that are written.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from files import atomic_write, read_jsonl

MAX_TOKEN_ID = (1 << 32) - 1  # a u32, as export-taps reads them
RETRY_STATUS = (408, 425, 429)  # refusals that are about the moment and not the request


class Bad(ValueError):
    """Why a trajectory cannot be written as the sequence that the trunk saw."""


def token_digest(ids: Iterable[int]) -> str:
    """The SHA-256 of token ids as little-endian u32, in hex: what a manifest holds a sequence against."""
    ids = list(ids)
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def _ids(value: Any, what: str) -> List[int]:
    """A list of token ids, or a Bad that says what it is instead."""
    if not isinstance(value, list) or not value:
        raise Bad(f"{what} must be a list of token ids that is not empty")
    for v in value:
        if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= MAX_TOKEN_ID:
            raise Bad(f"{what} must be token ids from 0 to 2**32 - 1, and {v!r} is none")
    return value


def _count(value: Any) -> Optional[int]:
    """A count of tokens that a record has, or None for one that it does not say. The collector writes 0 for that."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


@dataclass(frozen=True)
class ManifestEntry:
    tokens: int
    prompt_tokens: int
    sha256: str
    id: str = ""
    line: int = 0


def read_manifest(path: Path) -> List[ManifestEntry]:
    """The entries of a manifest, one for each sequence in order. A ValueError for a line that is none."""
    entries = []
    for number, obj in read_jsonl(path):
        try:
            if isinstance(obj, ValueError):
                raise Bad(f"not JSON: {obj}")
            if not isinstance(obj, dict):
                raise Bad("not a JSON object")
            tokens, prompt, digest = obj.get("tokens"), obj.get("prompt_tokens"), obj.get("sha256")
            if _count(tokens) is None or not isinstance(prompt, int) or isinstance(prompt, bool) or not 0 <= prompt <= tokens:
                raise Bad(f"it needs `tokens` of 1 or more and `prompt_tokens` from 0 to that, not {tokens!r} and {prompt!r}")
            if not isinstance(digest, str) or len(digest) != 64 or set(digest) - set("0123456789abcdef"):
                raise Bad("it needs the `sha256` of the token ids in 64 hex digits")
            line = obj.get("line")
            entries.append(ManifestEntry(tokens, prompt, digest, str(obj.get("id", "")), line if isinstance(line, int) else 0))
        except Bad as exc:
            raise ValueError(f"{path}: line {number} is no line of a manifest: {exc}") from None
    return entries


def answer_to_go_on_with(message: Any, cut_off: bool) -> Dict[str, Any]:
    """The last message of a trajectory as the server lays it out without closing it. A Bad for one that it cannot.

    `cut_off` says that the answer ran out of tokens. One that had reasoned and written nothing else by then has its
    reasoning left open: the trunk wrote no end of it.
    """
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise Bad("the last message is not the trunk's answer: its role is not assistant")
    if message.get("tool_calls"):
        raise Bad("the answer ends in tool calls, and the server lays those out in no message that it can go on with")
    fields = [message.get(k) for k in ("reasoning", "reasoning_content")]
    content = message.get("content")
    if any(f is not None and not isinstance(f, str) for f in fields) or (content is not None and not isinstance(content, (str, list))):
        raise Bad("the answer's content and reasoning must be text")
    reasoning = {f for f in fields if f}
    if len(reasoning) > 1:
        raise Bad("the answer's `reasoning` and `reasoning_content` are two texts")
    if isinstance(content, list):  # parts already: they are laid out as they are
        if not content and not reasoning:
            raise Bad("the answer has nothing that the trunk wrote")
        return {"role": "assistant", "content": content, **({"reasoning": reasoning.pop()} if reasoning else {})}
    parts: List[Dict[str, Any]] = []
    if reasoning:
        parts.append({"type": "thinking", "thinking": reasoning.pop(), "closed": bool(content) or not cut_off})
    if content:
        parts.append({"type": "text", "text": content})
    if not parts:
        raise Bad("the answer has nothing that the trunk wrote")
    return {"role": "assistant", "content": parts}


class Tokenizer:
    """`POST /tokenize` of a Sparkplug server."""

    def __init__(self, url: str, api_key: Optional[str] = None, timeout_s: float = 60.0, retries: int = 3, sleep: Callable[[float], None] = time.sleep) -> None:
        parts = urllib.parse.urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"the server must be http://HOST[:PORT] or https://HOST[:PORT], not {url!r}")
        self.url = url.rstrip("/") + ("" if parts.path.rstrip("/").endswith("/tokenize") else "/tokenize")
        self.api_key, self.timeout_s, self.retries, self.sleep = api_key, timeout_s, retries, sleep

    def __call__(self, body: Dict[str, Any]) -> Tuple[List[int], Optional[int]]:
        """The tokens of a chat request's prompt and the server's context length. A Bad for a request that it refuses,
        and an OSError when it cannot be reached or does not answer as a tokeniser, after some tries."""
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})}
        request = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as resp:
                    said = json.loads(resp.read().decode("utf-8"))
                tokens = _ids(said.get("tokens") if isinstance(said, dict) else None, "the server's `tokens`")
                return tokens, _count(said.get("max_model_len"))
            except urllib.error.HTTPError as exc:
                with exc:
                    raw = exc.read()[:2000].decode("utf-8", "replace").strip()
                try:
                    message = json.loads(raw)["error"]["message"]
                except (ValueError, KeyError, TypeError):
                    message = raw[:200] or exc.reason
                if exc.code < 500 and exc.code not in RETRY_STATUS:
                    if exc.code in (401, 403, 404):  # of the key or the address, and so of every request
                        raise OSError(f"{self.url}: HTTP {exc.code}: {message}") from None
                    raise Bad(f"the server refuses it: HTTP {exc.code}: {message}") from None
                failure = f"HTTP {exc.code}: {message}"
            except Bad as exc:
                failure = f"no answer of a tokeniser: {exc}"
            except (OSError, http.client.HTTPException, ValueError) as exc:  # unreachable, too slow, cut short, or no JSON
                failure = f"{type(exc).__name__}: {exc}"
            if attempt < self.retries:
                self.sleep(min(8.0, 0.5 * 2**attempt))
        raise OSError(f"{self.url}: {failure}")


@dataclass(frozen=True)
class TokenSequence:
    """One trajectory as export-taps reads it."""

    line: int
    id: str
    token_ids: List[int]
    prompt_tokens: int
    cut_from: Optional[int] = None  # how many tokens it had before --max-tokens cut it


def sequence_of(
    line: int,
    record: Any,
    tokenize: Optional[Callable[[Dict[str, Any]], Tuple[List[int], Optional[int]]]],
    model: Optional[str] = None,
    check_counts: bool = True,
    max_tokens: Optional[int] = None,
) -> TokenSequence:
    """The token ids of one line of a trajectories file, and how many of them are its prompt. A Bad that says why not."""
    if isinstance(record, ValueError):
        raise Bad(f"not JSON: {record}")
    if not isinstance(record, dict):
        raise Bad("not a JSON object")
    name = record.get("id")
    name = name if isinstance(name, str) else f"line-{line}"
    context = None
    if "token_ids" in record:
        ids = _ids(record["token_ids"], "`token_ids`")
        prompt = record.get("prompt_tokens")
        if not isinstance(prompt, int) or isinstance(prompt, bool) or not 0 <= prompt <= len(ids):
            raise Bad(f"a record with `token_ids` says how many of them are its prompt: `prompt_tokens` from 0 to {len(ids)}, not {prompt!r}")
    else:
        messages = record.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            raise Bad("it needs `messages`: a prompt of one message or more, and the trunk's answer")
        cut_off = record.get("finish_reason") == "length"
        answer = answer_to_go_on_with(messages[-1], cut_off)
        if tokenize is None:
            raise Bad("it has no `token_ids`, and there is no --server to ask for them")
        served = model or record.get("model")
        about = {"model": served} if isinstance(served, str) and served else {}
        before, _ = tokenize({**about, "messages": messages[:-1]})
        ids, context = tokenize({**about, "messages": messages[:-1] + [answer], "continue_final_message": True})
        prompt = len(before)
        if ids[:prompt] != before or len(ids) <= prompt:
            raise Bad(f"the conversation with its answer, {len(ids)} tokens, does not begin with the {prompt} tokens of its prompt and go on")
        if check_counts:
            said, written = _count(record.get("prompt_tokens")), _count(record.get("completion_tokens"))
            if said is not None and said != prompt:
                raise Bad(f"its prompt is {prompt} tokens here, and was {said} when it was answered: it was not laid out as it is now")
            # A finished answer ends in an end-of-sequence token, which the server counted and which is not written here.
            fits = (len(ids) - prompt,) if cut_off else (len(ids) - prompt, len(ids) - prompt + 1)
            if written is not None and written not in fits:
                raise Bad(
                    f"its answer is {len(ids) - prompt} tokens here, and the trunk wrote {written}: the text of the answer is not "
                    "all that it wrote, or other tokens. --counts ignore takes it as it is"
                )
    limit = min((n for n in (max_tokens, context) if n is not None), default=None)
    if limit is not None and len(ids) > limit:
        if max_tokens is None or max_tokens > limit:
            raise Bad(f"{len(ids)} tokens, and the context of the model is {limit}: export-taps would refuse the file for it")
        if prompt >= limit:
            raise Bad(f"its prompt alone is {prompt} tokens, and --max-tokens {limit} leaves nothing of the answer")
        return TokenSequence(line, name, ids[:limit], prompt, cut_from=len(ids))
    return TokenSequence(line, name, ids, prompt)


def _in_order(work: Callable[[Tuple[int, Any]], Any], items: Iterable[Tuple[int, Any]], workers: int) -> Iterator[Any]:
    """work(item) for each item, in their order, with `workers` of them under way and no more than a few waiting."""
    if workers <= 1:
        yield from map(work, items)
        return
    items = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while batch := list(islice(items, workers * 8)):
            yield from pool.map(work, batch)


def convert(
    trajectories: Path,
    output: Path,
    manifest: Path,
    tokenize: Optional[Callable[[Dict[str, Any]], Tuple[List[int], Optional[int]]]] = None,
    model: Optional[str] = None,
    bad: str = "error",
    check_counts: bool = True,
    max_tokens: Optional[int] = None,
    workers: int = 1,
    log: Callable[[str], None] = lambda line: print(line, file=sys.stderr),
) -> Dict[str, int]:
    """Writes `output` and `manifest` for the trajectories, and returns what it counted.

    A ValueError that lists the trajectories that cannot be written, unless bad == "skip", which leaves them out and
    logs them. Both files are written whole or not at all.
    """
    if bad not in ("error", "skip"):
        raise ValueError(f"bad must be error or skip, not {bad!r}")
    if max_tokens is not None and max_tokens < 2:
        raise ValueError(f"--max-tokens must be 2 or more, a token of a prompt and one of an answer, not {max_tokens}")
    if len({os.path.realpath(p) for p in (trajectories, output, manifest)}) != 3:
        raise ValueError("the trajectories, the output and the manifest are three files")

    def one(item: Tuple[int, Any]) -> Any:
        try:
            return sequence_of(item[0], item[1], tokenize, model, check_counts, max_tokens)
        except Bad as exc:
            return item[0], exc

    counts = {"trajectories": 0, "written": 0, "bad": 0, "cut": 0, "tokens": 0, "prompt_tokens": 0, "tokens_cut": 0}
    refused: List[str] = []
    with atomic_write(output) as out, atomic_write(manifest) as listed:
        for seq in _in_order(one, read_jsonl(trajectories), workers):
            counts["trajectories"] += 1
            if isinstance(seq, tuple):
                counts["bad"] += 1
                refused.append(f"line {seq[0]}: {seq[1]}")
                if bad == "skip":
                    log(f"[skip] {trajectories}: {refused[-1]}")
                continue
            entry = {"line": seq.line, "id": seq.id, "tokens": len(seq.token_ids), "prompt_tokens": seq.prompt_tokens, "sha256": token_digest(seq.token_ids)}
            if seq.cut_from is not None:
                entry["cut_from"] = seq.cut_from
                counts["cut"] += 1
                counts["tokens_cut"] += seq.cut_from - len(seq.token_ids)
            out.write(json.dumps({"token_ids": seq.token_ids}, separators=(",", ":")).encode("ascii") + b"\n")
            listed.write(json.dumps(entry, ensure_ascii=False).encode("utf-8") + b"\n")
            counts["written"] += 1
            counts["tokens"] += len(seq.token_ids)
            counts["prompt_tokens"] += seq.prompt_tokens
        if refused and bad == "error":
            shown = "\n  ".join(refused[:20] + ([f"and {len(refused) - 20} more"] if len(refused) > 20 else []))
            raise ValueError(
                f"{trajectories}: {len(refused)} of {counts['trajectories']} trajectories cannot be written as the sequences that the trunk saw, "
                f"and nothing was written. --bad skip leaves them out:\n  {shown}"
            )
        if not counts["written"]:
            raise ValueError(f"{trajectories}: no trajectory to write, of {counts['trajectories']}")
    return counts


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Write the token ids of on-policy trajectories as `sparkplug export-taps --input` reads them.")
    ap.add_argument("--trajectories", type=Path, required=True, help="trajectories.jsonl of generate_onpolicy.py")
    ap.add_argument("--output", type=Path, required=True, help="the JSONL for export-taps --input: a line of token_ids for each trajectory")
    ap.add_argument("--manifest", type=Path, default=None, help="where each sequence's prompt ends, for convert_taps.py (default: OUTPUT.manifest.jsonl)")
    ap.add_argument("--server", default=None, help="the server that gave the answers, as http://HOST:PORT: its /tokenize lays the conversations out")
    ap.add_argument("--model", default=None, help="the served model's name (default: the `model` of each trajectory)")
    ap.add_argument("--api-key-env", default="SPARKPLUG_API_KEY", help="environment variable with the server's API key, if it has one")
    ap.add_argument("--bad", choices=("error", "skip"), default="error", help="a trajectory that cannot be written as it was generated: stop, or leave it out and say so")
    ap.add_argument("--counts", choices=("check", "ignore"), default="check", help="hold each sequence against the token counts of its answer, or do not")
    ap.add_argument("--max-tokens", type=int, default=None, help="cut longer sequences to their first N tokens, and say how many (default: none is cut)")
    ap.add_argument("--workers", type=int, default=8, help="requests to the server at a time")
    ap.add_argument("--timeout-s", type=float, default=60.0)
    ap.add_argument("--retries", type=int, default=3, help="tries after the first for a request that the server does not answer")
    args = ap.parse_args(argv)
    try:
        if not args.output.name:  # "", "." or "/": nothing that a manifest could stand beside
            raise ValueError(f"--output {str(args.output)!r} names no file")
        manifest = args.manifest or args.output.with_name(args.output.name + ".manifest.jsonl")
        if args.workers < 1 or args.retries < 0 or not args.timeout_s > 0:
            raise ValueError("--workers must be 1 or more, --retries 0 or more, and --timeout-s above 0")
        tokenize = Tokenizer(args.server, os.environ.get(args.api_key_env) or None, args.timeout_s, args.retries) if args.server else None
        counts = convert(args.trajectories, args.output, manifest, tokenize, args.model, args.bad, args.counts == "check", args.max_tokens, args.workers)
    except (OSError, ValueError) as exc:
        print(f"taps_input: {exc}", file=sys.stderr)
        return 1
    if counts["cut"]:
        print(f"[cut] {counts['cut']} sequences of more than --max-tokens {args.max_tokens} are cut to their first tokens. That takes {counts['tokens_cut']} tokens", file=sys.stderr)
    print(
        f"{counts['written']} of {counts['trajectories']} trajectories, {counts['tokens']} tokens, {counts['prompt_tokens']} of them of prompts"
        f"{', ' + str(counts['bad']) + ' left out' if counts['bad'] else ''} -> {args.output} and {manifest}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
