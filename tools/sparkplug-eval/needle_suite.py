#!/usr/bin/env python3
"""Needle in a haystack of 64K tokens, at five depths.

Each case hides one sentence, "The archival identifier for project Willow is <code>.", among delivery
rows and asks for the identifier. It passes when the reply, stripped of surrounding whitespace, is the
code and nothing else, as the study of the baseline judged it. The report gives the recall, the time to the first
token, the prefill rate behind it and the decode rate.

prod-bench has the other lengths: ``needle`` is SPEC §10's gate G-A2 (32K, the study's own three prompts), and
``long`` fills windows of 131,072 and 524,288 tokens. ``--contexts`` takes any length all the same. This suite uses the
study's rows and sentence with two differences: no row occurs twice, and each prompt starts with a number of its own, so
that no case finds the beginning of another in the prefix cache and every first token is that of a cold prompt.

    needle_suite.py --out-dir results/needle --gate
    needle_suite.py --contexts 48k,96k --depths 10,50,90
"""

from __future__ import annotations

import argparse
import hashlib
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalkit as kit  # noqa: E402

QUESTION = "Return only the archival identifier for project Willow."
SEED = 42


@dataclass(frozen=True)
class Case:
    context: int
    """The nominal prompt length in tokens. The server's own count is in the results."""
    depth: float
    """How far into the rows the needle is, in percent."""
    code: str
    position: int
    """How many rows come before the needle."""
    rows: int
    prompt: str


def build(context: int, depth: float, seed: int, tokens_per_row: float) -> Case:
    """The case for a context and a depth: always the same text for the same arguments."""
    digest = hashlib.sha256(f"{seed}/{context}/{depth:g}".encode()).hexdigest()
    code, export = digest[:12], int(digest[12:24], 16) % 10**9
    rows = kit.delivery_rows(max(1, round(context / tokens_per_row)))
    position = round(len(rows) * depth / 100)
    lines = [*rows[:position], f"The archival identifier for project Willow is {code}.", *rows[position:]]
    text = "\n".join([f"Export {export:09}. Read these delivery archives.", *lines, QUESTION])
    return Case(context, depth, code, position, len(rows), text)


def size_name(tokens: int) -> str:
    return f"{tokens // 1000}k" if tokens % 1000 == 0 else str(tokens)


def ask(target: kit.Target, case: Case, max_tokens: int) -> dict:
    """Runs one case. ``outcome`` is ``pass``, ``miss``, ``failed``, or ``not judged`` if the prompt or
    the answer does not fit."""
    result = {
        "context": case.context,
        "depth": case.depth,
        "position": case.position,
        "rows": case.rows,
        "code": case.code,
        "prompt_sha256": hashlib.sha256(case.prompt.encode()).hexdigest(),
    }
    limit = target.max_model_len
    if limit and case.context + max_tokens > limit:
        return {**result, "outcome": kit.UNJUDGED, "error": f"the server's context is {limit:,} tokens"}
    stream = kit.stream_chat(target.client, target.body(
        messages=[{"role": "user", "content": case.prompt}], temperature=0.0, seed=SEED, max_tokens=max_tokens,
        stream=True, stream_options={"include_usage": True},
    ))
    if stream.error:
        too_long = stream.reply is not None and stream.reply.error().get("code") == "context_length_exceeded"
        return {**result, "outcome": kit.UNJUDGED if too_long else "failed", "error": stream.error}
    answer = stream.message.get("content") or ""
    prompt_tokens, cached = stream.usage("prompt_tokens"), stream.cached_tokens
    prefilled = None if prompt_tokens is None else max(0, prompt_tokens - (cached or 0))
    ttft = stream.ttft_ms
    # A code that the end of the budget or of the context follows may be the beginning of a longer answer.
    whole = stream.finish_reason == "stop"
    outcome = kit.PASS if whole and answer.strip() == case.code else "miss"
    cut = kit.cut_off(stream.finish_reason, stream.tokens, max_tokens)
    no_room = cut if cut != kit.BUDGET_ENDED else None
    return {
        **result,
        "outcome": kit.UNJUDGED if no_room else outcome,
        "answer": answer,
        "contained": case.code in answer,
        "finish_reason": stream.finish_reason,
        "reasoning_len": len(stream.message.get("reasoning", "")),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached,
        "completion_tokens": stream.tokens,
        "ttft_ms": ttft,
        "prefill_tok_s": prefilled * 1000 / ttft if prefilled and ttft else None,
        "decode_tok_s": stream.decode_tok_s,
        "latency_s": stream.end - stream.sent,
        "error": no_room,
    }


def judge(results: list[dict]) -> list[kit.Gate]:
    """One criterion per context: the exact identifier at every depth."""
    gates = []
    for context in dict.fromkeys(r["context"] for r in results):
        cases = [r for r in results if r["context"] == context]
        passed = sum(r["outcome"] == kit.PASS for r in cases)
        bad = [r for r in cases if r["outcome"] in ("miss", "failed")]
        unjudged = [r for r in cases if r["outcome"] == kit.UNJUDGED]
        verdict, reason = kit.PASS, None
        if bad:
            verdict = kit.FAIL
            reason = "; ".join(f"depth {r['depth']:g} %: {r['error'] or r['outcome']}" for r in bad)
        elif unjudged:
            verdict, reason = kit.UNJUDGED, unjudged[0]["error"]
        depths = ", ".join(f"{r['depth']:g}" for r in cases)
        criterion = f"the exact identifier from {context:,} tokens at every depth ({depths} %)"
        value = f"{passed} of {len(cases) - len(unjudged)}" if len(cases) > len(unjudged) else "nothing asked"
        gates.append(kit.Gate(f"needle-{size_name(context)}", criterion, value, verdict, reason))
    return gates


def summarize(results: list[dict]) -> list[dict]:
    """Per context: the recall over the cases that were judged, and the mean rates of those that were answered."""
    out = []
    for context in dict.fromkeys(r["context"] for r in results):
        cases = [r for r in results if r["context"] == context and r["outcome"] != kit.UNJUDGED]
        answered = [r for r in cases if r["outcome"] != "failed"]

        def mean(key: str) -> float | None:
            values = [r[key] for r in answered if r[key] is not None]
            return statistics.fmean(values) if values else None

        out.append({
            "context": context,
            "cases": len(cases),
            "exact": sum(r["outcome"] == kit.PASS for r in cases),
            "contained": sum(r["contained"] for r in answered),
            **{key: mean(key) for key in ("prompt_tokens", "ttft_ms", "prefill_tok_s", "decode_tok_s")},
        })
    return out


def render(summary: list[dict], results: list[dict]) -> str:
    page = [kit.table(
        ["Context", "Exact recall", "Code in the answer", "Prompt tokens", "TTFT (s)", "Prefill tok/s", "Decode tok/s"],
        [[
            size_name(s["context"]), share(s["exact"], s["cases"]), share(s["contained"], s["cases"]),
            kit.number(s["prompt_tokens"], 0), seconds(s["ttft_ms"]), kit.number(s["prefill_tok_s"], 0),
            kit.number(s["decode_tok_s"]),
        ] for s in summary],
    )]
    page.append(kit.table(
        ["Context", "Depth", "Outcome", "Prompt tokens", "Cached", "TTFT (s)", "Prefill tok/s", "Tokens",
         "Decode tok/s", "Said"],
        [[
            size_name(r["context"]), f"{r['depth']:g} %", r["outcome"], kit.number(r.get("prompt_tokens"), 0),
            r.get("cached_tokens"), seconds(r.get("ttft_ms")), kit.number(r.get("prefill_tok_s"), 0),
            r.get("completion_tokens"), kit.number(r.get("decode_tok_s")), said(r),
        ] for r in results],
    ))
    warm = sum(bool(r.get("cached_tokens")) for r in results)
    if warm:
        page.append(
            f"{warm} of {len(results)} prompts were partly in the prefix cache, so their TTFT is not that of a cold "
            "prompt. Restart the server or pass another --seed."
        )
    return "\n\n".join(page)


def share(count: int, of: int) -> str | None:
    return f"{count} of {of}" if of else None


def seconds(ms: float | None) -> str | None:
    return None if ms is None else f"{ms / 1000:.2f}"


def said(result: dict) -> str:
    """What the model said, where that is not simply the code."""
    if result["error"]:
        return kit.shorten(result["error"], 100)
    if result["outcome"] == kit.PASS:
        return "the code"
    cut = " (cut off by max_tokens)" if result["finish_reason"] == "length" else ""
    return f"`{kit.shorten(result['answer'], 80)}`{cut}" if result["answer"] else f"nothing{cut}"


def size(text: str) -> int:
    match = re.fullmatch(r"([1-9]\d*)(k?)", text.lower())
    if not match:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of tokens such as 32k or 32768")
    return int(match[1]) * (1000 if match[2] else 1)


def percent(text: str) -> float:
    try:
        value = float(text.removesuffix("%"))
    except ValueError:
        value = -1.0
    if not 0 <= value <= 100:
        raise argparse.ArgumentTypeError(f"{text!r} is not a depth between 0 and 100")
    return abs(value)  # -0 is 0, and has the same code.


@kit.cli
def main(argv: list[str] | None = None) -> int:
    p = kit.parser("Needle in a haystack: exact recall, TTFT and tok/s over contexts and depths.")
    p.add_argument(
        "--contexts", type=kit.list_of(size), default="64k", metavar="LIST",
        help="prompt lengths in tokens; k is 1,000 (default: %(default)s)",
    )
    p.add_argument(
        "--depths", type=kit.list_of(percent), default="0,25,50,75,100", metavar="LIST",
        help="where the needle is, in percent of the rows (default: %(default)s)",
    )
    p.add_argument("--max-tokens", type=kit.positive, default=1024, help="per answer (default: %(default)s)")
    p.add_argument("--seed", type=int, default=SEED, help="another seed gives other codes (default: %(default)s)")
    p.add_argument(
        "--tokens-per-row", type=kit.above_zero, default=55.0, metavar="N",
        help="how a length becomes rows; 55 fits the stock tokenizer (default: %(default)g)",
    )
    args = p.parse_args(argv)
    report = kit.Report("needle", args)
    target = kit.target_of(args)
    results = []
    for context in args.contexts:
        for depth in args.depths:
            result = ask(target, build(context, depth, args.seed, args.tokens_per_row), args.max_tokens)
            results.append(result)
            ttft = f", TTFT {seconds(result['ttft_ms'])} s" if result.get("ttft_ms") else ""
            why = f": {result['error']}" if result["error"] else ""
            kit.log(f"needle {size_name(context)} at {depth:g} %: {result['outcome']}{ttft}{why}")
    config = {
        "contexts": args.contexts,
        "depths": args.depths,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "seed": args.seed,
        "tokens_per_row": args.tokens_per_row,
        "extra_body": args.extra_body,
    }
    gates, summary = judge(results), summarize(results)
    report.finish(target.describe(), config, {"summary": summary, "cases": results}, gates, render(summary, results))
    return kit.exit_code(gates, args.gate)


if __name__ == "__main__":
    sys.exit(main())
