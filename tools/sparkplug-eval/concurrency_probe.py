#!/usr/bin/env python3
"""What one, four, eight and sixteen simultaneous users get, and what happens when some of them hang up.

At each level c, c streams start together, each with a prompt that no stream sent before. After a
discarded warm-up pass, the measured passes give the time to the first token (TTFT), the gaps between
chunks (ITL), and the tokens per second of all streams together and of each. The definitions are
prod-bench's.

Then the level is disturbed. The last pass runs again while every other stream hangs up, some after a
few chunks and some before the first. The rest must finish with the text they had before, the server must
free every slot, and a fresh round of c streams must go through.

Sixteen at once need a sparkplug server started with ``--max-concurrency 16 --queue-capacity 16``: by default it
runs eight, and before 5d1af9c its queue is too short for such a burst.

The throughput gates of SPEC §10 stay with ``prod-bench decode``: it uses the pinned bench prompt, and
this probe does not.

    concurrency_probe.py --out-dir results/probe --gate
    concurrency_probe.py --levels 1,8 --passes 5 --max-tokens 256
"""

from __future__ import annotations

import secrets
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalkit as kit  # noqa: E402

TASKS = (
    "Write an incident review with quantified evidence, limitations, monitoring thresholds and mitigation steps.",
    "Design a PostgreSQL migration for these records including deduplication, backfill, and rollback.",
    "Write Python asyncio code to retry transient failures with jitter and an overall deadline. Include tests.",
    "Rédige en français une synthèse pour la direction sur les retards et leurs conséquences. Cite des dossiers.",
)
TOKENS_PER_ROW = 55
TOKENS_AROUND_ROWS = 80

LEAVE_AFTER = 4
"""How many chunks a client reads before it hangs up mid-stream."""
DRAIN_TIMEOUT = 15.0
"""How long the server may take to free the slots of clients that are gone."""


# --- One pass -----------------------------------------------------------------------------------


def prompt(nonce: int, level: int, number: int, stream: int, tokens: int) -> str:
    """A prompt of about ``tokens`` tokens whose first words belong to this run, level, pass and stream alone."""
    task = TASKS[stream % len(TASKS)]
    count = max(1, round((tokens - TOKENS_AROUND_ROWS) / TOKENS_PER_ROW))
    skip = 7 * stream
    rows = kit.delivery_rows(skip + count)[skip:]
    return "\n".join([f"File {nonce:09}-{level}-{number}-{stream}. {task}", *rows, task])


def run_pass(target: kit.Target, prompts: list[str], config: dict, leavers: dict[int, int] | None = None):
    """Sends every prompt at the same moment. ``leavers`` says after how many chunks a stream hangs up."""
    fields = {"temperature": 0.0, "max_tokens": config["max_tokens"]}
    if config["ignore_eos"]:
        fields["ignore_eos"] = True
    barrier = threading.Barrier(len(prompts))

    def one(index: int) -> kit.ChatStream:
        body = target.body(
            messages=[{"role": "user", "content": prompts[index]}], **fields,
            stream=True, stream_options={"include_usage": True},
        )
        return kit.stream_chat(target.client, body, barrier.wait, (leavers or {}).get(index))

    with ThreadPoolExecutor(len(prompts)) as pool:
        return list(pool.map(one, range(len(prompts))))


def rates(streams: list[kit.ChatStream]) -> dict:
    """A pass's throughput over the streams that finished.

    Decode tok/s leaves the first token of each stream out: Σ(nᵢ − 1) ÷ (last chunk − first chunk) of all
    streams. The other rate has everything in it: Σnᵢ ÷ (last end − first request).
    """
    spoke = [s for s in streams if s.text_at and not s.error]
    if not spoke:
        return {"completion_tokens": 0, "wall_s": None, "decode_tok_s": None, "tok_s_incl_ttft": None}
    tokens = sum(s.tokens for s in spoke)
    window = max(s.text_at[-1] for s in spoke) - min(s.text_at[0] for s in spoke)
    wall = max(s.end for s in spoke) - min(s.sent for s in spoke)
    return {
        "completion_tokens": tokens,
        "wall_s": wall,
        "decode_tok_s": (tokens - len(spoke)) / window if window > 0 else None,
        "tok_s_incl_ttft": tokens / wall if wall > 0 else None,
    }


def failures(streams: Sequence[kit.ChatStream]) -> list[str]:
    """What went wrong, stream by stream. A 429 is a refusal and not a failure."""
    return [f"stream {i}: {s.error}" for i, s in enumerate(streams) if s.error and s.status != 429]


def stream_json(index: int, stream: kit.ChatStream) -> dict:
    """One stream, with every chunk's arrival, so that any statistic can be computed again later."""
    return {
        "stream": index,
        "ttft_ms": stream.ttft_ms,
        "tpot_ms": stream.tpot_ms,
        "prompt_tokens": stream.usage("prompt_tokens"),
        "cached_tokens": stream.cached_tokens,
        "completion_tokens": stream.usage("completion_tokens"),
        "finish_reason": stream.finish_reason,
        "error": stream.error,
        "chunk_offsets_ms": [round((at - stream.sent) * 1000, 3) for at in stream.text_at],
    }


# --- One level ----------------------------------------------------------------------------------


def summarize(passes: list[list[kit.ChatStream]], max_tokens: int, warm_up: Sequence[kit.ChatStream] = ()) -> dict:
    """The measured passes of a level: rates per pass, times pooled over all their streams. Of the warm-up pass
    only what failed is kept."""
    streams = [s for one in passes for s in one]
    finished = [s for s in streams if not s.error]
    refused = [s for s in streams if s.status == 429]
    failed = [s for s in streams if s.error and s.status != 429]
    problems = list(dict.fromkeys(problem for s in finished for problem in s.chunks.problems))
    short = sum(s.tokens < max_tokens for s in finished)
    notes = []
    if failed:
        notes.append(f"{len(failed)} of {len(streams)} streams failed: {failed[0].error}")
    if refused:
        notes.append(f"{len(refused)} of {len(streams)} streams were refused with 429")
    if short:
        notes.append(f"{short} of {len(streams)} streams ended before {max_tokens} tokens")
    if any(s.usage("completion_tokens") is None for s in finished):
        notes.append("the server reported no usage, so tokens are counted as chunks, a lower bound")
    if any(s.cached_tokens for s in finished):
        notes.append("some prompts were partly in the prefix cache, so their TTFT is not that of a cold prompt")
    per_pass = [rates(one) for one in passes]
    chunks = sum(len(s.text_at) for s in finished)

    def series(key: str) -> dict:
        values = [r[key] for r in per_pass if r[key] is not None]
        return {
            "values": values,
            "mean": statistics.fmean(values) if values else None,
            "sd": statistics.stdev(values) if len(values) > 1 else None,
        }

    return {
        "decode_tok_s": series("decode_tok_s"),
        "tok_s_incl_ttft": series("tok_s_incl_ttft"),
        "stream_tok_s": kit.dist(s.decode_tok_s for s in finished),
        "ttft_ms": kit.dist(s.ttft_ms for s in finished),
        "itl_ms": kit.dist(gap for s in finished for gap in s.gaps_ms),
        "tpot_ms": kit.dist(s.tpot_ms for s in finished),
        "tokens_per_chunk": sum(s.tokens for s in finished) / chunks if chunks else None,
        "streams": len(streams),
        "finished": len(finished),
        "refused": len(refused),
        "failed": len(failed),
        "warm_up_failed": failures(warm_up),
        "protocol_problems": problems,
        # Rates compare with another run's only if every stream did the same work.
        "comparable": len(finished) == len(streams) and not short,
        "notes": notes,
    }


def wait_idle(target: kit.Target) -> float | None:
    """How many seconds it takes until no request is active or queued; ``None`` if it does not come to that."""
    started = time.perf_counter()
    while time.perf_counter() - started < DRAIN_TIMEOUT:
        health = target.health() or {}
        if health.get("active") == 0 and health.get("queue_depth") == 0:
            return time.perf_counter() - started
        time.sleep(0.02)
    return None


def disturb(target: kit.Target, before: list[kit.ChatStream], prompts: list[str], fresh: list[str], config: dict):
    """Repeats a pass while every other stream hangs up, then sends a fresh round.

    ``before`` is the pass undisturbed, which the remaining streams are compared with.
    """
    level = len(prompts)
    leaving = range(1, level, 2) if level > 1 else range(1)
    # In turn: after a few chunks, and before the first token, when the prompt is still queued or prefilled.
    leavers = {index: LEAVE_AFTER if turn % 2 == 0 else 0 for turn, index in enumerate(leaving)}
    counters = target.metrics()
    streams = run_pass(target, prompts, config, leavers)
    stayed = {i: s for i, s in enumerate(streams) if i not in leavers}
    has_health = "active" in (target.health() or {})
    drained_s = wait_idle(target) if has_health else None
    cancelled = kit.counted(counters, target.metrics()).get("cancelled")
    after = run_pass(target, fresh, config)
    return {
        "left_mid_stream": sum(streams[i].left for i, chunks in leavers.items() if chunks),
        "left_before_first_token": sum(streams[i].left for i, chunks in leavers.items() if not chunks),
        "stayed": len(stayed),
        "stayed_finished": sum(not s.error for s in stayed.values()),
        "refused": sum(s.status == 429 for s in streams),
        "failed": failures(streams),
        "text_changed": [i for i, s in stayed.items() if not (s.error or before[i].error) and s.text != before[i].text],
        "has_health": has_health,
        "drained_s": drained_s,
        "cancelled_counted": cancelled,
        "after_refused": sum(s.status == 429 for s in after),
        "after_failed": failures(after),
        "after_ttft_ms": kit.dist(s.ttft_ms for s in after if not s.error),
    }


def probe(target: kit.Target, level: int, config: dict) -> dict:
    """Measures one level, and disturbs it unless told not to."""

    def prompts(number: int) -> list[str]:
        return [prompt(config["nonce"], level, number, i, config["prompt_tokens"]) for i in range(level)]

    warm_up = run_pass(target, prompts(0), config)
    before = target.metrics()
    passes = []
    for number in range(1, config["passes"] + 1):
        passes.append(run_pass(target, prompts(number), config))
        shown = rates(passes[-1])
        kit.log(
            f"c{level} pass {number}/{config['passes']}: {kit.number(shown['decode_tok_s']) or 'no'} tok/s decode, "
            f"{sum(not s.error for s in passes[-1])} of {level} streams finished"
        )
    result = {
        "concurrency": level,
        "summary": {**summarize(passes, config["max_tokens"], warm_up), **kit.counted(before, target.metrics())},
        "passes": [
            {"pass": number, **rates(one), "streams": [stream_json(i, s) for i, s in enumerate(one)]}
            for number, one in enumerate(passes, 1)
        ],
        "aborts": None,
    }
    if config["aborts"]:
        last = config["passes"]
        result["aborts"] = aborts = disturb(target, passes[-1], prompts(last), prompts(last + 1), config)
        left = aborts["left_mid_stream"] + aborts["left_before_first_token"]
        kit.log(f"c{level}, {left} of {level} hanging up: {judge_aborts(level, aborts, target.is_sparkplug).verdict}")
    return result


# --- Criteria and report ------------------------------------------------------------------------


def refused(level: int) -> str:
    """What to do about 429s. Before 5d1af9c, sparkplug's queue also holds the requests that a free slot is there for
    until the engine picks them up, which it does between two steps. So a burst can overflow it."""
    return f"the server refused some with 429; for {level} at once, start sparkplug with --queue-capacity {level}"


def judge_streams(level: int, summary: dict) -> kit.Gate:
    criterion = "every stream of every pass finishes as the protocol has it"
    value = f"{summary['finished']} of {summary['streams']} finished"
    # The first note is about the streams that failed, if any did.
    wrong = [*summary["notes"][: bool(summary["failed"])], *summary["protocol_problems"]]
    wrong += (f"warm-up, {error}" for error in summary["warm_up_failed"])
    if wrong:
        return kit.Gate(f"streams@c{level}", criterion, value, kit.FAIL, "; ".join(wrong))
    if summary["refused"]:
        return kit.Gate(f"streams@c{level}", criterion, value, kit.UNJUDGED, refused(level))
    return kit.Gate(f"streams@c{level}", criterion, value, kit.PASS)


def judge_aborts(level: int, aborts: dict, same_text_promised: bool) -> kit.Gate:
    """``same_text_promised``: sparkplug's tokens never depend on the other streams (invariant I8). Others round."""
    criterion = "clients that hang up change nothing for the others, free their slots, and the next round goes through"
    left = aborts["left_mid_stream"] + aborts["left_before_first_token"]
    value = f"{left} left, {aborts['stayed_finished']} of {aborts['stayed']} others finished"
    wrong = [*aborts["failed"]]
    if aborts["text_changed"] and same_text_promised:
        wrong.append(f"the text of streams {aborts['text_changed']} changed")
    if aborts["has_health"] and aborts["drained_s"] is None:
        wrong.append(f"slots still taken {DRAIN_TIMEOUT:g} s later")
    wrong += (f"next round, {error}" for error in aborts["after_failed"])
    if wrong:
        return kit.Gate(f"aborts@c{level}", criterion, value, kit.FAIL, "; ".join(wrong))
    if aborts["refused"] or aborts["after_refused"]:
        return kit.Gate(f"aborts@c{level}", criterion, value, kit.UNJUDGED, refused(level))
    if not left:
        return kit.Gate(f"aborts@c{level}", criterion, value, kit.UNJUDGED, "no client got to hang up mid-stream")
    return kit.Gate(f"aborts@c{level}", criterion, value, kit.PASS)


def judge(levels: list[dict], target: kit.Target) -> list[kit.Gate]:
    gates = [judge_streams(level["concurrency"], level["summary"]) for level in levels]
    for level in levels:
        if level["aborts"]:
            gates.append(judge_aborts(level["concurrency"], level["aborts"], target.is_sparkplug))
    return gates


def spread(series: dict) -> str | None:
    """Mean ± sample standard deviation over the passes."""
    if series["mean"] is None:
        return None
    return kit.number(series["mean"]) + ("" if series["sd"] is None else f" ± {series['sd']:.1f}")


def quantiles(dist: dict | None, *keys: str) -> str | None:
    return None if dist is None else " / ".join(f"{dist[key]:.1f}" for key in keys)


def render(levels: list[dict], target: kit.Target) -> str:
    header = [
        "Streams", "Decode tok/s", "tok/s incl. TTFT", "Per stream tok/s p50", "TTFT p50 / p95 (ms)",
        "ITL p50 / p95 / p99 (ms)", "TPOT p50 (ms)", "Tokens / chunk", "Mean batch", "Draft acceptance",
    ]
    rows, notes = [], []
    for level in levels:
        c, s = level["concurrency"], level["summary"]
        mark = "" if s["comparable"] else " *"
        acceptance = s.get("acceptance")
        rows.append([
            f"{c}{mark}", spread(s["decode_tok_s"]), spread(s["tok_s_incl_ttft"]), quantiles(s["stream_tok_s"], "p50"),
            quantiles(s["ttft_ms"], "p50", "p95"), quantiles(s["itl_ms"], "p50", "p95", "p99"),
            quantiles(s["tpot_ms"], "p50"), kit.number(s["tokens_per_chunk"], 2), kit.number(s.get("mean_batch"), 2),
            None if acceptance is None else f"{100 * acceptance:.0f} %",
        ])
        notes += (f"- c{c}: {note}" for note in s["notes"])
        if target.max_concurrency and c > target.max_concurrency:
            notes.append(
                f"- c{c}: the server runs {target.max_concurrency} streams at once, so the others wait in its queue "
                "and their TTFT includes that wait"
            )
    page = [kit.table(header, rows)]
    if any(not level["summary"]["comparable"] for level in levels):
        page.append("\\* The streams did not all do the same work, so these rates do not compare with another run's.")
    if notes:
        page.append("\n".join(notes))
    disturbed = [(level["concurrency"], level["aborts"]) for level in levels if level["aborts"]]
    if disturbed:
        page.append(kit.table(
            ["Streams", "Hung up mid-stream", "Hung up before the first token", "Others", "Failed", "Text changed",
             "Slots free after (ms)", "Counted as cancelled", "Failed in the next round"],
            [[
                c, a["left_mid_stream"], a["left_before_first_token"], a["stayed"], len(a["failed"]),
                len(a["text_changed"]), None if a["drained_s"] is None else f"{a['drained_s'] * 1000:.0f}",
                a["cancelled_counted"], len(a["after_failed"]),
            ] for c, a in disturbed],
        ))
    return "\n\n".join(page)


@kit.cli
def main(argv: list[str] | None = None) -> int:
    p = kit.parser("Latency, throughput and abort resilience with several simultaneous streams.")
    p.add_argument(
        "--levels", type=kit.list_of(kit.positive), default="1,4,8,16", metavar="LIST",
        help="how many streams at once (default: %(default)s)",
    )
    p.add_argument("--passes", type=kit.positive, default=3, help="measured passes per level (default: %(default)s)")
    p.add_argument("--max-tokens", type=kit.positive, default=128, help="per stream (default: %(default)s)")
    p.add_argument("--prompt-tokens", type=kit.positive, default=512, help="about how long (default: %(default)s)")
    p.add_argument("--nonce", type=int, help="number in every prompt (default: random, so that no prompt is cached)")
    p.add_argument("--no-ignore-eos", action="store_true", help="do not send ignore_eos, which strict servers refuse")
    p.add_argument("--no-aborts", action="store_true", help="only measure; do not hang up on the server")
    args = p.parse_args(argv)
    report = kit.Report("probe", args)
    target = kit.target_of(args)
    config = {
        "levels": args.levels,
        "passes": args.passes,
        "warmup_passes": 1,
        "max_tokens": args.max_tokens,
        "prompt_tokens": args.prompt_tokens,
        "temperature": 0.0,
        "nonce": secrets.randbelow(10**9) if args.nonce is None else args.nonce,
        "ignore_eos": not args.no_ignore_eos,
        "aborts": not args.no_aborts,
        "extra_body": args.extra_body,
    }
    health = target.health() or {}
    if health.get("active") or health.get("queue_depth"):
        kit.log("warning: the server is busy with other requests, which will show in every number")
    levels = [probe(target, level, config) for level in args.levels]
    gates = judge(levels, target)
    report.finish(target.describe(), config, {"levels": levels}, gates, render(levels, target))
    return kit.exit_code(gates, args.gate)


if __name__ == "__main__":
    sys.exit(main())
