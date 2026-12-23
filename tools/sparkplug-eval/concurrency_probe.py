#!/usr/bin/env python3
"""What happens to one, four, eight and sixteen simultaneous users when some of them hang up.

At each level c, c streams start together, each with a prompt that no stream sent before. Then the same prompts are
sent again while every other client hangs up, some after a few chunks and some before the first. The rest must finish
with the text they had before, the server must free every slot, and a fresh round of c streams must go through.

How fast the server is with c users is not looked at here. ``prod-bench decode`` and ``matrix`` measure that, on pinned
prompts.

    concurrency_probe.py --out-dir results/probe --gate
    concurrency_probe.py --levels 8 --max-tokens 256
"""

from __future__ import annotations

import secrets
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
        try:
            return list(pool.map(one, range(len(prompts))))
        except RuntimeError as e:
            raise kit.UsageError(f"{len(prompts)} streams at once are too many for this host: {e}") from e
        finally:
            barrier.abort()  # If a thread could not be started, the others would wait for it for ever.


def trouble(stream: kit.ChatStream) -> str | None:
    """What went wrong with a stream. One that nobody hung up on says why it ends, or nobody knows that it is whole."""
    if stream.error or stream.left or stream.finish_reason:
        return stream.error
    return "the stream ended without a finish_reason"


def failures(streams: Sequence[kit.ChatStream]) -> list[str]:
    """What went wrong, stream by stream. A 429 is a refusal and not a failure."""
    return [f"stream {i}: {why}" for i, s in enumerate(streams) if (why := trouble(s)) and s.status != 429]


def of_stream(index: int, stream: kit.ChatStream) -> dict:
    return {
        "stream": index,
        "prompt_tokens": stream.usage("prompt_tokens"),
        "completion_tokens": stream.usage("completion_tokens"),
        "finish_reason": stream.finish_reason,
        "error": trouble(stream),
    }


# --- One level ----------------------------------------------------------------------------------


def summarize(streams: list[kit.ChatStream]) -> dict:
    """How a pass went in which nobody hung up."""
    return {
        "streams": len(streams),
        "finished": sum(not trouble(s) for s in streams),
        "refused": sum(s.status == 429 for s in streams),
        "failed": failures(streams),
        "protocol_problems": list(dict.fromkeys(one for s in streams if not trouble(s) for one in s.chunks.problems)),
    }


def wait_idle(target: kit.Target) -> float | None:
    """How many seconds it takes until no request is active or queued; ``None`` if it does not come to that."""
    started = time.perf_counter()
    while time.perf_counter() - started < DRAIN_TIMEOUT:
        health = target.health() or {}
        took = time.perf_counter() - started  # an answer may take longer than all the time there is
        if health.get("active") == 0 and not health.get("queue_depth"):
            return took if took <= DRAIN_TIMEOUT else None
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
    # Asked before anybody hangs up: a server that no longer answers this afterwards has not come to rest.
    counters, has_health = target.metrics(), "active" in (target.health() or {})
    streams = run_pass(target, prompts, config, leavers)
    stayed = {i: s for i, s in enumerate(streams) if i not in leavers}
    drained_s = wait_idle(target) if has_health else None
    cancelled = kit.counted(counters, target.metrics()).get("cancelled")
    after = run_pass(target, fresh, config)
    return {
        "left_mid_stream": sum(streams[i].left for i, chunks in leavers.items() if chunks),
        "left_before_first_token": sum(streams[i].left for i, chunks in leavers.items() if not chunks),
        "stayed": len(stayed),
        "stayed_finished": sum(not trouble(s) for s in stayed.values()),
        "refused": sum(s.status == 429 for s in streams),
        "failed": failures(streams),
        "text_changed": [
            i for i, s in stayed.items() if not (trouble(s) or trouble(before[i])) and s.text != before[i].text
        ],
        "has_health": has_health,
        "drained_s": drained_s,
        "cancelled_counted": cancelled,
        "after_refused": sum(s.status == 429 for s in after),
        "after_failed": failures(after),
    }


def probe(target: kit.Target, level: int, config: dict) -> dict:
    """One level, first in peace and then disturbed."""

    def prompts(number: int) -> list[str]:
        return [prompt(config["nonce"], level, number, i, config["prompt_tokens"]) for i in range(level)]

    before = run_pass(target, prompts(1), config)
    aborts = disturb(target, before, prompts(1), prompts(2), config)
    left = aborts["left_mid_stream"] + aborts["left_before_first_token"]
    kit.log(f"c{level}, {left} of {level} hanging up: {judge_aborts(level, aborts, target.is_sparkplug).verdict}")
    return {
        "concurrency": level, "summary": summarize(before), "aborts": aborts,
        "streams": [of_stream(i, stream) for i, stream in enumerate(before)],
    }


# --- Criteria and report ------------------------------------------------------------------------


def refused(level: int) -> str:
    """What to do about 429s. Before af2c76c, sparkplug's queue also holds the requests that a free slot is there for
    until the engine picks them up, which it does between two steps. So a burst can overflow it."""
    return f"the server refused some with 429; for {level} at once, start sparkplug with --queue-capacity {level}"


def judge_streams(level: int, summary: dict) -> kit.Gate:
    criterion = "as long as nobody hangs up, every stream finishes as the protocol has it"
    value = f"{summary['finished']} of {summary['streams']} finished"
    if wrong := [*summary["failed"], *summary["protocol_problems"]]:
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
    if not aborts["left_mid_stream"]:
        return kit.Gate(f"aborts@c{level}", criterion, value, kit.UNJUDGED, "no client got to hang up mid-stream")
    return kit.Gate(f"aborts@c{level}", criterion, value, kit.PASS)


def judge(levels: list[dict], target: kit.Target) -> list[kit.Gate]:
    return [
        *(judge_streams(level["concurrency"], level["summary"]) for level in levels),
        *(judge_aborts(level["concurrency"], level["aborts"], target.is_sparkplug) for level in levels),
    ]


def render(levels: list[dict], target: kit.Target) -> str:
    page = [kit.table(
        ["Streams", "Finished in peace", "Hung up mid-stream", "Hung up before the first token", "Others", "Failed",
         "Text changed", "Slots free after (ms)", "Counted as cancelled", "Failed in the next round"],
        [[
            level["concurrency"], level["summary"]["finished"], a["left_mid_stream"], a["left_before_first_token"],
            a["stayed"], len(a["failed"]), len(a["text_changed"]),
            None if a["drained_s"] is None else f"{a['drained_s'] * 1000:.0f}", a["cancelled_counted"],
            len(a["after_failed"]),
        ] for level in levels for a in [level["aborts"]]],
    )]
    limit = target.max_concurrency
    if queued := [f"c{level['concurrency']}" for level in levels if limit and level["concurrency"] > limit]:
        page.append(f"The server runs {limit} streams at once. At {', '.join(queued)} the others wait in its queue.")
    return "\n\n".join(page)


@kit.cli
def main(argv: list[str] | None = None) -> int:
    p = kit.parser("What the others notice when some of several simultaneous clients hang up.")
    p.add_argument(
        "--levels", type=kit.list_of(kit.positive), default="1,4,8,16", metavar="LIST",
        help="how many streams at once (default: %(default)s)",
    )
    p.add_argument("--max-tokens", type=kit.positive, default=128, help="per stream (default: %(default)s)")
    p.add_argument("--prompt-tokens", type=kit.positive, default=512, help="about how long (default: %(default)s)")
    p.add_argument("--nonce", type=int, help="number in every prompt (default: random, so that no prompt is cached)")
    p.add_argument("--no-ignore-eos", action="store_true", help="do not send ignore_eos, which strict servers refuse")
    args = p.parse_args(argv)
    report = kit.Report("probe", args)
    target = kit.target_of(args)
    config = {
        "levels": args.levels,
        "max_tokens": args.max_tokens,
        "prompt_tokens": args.prompt_tokens,
        "temperature": 0.0,
        "nonce": secrets.randbelow(10**9) if args.nonce is None else args.nonce,
        "ignore_eos": not args.no_ignore_eos,
        "extra_body": args.extra_body,
    }
    health = target.health() or {}
    if health.get("active") or health.get("queue_depth"):
        kit.log("warning: the server is busy with other requests, so it will not come to rest")
    levels = [probe(target, level, config) for level in args.levels]
    gates = judge(levels, target)
    report.finish(target.describe(), config, {"levels": levels}, gates, render(levels, target))
    return kit.exit_code(gates, args.gate)


if __name__ == "__main__":
    sys.exit(main())
