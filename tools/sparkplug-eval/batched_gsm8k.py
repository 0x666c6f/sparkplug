#!/usr/bin/env python3
"""GSM8K-300 through the server, eight questions at a time (docs/M2_NOTES.md §11, item 2).

Everything but the concurrency is the run that gave the W25 v3 baseline its 289 of 300, and
``prod-bench gsm8k``: the first 300 questions in file order, one instruction, temperature 0,
``max_tokens`` 1,024, no seed, no streaming, and the answer read from the content alone. Rows come out in
that harness's schema, so a run pairs item by item with the baseline's own file by an exact two-sided
McNemar test.

SPEC §10 words gate G-Q1 for one question at a time. This runner applies the same two criteria, at least
285 correct and p ≥ 0.05, to a batched run and calls the result ``G-Q1@c8``. With ``--concurrency 1`` it
is G-Q1 itself.

    batched_gsm8k.py --dataset test.jsonl --baseline gsm.jsonl --out-dir results/gsm8k-c8 --gate
    batched_gsm8k.py --candidate results/gsm8k-c8/gsm8k.jsonl --baseline gsm.jsonl
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalkit as kit  # noqa: E402

INSTRUCTION = (
    "Solve the math problem concisely step-by-step. End with a final line "
    "of the form #### <number> with no units or commas in the number.\n\n"
)

# G-Q1, SPEC §10.
GATE_ITEMS, GATE_MAX_TOKENS, GATE_CORRECT, GATE_ALPHA = 300, 1024, 285, 0.05
# The one extra field that changes no answer: how many tokens are drafted per step.
HARMLESS_EXTRA = {"x_mtp_k"}

ROW_KEYS = (
    "idx", "gold", "pred", "correct", "method", "finish_reason", "truncated",
    "prompt_tokens", "completion_tokens", "latency_s", "content", "reasoning_len",
)
MAX_REFUSALS = 120
"""How often one question is sent again after a 429 before it counts as failed."""


# --- Questions and answers ----------------------------------------------------------------------


@dataclass(frozen=True)
class Item:
    idx: int
    question: str
    gold: str


def prompt(question: str) -> str:
    return INSTRUCTION + question


NUMBER = r"[+-]?\$?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)"
PATTERNS = (
    ("hash", re.compile(rf"####\s*\$?\s*({NUMBER})")),
    ("boxed", re.compile(rf"\\boxed\{{\s*({NUMBER})\s*\}}")),
    ("last_number", re.compile(f"({NUMBER})")),
)


def normalize(value) -> str | None:
    """A number as plain decimal digits: no ``$``, no commas, no trailing zeros. ``None`` if it is not one."""
    try:
        number = Decimal(str(value).replace(",", "").replace("$", "").strip())
    except InvalidOperation:
        return None
    return format(number.normalize(), "f") if number.is_finite() else None


def extract(content: str) -> tuple[str | None, str | None]:
    """The answer in a reply's content and the pattern that found it.

    The last match of the first pattern that matches at all: ``#### N``, else ``\\boxed{N}``, else any number.
    """
    for method, pattern in PATTERNS:
        found = pattern.findall(content)
        if found:
            return normalize(found[-1]), method
    return None, None


def is_correct(pred: str | None, gold: str) -> bool:
    return pred is not None and Decimal(pred) == Decimal(normalize(gold))


# --- Files --------------------------------------------------------------------------------------


def read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise kit.UsageError(f"{path}: {getattr(e, 'strerror', None) or e}") from e


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_lines(path: str, text: str):
    # Not splitlines(), which also cuts at characters that JSON lets stand inside a string, such as U+2028.
    for number, line in enumerate(text.split("\n"), 1):
        if line.strip():
            try:
                yield number, json.loads(line)
            except ValueError as e:
                raise kit.UsageError(f"{path}:{number}: {e}") from e


def load_dataset(path: str, limit: int) -> list[Item]:
    """The first ``limit`` questions of a JSONL file, never fewer.

    A row has ``question`` and either ``gold`` or the upstream ``answer``, whose number follows the last
    ``####``. ``idx`` defaults to the row's position.
    """
    items: list[Item] = []
    for number, row in json_lines(path, read(path)):
        if len(items) == limit:
            break
        if not isinstance(row, dict) or not isinstance(row.get("question"), str):
            raise kit.UsageError(f"{path}:{number}: no `question`")
        gold = row.get("gold")
        if gold is None:
            gold = str(row.get("answer", "")).rpartition("####")[2].strip().replace(",", "")
        if normalize(gold) is None:
            raise kit.UsageError(f"{path}:{number}: the answer {gold!r} is not a number")
        items.append(Item(row.get("idx", len(items)), row["question"], str(gold)))
    if len(items) < limit:
        raise kit.UsageError(f"{path} has {len(items)} questions, not the {limit} asked for; see --limit")
    if len({item.idx for item in items}) < len(items):
        raise kit.UsageError(f"{path}: an `idx` occurs twice")
    return items


@dataclass(frozen=True)
class Rows:
    """Per-item results from a file, and the run they came from if the file says so."""

    rows: list[dict]
    label: str
    config: dict
    target: dict


def load_rows(path: str) -> Rows:
    """Reads per-item results in any of the forms they are kept in.

    JSON lines, as the baseline's harness, prod-bench and this tool write them; the JSON report of
    prod-bench or of this tool; a JSON list of rows; or an object with ``rows``.
    """
    text = read(path)
    try:
        whole = json.loads(text)
    except ValueError:
        whole = [row for _, row in json_lines(path, text)]
    report = whole if isinstance(whole, dict) else {}
    rows = whole if isinstance(whole, list) else (report.get("results") or report).get("rows")
    if rows is None and "idx" in report:
        rows = [report]
    if not rows or not isinstance(rows, list):
        raise kit.UsageError(f"{path}: no per-item GSM8K results")
    for row in rows:
        if not isinstance(row, dict) or type(row.get("idx")) is not int or type(row.get("correct")) is not bool:
            raise kit.UsageError(f"{path}: a row without an integer `idx` and a true or false `correct`")
    if len({row["idx"] for row in rows}) < len(rows):
        raise kit.UsageError(f"{path}: an `idx` occurs twice")
    return Rows(rows, report.get("label") or Path(path).name, report.get("config") or {}, report.get("target") or {})


# --- The run ------------------------------------------------------------------------------------


def ask(target: kit.Target, item: Item, max_tokens: int) -> tuple[dict, int]:
    """One question: its row in the baseline harness's schema, and how often the server refused it with 429."""
    body = target.body(
        messages=[{"role": "user", "content": prompt(item.question)}], temperature=0.0, max_tokens=max_tokens
    )
    refusals = 0
    try:
        while True:
            reply = target.client.post(kit.CHAT, body)
            if reply.status != 429 or refusals == MAX_REFUSALS:
                break
            refusals += 1
            time.sleep(retry_after(reply))
        if reply.status != 200:
            return failed_row(item, reply.describe()), refusals
        answer = reply.json()
        choice = answer["choices"][0]
        message, usage = choice["message"], answer.get("usage") or {}
        content = message.get("content") or ""
        pred, method = extract(content)
        reasoning = kit.reasoning_of(message)
    except kit.RunFailed as e:
        return failed_row(item, str(e)), refusals
    except (AttributeError, IndexError, KeyError, TypeError):
        return failed_row(item, f"the reply is not a chat completion: {kit.shorten(reply.body)}"), refusals
    values = (
        item.idx, item.gold, pred, is_correct(pred, item.gold), method, choice.get("finish_reason"),
        choice.get("finish_reason") == "length", usage.get("prompt_tokens"), usage.get("completion_tokens"),
        reply.seconds, content, len(reasoning),
    )
    return dict(zip(ROW_KEYS, values, strict=True)), refusals


def failed_row(item: Item, error: str) -> dict:
    values = (item.idx, item.gold, None, False, None, "error", False, None, 0, None, "", 0)
    return {**dict(zip(ROW_KEYS, values, strict=True)), "error": error}


def retry_after(reply: kit.Reply) -> float:
    """The seconds a 429 asks to wait, within reason."""
    try:
        return min(max(float(reply.headers.get("retry-after", 1)), 0.0), 30.0)
    except ValueError:
        return 1.0


def run(target: kit.Target, items: list[Item], concurrency: int, max_tokens: int, sink=None):
    """Every question, ``concurrency`` in flight until none is left. Rows go to ``sink`` as they finish.

    Returns the rows, sorted by ``idx``, and what is known about the run as a whole.
    """
    rows, refusals = [], 0
    before = target.metrics()
    started = time.perf_counter()
    pool = ThreadPoolExecutor(concurrency)
    try:
        for future in as_completed([pool.submit(ask, target, item, max_tokens) for item in items]):
            row, refused = future.result()
            rows.append(row)
            refusals += refused
            if sink is not None:
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                sink.flush()
            if "error" in row:
                kit.log(f"gsm8k idx {row['idx']} failed: {row['error']}")
            if len(rows) % 25 == 0 or len(rows) == len(items):
                kit.log(f"gsm8k {len(rows)}/{len(items)}: {sum(r['correct'] for r in rows)} correct")
    finally:
        # After an interrupt only the requests in flight are waited for, not the ones never sent.
        pool.shutdown(cancel_futures=True)
    wall_s = time.perf_counter() - started
    rows.sort(key=lambda row: row["idx"])
    return rows, {"wall_s": wall_s, "refusals_429": refusals, **kit.counted(before, target.metrics())}


def summarize(rows: list[dict], wall_s: float | None) -> dict:
    """The baseline harness's summary, plus ``errors``."""
    tokens = sum(row.get("completion_tokens") or 0 for row in rows)
    correct = sum(row["correct"] for row in rows)
    return {
        "n": len(rows),
        "correct": correct,
        "accuracy_pct": 100 * correct / len(rows),
        "truncated_count": sum(bool(row.get("truncated")) for row in rows),
        "no_extract_count": sum(row.get("pred") is None for row in rows),
        "mean_completion_tokens": tokens / len(rows),
        "total_completion_tokens": tokens,
        "wall_s": wall_s,
        "agg_tok_s": tokens / wall_s if wall_s else None,
        "errors": sum(has_failed(row) for row in rows),
    }


# --- Pairing and the gate -----------------------------------------------------------------------


def has_failed(row: dict) -> bool:
    """Whether the request failed, which is not the same as a wrong answer."""
    return bool(row.get("error")) or row.get("finish_reason") == "error"


def pair(baseline: list[dict], candidate: list[dict]) -> dict:
    """The candidate against the baseline, item by item, with the exact McNemar test.

    An item whose request failed on the baseline says nothing and is left out; one that failed on the
    candidate counts as wrong. The keys are prod-bench's, plus ``same_content``: how many of the shared
    items have the same content to the byte.
    """
    a, b = ({row["idx"]: row for row in rows} for rows in (baseline, candidate))
    shared = sorted(a.keys() & b.keys())
    if not shared:
        raise kit.UsageError("the baseline and this run have no question in common")
    for idx in shared:
        golds = [normalize(row["gold"]) for row in (a[idx], b[idx]) if row.get("gold") is not None]
        if len(golds) == 2 and (None in golds or Decimal(golds[0]) != Decimal(golds[1])):
            raise kit.UsageError(f"idx {idx}: the answer is {golds[0]} in the baseline, {golds[1]} here: two test sets")
    failed = [idx for idx in shared if has_failed(a[idx])]
    items = [idx for idx in shared if idx not in set(failed)]
    right = {idx: (a[idx]["correct"], b[idx]["correct"] and not has_failed(b[idx])) for idx in items}
    lost = [idx for idx in items if right[idx] == (True, False)]
    gained = [idx for idx in items if right[idx] == (False, True)]
    texts = [(a[idx].get("content"), b[idx].get("content")) for idx in items]
    return {
        "items": len(items),
        "control_correct": sum(x for x, _ in right.values()),
        "candidate_correct": sum(y for _, y in right.values()),
        "both_correct": sum(x and y for x, y in right.values()),
        "both_wrong": sum(not x and not y for x, y in right.values()),
        "lost": lost,
        "gained": gained,
        "exact_two_sided_p": kit.mcnemar_exact(len(lost), len(gained)),
        "only_control": sorted(a.keys() - b.keys()),
        "only_candidate": sorted(b.keys() - a.keys()),
        "control_failed": failed,
        "same_content": None if any(None in both for both in texts) else sum(x == y for x, y in texts),
    }


def judge(summary: dict, config: dict, paired: dict | None) -> kit.Gate:
    """G-Q1's criteria on this run. Nothing passes that was not run as the gate says, but a failed request fails
    any run."""
    concurrency = config.get("concurrency")
    name = "G-Q1" if concurrency == 1 else f"G-Q1@c{concurrency or '?'}"
    criterion = (
        f"GSM8K-{GATE_ITEMS} at concurrency {concurrency or '?'}: at least {GATE_CORRECT} correct, "
        f"and exact McNemar p ≥ {GATE_ALPHA} against the baseline"
    )
    value = f"{summary['correct']} of {summary['n']} correct"
    if paired:
        lost, gained = len(paired["lost"]), len(paired["gained"])
        value += f", p = {paired['exact_two_sided_p']:.4f} (lost {lost}, gained {gained})"

    def verdict(verdict: str, reason: str | None = None) -> kit.Gate:
        return kit.Gate(name, criterion, value, verdict, reason)

    if summary["errors"]:
        return verdict(kit.FAIL, f"{summary['errors']} requests failed")
    off = []
    if summary["n"] != GATE_ITEMS:
        off.append(f"{summary['n']} questions, not {GATE_ITEMS}")
    if concurrency is None:
        off.append("rows alone do not say how they were measured")
    elif config.get("max_tokens") != GATE_MAX_TOKENS:
        off.append(f"max_tokens {config.get('max_tokens')}, not {GATE_MAX_TOKENS}")
    if extra := sorted(set(config.get("extra_body") or {}) - HARMLESS_EXTRA):
        off.append(f"--extra-body set {', '.join(extra)}")
    if off:
        return verdict(kit.UNJUDGED, "; ".join(off))
    if summary["correct"] < GATE_CORRECT:
        return verdict(kit.FAIL, f"{summary['correct']} is below {GATE_CORRECT}")
    if paired is None:
        return verdict(kit.UNJUDGED, "no --baseline to pair with")
    if paired["only_control"] or paired["only_candidate"]:
        return verdict(kit.UNJUDGED, "the baseline has other questions")
    if paired["control_failed"]:
        failed = len(paired["control_failed"])
        return verdict(kit.UNJUDGED, f"{failed} of the baseline's requests failed: measure it again")
    if paired.get("control_server") == "sparkplug":
        return verdict(kit.UNJUDGED, "the file to pair with is a sparkplug run, not the baseline")
    if paired["exact_two_sided_p"] < GATE_ALPHA:
        better = "this run" if len(paired["gained"]) > len(paired["lost"]) else "the baseline"
        return verdict(kit.FAIL, f"p is below {GATE_ALPHA}: {better} is better by more than chance")
    return verdict(kit.PASS)


# --- The report ---------------------------------------------------------------------------------


def render(results: dict, baseline: Rows | None, rows: list[dict]) -> str:
    s, facts, paired = results["summary"], results["run"], results["paired"]
    header = ["Correct", "Truncated", "No answer", "Errors", "Tokens", "Wall (s)", "tok/s", "Mean batch", "429s"]
    page = [kit.table(header, [[
        f"{s['correct']} of {s['n']} ({s['accuracy_pct']:.2f} %)", s["truncated_count"], s["no_extract_count"],
        s["errors"], f"{s['total_completion_tokens']:,}", kit.number(s["wall_s"]), kit.number(s["agg_tok_s"]),
        kit.number(facts.get("mean_batch"), 2), facts.get("refusals_429"),
    ]])]
    if paired and baseline:
        same = "" if paired["same_content"] is None else f" {paired['same_content']} answers are the same to the byte."
        page.append(
            f"Paired with {paired['control_label']} over {paired['items']} questions: "
            f"{paired['control_correct']} correct there, {paired['candidate_correct']} here, "
            f"exact McNemar p = {paired['exact_two_sided_p']:.4f}.{same}"
        )
        there, here = ({row["idx"]: row for row in side} for side in (baseline.rows, rows))
        changed = [
            [idx, change, *(side[idx].get(key) for side, key in ((here, "gold"), (there, "pred"), (here, "pred"))),
             here[idx].get("finish_reason")]
            for change in ("lost", "gained")
            for idx in paired[change]
        ]
        if changed:
            page.append(kit.table(["idx", "Change", "Answer", "Baseline said", "This run said", "Finish"], changed))
    return "\n\n".join(page)


def arguments(argv: list[str] | None):
    p = kit.parser("GSM8K-300 at a chosen concurrency, paired with the baseline's per-item results.")
    p.add_argument("--dataset", metavar="FILE", help="GSM8K test set, JSONL with `question` and `gold` or `answer`")
    p.add_argument("--baseline", metavar="FILE", help="per-item results to pair with, JSONL or a JSON report")
    p.add_argument("--candidate", metavar="FILE", help="pair these saved results instead of asking a server")
    p.add_argument("--concurrency", type=kit.positive, default=8, help="questions in flight (default: %(default)s)")
    p.add_argument("--limit", type=kit.positive, default=GATE_ITEMS, help="how many questions (default: %(default)s)")
    p.add_argument("--max-tokens", type=kit.positive, default=GATE_MAX_TOKENS, help="per answer (default: %(default)s)")
    args = p.parse_args(argv)
    if bool(args.dataset) == bool(args.candidate):
        p.error("give either --dataset, to run it, or --candidate, to pair saved results")
    return args


@kit.cli
def main(argv: list[str] | None = None) -> int:
    args = arguments(argv)
    report = kit.Report("gsm8k", args)
    baseline = load_rows(args.baseline) if args.baseline else None
    if args.candidate:
        saved = load_rows(args.candidate)
        rows, config, facts = saved.rows, saved.config, {}
        described = saved.target or {"model": saved.label}
        summary = summarize(rows, None)
    else:
        items = load_dataset(args.dataset, args.limit)
        if baseline:
            # A baseline from another test set is refused here, before the server spends minutes on it.
            pair(baseline.rows, [failed_row(item, "not asked yet") for item in items])
        target = kit.target_of(args)
        if target.max_concurrency and target.max_concurrency < args.concurrency:
            kit.log(f"warning: the server runs only {target.max_concurrency} at once; the others will queue")
        config = {
            "concurrency": args.concurrency,
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "limit": args.limit,
            "instruction": INSTRUCTION,
            "extra_body": args.extra_body,
            "dataset_sha256": digest(Path(args.dataset).read_bytes()),
            "prompts_sha256": digest("\0".join(prompt(item.question) for item in items).encode()),
        }
        if report.out_dir:
            with report.path("jsonl").open("w", encoding="utf-8") as sink:
                rows, facts = run(target, items, args.concurrency, args.max_tokens, sink)
        else:
            rows, facts = run(target, items, args.concurrency, args.max_tokens)
        described = target.describe()
        summary = summarize(rows, facts["wall_s"])
    paired = None
    if baseline:
        paired = pair(baseline.rows, rows)
        paired.update(control_label=baseline.label, control_server=baseline.target.get("server"))
    gate = judge(summary, config, paired)
    # The report's rows are the JSONL's without the text, as prod-bench keeps them.
    compact = [{key: row.get(key) for key in (*ROW_KEYS, "error") if key != "content"} for row in rows]
    results = {"summary": summary, "run": facts, "paired": paired, "rows": compact}
    report.finish(described, config, results, [gate], render(results, baseline, rows))
    return kit.exit_code([gate], args.gate)


if __name__ == "__main__":
    sys.exit(main())
