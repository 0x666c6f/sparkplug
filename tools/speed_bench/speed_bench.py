#!/usr/bin/env python3
"""SPEED-Bench against a running Sparkplug server: acceptance by draft position, acceptance length, tok/s.

    python3 tools/speed_bench/speed_bench.py --base-url http://127.0.0.1:8000 --json-out run.json
    python3 tools/speed_bench/speed_bench.py --categories coding,math --max-per-category 8 --concurrency 8 \\
        --temperature 0 --max-tokens 256 --seed 1 --save-outputs answers.jsonl --json-out run.json

The dataset (https://huggingface.co/datasets/nvidia/SPEED-Bench) is downloaded at a pinned revision into
--cache-dir; none of it is in this repository. Rows that are masked on the Hub are counted and left out.
The categories run one after the other, each between two scrapes of /metrics, so the server has to be
idle but for this run. README.md beside this file has every flag, the JSON that --json-out writes and how
each number is computed.

Exit status: 0; 1 if a request or a scrape failed (the JSON is written all the same); 2 for a usage
error, a dataset that cannot be had, or a server that does not answer.
"""
import argparse
import datetime
import http.client
import json
import os
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset  # noqa: E402
import metrics  # noqa: E402
from compare_outputs import FINISH_REASONS  # noqa: E402

SCHEMA = "sparkplug.speed_bench/1"
WARMUP_PROMPT = "Count from one to twenty in words."
WARMUP_TOKENS = 32


class ServerError(Exception):
    """The server did not answer as a request needs it to."""


class Server:
    """One HTTP endpoint: `http://host:port[/prefix]`, a timeout and an optional bearer token."""

    def __init__(self, base_url, timeout=600.0, api_key=None):
        u = urllib.parse.urlsplit(base_url if "://" in base_url else "http://" + base_url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError(f"--base-url {base_url!r}: expected http://HOST:PORT")
        self.base_url = f"{u.scheme}://{u.netloc}{u.path.rstrip('/')}"
        self._https, self._host, self._port, self._prefix = u.scheme == "https", u.hostname, u.port, u.path.rstrip("/")
        self.timeout, self.api_key = timeout, api_key

    def _connect(self):
        cls = http.client.HTTPSConnection if self._https else http.client.HTTPConnection
        return cls(self._host, self._port, timeout=self.timeout)

    def _headers(self, extra=None):
        h = {"Accept": "*/*", "User-Agent": "speed-bench-runner"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        h.update(extra or {})
        return h

    def get(self, path):
        """The body of a GET as text."""
        conn = self._connect()
        try:
            conn.request("GET", self._prefix + path, headers=self._headers())
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", "replace")
            if resp.status != 200:
                raise ServerError(f"GET {path}: HTTP {resp.status}: {body[:200]}")
            return body
        except (OSError, http.client.HTTPException) as exc:
            raise ServerError(f"GET {self.base_url}{path}: {exc}") from exc
        finally:
            conn.close()

    def chat(self, body, clock=time.perf_counter):
        """One chat completion. Never raises: what went wrong is in the record it returns.

        {"ok", "error", "status", "content", "reasoning", "finish_reason", "prompt_tokens", "cached_tokens",
         "completion_tokens", "tokens_estimated", "chunks", "sent", "first", "last", "done"}
        """
        rec = {"ok": False, "error": None, "status": None, "content": "", "reasoning": "", "finish_reason": None, "prompt_tokens": None,
               "cached_tokens": None, "completion_tokens": None, "tokens_estimated": False, "chunks": 0, "sent": None, "first": None,
               "last": None, "done": None}
        conn = self._connect()
        try:
            payload = json.dumps(body).encode("utf-8")
            rec["sent"] = clock()
            conn.request("POST", self._prefix + "/v1/chat/completions", body=payload, headers=self._headers({"Content-Type": "application/json"}))
            resp = conn.getresponse()
            rec["status"] = resp.status
            if resp.status != 200:
                rec["error"] = f"HTTP {resp.status}: {resp.read(2000).decode('utf-8', 'replace')}"
            elif body.get("stream"):
                self._read_stream(resp, rec, clock)
            else:
                self._read_whole(resp, rec)
            if rec["error"] is None and rec["finish_reason"] is None:
                raise ValueError("the answer has no finish_reason")
        except (OSError, http.client.HTTPException, ValueError, RecursionError) as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            rec["done"] = clock()
            conn.close()
        if rec["error"] is None:
            if rec["completion_tokens"] is None:
                # A server that sends no usage: a chunk is taken for a token.
                rec["completion_tokens"], rec["tokens_estimated"] = rec["chunks"], True
            rec["ok"] = True
        else:
            rec["completion_tokens"] = None
        return rec

    @staticmethod
    def _choice(rec, event, stream):
        """One choice, possibly spread over many deltas, followed by an optional usage trailer."""
        if not isinstance(event, dict):
            raise ValueError("the response must be an object")
        if event.get("error") is not None or event.get("object") == "error":
            raise ValueError(f"server error: {json.dumps(event.get('error') or event)[:300]}")
        usage = event.get("usage")
        if usage is not None:
            if not isinstance(usage, dict):
                raise ValueError("invalid usage")
            details = usage.get("prompt_tokens_details")
            if details is not None and not isinstance(details, dict):
                raise ValueError("invalid prompt_tokens_details")
            for key, source in [("prompt_tokens", usage), ("completion_tokens", usage), ("cached_tokens", details or {})]:
                if key in source:
                    value = source[key]
                    if type(value) is not int or value < 0:
                        raise ValueError(f"invalid {key}")
                    rec[key] = value

        choices = event.get("choices")
        if stream and rec["finish_reason"] is not None:
            if choices == [] and usage is not None:
                return "", ""
            raise ValueError("another choice after the answer finished")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError("expected exactly one choice")
        choice = choices[0]
        index = choice.get("index", 0)
        if type(index) is not int or index != 0:
            raise ValueError("expected choice index 0")
        reason = choice.get("finish_reason")
        if reason is not None and reason not in FINISH_REASONS:
            raise ValueError(f"unexpected finish_reason {reason!r}")
        rec["finish_reason"] = reason
        part = choice.get("delta" if stream else "message")
        if not isinstance(part, dict):
            raise ValueError("expected a message or stream delta")
        fields = ("content", "reasoning", "reasoning_content")
        if not stream and not any(field in part for field in fields):
            raise ValueError("the message has no content or reasoning field")
        for field in fields:
            if part.get(field) is not None and not isinstance(part[field], str):
                raise ValueError(f"invalid {field}")
        return part.get("content") or "", part.get("reasoning") or part.get("reasoning_content") or ""

    def _read_whole(self, resp, rec):
        rec["content"], rec["reasoning"] = self._choice(rec, json.loads(resp.read()), False)

    def _read_stream(self, resp, rec, clock):
        done = False
        while True:
            line = resp.readline()
            if not line:
                break
            now = clock()
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            text, thought = self._choice(rec, json.loads(data), True)
            if text or thought:
                rec["content"] += text
                rec["reasoning"] += thought
                rec["chunks"] += 1
                rec["first"] = now if rec["first"] is None else rec["first"]
                rec["last"] = now
        if not done:
            rec["error"] = "the stream ended without [DONE]"


def request_body(args, model, messages, max_tokens=None):
    body = {"model": model, "messages": messages, "max_tokens": args.max_tokens if max_tokens is None else max_tokens,
            "temperature": args.temperature, "stream": args.stream}
    if args.stream:
        body["stream_options"] = {"include_usage": True}
    if args.seed is not None:
        body["seed"] = args.seed
    body.update(args.extra_body)
    return body


def run_conversation(server, args, model, row):
    """The requests of one row: its turns in order, each with the answers before it. Returns their records."""
    turns = row["turns"] if args.turns == "all" else row["turns"][:1]
    messages, out = [], []
    for n, turn in enumerate(turns):
        messages.append({"role": "user", "content": turn})
        rec = server.chat(request_body(args, model, messages))
        rec.update({"category": row["category"], "question_id": row["question_id"], "turn": n})
        out.append(rec)
        # An answer that failed has no next turn, and neither has one that the budget cut short: the conversation
        # would go on from half an answer (the convention of SPEED-Bench's own tooling).
        if not rec["ok"] or (rec["finish_reason"] == "length" and not args.continue_after_truncation):
            break
        messages.append({"role": "assistant", "content": rec["content"]})
    return out


def run_category(server, args, model, rows, scrape):
    """All rows of a category at --concurrency, between two scrapes. Returns (records, wall seconds, delta or None, error or None)."""
    before, err = scrape()
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        records = [r for conv in pool.map(lambda row: run_conversation(server, args, model, row), rows) for r in conv]
    wall = time.perf_counter() - started
    delta = None
    if before is not None:
        after, err = scrape()
        if after is not None:
            try:
                delta = metrics.delta(before, after)
            except metrics.MetricsError as exc:
                err = str(exc)
    return records, wall, delta, err


def result(records, wall, delta):
    out = metrics.timing(records, wall)
    out["conversations"] = len({r["question_id"] for r in records})
    out["acceptance"] = None if delta is None else metrics.acceptance(delta)
    return out


def public_record(rec, t0):
    """A request as the JSON output has it: times relative to the start of the run, no text."""
    rel = lambda t: None if t is None else round(t - t0, 6)  # noqa: E731
    n = metrics.stream_decode_tokens(rec["completion_tokens"], rec["chunks"]) if rec["first"] is not None else None
    span = rec["last"] - rec["first"] if rec["first"] is not None else 0
    return {
        "category": rec["category"], "question_id": rec["question_id"], "turn": rec["turn"], "ok": rec["ok"], "error": rec["error"],
        "status": rec["status"], "finish_reason": rec["finish_reason"], "prompt_tokens": rec["prompt_tokens"],
        "cached_tokens": rec["cached_tokens"], "completion_tokens": rec["completion_tokens"], "tokens_estimated": rec["tokens_estimated"],
        "chunks": rec["chunks"], "sent_s": rel(rec["sent"]), "first_s": rel(rec["first"]), "last_s": rel(rec["last"]), "done_s": rel(rec["done"]),
        "ttft_s": None if rec["first"] is None else round(rec["first"] - rec["sent"], 6),
        "decode_tps": n / span if n is not None and span > 0 else None,
    }


def fmt(x, digits=3):
    return "-" if x is None else f"{x:.{digits}f}"


def table(rows):
    """Rows of cells as text, the first one a header; numbers to the right."""
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    lines = []
    for r in rows:
        lines.append("  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, widths))).rstrip())
    return "\n".join(lines)


def rows_table(counts):
    head = ["category", "total", "masked", "resolved", "unmasked", "skipped", "selected"]
    body = [[c, n["total"], n["masked"], n["resolved"], n["unmasked"], n["skipped_masked"], n["selected"]] for c, n in counts.items()]
    t = dataset.totals(counts)
    return table([head, *body, ["all", t["total"], t["masked"], t["resolved"], t["unmasked"], t["skipped_masked"], t["selected"]]])


def results_table(categories, overall):
    gamma = max((r["acceptance"]["gamma"] for r in [*categories.values(), overall] if r["acceptance"]), default=0)
    head = ["category", "req", "err", "out tok", "AL", *[f"AR{i}" for i in range(1, gamma + 1)], *[f"J{i}" for i in range(1, gamma + 1)],
            "out tok/s", "decode tok/s", "stream tok/s", "TTFT s"]
    body = []
    for name, r in [*categories.items(), ("all", overall)]:
        a = r["acceptance"] or {}
        pos = {p["position"]: p for p in a.get("positions", [])}
        body.append([name, r["requests"], r["errors"], r["completion_tokens"], fmt(a.get("acceptance_length")),
                     *[fmt(pos.get(i, {}).get("conditional")) for i in range(1, gamma + 1)],
                     *[fmt(pos.get(i, {}).get("joint")) for i in range(1, gamma + 1)],
                     fmt(r["output_tps"], 1), fmt(r["decode_output_tps"], 1), fmt((r["stream_decode_tps"] or {}).get("median"), 1),
                     fmt((r["ttft_s"] or {}).get("median"))])
    return table([head, *body])


def parse_args(argv):
    p = argparse.ArgumentParser(
        prog="speed_bench.py", formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__.split("\n\n")[0],
        epilog="Full documentation: tools/speed_bench/README.md. Dataset: https://huggingface.co/datasets/nvidia/SPEED-Bench "
               "(NVIDIA Evaluation Dataset License Agreement); paper: https://arxiv.org/abs/2604.09557.")
    g = p.add_argument_group("server")
    g.add_argument("--base-url", default="http://127.0.0.1:8000", metavar="URL", help="the server, without /v1 (default: %(default)s)")
    g.add_argument("--model", metavar="NAME", help="the `model` of every request (default: the first name of GET /v1/models)")
    g.add_argument("--api-key", default=os.environ.get("SPARKPLUG_API_KEY"), metavar="KEY", help="bearer token (default: $SPARKPLUG_API_KEY)")
    g.add_argument("--timeout", type=float, default=600.0, metavar="S", help="seconds a request may wait for the next bytes (default: %(default)s)")
    g.add_argument("--no-metrics", dest="scrape", action="store_false",
                   help="do not scrape /metrics: rates only, no acceptance (for a server without Sparkplug's series)")
    g = p.add_argument_group("dataset")
    g.add_argument("--split", default="qualitative", choices=dataset.SPLITS, help="the SPEED-Bench config (default: %(default)s)")
    g.add_argument("--categories", default="all", metavar="A,B,…", help="`all`, or the categories to run, comma-separated (default: all)")
    g.add_argument("--max-per-category", type=int, metavar="N", help="send the first N unmasked rows of each category (default: all of them)")
    g.add_argument("--turns", choices=("all", "first"), default="all",
                   help="`all`: every turn of a row in order, each with the model's own answers before it; `first`: only the first turn (default: all)")
    g.add_argument("--continue-after-truncation", action="store_true",
                   help="with --turns all, go on to the next turn after an answer that --max-tokens cut short (default: the conversation ends there)")
    g.add_argument("--cache-dir", default=os.environ.get("SPEED_BENCH_CACHE", "/tmp/speed-bench-cache"), metavar="DIR",
                   help="where the dataset files are kept (default: $SPEED_BENCH_CACHE or /tmp/speed-bench-cache)")
    g.add_argument("--revision", default=dataset.REVISION, metavar="REV", help="dataset revision on the Hub (default: the pinned %(default).12s…)")
    g.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", dataset.ENDPOINT), metavar="URL",
                   help="the Hub, or a mirror of it (default: $HF_ENDPOINT or %(default)s)")
    g.add_argument("--dataset-file", action="append", metavar="FILE",
                   help="read rows from this Parquet or JSONL file instead of the Hub; may be given more than once")
    g.add_argument("--resolved-file", metavar="JSONL",
                   help="turns for rows that are masked on the Hub, by question_id: a file as AIPerf's speed_bench_prepare.py --format raw writes it")
    g.add_argument("--masked", choices=("skip", "fail"), default="skip",
                   help="rows whose text is masked and not resolved: `skip` counts them and leaves them out, `fail` refuses to run (default: skip)")
    g = p.add_argument_group("generation")
    g.add_argument("--concurrency", type=int, default=1, metavar="N", help="conversations in flight at once (default: %(default)s)")
    g.add_argument("--temperature", type=float, default=0.0, metavar="T", help="sampling temperature; 0 is greedy (default: %(default)s)")
    g.add_argument("--max-tokens", type=int, default=4096, metavar="N", help="output budget of each answer (default: %(default)s, the benchmark's cap)")
    g.add_argument("--seed", type=int, metavar="N", help="the `seed` of every request (default: none is sent)")
    g.add_argument("--no-stream", dest="stream", action="store_false", help="one JSON answer instead of SSE: no TTFT and no decode rate")
    g.add_argument("--extra-body", type=json_object, default={}, metavar="JSON",
                   help='fields added to every request, e.g. \'{"x_cache": "bypass"}\' (default: none)')
    g.add_argument("--warmup", type=int, default=1, metavar="N",
                   help="rounds of --concurrency short requests before the first category, not counted (default: %(default)s)")
    g = p.add_argument_group("output")
    g.add_argument("--json-out", metavar="FILE", help="write the results as JSON (schema in README.md)")
    g.add_argument("--save-outputs", metavar="FILE", help="write every answer as a line of JSON, to compare runs with compare_outputs.py")
    g.add_argument("--label", metavar="TEXT", help="a name for this run, copied into the JSON")
    g.add_argument("--quiet", action="store_true", help="no progress on stderr")
    args = p.parse_args(argv)
    for field in ("model", "messages", "max_tokens", "max_completion_tokens", "temperature", "stream", "stream_options", "seed"):
        if field in args.extra_body:
            p.error(f"--extra-body cannot override {field}")
    n = args.extra_body.get("n", 1)
    if type(n) is not int or n != 1:
        p.error("--extra-body requires n to be the integer 1 for a single answer")
    for name in ("concurrency", "max_tokens"):
        if getattr(args, name) < 1:
            p.error(f"--{name.replace('_', '-')} has to be at least 1")
    if args.max_per_category is not None and args.max_per_category < 1:
        p.error("--max-per-category has to be at least 1")
    if args.temperature < 0 or args.warmup < 0 or args.timeout <= 0:
        p.error("--temperature and --warmup cannot be negative, and --timeout has to be positive")
    args.category_list = None if args.categories == "all" else [c.strip() for c in args.categories.split(",") if c.strip()]
    if args.category_list == []:
        p.error("--categories names no category")
    return args


def json_object(text):
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("has to be a JSON object")
    return value


def main(argv=None):
    args = parse_args(argv)
    log_lock = threading.Lock()

    def log(msg):
        if not args.quiet:
            with log_lock:
                print(msg, file=sys.stderr, flush=True)

    # The rows.
    try:
        if args.dataset_file:
            files = [{"path": f, "bytes": os.path.getsize(f), "sha256": dataset.sha256_of(f), "local": f} for f in args.dataset_file]
            origin = "file"
        else:
            files = dataset.fetch(args.split, args.cache_dir, revision=args.revision, endpoint=args.hf_endpoint.rstrip("/"),
                                  token=os.environ.get("HF_TOKEN"), log=log)
            origin = "hub"
        rows = dataset.load_rows([f["local"] for f in files])
        resolved = dataset.resolved_turns(args.resolved_file) if args.resolved_file else {}
        selected, counts = dataset.select(rows, args.category_list, args.max_per_category, resolved)
    except (dataset.DatasetError, OSError) as exc:
        print(f"speed_bench: {exc}", file=sys.stderr)
        return 2
    print(rows_table(counts))
    skipped = dataset.totals(counts)["skipped_masked"]
    if skipped and args.masked == "fail":
        print(f"speed_bench: {skipped} rows are masked and not resolved (--masked fail)", file=sys.stderr)
        return 2
    empty = [c for c, n in counts.items() if not n["selected"]]
    if empty:
        log(f"no row to send for: {', '.join(empty)}")
    if len(empty) == len(counts):
        print("speed_bench: no row is left to send", file=sys.stderr)
        return 2

    # The server.
    try:
        server = Server(args.base_url, args.timeout, args.api_key)
    except ValueError as exc:
        print(f"speed_bench: {exc}", file=sys.stderr)
        return 2
    try:
        listed = json.loads(server.get("/v1/models")).get("data") or []
    except (ServerError, ValueError, AttributeError) as exc:
        print(f"speed_bench: {exc}", file=sys.stderr)
        return 2
    entry = next((m for m in listed if isinstance(m, dict) and m.get("id") == args.model), None) if args.model else (listed[0] if listed else None)
    model = args.model or (entry or {}).get("id")
    if not model:
        print("speed_bench: GET /v1/models lists no model; name one with --model", file=sys.stderr)
        return 2

    scrape_errors = []

    def scrape():
        if not args.scrape:
            return None, None
        try:
            return metrics.snapshot(server.get("/metrics")), None
        except (ServerError, metrics.MetricsError) as exc:
            return None, str(exc)

    started_at = datetime.datetime.now(datetime.timezone.utc)
    t0 = time.perf_counter()
    for n in range(args.warmup):
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            warm = list(pool.map(lambda _i: server.chat(request_body(args, model, [{"role": "user", "content": WARMUP_PROMPT}], WARMUP_TOKENS)),
                                 range(args.concurrency)))
        bad = [w["error"] for w in warm if not w["ok"]]
        if bad:
            print(f"speed_bench: the warm-up failed: {bad[0]}", file=sys.stderr)
            return 2
        log(f"warm-up {n + 1}/{args.warmup}: {len(warm)} requests")

    categories, deltas, all_records, walls = {}, [], [], 0.0
    for name, chosen in selected.items():
        if not chosen:
            continue
        records, wall, delta, err = run_category(server, args, model, chosen, scrape)
        if err:
            scrape_errors.append({"category": name, "error": err})
            log(f"{name}: /metrics: {err}")
        categories[name] = result(records, wall, delta)
        if delta is not None:
            deltas.append(delta)
        all_records += records
        walls += wall
        r = categories[name]
        log(f"{name}: {r['requests']} requests, {r['errors']} errors, {r['completion_tokens']} tokens in {wall:.1f} s, "
            f"AL {fmt((r['acceptance'] or {}).get('acceptance_length'))}, decode {fmt(r['decode_output_tps'], 1)} tok/s")
    # The whole run: counts added up and divided once, never a mean of the categories' ratios. Its wall time is
    # that of the categories without the scrapes between them.
    overall = result(all_records, walls, metrics.add(deltas) if deltas and len(deltas) == len(categories) else None)
    finished_at = datetime.datetime.now(datetime.timezone.utc)
    print()
    print(results_table(categories, overall))

    failed = [r for r in all_records if not r["ok"]]
    for r in failed[:5]:
        log(f"failed: {r['category']} {r['question_id']} turn {r['turn']}: {r['error']}")
    out = {
        "schema": SCHEMA,
        "label": args.label,
        "started_at": started_at.isoformat(timespec="seconds"),
        "finished_at": finished_at.isoformat(timespec="seconds"),
        "dataset": {"repo": dataset.REPO, "revision": args.revision if origin == "hub" else None, "split": args.split, "origin": origin,
                    "files": [{k: f[k] for k in ("path", "bytes", "sha256")} for f in files], "resolved_file": args.resolved_file,
                    "mask_placeholder": dataset.MASK},
        "server": {"base_url": server.base_url, "model": model, "models_entry": entry},
        "settings": {"concurrency": args.concurrency, "temperature": args.temperature, "max_tokens": args.max_tokens, "seed": args.seed,
                     "turns": args.turns, "continue_after_truncation": args.continue_after_truncation, "stream": args.stream,
                     "extra_body": args.extra_body, "warmup": args.warmup, "max_per_category": args.max_per_category,
                     "categories": list(selected), "masked": args.masked, "scrape": args.scrape},
        "rows": {"categories": counts, "all": dataset.totals(counts)},
        "categories": categories,
        "overall": overall,
        "requests": [public_record(r, t0) for r in all_records],
        "scrape_errors": scrape_errors,
    }
    try:
        if args.save_outputs:
            with open(args.save_outputs, "w", encoding="utf-8") as f:
                for r in all_records:
                    f.write(json.dumps({"category": r["category"], "question_id": r["question_id"], "turn": r["turn"], "ok": r["ok"],
                                        "finish_reason": r["finish_reason"], "completion_tokens": r["completion_tokens"],
                                        "tokens_estimated": r["tokens_estimated"], "content": r["content"], "reasoning": r["reasoning"]}, ensure_ascii=False) + "\n")
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=1)
                f.write("\n")
    except OSError as exc:
        print(f"speed_bench: {exc}", file=sys.stderr)
        return 2
    return 1 if failed or scrape_errors else 0


if __name__ == "__main__":
    sys.exit(main())
