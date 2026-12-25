#!/usr/bin/env python3
"""docs/PERF_LEDGER.md: measured numbers, each with its commit and the load of the machine that ran it.

    python3 -IB tools/prod_bench/ledger.py add REPORT.json ... [--note TEXT]
    python3 -IB tools/prod_bench/ledger.py show REPORT.json ...     prints the rows and writes nothing
    python3 -IB tools/prod_bench/ledger.py check                    holds every row to the rules below

A report is what `prod-bench ... --out` or `sparkplug bench ... --report` wrote. It gives one row, or one for
each temperature or suite in it. A row needs a commit of this repository and the machine's load before and
after the run. A report that lacks one of them is refused, and so is a report on a server that runs on another
machine: the load in it is the client's. If one report is refused, nothing is written.

Exit codes: 0; 1 if a report was refused, a row breaks a rule or a file cannot be read; 2 for a wrong call.
"""
import argparse
import contextlib
import datetime
import json
import math
import os
import re
import socket
import statistics
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "docs/PERF_LEDGER.md"
COLUMNS = ("Date", "Commit", "Load", "Method", "Numbers", "Source")
# The prompts every report names by the first 16 digits of their BLAKE3.
PROMPTS = {
    "c1ee811437de8471": "the baseline's c1 prompt",
    "313e198cb491baa8": "`bench`'s own prompt",
    "06ea69f672cd1121": "prod-bench's bench prompt",
}
# The engine's flags at their defaults, as `off_default` of crates/sparkplug-cli/src/bench/mod.rs has them: a
# method names those a run changed. K is always named.
DEFAULTS = {
    "max_context": 131072,
    "router_min_k": 6,
    "router_cum_mass": 0.9,
    "router_unpruned_blocks": [27],
    "no_router_pruning": False,
    "packed_scales": False,
    "no_w2_columns": False,
    "no_head_screen": False,
    "no_draft_screen": False,
    "no_dual_stream": False,
    "mtp_reuse_selection": False,
    "step_batch": 16,
    "mtp_full_batch": 3,
    "head_audit": 0,
    "precapture": "default",
    "expert_ring": False,
    "on_demand_kv": False,
    "vision": False,
    "prefill_fp8": None,  # null when off, else the classes: a lossy run
    "no_telemetry": False,
    "cpu_affinity": "off",
    "ram_tier": None,  # a report writes null when the tier is off, else its bytes
    "ssd_cache": None,  # null, else the directory
}


class Refused(Exception):
    """Why a report gives no row."""


def git(*args):
    """What git prints about this repository, or None."""
    try:
        done = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    except OSError as why:
        raise SystemExit(f"ledger: git does not run: {why}") from None
    return done.stdout.strip() if done.returncode == 0 else None


def commit_name(sha):
    """What a report or a row names, if it can be the name of a commit."""
    if not sha or sha == "unknown":
        raise Refused("it names no commit")
    if not re.fullmatch(r"[0-9a-f]{7,40}", str(sha)):
        raise Refused(f"`{sha}` is not a commit")
    return sha


def commit_of(sha):
    """The commit a report names, shortened. One this repository does not have cannot be built again."""
    short = git("rev-parse", "--short=7", "--verify", "--quiet", f"{commit_name(sha)}^{{commit}}")
    if short is None:
        raise Refused(f"this repository has no commit {sha}")
    return short


def is_here(url):
    """Whether a server behind this URL runs on the machine of its client."""
    host = urlsplit(url).hostname or ""
    # A name may begin with 127 as well, and `hostname` is in small letters.
    return host in ("localhost", "::1", "0.0.0.0", socket.gethostname().lower()) or bool(re.fullmatch(r"127(\.\d+){1,3}", host))


def measured(v):
    """Whether it is a number: null stands for what was not measured."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def load_of(report, url):
    """The one-minute load averages before and after a run."""
    of = report.get("host_load") or {}
    ends = [(of.get(when) or [None])[0] for when in ("before", "after")]
    if not all(measured(x) and x >= 0 for x in ends):
        raise Refused("it does not say how busy the machine was (`host_load`)")
    if url and not is_here(url):
        raise Refused(f"its server ran on another machine ({urlsplit(url).hostname}), so the load in it is the client's: measure from there")
    return "{:.1f} → {:.1f}".format(*ends)


def counted(part, whole):
    """`part of whole`, or Refused: counts are whole numbers, and no more answers were right than there were."""
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in (part, whole)) or part > whole:
        raise Refused(f"`{part}` of `{whole}` is not a count of what it asked")
    return f"{part} of {whole}"


def number(v, digits=1):
    """A number, or None for what was not measured."""
    return f"{v:,.{digits}f}" if measured(v) else None


def said(form, v, digits=1):
    """`form` with the number in place of `{}`; nothing for one that was not measured."""
    n = number(v, digits)
    return [form.format(n)] if n else []


def failures(n):
    """How many requests failed, if any did: without that, an answer that never came reads like a wrong one."""
    return [f"{n} failed"] if n else []


def named(name, v):
    """`K = 2`, or None for a report that does not say."""
    return None if v is None else f"{name} = {v}"


def joined(*parts):
    return ", ".join(p for p in parts if p)


def prompt_of(fingerprint):
    return PROMPTS.get(fingerprint, f"prompt {fingerprint}")


# ---- prod-bench ----


def k_of(report, asked=None):
    """The K a request asked for, or else its server's: the most it goes to, as it picks fewer drafts for more
    streams, or "auto" if its engine picks K from step to step."""
    own = report["target"].get("mtp_k")
    return named("K", asked) if asked is not None else f"K up to {own}" if isinstance(own, int) else named("K", own)


def streams_of(setting, prompts):
    """What a setting is called next to the others of its row. The kinds of text all run at c1: there its key says which it is."""
    kind = re.match(r"c\d+_t[^_]+_([a-z]+)", setting.get("key") or "") if prompts == "kinds" else None
    return f"c{setting['concurrency']}" + (f" {kind[1]}" if kind else "")


def decode_rows(report):
    cfg = report["config"]
    prompts = prompt_of(cfg.get("prompt_blake3_16")) if cfg["prompts"] == "same" else f"{cfg['prompts']} prompts"
    groups = {}
    for s in report["results"]["settings"]:
        groups.setdefault((s["temperature"], s.get("k")), []).append(s)
    for (t, k), settings in groups.items():
        numbers = []
        for s in sorted(settings, key=lambda s: s["concurrency"]):
            x = s["summary"]
            itl, ttft = x["itl_ms"] or {}, x["ttft_ms"] or {}  # null where no answer came in more than one piece, or none had text
            of = said("{} tok/s incl. TTFT", x["tok_s_incl_ttft"].get("mean")) + said("{} decode", x["decode_tok_s"].get("mean"))
            of += said("ITL p50 {} ms", itl.get("p50"), 2) + said("TTFT p50 {} ms", ttft.get("p50"))
            of += said("{} drafts a step", x.get("drafts_per_step") if k is None else None, 2)
            if of and not x["conformance"]["ok"]:
                of.append("**not conformant**")
            numbers += [f"{streams_of(s, cfg['prompts'])}: {', '.join(of)}"] if of else []
        method = joined("prod-bench decode", prompts, f"{cfg['max_tokens']} tokens", f"T = {t:g}", k_of(report, k), f"{cfg['warm_passes']} warm passes")
        yield method, "; ".join(numbers)


def load_rows(report):
    cfg, results = report["config"], report["results"]
    limits, asked = cfg.get("limits"), cfg["rates"]
    highest = results.get("highest") or {}
    numbers = []
    if limits:
        kept = f"{highest['kept']:g} requests/s" if highest.get("kept") is not None else "none"
        numbers.append(f"highest rate within TTFT p{limits['at']:g} {limits['ttft_ms']:g} ms and p{limits['at']:g} between tokens {limits['itl_ms']:g} ms: {kept}")
    for r in results["rates"]:
        if r["rate"] in (*asked, highest.get("kept")):
            of = said("{} served", r["served_per_s"], 2)
            for name, key, digits in (("TTFT", "ttft_ms", 0), ("between tokens", "itl_ms", 1)):
                x = r.get(key) or {}
                if number(x.get("p50")):
                    of.append(f"{name} p50/p95/p99 {'/'.join(number(x[p], digits) for p in ('p50', 'p95', 'p99'))} ms")
            of += [f"{r['refused']} of {r['sent']} refused", *failures(r["failed"])]
            numbers.append(f"at {r['rate']:g}/s: {', '.join(of)}")
    if results.get("cut_short"):
        numbers.append(f"cut short at {results['cut_short']['rate']:g}/s, where every request failed")
    slots = (report["target"].get("x_sparkplug") or {}).get("max_concurrency")
    shared = f"{100 * cfg['shared']:g} % behind {cfg['prefixes']} shared texts of {cfg['prefix_tokens']} tokens" if cfg["shared"] else "nothing shared"
    method = joined("prod-bench load", f"prompts {cfg['prompt_tokens']} tokens", shared, f"answers {cfg['max_tokens']}", f"T = {cfg['temperature']:g}",
                    k_of(report), slots and f"{slots} slots", f"{cfg['requests']} requests a rate", f"seed {cfg['seed']}")
    yield method, "; ".join(numbers)


def found(cases):
    """What came of the questions, and nothing if there was none: 0 of 0 are numbers that say nothing."""
    return [f"{sum(c['passed'] for c in cases)} of {len(cases)} found", *failures(sum(bool(c.get("error")) for c in cases))] if cases else []


def needle_rows(report):
    cases = report["results"]["cases"]
    tokens = [c["prompt_tokens"] for c in cases if c.get("prompt_tokens")]
    size = f"prompts of up to {max(tokens):,} tokens" if tokens else None
    yield joined("prod-bench needle", size), ", ".join(found(cases))


def long_rows(report):
    cases, decode = report["results"]["cases"], report["results"].get("decode") or {}
    numbers = [*found(cases), *said("first prompt read in {} s", cases[0].get("ttft_s") if cases else None, 2)]
    numbers += said("decode {} tok/s", ((decode.get("summary") or {}).get("decode_tok_s") or {}).get("mean"))
    numbers += ["decode failed"] if decode.get("error") else []
    yield joined("prod-bench long", f"window {report['config']['window']:,} tokens", k_of(report)), ", ".join(numbers)


def gsm8k_rows(report):
    cfg, x, pair = report["config"], report["results"]["summary"], report["results"].get("paired")
    numbers = [f"{counted(x['correct'], x['n'])} correct", *failures(x.get("errors")), *said("{} tok/s", x.get("agg_tok_s"))]
    if pair:
        if not (measured(pair["exact_two_sided_p"]) and 0 <= pair["exact_two_sided_p"] <= 1):
            raise Refused(f"`{pair['exact_two_sided_p']}` is not a probability (`exact_two_sided_p`)")
        numbers.append(f"McNemar p = {pair['exact_two_sided_p']:.4f} against {pair['control_correct']} ({pair['control_label']})")
    method = joined("prod-bench gsm8k", f"T = {cfg['temperature']:g}", k_of(report), f"c{cfg['concurrency']}", f"max_tokens {cfg['max_tokens']}")
    yield method, ", ".join(numbers) if x["n"] else ""


def real_bench_rows(report):
    cfg, x = report["config"], report["results"]["summary"]
    numbers = f"{counted(x['passed'], x['n'])} passed, {counted(x['errors'], x['n']).split()[0]} errors" if x["n"] else ""
    yield joined("prod-bench real-bench", f"c{cfg['concurrency']}", f"T = {cfg['temperature']:g}"), numbers


PROD_BENCH = {"decode": decode_rows, "load": load_rows, "needle": needle_rows, "long": long_rows, "gsm8k": gsm8k_rows, "real-bench": real_bench_rows}


# ---- sparkplug bench ----


def warm(section):
    return [p for p in section.get("passes") or [] if p.get("kind") == "warm"]


def bench_decode(x, metric):
    kinds = [[p[key] for p in warm(x) if (p.get(key) or {}).get("p50")] for key in ("itl_us", "event_gap_us")]
    per_step = [p["mean_a"] for p in warm(x) if p.get("mean_a")]
    method = joined(prompt_of(x["prompt_blake3_16"]), f"{x['max_tokens']} tokens", f"T = {x['temperature']:g}", named("K", x["k"]), f"{x['warm_passes']} warm passes")
    # The two gaps of a pass are of the same steps: the first kind of them that the report has is enough. One kind
    # only: the median over gaps between tokens of some passes and gaps between events of others is neither.
    gaps = [g["p50"] / 1000 for g in next((kind for kind in kinds if kind), [])]
    numbers = said("{} tok/s incl. TTFT", metric("warm.tok_s_incl_ttft")) + said("{} decode", metric("warm.decode_tok_s"))
    numbers += said("ITL p50 {} ms", statistics.median(gaps) if gaps else None, 2) + said("TTFT {} ms", metric("warm.ttft_ms"))
    return method, numbers + said("{} tokens a step", statistics.fmean(per_step) if per_step else None, 2)


def bench_prefill(x, metric):
    numbers = []
    for probe in x["probes"]:
        took = [r["ttft_s"] for r in probe["runs"]]
        tokens = probe["runs"][0]["prompt_tokens"] if took else None
        numbers += [f"{tokens:,} tokens in {statistics.median(took):.3f} s ({min(took):.3f}–{max(took):.3f})"] if took else []
    return f"median of {x['runs_per_probe']}", numbers


def bench_exactness(x, metric):
    screens = x.get("screens")
    how = {True: "screened", False: "in full"}
    heads = f"LM head {how[screens['lm_head']]}, draft head {how[screens['draft_head']]}" if screens else None
    n = len(x["prompts"])
    numbers = [f"{n - x['differing_prompts']} of {n} prompts identical to K = 0", f"{x['tokens_compared']:,} tokens", *said("{} tokens a step", x["mean_a"], 3)]
    return joined(named("K", x["k"]), "T = 0", heads, f"{x['max_tokens']} tokens a prompt"), numbers


def bench_cold_start(x, metric):
    return "exec to the first 200 of /healthz, artifact in the page cache", said("{} s", metric("total_median_s"), 3)


def bench_soak(x, metric):
    numbers = [f"{x['requests']:,} requests", f"{x['tokens']:,} tokens", f"{x['errors']} errors", f"{x['invariant_violations']} invariant violations"]
    return f"{x['duration_s']:g} s, {x['clients']} clients on {x['max_concurrency']} slots", numbers + said("tok/s {} % off at the end", x["drift_pct"])


def bench_kernels(x, metric):
    # Without the weights it streams a kernel has no bandwidth.
    of = [f for f in x["families"] if f["phase"] == "decode" and f["weight_bytes"]]
    method = joined(prompt_of(x["prompt_blake3_16"]), f"{x['max_tokens']} tokens", f"T = {x['temperature']:g}", named("K", x["k"]), "a sync after every launch")
    return method, [f"{f['family']} {f['gb_per_s']:.1f} GB/s" for f in of]


BENCH = {
    "decode": bench_decode,
    "prefill": bench_prefill,
    "exactness": bench_exactness,
    "cold-start": bench_cold_start,
    "soak": bench_soak,
    "kernels": bench_kernels,
}


def changed_flags(engine):
    """The engine flags a run did not leave at their defaults, as they are typed."""
    for name, default in DEFAULTS.items():
        v = engine.get(name, default)
        same = math.isclose(v, default, abs_tol=1e-6) if isinstance(default, float) else v == default
        if not same:
            flag = "--" + name.replace("_", "-")
            yield flag if v is True else f"{flag} {(','.join(map(str, v)) or 'none') if isinstance(v, list) else v}"
    # The flags about drafts are in a report as they are typed, in pairs. K says who picks it, but not up to where.
    drafts = engine.get("drafts") or []
    for flag, v in zip(drafts[::2], drafts[1::2]):
        if (flag, v) == ("--k-policy", "auto") and engine["mtp_k"] != 2:
            yield f"--mtp-k {engine['mtp_k']}"
        elif flag != "--k-policy" and (flag, v) not in (("--drafter", "mtp"), ("--host-drafter", "off")):
            yield f"{flag} {v}"


def bench_rows(report):
    suites = report["suites"] if report["suite"] == "all" else {report["suite"]: report}
    target, metrics = report.get("target") or {}, report.get("metrics") or {}
    around = [] if target.get("judged", True) else [target["backend"]]
    if target.get("url"):
        around = around or ["over HTTP"]  # the name of a backend behind a URL says it already
    elif target:
        around += [] if report.get("residency") in ("device", "host") else [f"residency {report['residency']}"]
        around += changed_flags(report["config"]["engine"])
    verdicts = {}
    for g in report.get("gates", []):
        verdicts.setdefault(g["suite"], []).append(f"{g['id']} {g['verdict'].replace('_', ' ')}")
    for name, x in suites.items():
        suite = next((s for s in BENCH if name == s or name.startswith(s + "-")), None)
        if suite is None:
            raise Refused(f"no row is made of the suite `{name}`")
        method, numbers = BENCH[suite](x, lambda key, name=name: metrics.get(f"{name}.{key}"))
        yield joined(f"bench {suite}", method, *around), ", ".join(numbers + verdicts.get(name, []) if numbers else [])


# ---- the ledger ----


def rows_of(report, source, note=None):
    """The rows a report gives, or Refused."""
    if report.get("tool") == "prod-bench":
        target = report.get("target") or {}
        make, sha, url = PROD_BENCH.get(report.get("kind")), (target.get("build_info") or {}).get("git_sha"), target.get("url")
        if make is None:
            raise Refused(f"a `{report.get('kind')}` holds no measurement of its own")
        if target.get("server") not in (None, "sparkplug"):
            raise Refused(f"its server is {target['server']}: the ledger is of this repository's commits")
        if sha == "unknown":
            raise Refused("its server does not know the commit it was built from (`sparkplug_build_info`)")
    elif report.get("suite") in (*BENCH, "all"):
        target = report.get("target") or {}
        make, url = bench_rows, target.get("url")
        sha = target.get("git_sha") if url else (report.get("sparkplug") or {}).get("git_sha")
    else:
        raise Refused("it is not a result of `prod-bench` or of a suite of `sparkplug bench` that measures")
    commit, load = commit_of(sha), load_of(report, url)
    day = datetime.datetime.fromtimestamp(report["started_unix"], datetime.timezone.utc).date().isoformat()
    rows = [(day, commit, load, joined(method, note), numbers, source) for method, numbers in make(report)]
    # As `check` holds a row: words alone, such as "decode failed", are no numbers.
    if not rows or any(not re.search(r"\d", numbers) for *_, numbers, _ in rows):
        raise Refused("it has no numbers")
    return rows


def line(row):
    """A row as one line of the table, whatever a note or the name of a file holds: a line break would end the table there."""
    return "| " + " | ".join(" ".join(cell.split()).replace("|", "\\|") for cell in row) + " |"


def read(path):
    """The text of a ledger."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, ValueError) as why:
        raise SystemExit(f"ledger: {path}: {why}") from None


def table(text):
    """The lines of a ledger, and where its rows begin and end."""
    lines = text.split("\n")
    if line(COLUMNS) not in lines:
        raise SystemExit(f"ledger: no table `{line(COLUMNS)}` in it")
    begin = end = lines.index(line(COLUMNS)) + 2
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    return lines, begin, end


def add(path, rows):
    """Writes the rows below the last one."""
    lines, begin, end = table(read(path))
    new = [line(r) for r in rows]
    for one in new:
        if one in lines[begin:end] or new.count(one) > 1:
            raise Refused(f"it is in the ledger already: {one}")
    lines[end:end] = new
    # All of it or nothing. Written in place, a disk that fills or a quota leaves the ledger cut off where the write ended.
    target = path.resolve()
    beside = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        beside.write_text("\n".join(lines), encoding="utf-8")
        os.chmod(beside, target.stat().st_mode & 0o7777)
        os.replace(beside, target)
    except OSError as why:
        raise SystemExit(f"ledger: {path}: {why}") from None
    finally:
        with contextlib.suppress(OSError):
            beside.unlink()


def here(text):
    """{earlier name: name in this repository's history} of the commits that have two, from the ledger's own table."""
    return dict(re.findall(r"^\| ([0-9a-f]{7,40}) \| ([0-9a-f]{7,40}) \|$", text, re.M))


def is_day(text):
    """Whether it is a date as the script writes it. Python reads `20261222` and `2026-W52-2` too."""
    try:
        return datetime.date.fromisoformat(text).isoformat() == text
    except ValueError:
        return False


def faults(text, known=commit_of):
    """What is wrong with the rows of a ledger, one line each."""
    lines, begin, end = table(text)
    names = here(text)
    seen = set()
    for at in range(begin, end):
        _, *cells, rest = [c.strip() for c in re.split(r"(?<!\\)\|", lines[at])]
        where = f"line {at + 1}"
        if rest:
            yield f"{where}: it does not end in a bar"
            continue
        if len(cells) != len(COLUMNS):
            yield f"{where}: {len(cells)} cells instead of {len(COLUMNS)}"
            continue
        day, commit, load, method, numbers, source = cells
        if not is_day(day):
            yield f"{where}: `{day}` is not a date"
        try:
            known(names.get(commit, commit))
        except Refused as why:
            yield f"{where}: {why}"
        if not re.fullmatch(r"\d+(\.\d+)?( ?[→–] ?\d+(\.\d+)?)?", load):
            yield f"{where}: `{load}` is not a load"
        if not method or not source or not re.search(r"\d", numbers):
            yield f"{where}: a row needs a method, numbers and a source"
        if lines[at] in seen:
            yield f"{where}: it is there twice"
        seen.add(lines[at])
    # Whatever stands between two rows ends the table, and the rows below it are held to nothing.
    for at, one in enumerate(lines, 1):
        if not begin < at <= end and re.match(r"\|\s*\d{4}-\d{2}-\d{2}\s*\|", one):
            yield f"line {at}: a row outside of the table"


def finite(text):
    """A number of a report, or None for `NaN`, `Infinity` and what a float reads as one (`1e999`): that was not measured,
    and null is how a report says so. Read as they are, they went into a row as `nan` and `inf`."""
    v = float(text)
    return v if math.isfinite(v) else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("add", "show", "check"))
    ap.add_argument("reports", nargs="*", type=Path, metavar="REPORT.json")
    ap.add_argument("--note", help="what the report does not say about the run, such as a flag of its server")
    ap.add_argument("--ledger", type=Path, default=LEDGER, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if (a.what == "check") == bool(a.reports):
        ap.error("`check` takes no report" if a.reports else f"`{a.what}` needs a report")
    if a.what == "check":
        # A shallow clone has the ledger and not the commits it names. That each row names one it can see. CI's job
        # `tools` fetches the whole history (.github/workflows/ci.yml).
        shallow = git("rev-parse", "--is-shallow-repository")
        blind = {"false": None, "true": "a shallow clone"}.get(shallow, "git does not know this repository")
        found = list(faults(read(a.ledger), known=commit_name if blind else commit_of))
        print("\n".join(found) if found else f"ledger: every row has its commit and its load{f' (the commits were not looked up: {blind})' if blind else ''}")
        return 1 if found else 0
    rows, refused = [], 0
    for path in a.reports:
        try:
            report = json.loads(path.read_text(encoding="utf-8"), parse_constant=finite, parse_float=finite)
            rows += rows_of(report, f"`{path.name}`", a.note)
        except RecursionError:
            print(f"ledger: {path}: it is nested deeper than a report is", file=sys.stderr)
            refused += 1
        except (OSError, ValueError, Refused) as why:
            print(f"ledger: {path}: {why}", file=sys.stderr)
            refused += 1
        except (KeyError, TypeError, AttributeError, IndexError, ArithmeticError) as why:
            print(f"ledger: {path}: it is not laid out as this script knows a report ({type(why).__name__}: {why})", file=sys.stderr)
            refused += 1
    if not refused:
        try:
            if a.what == "add":
                add(a.ledger, rows)
        except Refused as why:
            print(f"ledger: {why}", file=sys.stderr)
            refused += 1
    if refused:
        if a.what == "add":
            print("ledger: nothing was written", file=sys.stderr)
        return 1
    print("\n".join(line(r) for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
