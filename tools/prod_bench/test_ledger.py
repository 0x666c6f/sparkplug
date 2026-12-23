#!/usr/bin/env python3
"""Tests of ledger.py: the row each kind of report gives, what is refused, and what `check` finds in a ledger."""
import contextlib
import io
import json
import os
import re
import resource
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ledger  # noqa: E402

HEAD = ledger.git("rev-parse", "HEAD")
SHORT = ledger.commit_of(HEAD)
AT = 1797925907  # 2026-12-22, 07:51 UTC
EMPTY = "# Ledger\n\n" + ledger.line(ledger.COLUMNS) + "\n|---|---|---|---|---|---|\n"
LOAD = {"before": [4.1, 9.0, 9.0], "after": [5.93, 9.0, 9.0]}


def run(*args):
    """(exit status, standard output, standard error)"""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            status = ledger.main([str(a) for a in args])
        except SystemExit as e:  # argparse
            status = e.code
    return status, out.getvalue(), err.getvalue()


def prod(kind, config, results, **target):
    """A report of `prod-bench`, whose own commit is not the server's."""
    of = {"server": "sparkplug", "url": "http://127.0.0.1:8011", "mtp_k": 2, "build_info": {"git_sha": HEAD[:12]}, "x_sparkplug": {"max_concurrency": 8}}
    return {"tool": "prod-bench", "kind": kind, "git_sha": "0123456789ab", "started_unix": AT, "host_load": LOAD, "target": {**of, **target}, "config": config, "results": results}


def setting(c, itl, t=0.0, k=None, ok=True):
    summary = {"tok_s_incl_ttft": {"mean": 100.0 * c}, "decode_tok_s": {"mean": 101.26 * c}, "itl_ms": {"p50": itl}, "ttft_ms": {"p50": 37.6}, "drafts_per_step": 2.0 / c}
    return {"concurrency": c, "temperature": t, "k": k, "summary": {**summary, "conformance": {"ok": ok}}}


def decode(*settings, prompts="suite", **target):
    return prod("decode", {"prompts": prompts, "prompt_blake3_16": "06ea69f672cd1121", "max_tokens": 256, "warm_passes": 5}, {"settings": settings or [setting(1, 19.26)]}, **target)


ENGINE = {**ledger.DEFAULTS, "mtp_k": 2, "router_cum_mass": 0.8999999761581421}  # as the CLI writes an f32


def bench(suite, section, metrics=(), gates=(), engine=ENGINE, **more):
    """A report of `sparkplug bench` with one suite."""
    target = {"kind": "local", "backend": "cuda (GB10)", "judged": True, "url": None, "git_sha": None}
    of = {"suite": suite, "started_unix": AT, "host_load": LOAD, "sparkplug": {"git_sha": HEAD[:12]}, "target": target, "residency": "device", "config": {"engine": engine}}
    return {**of, "metrics": {f"{suite}.{k}": v for k, v in dict(metrics).items()}, "gates": list(gates), **section, **more}


PASS = {"kind": "warm", "itl_us": {"p50": 18150}, "event_gap_us": {"p50": 18150}, "mean_a": 2.12}
WARM = {"warm.tok_s_incl_ttft": 116.6, "warm.decode_tok_s": 117.0, "warm.ttft_ms": 16.44}
DECODE = {"prompt_blake3_16": "c1ee811437de8471", "max_tokens": 256, "temperature": 0.0, "k": 2, "warm_passes": 2, "passes": [{"kind": "cold", "itl_us": {"p50": 99999}, "mean_a": 1.0}, PASS, PASS]}


def row(report, note=None):
    """The one row of a report: its method and its numbers."""
    (day, commit, load, method, numbers, source), = ledger.rows_of(report, "`run.json`", note)
    assert (day, commit, load, source) == ("2026-12-22", SHORT, "4.1 → 5.9", "`run.json`"), (day, commit, load, source)
    return method, numbers


class OfProdBench(unittest.TestCase):
    def test_decode(self):
        method, numbers = row(decode(setting(4, 29.25), setting(1, 19.18)))
        self.assertEqual(method, "prod-bench decode, suite prompts, 256 tokens, T = 0, K up to 2, 5 warm passes")
        self.assertEqual(numbers, "c1: 100.0 tok/s incl. TTFT, 101.3 decode, ITL p50 19.18 ms, TTFT p50 37.6 ms, 2.00 drafts a step; "
                                  "c4: 400.0 tok/s incl. TTFT, 405.0 decode, ITL p50 29.25 ms, TTFT p50 37.6 ms, 0.50 drafts a step")

    def test_a_row_for_each_temperature_and_each_k_asked_for(self):
        rows = ledger.rows_of(decode(setting(1, 19.26), setting(1, 19.39, t=0.6), setting(1, 14.3, k=0), prompts="same"), "x")
        self.assertEqual([re.search(r"T = .*?, K[^,]*", r[3])[0] for r in rows], ["T = 0, K up to 2", "T = 0.6, K up to 2", "T = 0, K = 0"])
        self.assertIn("prod-bench's bench prompt", rows[0][3])
        self.assertNotIn("drafts", rows[2][4])

    def test_a_server_whose_engine_picks_k(self):
        auto = decode(setting(1, 19.26), setting(1, 14.3, k=0), mtp_k="auto")
        self.assertEqual([re.search(r"T = 0, (.*?), 5 warm", r[3])[1] for r in ledger.rows_of(auto, "x")], ["K = auto", "K = 0"])
        self.assertIn("T = 0, 5 warm passes", row(decode(mtp_k=None))[0])  # a server that does not name its K

    def test_a_run_that_was_not_conformant_says_so(self):
        self.assertIn("c4: 400.0 tok/s incl. TTFT", row(decode(setting(4, 29.25, ok=False)))[1])
        self.assertIn("**not conformant**", row(decode(setting(4, 29.25, ok=False)))[1])

    def test_each_kind_of_text_is_named(self):
        """The five of them run at c1: without its name none of five numbers says whose it is."""
        def kind(name, itl, k):
            return {**setting(1, itl, k=k), "key": f"c1_t0_{name}_k{k}"}

        rows = ledger.rows_of(decode(kind("edit", 14.1, 2), kind("prose", 19.2, 2), kind("edit", 17.3, "auto"), prompts="kinds"), "x")
        self.assertEqual([re.findall(r"(c1[^:]*): .*?ITL p50 ([0-9.]+)", r[4]) for r in rows], [[("c1 edit", "14.10"), ("c1 prose", "19.20")], [("c1 edit", "17.30")]])
        self.assertTrue(rows[0][3].startswith("prod-bench decode, kinds prompts, 256 tokens, T = 0, K = 2"), rows[0][3])
        # The keys of the other sweeps say nothing that the method does not.
        self.assertTrue(row(decode({**setting(4, 29.25), "key": "c4_t0_suite"}))[1].startswith("c4: 400.0"))

    def test_what_was_not_measured_is_left_out(self):
        """Answers that came in one piece have no gap between their tokens, and no decode rate."""
        whole = setting(4, None)
        whole["summary"].update(itl_ms=None, ttft_ms=None, decode_tok_s={"mean": None, "values": []})
        self.assertEqual(row(decode(whole))[1], "c4: 400.0 tok/s incl. TTFT, 0.50 drafts a step")

    def test_load(self):
        def rate(r, ttft, refused=0):
            return {"rate": r, "served_per_s": r * 0.97, "ttft_ms": {"p50": ttft, "p95": ttft * 3, "p99": ttft * 4}, "itl_ms": {"p50": 26.13, "p95": 40, "p99": 55.5}, "sent": 100, "refused": refused, "failed": 0}

        config = {"limits": {"ttft_ms": 1500.0, "itl_ms": 60.0, "at": 95.0}, "rates": [0.5, 2.0], "prompt_tokens": "256:4,1024:3", "shared": 0.5, "prefixes": 4, "prefix_tokens": 2048,
                  "max_tokens": "128:1", "temperature": 0.0, "requests": 100, "seed": 42}
        results = {"highest": {"kept": 1.31, "broken": 1.4}, "rates": [rate(0.5, 200), rate(1.31, 400), rate(1.4, 600), rate(2.0, 900, refused=7)]}
        method, numbers = row(prod("load", config, results))
        self.assertEqual(method, "prod-bench load, prompts 256:4,1024:3 tokens, 50 % behind 4 shared texts of 2048 tokens, answers 128:1, T = 0, K up to 2, 8 slots, 100 requests a rate, seed 42")
        self.assertEqual(numbers.split("; "), [
            "highest rate within TTFT p95 1500 ms and p95 between tokens 60 ms: 1.31 requests/s",
            "at 0.5/s: 0.48 served, TTFT p50/p95/p99 200/600/800 ms, between tokens p50/p95/p99 26.1/40.0/55.5 ms, 0 of 100 refused",
            "at 1.31/s: 1.27 served, TTFT p50/p95/p99 400/1,200/1,600 ms, between tokens p50/p95/p99 26.1/40.0/55.5 ms, 0 of 100 refused",  # the highest it kept; the search's other rates stay out
            "at 2/s: 1.94 served, TTFT p50/p95/p99 900/2,700/3,600 ms, between tokens p50/p95/p99 26.1/40.0/55.5 ms, 7 of 100 refused"])
        results["highest"]["kept"] = None
        self.assertIn("60 ms: none; at 0.5/s", row(prod("load", {**config, "shared": 0.0}, results))[1])
        self.assertIn("nothing shared", row(prod("load", {**config, "shared": 0.0}, results))[0])
        # A server that died in the search: what was measured until then is a row, and the row says so.
        results["cut_short"] = {"rate": 2.8, "error": "cannot connect: h:8011: Connection refused"}
        results["rates"][-1]["failed"] = 60
        self.assertEqual(row(prod("load", config, results))[1].split(" ms, ")[-1], "7 of 100 refused, 60 failed; cut short at 2.8/s, where every request failed")

    def test_a_request_that_failed_is_not_a_wrong_answer(self):
        cases = [{"passed": True, "ttft_s": 7.5, "error": None}, {"passed": False, "error": "HTTP 500"}]
        self.assertEqual(row(prod("needle", {}, {"cases": cases}))[1], "1 of 2 found, 1 failed")
        long = [{"cases": cases, "decode": None}, {"cases": cases[:1], "decode": {"error": "HTTP 500"}}]
        self.assertEqual([row(prod("long", {"window": 131072}, r))[1] for r in long],
                         ["1 of 2 found, 1 failed, first prompt read in 7.50 s", "1 of 1 found, first prompt read in 7.50 s, decode failed"])
        config, summary = {"temperature": 0.0, "concurrency": 1, "max_tokens": 1024}, {"correct": 288, "n": 300, "errors": 12}
        self.assertEqual(row(prod("gsm8k", config, {"summary": summary}))[1], "288 of 300 correct, 12 failed")
        self.assertEqual(row(prod("gsm8k", config, {"summary": {**summary, "errors": 0}}))[1], "288 of 300 correct")

    def test_quality(self):
        cases = [{"passed": True, "prompt_tokens": 31729, "ttft_s": 7.5}, {"passed": False, "prompt_tokens": 31730, "ttft_s": 7.6}]
        self.assertEqual(row(prod("needle", {}, {"cases": cases})), ("prod-bench needle, prompts of up to 31,730 tokens", "1 of 2 found"))
        long = {"cases": cases, "decode": {"summary": {"decode_tok_s": {"mean": 88.04}}}}
        self.assertEqual(row(prod("long", {"window": 131072}, long)), ("prod-bench long, window 131,072 tokens, K up to 2", "1 of 2 found, first prompt read in 7.50 s, decode 88.0 tok/s"))
        summary = {"correct": 290, "n": 300, "agg_tok_s": 105.28}
        paired = {"exact_two_sided_p": 1.0, "control_correct": 289, "control_label": "vLLM"}
        config = {"temperature": 0.0, "concurrency": 1, "max_tokens": 1024}
        self.assertEqual(row(prod("gsm8k", config, {"summary": summary, "paired": paired})),
                         ("prod-bench gsm8k, T = 0, K up to 2, c1, max_tokens 1024", "290 of 300 correct, 105.3 tok/s, McNemar p = 1.0000 against 289 (vLLM)"))
        self.assertEqual(row(prod("gsm8k", config, {"summary": summary}))[1], "290 of 300 correct, 105.3 tok/s")
        self.assertEqual(row(prod("real-bench", {"concurrency": 2, "temperature": 0.6}, {"summary": {"passed": 25, "n": 30, "errors": 1}})), ("prod-bench real-bench, c2, T = 0.6", "25 of 30 passed, 1 errors"))


class OfBench(unittest.TestCase):
    def test_decode(self):
        gates = [{"suite": "decode", "id": "G-D1", "verdict": "pass"}, {"suite": "decode", "id": "G-D0", "verdict": "not_judged"}, {"suite": "prefill", "id": "G-P1", "verdict": "fail"}]
        self.assertEqual(row(bench("decode", DECODE, WARM, gates)),
                         ("bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 2 warm passes", "116.6 tok/s incl. TTFT, 117.0 decode, ITL p50 18.15 ms, TTFT 16.4 ms, 2.12 tokens a step, G-D1 pass, G-D0 not judged"))
        # Through HTTP a pass has the gaps between events, and no tokens a step.
        far = {**DECODE, "passes": [{"kind": "warm", "event_gap_us": {"p50": 19180}}]}
        self.assertIn("ITL p50 19.18 ms, TTFT 16.4 ms", row(bench("decode", far, WARM))[1])
        self.assertNotIn("a step", row(bench("decode", far, WARM))[1])

    def test_the_gaps_are_of_one_kind(self):
        """A report with the gaps between tokens of one pass only: the median took in a gap between events of another."""
        first, second = {"kind": "warm", "itl_us": {"p50": 10000}, "event_gap_us": {"p50": 30000}}, {"kind": "warm", "event_gap_us": {"p50": 30000}}
        self.assertIn("ITL p50 10.00 ms", row(bench("decode", {**DECODE, "passes": [first, second]}, WARM))[1])
        self.assertIn("ITL p50 30.00 ms", row(bench("decode", {**DECODE, "passes": [{**first, "itl_us": None}, second]}, WARM))[1])

    def test_a_run_that_does_not_know_its_k_names_none(self):
        section = {**DECODE, "k": None}
        self.assertIn("T = 0, 2 warm passes", row(bench("decode", section, WARM))[0])
        self.assertIn("T = 0, a sync after every launch", row(bench("kernels", section, families=[{"phase": "decode", "family": "K03", "weight_bytes": 9, "gb_per_s": 179.1}]))[0])
        exact = {"k": None, "max_tokens": 256, "prompts": [{}] * 32, "differing_prompts": 0, "tokens_compared": 8192, "mean_a": None}
        self.assertEqual(row(bench("exactness", exact)), ("bench exactness, T = 0, 256 tokens a prompt", "32 of 32 prompts identical to K = 0, 8,192 tokens"))

    def test_the_flags_a_run_changed_are_in_its_method(self):
        self.assertNotIn("--", row(bench("decode", DECODE, WARM))[0])
        changed = {**ENGINE, "no_dual_stream": True, "mtp_full_batch": 8, "router_cum_mass": 0.95, "router_unpruned_blocks": [], "precapture": "none"}
        method = row(bench("decode", DECODE, WARM, engine=changed))[0]
        self.assertTrue(method.endswith("--router-cum-mass 0.95, --router-unpruned-blocks none, --no-dual-stream, --mtp-full-batch 8, --precapture none"), method)
        # A report has null for the FP8 switch when it is off, and its classes as they were typed.
        lossy = row(bench("decode", DECODE, WARM, engine={**ENGINE, "prefill_fp8": "gdp.wqkv_gate,mlp.w2"}))[0]
        self.assertTrue(lossy.endswith("--prefill-fp8 gdp.wqkv_gate,mlp.w2"), lossy)

    def test_who_drafts_is_in_its_method(self):
        def method(k, mtp_k, *drafts):
            return row(bench("decode", {**DECODE, "k": k}, WARM, engine={**ENGINE, "mtp_k": mtp_k, "drafts": drafts}))[0]

        self.assertTrue(method(2, 2, "--host-drafter", "off").endswith("K = 2, 2 warm passes"))
        self.assertTrue(method(3, 3, "--host-drafter", "off", "--k-policy", "fixed").endswith("K = 3, 2 warm passes"))
        self.assertTrue(method("auto", 2, "--host-drafter", "off", "--k-policy", "auto").endswith("K = auto, 2 warm passes"))
        self.assertTrue(method("auto", 4, "--host-drafter", "off", "--k-policy", "auto").endswith("K = auto, 2 warm passes, --mtp-k 4"))
        self.assertTrue(method(2, 2, "--host-drafter", "hybrid", "--host-drafts", "5").endswith("K = 2, 2 warm passes, --host-drafter hybrid, --host-drafts 5"))
        # The flag is called `--drafter` since, and its default is `mtp`.
        self.assertTrue(method("auto", 2, "--drafter", "mtp", "--k-policy", "auto").endswith("K = auto, 2 warm passes"))
        self.assertTrue(method(2, 2, "--drafter", "hybrid", "--host-drafts", "5").endswith("K = 2, 2 warm passes, --drafter hybrid, --host-drafts 5"))

    def test_the_flags_are_those_of_the_command_line(self):
        source = (ledger.ROOT / "crates/sparkplug-cli/src/bench/mod.rs").read_text(encoding="utf-8")
        flags = re.findall(r'\("--([a-z0-9-]+)", !?(?:K::of\()?e\b', source[source.index("fn off_default"):])
        self.assertGreater(len(flags), 10)
        self.assertEqual({f.replace("-", "_") for f in flags} - {"mtp_k"}, set(ledger.DEFAULTS), "a flag of the engine is new or gone: follow it in DEFAULTS")

    def test_where_it_ran(self):
        here = bench("decode", DECODE, WARM)
        self.assertIn(", residency registered", row({**here, "residency": "registered"})[0])
        cpu = {**here, "target": {**here["target"], "backend": "reference (CPU FP32)", "judged": False}, "residency": "host"}
        self.assertTrue(row(cpu)[0].endswith("2 warm passes, reference (CPU FP32)"), row(cpu)[0])
        served = {**here, "sparkplug": {"git_sha": "0" * 12}, "target": {**here["target"], "url": "http://localhost:8011", "git_sha": HEAD}}
        self.assertTrue(row(served)[0].endswith("2 warm passes, over HTTP"))  # and the commit is the server's
        served["target"].update(backend="reference (CPU FP32), over HTTP", judged=False)
        self.assertTrue(row(served)[0].endswith("2 warm passes, reference (CPU FP32), over HTTP"), row(served)[0])

    def test_prefill(self):
        probes = [{"runs": [{"ttft_s": s, "prompt_tokens": n} for s in took]} for n, took in ((5960, (1.662, 1.642, 1.646, 1.644)), (8139, (2.324, 2.263, 2.27)))]
        self.assertEqual(row(bench("prefill", {"probes": probes, "runs_per_probe": 4})), ("bench prefill, median of 4", "5,960 tokens in 1.645 s (1.642–1.662), 8,139 tokens in 2.270 s (2.263–2.324)"))

    def test_exactness_names_the_heads(self):
        section = {"k": 2, "max_tokens": 256, "prompts": [{}] * 32, "differing_prompts": 1, "tokens_compared": 8192, "mean_a": 1.9271, "screens": {"lm_head": False, "draft_head": True}}
        self.assertEqual(row(bench("exactness", section)), ("bench exactness, K = 2, T = 0, LM head in full, draft head screened, 256 tokens a prompt", "31 of 32 prompts identical to K = 0, 8,192 tokens, 1.927 tokens a step"))
        del section["screens"]  # a report from before they were named
        self.assertEqual(row(bench("exactness", section))[0], "bench exactness, K = 2, T = 0, 256 tokens a prompt")

    def test_the_other_suites(self):
        self.assertEqual(row(bench("cold-start", {}, {"total_median_s": 2.8764})), ("bench cold-start, exec to the first 200 of /healthz, artifact in the page cache", "2.876 s"))
        soak = {"requests": 5400, "tokens": 64200, "errors": 0, "invariant_violations": 0, "drift_pct": 1.23, "duration_s": 600, "clients": 16, "max_concurrency": 8}
        self.assertEqual(row(bench("soak", soak)), ("bench soak, 600 s, 16 clients on 8 slots", "5,400 requests, 64,200 tokens, 0 errors, 0 invariant violations, tok/s 1.2 % off at the end"))
        family = [{"phase": "decode", "family": "K03", "weight_bytes": 9, "gb_per_s": 179.1}, {"phase": "decode", "family": "K14", "weight_bytes": 0, "gb_per_s": None}, {"phase": "prefill", "family": "K04", "weight_bytes": 9, "gb_per_s": 99.0}]
        self.assertEqual(row(bench("kernels", {**DECODE, "k": 0, "prompt_blake3_16": "feed"}, families=family)), ("bench kernels, prompt feed, 256 tokens, T = 0, K = 0, a sync after every launch", "K03 179.1 GB/s"))

    def test_all_suites_give_a_row_each(self):
        report = bench("all", {}, suites={"decode": DECODE, "decode-t0.6": {**DECODE, "temperature": 0.6000000238418579}})
        report["metrics"] = {f"{s}.{k}": v for s in report["suites"] for k, v in WARM.items()}
        report["gates"] = [{"suite": "decode-t0.6", "id": "G-D2", "verdict": "pass"}]
        rows = ledger.rows_of(report, "x")
        self.assertEqual([re.search("T = [^,]*", r[3])[0] for r in rows], ["T = 0", "T = 0.6"])
        self.assertEqual(["G-D2 pass" in r[4] for r in rows], [False, True])


class Files(unittest.TestCase):
    """Tests that write reports and a ledger of their own."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.ledger = self.folder / "LEDGER.md"
        self.ledger.write_text(EMPTY, encoding="utf-8")

    def report(self, report, name="run.json"):
        path = self.folder / name
        path.write_text(report if isinstance(report, str) else json.dumps(report), encoding="utf-8")
        return path

    def refused(self, report, why):
        """A report that `add` and `show` refuse, and that leaves the ledger as it was."""
        path = self.report(report)
        for what in ("show", "add"):
            status, out, err = run(what, path, "--ledger", self.ledger)
            self.assertEqual((status, out), (1, ""))
            self.assertIn(why, err)
        self.assertIn("nothing was written", err)
        self.assertEqual(self.ledger.read_text(encoding="utf-8"), EMPTY)


class Refused(Files):
    def test_without_a_commit(self):
        for build in ({}, {"git_sha": None}, {"git_sha": ""}):
            self.refused(decode(build_info=build), "it names no commit")
        self.refused(decode(build_info=None), "it names no commit")
        self.refused({**bench("decode", DECODE, WARM), "sparkplug": {}}, "it names no commit")
        self.refused({**bench("decode", DECODE, WARM), "sparkplug": {"git_sha": "unknown"}}, "it names no commit")
        self.refused(decode(build_info={"git_sha": "unknown"}), "its server does not know the commit it was built from")

    def test_a_commit_that_cannot_be_built_again(self):
        self.refused(decode(build_info={"git_sha": "mock"}), "`mock` is not a commit")
        self.refused(decode(build_info={"git_sha": "0123456789ab"}), "this repository has no commit 0123456789ab")
        self.refused(decode(build_info={"git_sha": ledger.git("rev-parse", "HEAD^{tree}")}), "this repository has no commit")

    def test_the_commit_of_prod_bench_is_not_the_servers(self):
        self.refused({**decode(build_info={}), "git_sha": HEAD}, "it names no commit")

    def test_without_the_load(self):
        for of in (None, {}, {"before": [4.1, 9, 9]}, {"before": [4.1, 9, 9], "after": None}, {"before": [], "after": []}):
            self.refused({**decode(), "host_load": of}, "how busy the machine was")
        # What `check` would not take for a load is not written in the first place.
        for no_load in (float("nan"), float("inf"), -1.0, True, "4.1"):
            self.refused({**decode(), "host_load": {"before": [4.1, 9, 9], "after": [no_load, 9, 9]}}, "how busy the machine was")
        report = bench("decode", DECODE, WARM)
        del report["host_load"]
        self.refused(report, "how busy the machine was")

    def test_a_server_on_another_machine(self):
        self.refused(decode(url="http://192.0.2.7:8011/v1"), "ran on another machine (192.0.2.7)")
        for host in ("127.0.0.1", "localhost", "[::1]", "0.0.0.0", socket.gethostname().lower()):
            self.assertTrue(ledger.is_here(f"http://{host}:8011/v1"), host)
        self.assertTrue(ledger.is_here("http://127.1:8011"), "as short as the system takes it")
        for host in ("127.example.org", "127.0.0.1.example.org", "localhost.example.org"):
            self.assertFalse(ledger.is_here(f"http://{host}:8011/v1"), host)
        # A URL is read in small letters, whatever the machine calls itself.
        with mock.patch.object(ledger.socket, "gethostname", return_value="Bench-1"):
            self.assertTrue(ledger.is_here("http://Bench-1:8011"))
            self.assertFalse(ledger.is_here("http://bench-2:8011"))

    def test_another_server(self):
        self.refused(decode(server="vllm"), "its server is vllm")

    def test_what_is_not_a_measurement(self):
        for kind in ("diff", "comparison"):
            self.refused(prod(kind, {}, {}), f"a `{kind}` holds no measurement of its own")
        for report in ({}, {"suite": "parity"}, {"tool": "another"}):
            self.refused(report, "it is not a result of")
        self.refused(decode(setting(1, None)) | {"results": {"settings": []}}, "it has no numbers")
        empty = setting(1, None)
        empty["summary"].update(tok_s_incl_ttft={"mean": None}, decode_tok_s={"mean": None}, ttft_ms={}, drafts_per_step=None)
        self.refused(decode(empty), "it has no numbers")

    def test_a_run_without_a_question(self):
        """0 of 0 are numbers to look at, and say nothing."""
        none = {"correct": 0, "n": 0, "errors": 0, "agg_tok_s": 0.0}
        self.refused(prod("gsm8k", {"temperature": 0.0, "concurrency": 1, "max_tokens": 1024}, {"summary": none}), "it has no numbers")
        self.refused(prod("real-bench", {"concurrency": 1, "temperature": 0.0}, {"summary": {"passed": 0, "n": 0, "errors": 0}}), "it has no numbers")
        self.refused(prod("needle", {}, {"cases": []}), "it has no numbers")
        self.refused(prod("long", {"window": 131072}, {"cases": [], "decode": None}), "it has no numbers")

    def test_a_number_beyond_all_bounds(self):
        for of in ({"started_unix": 1e300}, {"started_unix": 10**400}, {"host_load": {"before": [10**400], "after": [1.0]}}):
            path = self.report({**decode(), **of})
            status, out, err = run("add", path, "--ledger", self.ledger)
            self.assertEqual((status, out), (1, ""), of)
            self.assertIn("nothing was written", err)

    def test_what_is_not_a_report(self):
        self.refused("{", "Expecting property name")
        for text in ("[]", "7", json.dumps(prod("decode", {}, {}))):
            self.refused(text, "it is not laid out as this script knows a report")
        status, _, err = run("add", self.folder / "missing.json", "--ledger", self.ledger)
        self.assertEqual(status, 1)
        self.assertIn("No such file", err)

    def test_numbers_that_are_none(self):
        """NaN, infinity and 9 right answers of 5 went into a row, with status 0."""
        config = {"temperature": 0.0, "concurrency": 1, "max_tokens": 1024}
        gsm = lambda summary, **more: json.dumps(prod("gsm8k", config, {"summary": summary, **more}))
        good = {"correct": 4, "n": 5, "errors": 0, "agg_tok_s": 100.0}
        paired = lambda p: {"exact_two_sided_p": p, "control_correct": 3, "control_label": "x"}
        self.refused(gsm({**good, "correct": float("nan")}), "`None` of `5` is not a count of what it asked")
        self.refused(gsm(good, paired=paired(float("inf"))), "`None` is not a probability")
        self.refused(gsm(good, paired=paired(1)).replace('"exact_two_sided_p": 1,', '"exact_two_sided_p": -1e999,'), "`None` is not a probability")
        # A rate that is none was not measured, and is left out as a null is.
        for rate in ("1e999", "NaN", "-Infinity"):
            self.assertEqual(run("show", self.report(gsm(good).replace("100.0", rate)))[:2], (0, f"| 2026-12-22 | {SHORT} | 4.1 → 5.9 | prod-bench gsm8k, T = 0, K up to 2, c1, max_tokens 1024 | 4 of 5 correct | `run.json` |\n"), rate)
        self.refused(gsm({**good, "correct": 9}), "`9` of `5` is not a count of what it asked")
        self.refused(gsm({**good, "correct": 4.5}), "`4.5` of `5` is not a count of what it asked")
        self.refused(gsm(good, paired=paired(1.5)), "`1.5` is not a probability")
        real = lambda **summary: prod("real-bench", {"concurrency": 1, "temperature": 0.0}, {"summary": {"passed": 2, "n": 3, "errors": 0, **summary}})
        self.refused(real(passed=4), "`4` of `3` is not a count of what it asked")
        self.refused(real(errors=-1), "`-1` of `3` is not a count of what it asked")
        self.assertEqual(run("show", self.report(gsm(good, paired=paired(0.5))))[:2], (0, f"| 2026-12-22 | {SHORT} | 4.1 → 5.9 | prod-bench gsm8k, T = 0, K up to 2, c1, max_tokens 1024 | 4 of 5 correct, 100.0 tok/s, McNemar p = 0.5000 against 3 (x) | `run.json` |\n"))

    def test_words_are_no_numbers(self):
        """`add` wrote a row of "decode failed" alone, which `check` then held against the ledger."""
        self.refused(prod("long", {"window": 4096}, {"cases": [], "decode": {"error": "HTTP 500"}}), "it has no numbers")

    def test_a_report_nested_without_end(self):
        """One line and status 1, not a traceback."""
        self.refused("[" * 200_000, "it is nested deeper than a report is")

    def test_wrong_calls(self):
        for args in (("add",), ("show",), ("check", self.report(decode())), ("remove", "x"), ()):
            self.assertEqual(run(*args)[0], 2, args)


class Add(Files):
    def test_below_the_last_row_and_above_the_text_that_follows(self):
        self.ledger.write_text(EMPTY + "\n## Afterwards\n\n| not | the | ledger |\n", encoding="utf-8")
        for itl, name in ((19.26, "first.json"), (18.15, "second.json")):
            status, out, err = run("add", self.report(decode(setting(1, itl)), name), "--ledger", self.ledger)
            self.assertEqual((status, err), (0, ""))
        lines = self.ledger.read_text(encoding="utf-8").split("\n")
        self.assertEqual([re.search("ITL p50 [^ ]*", x)[0] for x in lines[4:6]], ["ITL p50 19.26", "ITL p50 18.15"])
        self.assertEqual(lines[5] + "\n", out)
        self.assertEqual(lines[6:], ["", "## Afterwards", "", "| not | the | ledger |", ""])
        self.assertTrue(lines[4].startswith(f"| 2026-12-22 | {SHORT} | 4.1 → 5.9 | prod-bench decode, "))
        self.assertTrue(lines[4].endswith(" | `first.json` |"))
        self.assertEqual(run("check", "--ledger", self.ledger)[0], 0)

    def test_show_writes_nothing(self):
        status, out, _ = run("show", self.report(decode()), "--ledger", self.ledger)
        self.assertEqual((status, out.count("\n")), (0, 1))
        self.assertEqual(self.ledger.read_text(encoding="utf-8"), EMPTY)

    def test_all_or_nothing(self):
        good, bad = self.report(decode(), "good.json"), self.report(decode(server="vllm"), "bad.json")
        status, out, err = run("add", good, bad, "--ledger", self.ledger)
        self.assertEqual((status, out), (1, ""))
        self.assertIn("bad.json: its server is vllm", err)
        self.assertNotIn("good.json", err)
        self.assertEqual(self.ledger.read_text(encoding="utf-8"), EMPTY)

    def test_not_twice(self):
        path = self.report(decode())
        self.assertEqual(run("add", path, path, "--ledger", self.ledger)[0], 1)
        self.assertEqual(self.ledger.read_text(encoding="utf-8"), EMPTY)
        self.assertEqual(run("add", path, "--ledger", self.ledger)[0], 0)
        once = self.ledger.read_text(encoding="utf-8")
        status, _, err = run("add", path, "--ledger", self.ledger)
        self.assertEqual(status, 1)
        self.assertIn("it is in the ledger already", err)
        self.assertEqual(self.ledger.read_text(encoding="utf-8"), once)

    def test_a_note_and_a_bar_in_it(self):
        self.assertEqual(run("add", self.report(decode()), "--note", "--step-batch 4 | alone", "--ledger", self.ledger)[0], 0)
        self.assertIn("5 warm passes, --step-batch 4 \\| alone | c1: ", self.ledger.read_text(encoding="utf-8"))
        self.assertEqual(run("check", "--ledger", self.ledger)[0], 0)

    def test_a_row_is_one_line(self):
        """A line break in it would end the table there: neither the rest of the row nor any row below it would be checked again."""
        for note, name in (("two\nlines", "a.json"), ("three\r\nof\rthem\n", "b\nc.json")):
            self.assertEqual(run("add", self.report(decode(), name), "--note", note, "--ledger", self.ledger)[0], 0)
        lines = self.ledger.read_text(encoding="utf-8").split("\n")
        self.assertEqual([len(lines), lines[-1]], [7, ""], lines)
        self.assertIn(" two lines | c1: ", lines[4])
        self.assertTrue(" three of them | c1: " in lines[5] and lines[5].endswith("| `b c.json` |"), lines[5])
        self.assertEqual(run("check", "--ledger", self.ledger)[0], 0)

    def test_the_day_is_utc(self):
        rows = ledger.rows_of({**decode(), "started_unix": 1797895800}, "x")  # 23:30 UTC, half past midnight in Paris
        self.assertEqual(rows[0][0], "2026-12-21")

    def test_a_write_that_fails_half_way_leaves_the_ledger_whole(self):
        """Written in place, a ledger of 4 KB was 1 KB long after a write that the system cut off."""
        text = EMPTY + "\n" + "what the numbers above are held to\n" * 120
        self.ledger.write_text(text, encoding="utf-8")
        os.chmod(self.ledger, 0o640)
        call = [sys.executable, "-IB", str(Path(ledger.__file__)), "add", str(self.report(decode())), "--ledger", str(self.ledger)]
        cut = subprocess.run(call, capture_output=True, text=True, timeout=60, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (1024, 1024)))
        self.assertEqual((cut.returncode, cut.stdout), (1, ""), cut.stderr)
        self.assertIn("File too large", cut.stderr)
        self.assertEqual((self.ledger.read_text(encoding="utf-8"), sorted(p.name for p in self.folder.iterdir())), (text, ["LEDGER.md", "run.json"]))
        # And with room for it, the row is in it, and the file is whose it was.
        whole = subprocess.run(call, capture_output=True, text=True, timeout=60)
        self.assertEqual(whole.returncode, 0, whole.stderr)
        self.assertEqual(self.ledger.read_text(encoding="utf-8"), text.replace("|---|---|---|---|---|---|\n", "|---|---|---|---|---|---|\n" + whole.stdout, 1))
        self.assertEqual((self.ledger.stat().st_mode & 0o7777, sorted(p.name for p in self.folder.iterdir())), (0o640, ["LEDGER.md", "run.json"]))

    def test_a_file_without_a_ledger(self):
        self.ledger.write_text("# Notes\n", encoding="utf-8")
        self.assertIn("no table", str(run("add", self.report(decode()), "--ledger", self.ledger)[0]))

    def test_a_ledger_that_cannot_be_read_or_written(self):
        """It is said in a line, and ends with 1, as whatever goes wrong with a ledger does."""
        missing, report = self.folder / "no" / "LEDGER.md", self.report(decode())
        for args in (("check",), ("add", report)):
            self.assertIn("No such file", str(run(*args, "--ledger", missing)[0]), args)
        with mock.patch.object(Path, "write_text", side_effect=PermissionError(13, "Permission denied")):
            self.assertIn("Permission denied", str(run("add", report, "--ledger", self.ledger)[0]))


class Check(unittest.TestCase):
    GOOD = ("2026-12-22", SHORT, "4.1 → 5.9", "bench decode", "112.8 tok/s", "M2_NOTES.md §1")

    def faults(self, *rows):
        return list(ledger.faults(EMPTY + "".join(ledger.line(r) + "\n" for r in rows)))

    def planted(self, column, value):
        at = ledger.COLUMNS.index(column)
        return self.faults(self.GOOD[:at] + (value,) + self.GOOD[at + 1:])

    def test_a_good_row(self):
        self.assertEqual(self.faults(self.GOOD), [])
        for load in ("7", "18.4", "12–16", "1.3–4.75", "8.6 → 8.6"):
            self.assertEqual(self.planted("Load", load), [])

    def test_a_row_without_its_load_or_its_commit(self):
        for load in ("", "—", "busy", "~5", "4.1 →"):
            self.assertEqual(self.planted("Load", load), [f"line 5: `{load}` is not a load"])
        for commit, why in (("", "it names no commit"), ("unknown", "it names no commit"), ("the final build", "`the final build` is not a commit"), ("0123456", "this repository has no commit 0123456")):
            self.assertEqual(self.planted("Commit", commit), [f"line 5: {why}"])

    def test_a_commit_with_an_earlier_name(self):
        """The ledger's own table says what this history calls it, and that name is looked up."""
        row = ledger.line(self.GOOD[:1] + ("7654321",) + self.GOOD[2:]) + "\n"
        self.assertEqual(list(ledger.faults(EMPTY + row)), ["line 5: this repository has no commit 7654321"])
        for name, faults in ((SHORT, []), ("0123456", ["line 9: this repository has no commit 0123456"])):
            names = f"| Earlier | Here |\n|---|---|\n| 7654321 | {name} |\n\n"
            self.assertEqual(list(ledger.faults(names + EMPTY + row)), faults)

    def test_the_other_columns(self):
        for day in ("yesterday", "20261222", "2026-W52-2", "2026-12-32"):
            self.assertEqual(self.planted("Date", day), [f"line 5: `{day}` is not a date"])
        for column, value in (("Method", ""), ("Source", ""), ("Numbers", ""), ("Numbers", "faster")):
            self.assertEqual(self.planted(column, value), ["line 5: a row needs a method, numbers and a source"])
        self.assertEqual(self.faults(self.GOOD[:-1]), ["line 5: 5 cells instead of 6"])
        # What stands behind the last bar no reader of the table is shown.
        good = ledger.line(self.GOOD)
        for text in (good + " and this", good + " `x.json`", good.removesuffix(" |")):
            self.assertEqual(list(ledger.faults(EMPTY + text + "\n")), ["line 5: it does not end in a bar"], text)

    def test_a_row_below_the_end_of_the_table(self):
        """A blank line ends a table, and a mark of a merge does. The rows below it are none of it, and were held to nothing."""
        good, bad = ledger.line(self.GOOD) + "\n", ledger.line(self.GOOD[:2] + ("busy",) + self.GOOD[3:]) + "\n"
        for between in ("\n", "=======\n", "\n" + ledger.line(ledger.COLUMNS) + "\n|---|---|---|---|---|---|\n"):
            at = 6 + between.count("\n")
            self.assertEqual(list(ledger.faults(EMPTY + good + between + bad)), [f"line {at}: a row outside of the table"])

    def test_the_same_row_twice(self):
        self.assertEqual(self.faults(self.GOOD, self.GOOD), ["line 6: it is there twice"])

    def test_the_command(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "LEDGER.md"
            path.write_text(EMPTY + ledger.line(self.GOOD[:2] + ("",) + self.GOOD[3:]) + "\n", encoding="utf-8")
            self.assertEqual(run("check", "--ledger", path), (1, "line 5: `` is not a load\n", ""))

    def test_a_clone_without_the_commits(self):
        """It cannot look a commit up. That a row names none it can see, and CI has no other clone."""
        def check(commit, git):
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(ledger, "git", lambda *args: git):
                path = Path(folder) / "LEDGER.md"
                path.write_text(EMPTY + ledger.line(self.GOOD[:1] + (commit,) + self.GOOD[2:]) + "\n", encoding="utf-8")
                return run("check", "--ledger", path)[:2]

        for git, why in (("true", "a shallow clone"), (None, "git does not know this repository")):
            self.assertEqual(check("0123456", git), (0, f"ledger: every row has its commit and its load (the commits were not looked up: {why})\n"))
            for commit, fault in (("", "it names no commit"), ("unknown", "it names no commit"), ("the final build", "`the final build` is not a commit")):
                self.assertEqual(check(commit, git), (1, f"line 5: {fault}\n"))

    def test_without_git(self):
        with mock.patch.object(ledger.subprocess, "run", side_effect=FileNotFoundError(2, "No such file or directory", "git")):
            self.assertIn("ledger: git does not run: ", str(run("check")[0]))


class TheLedger(unittest.TestCase):
    def test_every_row_has_its_commit_and_its_load(self):
        status, out, _ = run("check")
        self.assertEqual(status, 0, out)

    def test_it_is_not_empty(self):
        _, begin, end = ledger.table(ledger.LEDGER.read_text(encoding="utf-8"))
        self.assertGreater(end - begin, 100)


if __name__ == "__main__":
    unittest.main()
