"""Offline harness tests. The only subprocess work is Git and fixture Python."""

from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).absolute().parent))
from contract import Refused, load_contract
from reports import ARCH, DEVICE, GX1_PROMPTS, MEMORY_PROTOCOL, PROMPT, SEEDS, baseline_reports, check_timed_baseline, decode_report, greedy_report, memory_sample
from runner import GIT, GIT_ENV, Verification, accuracy, measurements, test_count

ROOT = Path(__file__).absolute().parents[1]
DEVICE_UUID = "GPU-12345678-9abc-1234-5678-123456789abc"
ARTIFACT = "models/fixture.splug"

CONTRACT = ".agent-contract-fixture.yaml"


def cpu_contract():
    return {
        "schema": 1, "task_id": "fixture-local", "goal": "Exercise the offline contract",
        "in_scope": ["src"], "out_of_scope": ["src/checked"],
        "acceptance": {"build_max_seconds": 5, "min_unit_tests": 3, "cuda": None},
        "max_attempts": {}, "verification_command": ["harness/verify.sh"],
    }


class ContractTests(unittest.TestCase):
    def test_strict_contract(self):
        c = cpu_contract()
        self.assertEqual(load_contract(json.dumps(c).encode()), c)
        for key, value in (("schema", True), ("task_id", "../escape"), ("task_id", "/root"),
                           ("in_scope", ["src/../other"]), ("goal", ""), ("max_attempts", {"build": 4}),
                           ("acceptance", {"build_max_seconds": 5, "min_unit_tests": 0, "cuda": None}),
                           ("verification_command", ["bash", "-c", "true"]), ("unknown", None)):
            with self.subTest(key=key, value=value), self.assertRaises(Refused):
                load_contract(json.dumps({**c, key: value}).encode())
        for data in (b'{"schema":1,"schema":1}', b'{"value":NaN}'):
            with self.assertRaises(Refused):
                load_contract(data)

    def test_metrics_and_test_counts_fail_closed(self):
        unit = b"test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out"
        self.assertEqual(test_count(unit), 3)
        for text in (b"", unit.replace(b"0 ignored", b"1 ignored"), unit + b"\n" + unit):
            with self.assertRaises(Refused):
                test_count(text)
        for text in (b"{}", b'{"decode_tok_s":NaN,"sampled_vram_bytes":100,"samples":2}',
                     b'{"decode_tok_s":1,"sampled_vram_bytes":true,"samples":2}',
                     b'{"decode_tok_s":1,"sampled_vram_bytes":100,"samples":1}'):
            with self.assertRaises(Refused):
                measurements(text)
        with self.assertRaises(Refused):
            accuracy(json.dumps({"greedy_sha256": "a" * 64, "differing_prompts": 1}).encode())

    def native_reports(self):
        head = "b" * 40
        identity = {"backend": DEVICE, "residency": "device", "runtime_profile": "moe", "runtime_profile_requested": "auto"}
        target = {**identity, "kind": "local", "judged": True, "url": None, "model": None, "git_sha": None}
        artifact = {"path": ARTIFACT, "uuid": "f" * 32, "arch": ARCH, "recipe": "mxfp4"}
        header = {**identity, "schema": "sparkplug.bench/1", "sparkplug": {"git_sha": head[:12], "features": "cuda=on", "abi": "2"},
                  "target": target, "artifact": artifact, "k": 2, "prompt_source": "builtin", "mode": "speculative",
                  "max_tokens": 256, "host": {"cpus": 12, "mem_total_bytes": 128 << 30}}
        engine = {
            "backend": "auto", "profile": "auto", "max_context": 131072, "mtp_k": 2, "residency": "auto", "mlock": "auto",
            "expert_ring": False, "serial_start": False, "router_min_k": 6, "router_cum_mass": 0.9, "router_unpruned_blocks": [27],
            "no_router_pruning": False, "no_head_screen": False, "no_draft_screen": False, "no_dual_stream": False,
            "mtp_reuse_selection": False, "step_batch": 1, "mtp_full_batch": 3, "drafts": [], "head_audit": 0, "no_telemetry": False,
            "precapture": "default", "packed_scales": False, "cpu_affinity": "default", "ram_tier": None, "ssd_cache": None,
            "ssd_cache_budget": None, "on_demand_kv": False, "vision": None, "vision_cache_next_use": None,
            "vision_repetition_penalty": None, "no_w2_columns": False, "prefill_fp8": None,
        }
        config = {"prompt": "builtin", "url": None, "model": None, "temperature": 0, "max_tokens": 256, "warm_passes": 5,
                  "seeds": SEEDS, "engine": engine}
        exact = {**deepcopy(header), "suite": "exactness", "verdict": "pass", "full_head": True,
                 "screens": {"lm_head": False, "draft_head": True}, "config": {**deepcopy(config), "suite": "exactness", "gate": True, "k": None},
                 "gates": [{"id": "G-X1", "suite": "exactness", "verdict": "pass", "why": None,
                            "criteria": [{"value": 0.0, "limit": 0.0, "cmp": "<=", "held": True, "why": None}]}],
                 "metrics": {"exactness.differing_prompts": 0.0}, "differing_prompts": 0, "tokens_compared": 8192,
                 "exactness_digests": {"schema": 1, "suite_blake3_16": "200b51c892e94487",
                                       "execution": {**identity, "max_context": 8192, "max_k": 2},
                                       "artifact": {"uuid": artifact["uuid"], "arch": ARCH, "recipe": "mxfp4", "header_crc32c": 23,
                                                    "index_blake3": "9" * 64, "payload_blake3": "a" * 64}},
                 "prompts": [{"prompt": i, "prompt_tokens": 20 + i, "prompt_blake3_16": GX1_PROMPTS[i],
                              "input_ids_blake3": "d" * 64, "greedy_ids_blake3": "e" * 64,
                              "identical": True, "tokens": 256, "first_difference": None} for i in range(32)]}
        # decode_over names an explicit single-K section. report::build flattens
        # its body but keeps the section prefix on the gate and flat metrics.
        why = "the gate is measured on another recipe"
        decode = {**deepcopy(header), "suite": "decode", "temperature": 0, "concurrency": 1, "lossless_k0": False,
                  "verdict": "not_judged", "started_unix": 8, "elapsed_s": 20,
                  "gates": [{"id": "G-D1", "suite": "decode-k2", "verdict": "not_judged", "why": why,
                             "criteria": [{"value": 256 / 3, "limit": 110.0, "cmp": ">=", "held": None, "why": why}]}],
                  "metrics": {"decode-k2.warm.decode_tok_s": 100, "decode-k2.warm.tok_s_incl_ttft": 256 / 3,
                              "decode-k2.warm.ttft_ms": 450, "decode-k2.cold.ttft_ms": 450, "decode-k2.cold.tok_s_incl_ttft": 256 / 3},
                  "warm_passes": 5, "seeds": SEEDS, "prompt_blake3_16": PROMPT, "prompt_tokens": 2,
                  "warm_mean": {"decode_tok_s": 100, "tok_s_incl_ttft": 256 / 3, "ttft_ms": 450}, "timed_input_ids": [15, 16],
                  "config": {**deepcopy(config), "suite": "decode", "gate": False, "k": [2], "record_decode_evidence": True}, "passes": []}
        samples = []
        for i, seed in enumerate([42, *SEEDS]):
            start = (10 + 3 * i) * 1_000_000_000
            decode["passes"].append({
                "kind": "warm" if i else "cold", "pass": i, "seed": seed, "completion_tokens": 256,
                "mode": "speculative", "k": 2, "runtime_profile": "moe", "tokens_counted": True, "finish": "length",
                "decode_tok_s": 100, "tok_s_incl_ttft": 256 / 3, "total_s": 3, "ttft_ms": 450, "prompt_tokens": 2, "cached_tokens": 0,
                "timed_ids": [3] * 256, "decode_window_unix_ns": [start, start + 2_550_000_000],
            })
            if i:
                samples.append({"start_ns": start + 1_000_000_000, "end_ns": start + 1_100_000_000, "bytes": 300 << 20, "device_uuid": DEVICE_UUID})
        return head, exact, decode, samples

    def test_native_reports_require_exact_revision_and_complete_protocol(self):
        head, exact, decode, samples = self.native_reports()
        result = greedy_report(exact, head, ARTIFACT, "a" * 64)
        self.assertEqual(len(result["greedy_sha256"]), 64)
        with self.assertRaises(Refused):
            greedy_report(exact, "c" * 40, ARTIFACT, "a" * 64)
        with self.assertRaises(Refused):
            greedy_report({**exact, "prompts": exact["prompts"][:-1]}, head, ARTIFACT, "a" * 64)
        self.assertEqual(decode_report(decode, head, ARTIFACT, result["identity"], samples, DEVICE_UUID)["memory"]["sampled_vram_bytes"], 300 << 20)
        for key, value in (("backend", "reference"), ("kind", "remote"), ("judged", False), ("runtime_profile", "dense")):
            with self.subTest(key=key), self.assertRaises(Refused):
                greedy_report({**exact, "target": {**exact["target"], key: value}}, head, ARTIFACT, "a" * 64)
        with self.assertRaises(Refused):
            greedy_report({**exact, "sparkplug": {**exact["sparkplug"], "features": "cuda=off"}}, head, ARTIFACT, "a" * 64)
        exact["exactness_digests"]["execution"]["residency"] = "other"
        with self.assertRaisesRegex(Refused, "execution identity"):
            greedy_report(exact, head, ARTIFACT, "a" * 64)

    def test_rejects_each_native_protocol_contradiction(self):
        head, exact, decode, samples = self.native_reports()
        identity = greedy_report(exact, head, ARTIFACT, "a" * 64)["identity"]
        for field, altered in (("finish", "cancelled"), ("tokens_counted", False), ("k", 0), ("mode", "lossy")):
            invalid = deepcopy(decode)
            invalid["passes"][1][field] = altered
            with self.subTest(field=field), self.assertRaises(Refused):
                decode_report(invalid, head, ARTIFACT, identity, samples, DEVICE_UUID)
        for field, altered in (("prompt_blake3_16", "0" * 16),
                               ("artifact", {**decode["artifact"], "uuid": "f0" * 16}),
                               ("config", {**decode["config"], "engine": {"no_head_screen": False, "no_draft_screen": True}})):
            with self.subTest(field=field), self.assertRaises(Refused):
                decode_report({**decode, field: altered}, head, ARTIFACT, identity, samples, DEVICE_UUID)
        exact["screens"]["draft_head"] = False
        with self.assertRaisesRegex(Refused, "G-X1"):
            greedy_report(exact, head, ARTIFACT, "a" * 64)

    def report_readers(self, head):
        def run_base(gx, perf, observations):
            return baseline_reports({"artifact": ARTIFACT, "payload_blake3": "a" * 64, "device_uuid": DEVICE_UUID,
                                     "baseline": {"sha": head, "exactness": gx, "decode": perf, "samples": observations}})

        def run_candidate(gx, perf, observations):
            new_head = "a" * 40
            for report in (gx, perf):
                report["sparkplug"]["git_sha"] = new_head[:12]
            parsed = greedy_report(gx, new_head, ARTIFACT, "a" * 64)
            return decode_report(perf, new_head, ARTIFACT, parsed["identity"], observations, DEVICE_UUID)

        return run_base, run_candidate

    def test_both_report_arms_reject_release_review_mutations(self):
        head, exact, decode, samples = self.native_reports()
        args = {"gx": exact, "decode": decode, "samples": samples}
        mutations = {
            "gx.suites": {"exactness": {"differing_prompts": 3}}, "gx.exactness_digests.schema": True,
            "gx.config.max_tokens": 256.0, "gx.screens.extra": True, "gx.screens.draft_head": 1,
            "gx.metrics": {"exactness.differing_prompts": 1}, "gx.gates.0.criteria.0.held": False,
            "gx.gates.0.criteria.0.value": 1, "gx.gates.0.why": "unavailable",
            "decode.suites": {}, "decode.config.k": None, "decode.gates.0.suite": "decode",
            "decode.metrics": {**decode["metrics"], "decode.warm.decode_tok_s": 1},
            "decode.config.seeds": [42.0, 43, 44, 45, 46],
            "decode.config.k.0": 2.0, "decode.gates.0.criteria.0.value": 1, "decode.gates.0.criteria.0.held": True,
            "gx.mode": "lossy", "gx.max_tokens": 512, "gx.gates.0.suite": "decode", "gx.prompts.0.prompt_tokens": 0,
            "gx.prompts.0.prompt_blake3_16": GX1_PROMPTS[1], "gx.exactness_digests.execution.max_k": 0,
            "gx.exactness_digests.execution.max_context": 0, "gx.exactness_digests.artifact.index_blake3": "bad",
            "gx.exactness_digests.artifact.header_crc32c": -1, "gx.config.engine.no_draft_screen": True,
            "gx.config.engine.max_context": 4096, "gx.sparkplug.abi": "other", "gx.host.cpus": 0,
            "gx.exactness_digests.unavailable": "mismatch", "decode.lossless_k0": True, "decode.passes.2.cached_tokens": 1000,
            "decode.passes.1.tok_s_incl_ttft": 1, "decode.warm_mean.ttft_ms": 9999, "decode.started_unix": 40,
            "decode.elapsed_s": 1, "decode.verdict": "fail", "decode.gates.0.verdict": "fail",
            "samples.1.end_ns": samples[1]["end_ns"] + 0.5,
        }
        for parse in self.report_readers(head):
            self.assertEqual(parse(*deepcopy(list(args.values())))["decode_tok_s"], 100)
            for path, value in mutations.items():
                with self.subTest(arm=parse.__name__, path=path), self.assertRaises(Refused):
                    trial = deepcopy(args)
                    keys = [int(key) if key.isnumeric() else key for key in path.split(".")]
                    parent = trial
                    for key in keys[:-1]:
                        parent = parent[key]
                    parent[keys[-1]] = value
                    parse(*trial.values())

    def test_explicit_k2_summary_and_verdict_on_both_arms(self):
        head, exact, decode, samples = self.native_reports()
        for parse in self.report_readers(head):
            for key in decode["metrics"]:
                for missing in (True, False):
                    with self.subTest(arm=parse.__name__, metric=key, missing=missing), self.assertRaises(Refused):
                        bad = deepcopy(decode)
                        if missing:
                            del bad["metrics"][key]
                        else:
                            bad["metrics"][key] = 1
                        parse(deepcopy(exact), bad, samples)
            for axis, section in ((None, "decode"), ([2], "decode"), (None, "decode-k2")):
                with self.subTest(axis=axis, section=section, arm=parse.__name__), self.assertRaises(Refused):
                    bad = deepcopy(decode)
                    bad["config"]["k"] = axis
                    bad["gates"][0]["suite"] = section
                    parse(deepcopy(exact), bad, samples)
            bad = deepcopy(decode)
            bad["verdict"] = bad["gates"][0]["verdict"] = "pass"
            with self.assertRaises(Refused):
                parse(deepcopy(exact), bad, samples)

    def test_one_run_start_must_cover_all_windows_before_sampling(self):
        for epoch in (0, 1_798_000_000):
            head, exact, decode, samples = self.native_reports()
            decode.update(started_unix=epoch + 9, elapsed_s=18.05)
            for i, row in enumerate(decode["passes"]):
                offset = epoch * 10**9 - 450_000_000 + (900_000_000 if i == 5 else 0)
                row["decode_window_unix_ns"] = [t + offset for t in row["decode_window_unix_ns"]]
                if i:
                    for key in ("start_ns", "end_ns"):
                        samples[i - 1][key] += offset
            samples.append({"start_ns": epoch * 10**9 + 27_825_000_000, "end_ns": epoch * 10**9 + 27_925_000_000,
                            "bytes": 600 << 20, "device_uuid": DEVICE_UUID})
            for parse in self.report_readers(head):
                with self.subTest(arm=parse.__name__, epoch=epoch):
                    with self.assertRaisesRegex(Refused, "common run start"):
                        parse(deepcopy(exact), deepcopy(decode), samples)
                    result = parse(deepcopy(exact), {**deepcopy(decode), "elapsed_s": 19}, samples)
                    self.assertEqual(result["memory"]["sampled_vram_bytes"], 600 << 20)

    def test_stamped_bounds_account_for_truncation_and_serial_totals(self):
        head, exact, decode, samples = self.native_reports()
        identity = greedy_report(exact, head, ARTIFACT, "a" * 64)["identity"]
        decode.update(started_unix=9, elapsed_s=18)
        self.assertEqual(decode_report(decode, head, ARTIFACT, identity, samples, DEVICE_UUID)["decode_tok_s"], 100)
        decode["elapsed_s"] = 17.75
        with self.assertRaisesRegex(Refused, "serial passes exceed"):
            decode_report(decode, head, ARTIFACT, identity, samples, DEVICE_UUID)

    def test_matching_gx1_ids_still_bind_prompt_counts_and_settings(self):
        head, exact, _decode, _samples = self.native_reports()
        accepted = greedy_report(exact, head, ARTIFACT, "a" * 64)
        altered = deepcopy(exact)
        altered["prompts"][0]["prompt_tokens"] += 1
        self.assertNotEqual(greedy_report(altered, head, ARTIFACT, "a" * 64)["greedy_sha256"], accepted["greedy_sha256"])
        altered = deepcopy(exact)
        altered["exactness_digests"]["artifact"]["index_blake3"] = "8" * 64
        self.assertNotEqual(greedy_report(altered, head, ARTIFACT, "a" * 64)["gx1_settings_sha256"], accepted["gx1_settings_sha256"])
        del altered["config"]["engine"]["cpu_affinity"]
        with self.assertRaisesRegex(Refused, "native engine settings"):
            greedy_report(altered, head, ARTIFACT, "a" * 64)

    def test_matching_full_head_does_not_cover_timed_token_or_mode_changes(self):
        head, exact, decode, samples = self.native_reports()
        identity = greedy_report(exact, head, ARTIFACT, "a" * 64)["identity"]
        perf = decode_report(decode, head, ARTIFACT, identity, samples, DEVICE_UUID)
        baseline = baseline_reports({"artifact": ARTIFACT, "payload_blake3": "a" * 64, "device_uuid": DEVICE_UUID,
                                     "baseline": {"sha": head, "exactness": exact, "decode": decode, "samples": samples}})
        self.assertEqual(baseline["memory"]["protocol"], MEMORY_PROTOCOL)
        check_timed_baseline(perf, baseline)
        decode["passes"][4]["timed_ids"][15] += 1
        with self.assertRaisesRegex(Refused, "timed decode tokens differ"):
            check_timed_baseline(decode_report(decode, head, ARTIFACT, identity, samples, DEVICE_UUID), baseline)
        decode["passes"][4]["mode"] = "lossless_k0"
        with self.assertRaisesRegex(Refused, "mismatched timed pass"):
            decode_report(decode, head, ARTIFACT, identity, samples, DEVICE_UUID)

    def test_raw_rates_and_warm_memory_are_required(self):
        head, exact, decode, samples = self.native_reports()
        identity = greedy_report(exact, head, ARTIFACT, "a" * 64)["identity"]
        forged = deepcopy(decode)
        for row in forged["passes"]:
            row["decode_tok_s"] *= 2
        forged["warm_mean"]["decode_tok_s"] *= 2
        with self.assertRaisesRegex(Refused, "raw decode rate"):
            decode_report(forged, head, ARTIFACT, identity, samples, DEVICE_UUID)
        incomplete = deepcopy(decode)
        incomplete["passes"][0]["finish"] = "stop"
        with self.assertRaisesRegex(Refused, "mismatched timed pass"):
            decode_report(incomplete, head, ARTIFACT, identity, samples, DEVICE_UUID)
        for observations in (samples[:-1], [{**row, "start_ns": row["start_ns"] - 8_000_000_000,
                                               "end_ns": row["end_ns"] - 8_000_000_000} for row in samples],
                             [{**row, "bytes": 0} for row in samples],
                             [{**row, "device_uuid": "GPU-other"} for row in samples]):
            with self.assertRaises(Refused):
                decode_report(decode, head, ARTIFACT, identity, observations, DEVICE_UUID)
        good = f"0, {DEVICE_UUID}, {DEVICE}, 128".encode()
        self.assertEqual(memory_sample(good, 1, 2, DEVICE_UUID)["bytes"], 128 << 20)
        for bad in (good.replace(b"128", b"0"), good.replace(b"128", b"N/A"), good + b"\n" + good, good.replace(b"GB10", b"other")):
            with self.assertRaises(Refused):
                memory_sample(bad, 1, 2, DEVICE_UUID)


class EndToEnd(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / ".agent-state"
        scratch.mkdir(mode=0o700, exist_ok=True)
        self.assertFalse(scratch.is_symlink())
        tmp = tempfile.TemporaryDirectory(prefix="harness-test-", dir=scratch)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = {**GIT_ENV, "TMPDIR": tmp.name,
                    "GIT_AUTHOR_NAME": "Fixture", "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
                    "GIT_COMMITTER_NAME": "Fixture", "GIT_COMMITTER_EMAIL": "fixture@example.invalid"}
        self.git("init", "--quiet", "-b", "fixture")
        (self.root / ".gitignore").write_text("/.agent-state/\n/.agent-contract*.yaml\n", encoding="utf-8")
        (self.root / "harness").mkdir()
        for name in ("contract.py", "runner.py", "reports.py", "verify.sh", "fixture.py"):
            shutil.copy2(ROOT / "harness" / name, self.root / "harness" / name)
        sprint = self.root / "tools/sprint"
        sprint.mkdir(parents=True)
        shutil.copy2(ROOT / "tools/sprint/experiment_registry.py", sprint)
        ci = self.root / "tools/ci"
        ci.mkdir()
        shutil.copy2(ROOT / "tools/ci/hygiene.py", ci)
        (self.root / "src").mkdir()
        (self.root / "src/example").write_text("baseline\n", encoding="utf-8")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Fixture base")
        self.base = self.git("rev-parse", "HEAD")
        self.c = cpu_contract()
        self.state = self.root / ".agent-state" / self.c["task_id"]

    def git(self, *args):
        return subprocess.check_output([*GIT, *args], cwd=self.root, env=self.env, timeout=15, text=True).strip()

    def fixture_gpu(self):
        self.c["acceptance"]["cuda"] = {
            "artifact": ARTIFACT, "artifact_sha256": "c" * 64, "payload_blake3": "d" * 64, "device_uuid": DEVICE_UUID,
            "baseline": {"sha": self.base, "exactness": {}, "decode": {}, "samples": []},
            "min_decode_ratio": 1, "max_sampled_vram_ratio": 1,
        }

    def write_contract(self):
        (self.root / CONTRACT).write_text(json.dumps(self.c), encoding="utf-8")

    def invoke(self, action, fixture="success", more=(), contract=CONTRACT):
        bootstrap = subprocess.check_output([*GIT, "show", f"{self.base}:harness/verify.sh"], cwd=self.root, env=self.env)
        options = ["--fixture", fixture] if fixture else []
        run = subprocess.run(["/bin/sh", "-s", "--", self.base, action, contract, *options, *more],
                             input=bootstrap, cwd=self.root, env=self.env, timeout=30, capture_output=True)
        return subprocess.CompletedProcess(run.args, run.returncode, run.stdout.decode(), run.stderr.decode())

    def init(self):
        self.write_contract()
        result = self.invoke("init", more=("--base-sha", self.base))
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        return result

    def read(self, name):
        path = self.state
        if name == "evidence":
            path /= self.read("state")["last_result"]["run"]
        return json.loads((path / (name + ".json")).read_bytes())

    def assert_fail(self, result, why):
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(why, result.stdout + result.stderr)

    def commit_work(self, text="candidate"):
        (self.root / "src/example").write_text(text + "\n", encoding="utf-8")
        self.git("add", "src/example")
        self.git("commit", "--quiet", "-m", "Fixture candidate")
        return self.git("rev-parse", "HEAD")

    def test_success_and_fixture_never_counts_as_real(self):
        self.fixture_gpu()
        self.init()
        result = self.invoke("verify")
        self.assertEqual((result.returncode, result.stdout.strip()), (0, "FIXTURE_PASS"), result.stderr + result.stdout)
        evidence = self.read("evidence")
        self.assertEqual((evidence["mode"], evidence["result"], evidence["tested_sha"]), ("fixture", "FIXTURE_PASS", self.base))
        self.assertEqual([x["stage"] for x in evidence["commands"]], ["hygiene", "build", "test", "accuracy", "perf"])
        self.assertEqual(evidence["metrics"]["unit_tests_passed"], 3)
        self.assert_fail(self.invoke("verify", fixture=None), "fixture task cannot enter real mode")
        self.assertEqual(self.read("evidence"), evidence)

    def test_build_failure_is_bounded_and_stops(self):
        self.c["max_attempts"] = {"build": 2}
        self.init()
        for count in (1, 2):
            self.assert_fail(self.invoke("verify", "build"), "verification subprocess failed")
            self.assertEqual(self.read("state")["attempts"]["build"], count)
            evidence = self.read("evidence")
            self.assertEqual((evidence["result"], evidence["commands"][-1]["exit"]), ("FAIL", 7))
        self.assertEqual(self.read("state")["phase"], "stopped")
        self.assertEqual(evidence["escalation"]["attempts"]["build"], 2)
        self.assert_fail(self.invoke("verify"), "task is stopped")
        self.assertEqual(self.read("evidence"), evidence)

    def test_test_failure_accounts_for_build_and_test_separately(self):
        self.c["max_attempts"] = {"test": 1}
        self.init()
        self.assert_fail(self.invoke("verify", "test"), "verification subprocess failed")
        self.assertEqual(self.read("state")["attempts"], {"hygiene": 1, "build": 1, "test": 1, "accuracy": 0, "perf": 0})
        self.assertEqual([row["exit"] for row in self.read("evidence")["commands"]], [0, 0, 7])

    def test_stale_dirty_and_explicit_advance(self):
        self.init()
        (self.root / "src/example").write_text("dirty", encoding="utf-8")
        self.assert_fail(self.invoke("verify"), "dirty worktree")
        self.assertIsNone(self.read("state")["last_result"])
        new = self.commit_work()
        self.assert_fail(self.invoke("verify"), "stale or different HEAD")
        self.assertIsNone(self.read("state")["last_result"])
        result = self.invoke("advance", more=("--from-sha", self.base, "--to-sha", new))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.read("state")["current_sha"], new)
        self.assertEqual(self.invoke("verify").returncode, 0)
        self.git("switch", "--quiet", "-c", "other")
        self.assert_fail(self.invoke("verify"), "stale or different HEAD")

    def test_protected_changes_and_hypothesis_limit(self):
        self.init()
        self.assertEqual(self.invoke("hypothesis").returncode, 0)
        self.assert_fail(self.invoke("hypothesis"), "hypothesis budget exhausted")
        with (self.root / "harness/verify.sh").open("a", encoding="utf-8") as script:
            script.write("# fixture change\n")
        self.git("add", "harness/verify.sh")
        self.git("commit", "--quiet", "-m", "Change validator")
        self.assert_fail(self.invoke("advance", more=("--from-sha", self.base, "--to-sha", self.git("rev-parse", "HEAD"))),
                         "protected inputs")

    def test_contract_mutation_and_no_contract(self):
        self.assert_fail(self.invoke("init", more=("--base-sha", self.base)), "FileNotFoundError")
        self.assertFalse(self.state.exists())
        self.init()
        with (self.root / CONTRACT).open("a", encoding="utf-8") as stream:
            stream.write("\n")
        self.assert_fail(self.invoke("verify"), "contract changed")
        self.assertIsNone(self.read("state")["last_result"])

    def test_missing_and_nonfinite_metric(self):
        self.fixture_gpu()
        self.init()
        self.assert_fail(self.invoke("verify", "metric"), "invalid performance metrics")
        self.assertEqual(self.read("evidence")["failed_stage"], "perf")
        self.assert_fail(self.invoke("verify", "contradictory"), "nonfinite")
        self.assertEqual(self.read("evidence")["result"], "FAIL")

    def test_lock_contention_and_timeout(self):
        self.fixture_gpu()
        self.init()
        path = self.state / "fixture-gpu.lock"
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            os.write(fd, b"sentinel")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assert_fail(self.invoke("verify"), "GPU lock busy")
            self.assertEqual(path.read_bytes(), b"sentinel")
            self.assertEqual(self.read("state")["attempts"]["accuracy"], 1)
        finally:
            os.close(fd)
        self.assert_fail(self.invoke("verify", "timeout"), "timed out")
        self.assertTrue(self.read("evidence")["commands"][-1]["timeout"])

    def test_sampling_cannot_hide_a_late_successful_process_exit(self):
        self.fixture_gpu()
        self.init()
        supervisor = Verification.__new__(Verification)
        supervisor.root_fd = None
        supervisor.c = self.c
        supervisor.env = self.env
        supervisor.evidence = {"commands": []}
        supervisor.run_path = self.state
        supervisor.stage = "perf"
        supervisor.run_fd = os.open(self.state, os.O_RDONLY | os.O_DIRECTORY)
        self.addCleanup(os.close, supervisor.run_fd)
        device_row = f"0, {DEVICE_UUID}, {DEVICE}, 128".encode()
        process = mock.Mock(pid=123)
        process.wait.return_value = 0

        for probe_time, should_timeout in ((0.25, False), (0.51, True)):
            with self.subTest(probe_time=probe_time):
                clock = [0.0]
                process.poll.return_value = None

                def probe(_argv, seconds, **_kwargs):
                    self.assertLessEqual(seconds, 0.5)
                    clock[0] = probe_time
                    process.poll.return_value = 0
                    return device_row, []

                with mock.patch("runner.subprocess.Popen", return_value=process), mock.patch("runner.os.killpg"), \
                     mock.patch("runner.time.monotonic", side_effect=lambda: clock[0]), \
                     mock.patch("runner.time.time_ns", side_effect=lambda: 1 + int(clock[0] * 1_000_000_000)), \
                     mock.patch.object(supervisor, "command", side_effect=probe):
                    if should_timeout:
                        with self.assertRaisesRegex(Refused, "timed out"):
                            Verification.command(supervisor, ["fixture-child"], 0.5, sample=True)
                    else:
                        Verification.command(supervisor, ["fixture-child"], 0.5, sample=True)
                entry = supervisor.evidence["commands"][-1]
                self.assertEqual(entry["timeout"], should_timeout)
                self.assertEqual(entry["exit"], 0)

    def test_task_lock_and_interrupted_recovery(self):
        self.init()
        with (self.state / "lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assert_fail(self.invoke("verify"), "task lock busy")
        self.assertEqual(self.invoke("verify").returncode, 0)
        state = self.read("state")
        run = state["last_result"]["run"]
        path = self.state / "state.json"
        final_record = self.state / run / "evidence.json"
        held = self.state / "fixture-held-record"
        final_record.rename(held)
        # Simulate both sides of the immutable evidence write, before the
        # pointer commits. Neither interruption can adopt a result.
        for pending in ("build", None):
            if pending is None:
                held.rename(final_record)
            files = self.run_records()
            path.write_text(json.dumps({**state, "active_run": run, "pending": pending,
                                        "phase": "verifying", "last_result": None}), encoding="utf-8")
            before = path.read_bytes()
            self.assert_fail(self.invoke("verify"), "interrupted check")
            self.assert_fail(self.invoke("status"), "interrupted check")
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(self.run_records(), files)
        path.write_text(json.dumps(state), encoding="utf-8")
        self.assertTrue(self.invoke("status").stdout.startswith("FIXTURE_VERIFIED "))

    def run_records(self):
        return {p.relative_to(self.state): p.read_bytes() for p in self.state.glob("run-*/*.json")}

    def test_dirty_retry_does_not_republish_and_status_checks_evidence(self):
        self.init()
        self.assertEqual(self.invoke("verify").returncode, 0)
        saved = self.run_records()
        state_before = (self.state / "state.json").read_bytes()
        (self.root / "src/example").write_text("dirty", encoding="utf-8")
        self.assert_fail(self.invoke("verify"), "dirty worktree")
        self.assert_fail(self.invoke("status"), "dirty worktree")
        self.assertEqual(self.run_records(), saved)
        self.assertEqual((self.state / "state.json").read_bytes(), state_before)
        (self.root / "src/example").write_text("baseline\n", encoding="utf-8")
        self.assertTrue(self.invoke("status").stdout.startswith("FIXTURE_VERIFIED "))
        file = self.state / self.read("state")["last_result"]["run"] / "evidence.json"
        file.write_bytes(file.read_bytes() + b"\n")
        self.assert_fail(self.invoke("status"), "evidence changed")
        self.assert_fail(self.invoke("verify"), "evidence changed")

    def test_exhausted_required_class_blocks_all_children_and_preserves_cause(self):
        self.c["max_attempts"].update(build=1, test=3)
        self.init()
        self.assert_fail(self.invoke("verify", "test"), "verification subprocess failed in test (exit 7)")
        before = self.run_records()
        record = self.read("evidence")
        self.assertEqual(record["escalation"]["exhausted"], ["build"])
        self.assertEqual(record["commands"][-1]["exit"], 7)
        self.assert_fail(self.invoke("verify"), "task is stopped")
        self.assertEqual(self.run_records(), before)

    def test_hygiene_failures_charge_the_only_entered_budget(self):
        self.c["max_attempts"].update(hygiene=1, build=3)
        self.init()
        self.assert_fail(self.invoke("verify", "hygiene"), "verification subprocess failed in hygiene (exit 7)")
        state = self.read("state")
        self.assertEqual(state["attempts"], {"hygiene": 1, "build": 0, "test": 0, "accuracy": 0, "perf": 0})
        before = self.run_records()
        self.assert_fail(self.invoke("verify"), "task is stopped")
        self.assertEqual(self.run_records(), before)

    def test_hidden_candidate_index_refuses_before_creating_a_run(self):
        self.init()
        self.git("update-index", "--skip-worktree", "src/example")
        self.assert_fail(self.invoke("verify"), "hidden or unmerged")
        self.assertFalse(self.run_records())

    def test_pinned_launcher_never_imports_changed_candidate_dependency(self):
        self.init()
        marker = self.state / "loaded"
        dependency = self.root / "tools/sprint/experiment_registry.py"
        dependency.write_text(f"open({str(marker)!r}, 'w').close()\n", encoding="utf-8")
        self.assert_fail(self.invoke("verify"), "dirty worktree")
        self.git("add", "tools/sprint/experiment_registry.py")
        self.git("commit", "--quiet", "-m", "Unreviewed dependency")
        self.assert_fail(self.invoke("advance", more=("--from-sha", self.base, "--to-sha", self.git("rev-parse", "HEAD"))),
                         "protected inputs")
        self.assertFalse(marker.exists())
        self.assertFalse(self.run_records())

    def test_rejects_contract_and_state_symlinks(self):
        self.init()
        alias = self.root / ".agent-contract-alias.yaml"
        alias.symlink_to(CONTRACT)
        self.assert_fail(self.invoke("verify", contract=alias.name), "OSError")
        held = self.state.with_name("held")
        self.state.rename(held)
        self.state.symlink_to(held.name, target_is_directory=True)
        self.assert_fail(self.invoke("verify"), "NotADirectoryError")


if __name__ == "__main__":
    unittest.main()
