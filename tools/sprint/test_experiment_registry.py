#!/usr/bin/env python3
"""Tests of the experiment registry: on logs, reports and repositories made here, and without any measurement.

Usage:
    python3 -IB tools/sprint/test_experiment_registry.py
"""
import contextlib
import copy
import errno
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experiment_registry as er  # noqa: E402

A, B = "a" * 40, "b" * 40
BINARY = b"\x7fELF a program"
SPEC = {
    "commit": A, "tree": B, "model": "toy", "recipe": "mxfp4", "artifact_digest": "blake3:" + "1" * 64, "binary_digest": er.sha256(BINARY),
    "binary": {"commit": A, "dirty": False, "profile": "release", "features": ["cuda"], "toolchain": "rustc 1.90.0, nvcc 13.0.88"},
    "protocol": {"name": "decode-pairs", "version": 2, "replicates": 2}, "flags": {"--mtp-k": 2, "--temperature": 0.7},
    "workload": {"name": "chat", "streams": 4}, "seeds": [1, 2], "hardware": {"gpu": "GB10", "memory_gib": 128},
    "software": {"kernel": "7.0.0", "driver": "580.95.05", "cuda": "13.0"}, "environment": {}, "class": "screen",
    "required_memory_gib": 90, "required_disk_gib": 1.5, "expected_minutes": 20,
}
T0, LATER = "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"


def spec(**changes):
    """SPEC with other fields; `binary__dirty=True` is a field within one."""
    made = copy.deepcopy(SPEC)
    for name, value in changes.items():
        *outer, last = name.split("__")
        (made[outer[0]] if outer else made)[last] = value
    return made


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.log = self.dir / "log.jsonl"
        self.time = T0
        self.registry = er.Registry.create(self.log, clock=lambda: self.time, wait=5)
        self.binary = self.dir / "sparkplug"
        self.binary.write_bytes(BINARY)

    def refused(self, says, call, *args, **kw):
        with self.assertRaises(er.Refused) as caught:
            call(*args, **kw)
        self.assertIn(says, str(caught.exception))

    def report(self, name="r.json", seeds=(1, 2), text=None, **kw):
        (self.dir / name).write_text(json.dumps({"of": name}) if text is None else text)
        return er.evidence(self.dir, name, seeds=seeds, **kw)

    def ran(self, status, reason=None, evidence=None, **changes):
        """A job that was added, started and ended."""
        told = self.registry.add(spec(**changes))
        self.assertTrue(told.go, told)
        self.assertEqual(self.registry.start(told.jobs[0], self.binary), "running")
        if evidence is None:
            evidence = [self.report(f"{told.jobs[0]}.json")] if status in er.RESULTS else []
        self.registry.finish(told.jobs[0], status, reason or (None if status in ("passed", "negative") else "a reason"), evidence)
        return told.jobs[0]


class Keys(Case):
    def key(self, **changes):
        return er.experiment_key(er.entry_of(spec(**changes)))

    def test_the_key_is_the_same_everywhere_and_always(self):
        # Another value here means that every log written so far names its experiments differently: raise SCHEMA then.
        self.assertEqual(self.key(), "experiment-9149081e2531f3e91d4111d83156261bf43988e49ca853da233a13dd1ea5df60")
        backwards = json.loads(json.dumps(dict(reversed(SPEC.items()))))
        self.assertEqual(er.experiment_key(er.entry_of(backwards)), self.key())
        for same in ({"flags": {"--temperature": 0.7, "--mtp-k": 2.0}}, {"seeds": [2, 1]}, {"binary__features": ["cuda", "cuda"]}):
            self.assertEqual(self.key(**same), self.key(), same)

    def test_everything_an_outcome_depends_on_is_in_the_key(self):
        changes = [
            {"commit": B}, {"tree": A}, {"model": "toy2"}, {"recipe": "w25"}, {"artifact_digest": "blake3:" + "2" * 64}, {"artifact_digest": "sha256:" + "1" * 64},
            {"binary_digest": "sha256:" + "3" * 64}, {"binary__profile": "dev"}, {"binary__features": []}, {"binary__toolchain": "rustc 1.91.0"}, {"binary__dirty": True}, {"binary__commit": B},
            {"protocol__name": "pairs"}, {"protocol__version": 3}, {"protocol__replicates": 3}, {"protocol__warm": 1}, {"flags": {"--mtp-k": 2}},
            {"flags": {"--mtp-k": 2, "--temperature": 1}}, {"flags": {"--mtp-k": "2", "--temperature": 0.7}}, {"workload__streams": 8}, {"seeds": [1]}, {"seeds": [1, 3]},
            {"hardware__gpu": "other"}, {"hardware__memory_gib": 64}, {"software__driver": "580.95.06"}, {"software__kernel": "7.0.1"}, {"software__cuda": "13.5"},
            {"environment": {"CUDA_VISIBLE_DEVICES": "0"}}, {"class": "confirm"},
        ]
        self.assertEqual({name.split("__")[0] for change in changes for name in change}, set(er.IDENTITY))
        keys = {self.key(**change) for change in changes} | {self.key()}
        self.assertEqual(len(keys), len(changes) + 1)

    def test_what_a_run_costs_and_is_called_is_not_in_it(self):
        for change in ({"job_id": "x"}, {"required_memory_gib": 1}, {"required_disk_gib": 9}, {"expected_minutes": 1}, {"replicate": 2}, {"repeat": "why"}, {"created_at": T0}, {"status": "queued"}):
            self.assertEqual(self.key(**change), self.key(), change)

    def test_an_entry_that_says_too_little_or_too_much_is_refused(self):
        for name in er.IDENTITY + er.COSTS:
            with self.subTest(name):
                self.refused(f"lacks `{name}`", er.entry_of, {n: v for n, v in SPEC.items() if n != name})
        for outer, names in er.WITHIN.items():
            for name in names:
                with self.subTest(outer, name=name):
                    self.refused(f"`{outer}` lacks `{name}`", er.entry_of, spec(**{outer: {n: v for n, v in SPEC[outer].items() if n != name}}))
        for says, change in (
            ("unknown `seed`", {"seed": 1}), ("`commit` is not", {"commit": A[:9]}), ("`tree` is not", {"tree": "HEAD"}), ("`artifact_digest`", {"artifact_digest": "1" * 64}),
            ("`binary_digest`", {"binary_digest": "blake3:" + "1" * 64}), ("empty file", {"binary_digest": er.NOTHING}), ("`recipe` does not say", {"recipe": "unknown"}),
            ("write `absent`", {"software__driver": ""}), ("write `absent`", {"hardware__gpu": None}), ("write `absent`", {"software__cuda": "Unknown"}), ("`class`", {"class": "quick"}),
            ("different whole numbers", {"seeds": []}), ("different whole numbers", {"seeds": [1, 1]}), ("different whole numbers", {"seeds": [1.5]}), ("different whole numbers", {"seeds": [True]}),
            ("not an amount", {"required_memory_gib": -1}), ("not an amount", {"required_disk_gib": "1"}), ("is 0", {"expected_minutes": 0}), ("not a number", {"flags": {"x": float("nan")}}),
            ("not a count", {"protocol__replicates": 0}), ("not one of the 2", {"replicate": 3}), ("not the number", {"replicate": 0}), ("does not say why", {"repeat": " "}),
            ("`job_id`", {"job_id": "a/b"}), ("not a time", {"created_at": "2026-01-01"}), ("not a time", {"created_at": "2026-02-30T00:00:00Z"}), ("is `queued`", {"status": "passed"}),
            ("true or false", {"binary__dirty": 0}), ("does not print", {"model": "a\nb"}), ("not an object", {"flags": ["--mtp-k", "2"]}),
        ):
            with self.subTest(str(change)):
                self.refused(says, er.entry_of, spec(**change))
        self.refused("not an object", er.entry_of, [SPEC])

    def test_nothing_that_tells_of_a_person_or_a_machine_is_taken(self):
        tailnet, private = ".".join(("100", "101", "1", "2")), ".".join(("192", "168", "1", "2"))
        for value in ("/home/user/model", "--model=/mnt/x", "~/x", "~user/x", "C:\\Users", "file:///home/user/x", "x:/data", "user@example.com", f"http://{tailnet}:80", private):
            for change in ({"flags": {"--model": value}}, {"environment": {"X": ["a", {"b": value}]}}, {"workload__name": value}, {"flags": {value: 1}}, {"repeat": value}):
                with self.subTest(value, change=str(change)):
                    self.refused(" in it", er.entry_of, spec(**change))
        self.refused("whose machine", er.entry_of, spec(hardware__hostname="x"))
        for value in ("12 tok/s", "http://127.0.0.1:8080/v1", "deploy/x.json", "580.95.05", "a / b", "K=2"):
            er.entry_of(spec(flags={"x": value}))


class Decisions(Case):
    def test_a_replicate_the_protocol_asks_for_is_no_duplicate(self):
        first = self.registry.add(spec(job_id="one"))
        self.assertEqual((first.verdict, first.go, first.jobs), ("run", True, ("one",)))
        for state in ("queued", "running", "passed"):
            with self.subTest(state):
                again = self.registry.add(spec(job_id="other"))
                self.assertEqual((again.verdict, again.go, again.jobs), ("duplicate", False, ("one",)))
                if state == "queued":
                    self.registry.start("one", self.binary)
                elif state == "running":
                    self.registry.finish("one", "passed", evidence=[self.report()])
        second = self.registry.add(spec(replicate=2))
        self.assertEqual((second.verdict, second.go, second.jobs[1:]), ("replicate", True, ("one",)))
        self.assertEqual(second.key, first.key)
        self.assertEqual(self.registry.add(spec(replicate=2)).verdict, "duplicate")
        # A third run that the protocol does not have is refused, however it is asked for: more runs are another protocol.
        self.refused("not one of the 2", self.registry.add, spec(replicate=3))
        self.assertEqual(len(self.registry.state().jobs), 2)

    def test_one_report_is_not_two_runs(self):
        report = self.report()
        self.ran("passed", evidence=[report])
        two = self.registry.add(spec(replicate=2)).jobs[0]
        self.registry.start(two, self.binary)
        (self.dir / "copy.json").write_bytes((self.dir / "r.json").read_bytes())
        self.refused("one run is not two", self.registry.finish, two, "passed", evidence=[er.evidence(self.dir, "copy.json", seeds=[1, 2])])
        self.assertEqual(self.registry.state().jobs[two]["status"], "running")

    def test_a_negative_result_is_one(self):
        job = self.ran("negative")
        again = self.registry.add(spec())
        self.assertEqual((again.verdict, again.go, again.jobs), ("negative", False, (job,)))
        # The verdict of the protocol is over all of its runs. The other one is still owed.
        self.assertEqual(self.registry.add(spec(replicate=2)).verdict, "replicate")
        # Other seeds are another experiment. That these have failed is said, for whoever would search for lucky ones.
        other = self.registry.add(spec(seeds=[3]))
        self.assertEqual((other.verdict, other.go, other.related), ("run", True, (job,)))
        self.assertEqual(self.registry.add(spec(flags={})).related, ())

    def test_futility_ends_all_runs(self):
        job = self.registry.add(spec()).jobs[0]
        self.registry.start(job, self.binary)
        self.refused("needs a reason", self.registry.finish, job, "futile", evidence=[self.report(seeds=[1])])
        self.refused("needs a report", self.registry.finish, job, "futile", "the bound was crossed")
        self.registry.finish(job, "futile", "the bound was crossed after seed 1", [self.report(seeds=[1])])
        for replicate in (1, 2):
            told = self.registry.add(spec(replicate=replicate))
            self.assertEqual((told.verdict, told.go, told.jobs), ("negative", False, (job,)))

    def test_what_gave_no_result_may_run_again(self):
        jobs = []
        for status in ("partial", "error", "invalid"):
            jobs.append(self.ran(status))
            told = er.State.decide(self.registry.state(), er.entry_of(spec()), T0)
            self.assertEqual((told.verdict, told.go, told.jobs), ("retry", True, tuple(jobs)), status)
            self.assertIn(f"attempt {len(jobs) + 1}: the last one ended as `{status}`", told.why)
        self.assertEqual([j[-3:] for j in jobs], ["-a1", "-a2", "-a3"])

    def test_a_result_can_turn_out_invalid_and_only_that(self):
        job = self.ran("passed")
        for status in ("negative", "running", "partial", "stale"):
            self.refused("cannot become", self.registry.finish, job, status, "why", [])
        self.refused("needs a reason", self.registry.finish, job, "invalid")
        self.registry.finish(job, "invalid", "another job used the GPU")
        self.assertEqual(self.registry.add(spec()).verdict, "retry")

    def test_a_stale_binary_never_runs(self):
        for change, says in (({"binary__commit": B}, "built from bbbbbbbbb, not from aaaaaaaaa"), ({"binary__dirty": True}, "in no commit")):
            told = self.registry.add(spec(**change, repeat="please"))
            self.assertEqual((told.verdict, told.go), ("stale", False))
            self.assertIn(says, told.why)
        self.assertEqual(self.registry.state().jobs, {})
        # It was the right one when the job was added, and a build has replaced it since.
        job = self.registry.add(spec()).jobs[0]
        self.binary.write_bytes(BINARY + b"2")
        self.assertEqual(self.registry.start(job, self.binary), "stale")
        self.assertEqual(self.registry.add(spec()).verdict, "retry")

    def test_a_run_beyond_the_protocol_needs_a_reason_and_no_live_twin(self):
        job = self.ran("negative")
        self.assertEqual(self.registry.add(spec(repeat="the driver logged an error")).verdict, "repeat")
        self.assertEqual(self.registry.add(spec(repeat="again")).verdict, "duplicate")
        self.assertEqual(len(self.registry.state().keys[er.experiment_key(er.entry_of(spec()))]), 2)
        self.assertEqual(self.registry.state().jobs[job]["status"], "negative")

    def test_a_baseline_is_reused_while_it_holds(self):
        one = self.ran("passed")
        approve = self.registry.approve
        self.refused("asks for 2 runs", approve, [one], LATER, "main", self.dir)
        two = self.ran("passed", replicate=2)
        other = self.ran("passed", flags={})
        failed = self.ran("error", seeds=[9])
        self.refused("runs of one experiment", approve, [one, other], LATER, "main", self.dir)
        self.refused("runs of one experiment", approve, [], LATER, "main", self.dir)
        self.refused("is error, not passed", approve, [failed], LATER, "main", self.dir)
        self.refused("each of them once", approve, [one, one], LATER, "main", self.dir)
        self.refused("needs a reason", approve, [one, two], LATER, "", self.dir)
        for end in (T0, "2026-01-05", None):
            self.refused("needs an end", approve, [one, two], end, "main", self.dir)
        self.assertEqual(self.registry.add(spec()).verdict, "duplicate")
        approve([one, two], LATER, "main at the start of the sprint", self.dir)
        for replicate in (1, 2):
            told = self.registry.add(spec(replicate=replicate))
            self.assertEqual((told.verdict, told.go, told.jobs), ("baseline", False, (one, two)))
        # Any other identity is not that baseline.
        self.assertEqual(self.registry.add(spec(software__driver="580.95.06")).verdict, "run")
        self.time = LATER
        self.assertEqual(self.registry.add(spec()).verdict, "duplicate")
        fresh = self.registry.add(spec(repeat="the baseline has expired"))
        self.assertEqual((fresh.verdict, fresh.go), ("repeat", True))

    def test_a_baseline_ends_with_one_of_its_runs(self):
        jobs = [self.ran("passed", replicate=n) for n in (1, 2)]
        self.registry.approve(jobs, LATER, "main", self.dir)
        self.registry.finish(jobs[1], "invalid", "a build ran beside it")
        self.assertEqual(self.registry.add(spec()).verdict, "duplicate")
        self.assertEqual(self.registry.add(spec(replicate=2)).verdict, "retry")

    def test_a_baseline_needs_its_evidence_as_it_was(self):
        for how, says in ((Path.unlink, "is not there"), (lambda p: p.write_text(""), "is cut off"), (lambda p: p.write_text("x" * 99), "another file now")):
            with self.subTest(says):
                jobs = [self.ran("passed", replicate=n, seeds=[1, 2], flags={"x": says}) for n in (1, 2)]
                how(self.dir / f"{jobs[1]}.json")
                self.refused(says, self.registry.approve, jobs, LATER, "main", self.dir)
                self.assertEqual(self.registry.state().baselines, {})


class Evidence(Case):
    def test_boolean_labels_cannot_cover_integer_seeds_or_replay_a_result(self):
        job = self.registry.add(spec(seeds=[0, 1])).jobs[0]
        self.registry.start(job, self.binary)
        valid = self.report(seeds=[0, 1])
        invalid = {**valid, "seeds": [False, True]}
        before = self.log.read_bytes()
        for status in ("passed", "negative"):
            with self.assertRaises(er.Refused):
                self.registry.finish(job, status, evidence=[invalid])
        self.assertEqual(self.log.read_bytes(), before)
        self.registry.finish(job, "passed", evidence=[valid])
        after = self.log.read_bytes()
        self.registry.finish(job, "passed", evidence=[valid])
        with self.assertRaises(er.Refused):
            self.registry.finish(job, "passed", evidence=[invalid])
        self.assertEqual(self.log.read_bytes(), after)

    def test_a_result_needs_a_whole_report_of_every_seed(self):
        job = self.registry.add(spec()).jobs[0]
        self.refused("is queued, and cannot become `passed`", self.registry.finish, job, "passed", evidence=[self.report()])
        self.registry.start(job, self.binary)
        whole, half, log = self.report(), self.report("half.json", seeds=[1]), self.report("run.log", kind="log")
        for says, items in (
            ("needs a report", []), ("needs a report", [log]), ("no report of the seeds [2]: that is `partial`", [half]), ("does not have", [{**whole, "seeds": [1, 2, 3]}]),
            ("no digest, or is empty", [{**whole, "bytes": 0}]), ("no digest, or is empty", [{**whole, "digest": er.NOTHING}]), ("no digest, or is empty", [{**whole, "digest": "x"}]),
            ("lacks `bytes`", [{n: v for n, v in whole.items() if n != "bytes"}]), ("unknown `path`", [{**whole, "path": "x"}]), ("a `report` or a `log`", [{**whole, "kind": "note"}]),
            ("an absolute path", [{**whole, "name": "/tmp/r.json"}]), ("not named from its directory", [{**whole, "name": "../r.json"}]), ("seeds are no list", [{**whole, "seeds": None}]),
        ):
            for status in ("passed", "negative"):
                with self.subTest(says, status=status):
                    self.refused(says, self.registry.finish, job, status, evidence=items)
        before = self.log.read_bytes()
        self.registry.finish(job, "passed", evidence=[whole, half, log])
        after = self.log.read_bytes()
        self.assertEqual((after.startswith(before), after.count(b"\n")), (True, before.count(b"\n") + 1))
        # Whoever died before the answer calls again.
        self.registry.finish(job, "passed", evidence=[whole, half, log])
        self.assertEqual(self.log.read_bytes(), after)
        self.refused("is passed, and cannot become `passed`", self.registry.finish, job, "passed", evidence=[whole])

    def test_a_file_that_is_missing_empty_cut_off_or_elsewhere_is_none(self):
        self.refused("is empty", self.report, text="")
        self.refused("is cut off", self.report, text='{"tok_s": [1, 2')
        self.report("whole.txt", text='{"tok_s": [1, 2')  # not said to be JSON
        (self.dir / "link.json").symlink_to(HERE / "experiment_registry.py")
        (self.dir / "sub").mkdir()
        for name, says in (("none.json", "not there"), ("sub", "not there"), ("link.json", "out of its directory"), ("../x", "not named"), (str(self.binary), "not named"), ("", "not named")):
            with self.subTest(name):
                self.refused(says, er.evidence, self.dir, name)

    def test_phases_are_of_a_running_job(self):
        job = self.registry.add(spec()).jobs[0]
        self.refused("only a running job", self.registry.phase, job, "load")
        self.registry.start(job, self.binary)
        self.refused("is not one of", self.registry.phase, job, "coffee")
        for self.time, phase in (("2026-01-01T00:01:00Z", "load"), ("2026-01-01T00:03:00Z", "measure")):
            self.registry.phase(job, phase)
        self.time = "2026-01-01T00:30:00Z"
        self.registry.finish(job, "passed", evidence=[self.report()])
        self.refused("only a running job", self.registry.phase, job, "analyse")
        kept = self.registry.state().jobs[job]
        self.assertEqual(kept["times"], [["queued", T0], ["running", T0], ["load", "2026-01-01T00:01:00Z"], ["measure", "2026-01-01T00:03:00Z"], ["passed", self.time]])
        self.assertEqual(er.minutes(kept), "30.0")

    def test_a_clock_that_was_set_back_loses_no_result(self):
        job = self.registry.add(spec()).jobs[0]
        self.registry.start(job, self.binary)
        self.time = "2025-12-31T00:00:00Z"
        self.registry.finish(job, "passed", evidence=[self.report()])
        self.assertEqual(er.minutes(self.registry.state().jobs[job]), "-")

    def test_the_log_has_no_place_of_this_machine_in_it(self):
        job = self.ran("passed")
        self.registry.finish(job, "invalid", "x")
        for reason in ("see /home/user/x", "ask user@example.com"):
            self.refused(" in it", self.registry.finish, self.registry.add(spec()).jobs[0], "error", reason)
            self.registry.finish(self.registry.add(spec(repeat="x")).jobs[0], "cancelled", "x")
        self.assertNotIn(str(self.dir).encode(), self.log.read_bytes())


class Log(Case):
    def three(self):
        for name in ("one", "two", "three"):
            self.registry.add(spec(job_id=name, flags={"n": name}))
        return self.log.read_bytes()

    def test_a_write_that_was_interrupted_at_any_byte_is_no_record_and_no_obstacle(self):
        whole = self.three()
        start = whole.rindex(b"\n", 0, -1) + 1
        for end in range(start, len(whole)):
            self.log.write_bytes(whole[:end])
            self.assertEqual(list(self.registry.state().jobs), ["one", "two"], end)
            self.assertEqual(self.log.read_bytes(), whole[:end], "a reader wrote")
        # A stump that is longer than the next record goes as well, all of it.
        self.log.write_bytes(whole + b"{" * 9999)
        self.registry.add(spec(job_id="four"))
        self.assertEqual(self.log.read_bytes()[-2:], b"}\n")
        self.assertEqual(list(self.registry.state().jobs), ["one", "two", "three", "four"])
        self.log.write_bytes(whole[:-1])
        # The one who died before the answer asks again, and the log is as if nothing had happened.
        self.assertEqual(self.registry.add(spec(job_id="three", flags={"n": "three"})).verdict, "run")
        self.assertEqual(self.log.read_bytes(), whole)
        self.assertEqual(self.registry.add(spec(job_id="three", flags={"n": "three"})).verdict, "registered")
        self.assertEqual(self.log.read_bytes(), whole)
        self.refused("the name of another job", self.registry.add, spec(job_id="three"))

    def test_any_other_damage_stops_readers_and_writers(self):
        whole = self.three()
        lines = whole.splitlines(keepends=True)
        for what, data in {
            "a changed value": whole.replace(b'"expected_minutes":20', b'"expected_minutes":21', 1),
            "a lost line": b"".join(lines[:1] + lines[2:]),
            "a line twice": b"".join(lines[:2] + lines[1:]),
            "other order": b"".join([lines[0], lines[2], lines[1], lines[3]]),
            "no first line": b"".join(lines[1:]),
            "zeros": b"".join(lines[:2]) + b"\0" * 50 + b"\n",
            "a stump amid the lines": lines[0] + lines[1][:40] + lines[2],
            "another file": b'{"tokens": 1}\n',
            "nothing": b"",
            "a list": lines[0] + b"[]\n",
        }.items():
            with self.subTest(what):
                self.log.write_bytes(data)
                for call in (self.registry.state, lambda: self.registry.add(spec(job_id="four"))):
                    self.assertRaises(er.Damaged, call)
                self.assertEqual(self.log.read_bytes(), data)

    def test_a_record_with_a_right_sum_is_held_to_the_rules(self):
        whole = self.three()
        entry = {"job_id": "x", "created_at": T0, **er.entry_of(spec())}
        key = er.experiment_key(entry)
        self.log.write_bytes(whole + er.seal({"seq": 4, "event": "job", "at": T0, "key": key, "entry": entry}))
        self.assertIn("x", self.registry.state().jobs)
        for says, record in (
            ("is not that of its entry", {"event": "job", "key": "experiment-" + "0" * 64, "entry": entry}),
            ("is not to run", {"event": "job", "key": key, "entry": {**entry, "binary": {**entry["binary"], "dirty": True}}}),
            ("cannot become", {"event": "status", "job": "one", "status": "passed", "reason": None, "evidence": []}),
            ("no job `y`", {"event": "phase", "job": "y", "phase": "load"}),
            ("KeyError", {"event": "party"}), ("begins with one", {"event": "open", "schema": 1}),
        ):
            with self.subTest(says):
                if says == "is not to run":
                    record["key"] = er.experiment_key(record["entry"])
                self.log.write_bytes(whole + er.seal({"seq": 4, "at": T0, **record}))
                with self.assertRaises(er.Damaged) as caught:
                    self.registry.state()
                self.assertIn(f"line 5: ", str(caught.exception))
                self.assertIn(says, str(caught.exception))
        self.log.write_bytes(er.seal({"seq": 0, "event": "open", "schema": 2, "at": T0}))
        with self.assertRaisesRegex(er.Damaged, "its schema is 2"):
            self.registry.state()

    def test_a_full_disk_leaves_the_log_as_it_was(self):
        whole = self.three()
        pwrite, calls = os.pwrite, []

        def half(fd, data, at):
            calls.append(at)
            if len(calls) > 1:
                raise OSError(errno.ENOSPC, "No space left on device")
            return pwrite(fd, data[: len(data) // 2], at)

        for name, fake in (("pwrite", half), ("fsync", mock.Mock(side_effect=OSError(errno.EIO, "I/O error"))), ("fsync", mock.Mock(side_effect=KeyboardInterrupt))):
            with self.subTest(name), mock.patch.object(er.os, name, fake), self.assertRaises((OSError, KeyboardInterrupt)):
                self.registry.add(spec(job_id="four"))
            self.assertEqual(self.log.read_bytes(), whole)
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.registry.add(spec(job_id="four")).verdict, "run")

    def test_a_short_write_is_continued(self):
        pwrite = os.pwrite
        with mock.patch.object(er.os, "pwrite", lambda fd, data, at: pwrite(fd, data[:100], at)):
            self.registry.add(spec(job_id="one"))
        self.assertEqual(list(self.registry.state().jobs), ["one"])

    def test_a_new_log_replaces_nothing_and_a_missing_one_is_an_error(self):
        before = self.log.read_bytes()
        self.assertRaises(FileExistsError, er.Registry.create, self.log)
        self.assertEqual(self.log.read_bytes(), before)
        missing = er.Registry(self.dir / "other.jsonl")
        self.assertRaises(FileNotFoundError, missing.state)
        self.assertRaises(FileNotFoundError, missing.add, spec())
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["log.jsonl", "sparkplug"])

    def test_a_record_that_is_too_long_is_refused(self):
        before = self.log.read_bytes()
        self.refused("is longer than", self.registry.add, spec(flags={"x": "y" * er.LONGEST}))
        self.assertEqual(self.log.read_bytes(), before)

    def test_a_lock_that_is_held_is_waited_for_and_not_for_ever(self):
        impatient = er.Registry(self.log, wait=0.05)
        with self.registry.locked(write=True):
            self.refused("has held the registry", impatient.state)
            self.refused("has held the registry", impatient.add, spec())
        with self.registry.locked(write=False):
            self.assertEqual(impatient.state().jobs, {})
            self.refused("has held the registry", impatient.add, spec())
        self.assertTrue(impatient.add(spec()).go)

    def run_python(self, code, **kw):
        return subprocess.Popen([sys.executable, "-IBc", f"import sys, json; sys.path.insert(0, {str(HERE)!r}); import experiment_registry as er\n{code}", str(self.log), json.dumps(SPEC)],
                                stdout=subprocess.PIPE, text=True, **kw)

    def test_of_many_who_ask_at_once_one_is_told_to_run(self):
        code = "told = [er.Registry(sys.argv[1], wait=60).add({**json.loads(sys.argv[2]), 'flags': {'n': n}}) for n in range(5)]; print(*[t.verdict for t in told])"
        asked = [self.run_python(code) for _ in range(6)]
        answers = [p.communicate(timeout=120)[0].split() for p in asked]
        self.assertEqual([p.returncode for p in asked], [0] * 6)
        for one in zip(*answers):
            self.assertEqual(sorted(one), ["duplicate"] * 5 + ["run"])
        self.assertEqual(len(self.registry.state().jobs), 5)

    def test_what_was_answered_survives_a_kill(self):
        code = "r, n = er.Registry(sys.argv[1]), 0\nwhile True:\n    print(r.add({**json.loads(sys.argv[2]), 'flags': {'n': n}}).jobs[0], flush=True); n += 1"
        answered = []
        for _ in range(5):
            p = self.run_python(code.replace("n = er.Registry(sys.argv[1]), 0", f"n = er.Registry(sys.argv[1]), {1000 * len(answered)}"))
            with p.stdout:
                answered += [p.stdout.readline().strip() for _ in range(4)]
                p.send_signal(signal.SIGKILL)
                answered += [line.strip() for line in p.stdout if line.endswith("\n")]
            p.wait(60)
            self.assertLessEqual(set(answered), set(self.registry.state().jobs))
            self.assertTrue(self.registry.add(spec(flags={"after": len(answered)})).go)
        self.assertNotIn("", answered)


class Gates(Case):
    def setUp(self):
        super().setUp()
        self.root = self.dir / "checkout"
        self.root.mkdir()
        self.env = {"PATH": os.environ["PATH"], "HOME": str(self.dir), "LANG": "C", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
        patched = mock.patch.dict(os.environ, self.env, clear=True)  # git is asked in this process's environment
        patched.start()
        self.addCleanup(patched.stop)
        for name, text in (("a.rs", "fn a() {}"), ("b.sh", "true"), (".gitignore", "target\nignored\n")):
            (self.root / name).write_text(text)
        self.commit("init", "-q")
        self.commit("add", "-A")
        self.commit("commit", "-qm", "one")
        self.tool = self.dir / "toolc"
        self.version("1")

    def commit(self, *args):
        subprocess.run(["git", "-C", self.root, "-c", "user.name=x", "-c", "user.email=x@example.com", *args], check=True)

    def version(self, text):
        self.tool.write_text(f"#!/bin/sh\necho toolc {text}\n")
        self.tool.chmod(0o755)

    def gate(self, root=None, env={}, **changes):
        environ = {name: value for name, value in {**self.env, **env}.items() if value is not None}
        return er.gate(root or self.root, **{"command": ["cargo", "test"], "profile": "dev", "features": ["cuda"], "tools": [str(self.tool)], "environ": environ, **changes})

    def test_every_input_of_a_gate_is_in_its_key(self):
        first = self.gate()
        self.assertEqual(first, self.gate(env={"TERM": "x", "SSH_TTY": "x", "PWD": "/x"}))
        seen = {first["key"]}

        def differs(what, gate):
            self.assertNotIn(gate["key"], seen, what)
            seen.add(gate["key"])

        for change in ({"command": ["cargo", "test", "-p", "x"]}, {"command": ["cargo test"]}, {"profile": "release"}, {"features": []}, {"features": ["cuda", "x"]}, {"tools": []}, {"tools": ["no-such-tool"]}):
            differs(change, self.gate(**change))
        for env in ({"RUSTFLAGS": "-g"}, {"GRAMMAR_FUZZ": "9"}, {"SPARKPLUG_W25_BIN": "x"}, {"NEVER_HEARD_OF": "1"}, {"LANG": None}):
            differs(env, self.gate(env=env))
        self.version("2")
        differs("another version of a tool", self.gate())
        for what, change in (
            ("a changed file", lambda: (self.root / "a.rs").write_text("fn b() {}")),
            ("a new file, not tracked", lambda: (self.root / "new.rs").write_text("")),
            ("the same file, tracked", lambda: self.commit("add", "new.rs")),
            ("the same files, committed", lambda: self.commit("commit", "-qam", "two")),
            ("a program", lambda: (self.root / "b.sh").chmod(0o755)),
            ("a file that is gone", lambda: (self.root / "b.sh").unlink()),
            ("a link in its place", lambda: (self.root / "b.sh").symlink_to("a.rs")),
        ):
            change()
            differs(what, self.gate())

    def test_a_key_is_that_of_the_contents_and_not_of_the_place(self):
        other = self.dir / "other"
        subprocess.run(["git", "clone", "-q", self.root, other], check=True)
        one, two = self.gate(), self.gate(other)
        self.assertEqual(one["key"], two["key"])
        self.assertNotEqual((one["checkout"], one["target_dir"]), (two["checkout"], two["target_dir"]))
        secret = self.gate(env={"API_TOKEN": "hunter2"})
        for text in (str(self.dir), "hunter2", "API_TOKEN"):
            self.assertNotIn(text, json.dumps(secret))

    def test_a_target_directory_that_may_be_shared_gives_no_key(self):
        for name in er.TARGETS:
            self.refused("outside of the checkout", self.gate, env={name: str(self.dir / "target")})
            self.assertEqual(self.gate(env={name: "build/x"})["key"], self.gate()["key"])
            self.assertEqual(self.gate(env={name: str(self.dir / "target")}, own_target=True)["key"], self.gate()["key"])
        # What a caller says of its directory is held against what others have said.
        other = self.dir / "other"
        subprocess.run(["git", "clone", "-q", self.root, other], check=True)
        mine, theirs = (self.gate(root, env={"CARGO_TARGET_DIR": str(self.dir / "target")}, own_target=True) for root in (self.root, other))
        self.registry.record_gate(mine, mine, 0, {"test": "passed"})
        self.refused("two checkouts use this target directory", self.registry.record_gate, theirs, theirs, 0, {"test": "passed"})

    def test_a_receipt_is_of_a_gate_that_ran_on_what_its_key_says_and_passed(self):
        gate, record = self.gate(), self.registry.record_gate
        self.assertIsNone(self.registry.passed_gate(gate, self.env))
        for says, status, checks in (
            ("a check failed or none ran", 0, {}), ("a check failed or none ran", 0, {"test": "skipped"}), ("a check failed or none ran", 0, {"test": "passed", "fmt": "failed"}),
            ("whether it passed", 0, {"test": "ok"}), ("no exit status", None, {"test": "passed"}), ("no exit status", False, {"test": "passed"}),
        ):
            with self.subTest(says, checks=checks):
                self.refused("whether it passed" if not checks else says, record, gate, gate, status, checks)
        record(gate, gate, 0, {"test": "passed", "kernels": "skipped"})
        self.assertEqual(self.registry.passed_gate(gate, self.env)["checks"], {"test": "passed", "kernels": "skipped"})
        (self.root / "a.rs").write_text("fn c() {}")
        after = self.gate()
        self.assertIsNone(self.registry.passed_gate(after, self.env))
        self.refused("changed while it ran", record, gate, after, 0, {"test": "passed"})
        # A gate that both passed and failed on the same inputs is not settled by the pass, whichever came last.
        record(gate, gate, 1, {"test": "failed"})
        record(gate, gate, 0, {"test": "passed"})
        self.assertIsNone(self.registry.passed_gate(gate, self.env))

    def test_hosted_ci_gets_neither_a_key_nor_an_answer(self):
        gate = self.gate()
        self.registry.record_gate(gate, gate, 0, {"test": "passed"})
        for env in ({"CI": "true"}, {"GITHUB_ACTIONS": "true"}, {"CI": "1"}):
            self.refused("hosted CI", self.gate, env=env)
            self.refused("hosted CI", self.registry.passed_gate, gate, {**self.env, **env})
        self.assertTrue(self.registry.passed_gate(gate, {**self.env, "CI": "false"}))

    def test_what_cannot_be_known_gives_no_key(self):
        self.refused("not that of a checkout", self.gate, self.sub("sub"))
        self.refused("git rev-parse", self.gate, self.dir)
        self.refused("a command", self.gate, command=[])
        self.refused("a command", self.gate, profile="")
        self.refused("an absolute path", self.gate, command=["cargo", "test", "--manifest-path", "/x/Cargo.toml"])
        self.tool.write_text("#!/bin/sh\nexit 1\n")
        self.refused("does not tell its version", self.gate)
        self.version("1")
        os.mkfifo(self.root / "pipe")
        self.commit("rm", "-q", "--cached", "a.rs")
        (self.root / "a.rs").unlink()
        self.gate()  # git lists no pipe that it does not track
        (self.root / "b.sh").unlink()
        os.mkfifo(self.root / "b.sh")
        self.refused("neither a file nor a link", self.gate)

    def sub(self, name):
        path = self.root / name
        path.mkdir()
        return path


class CommandLine(Case):
    def call(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = er.main([str(a) for a in args])
        return status, out.getvalue(), err.getvalue()

    def file(self, name, content):
        (self.dir / name).write_text(content if isinstance(content, str) else json.dumps(content))
        return self.dir / name

    def test_no_command_writes(self):
        job = self.ran("passed")
        a = self.file("a.json", spec())
        with open(self.log, "ab") as f:
            f.write(b'{"torn')
        before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.dir.iterdir()}
        for args in (["key", a], ["plan", a], ["plan", "--store", self.log, a], ["list", "--store", self.log], ["list", "--json", "--store", self.log], ["check", "--store", self.log, "--evidence", self.dir]):
            with self.subTest(args[0]), mock.patch.object(er.Registry, "change", side_effect=AssertionError("it writes")):
                status, out, err = self.call(*args)
                self.assertEqual((status, err), (int("--store" in args and args[0] == "plan"), ""), out)
        self.assertEqual({p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.dir.iterdir()}, before)
        self.assertIn(job, out + self.call("list", "--store", self.log)[1])

    def test_a_plan_sees_the_specs_before_it(self):
        self.ran("negative")
        files = [self.file(f"{n}.json", s) for n, s in enumerate((spec(), spec(replicate=2), spec(replicate=2), spec(seeds=[5]), spec(binary__commit=B), spec(tree="x"), '{"commit": 1, "commit": 2}', '{"a'))]
        status, out, _ = self.call("plan", "--store", self.log, *files)
        self.assertEqual(status, 1)
        found = [line.partition(": ")[2].partition(":")[0] for line in out.splitlines() if not line.startswith(" ")]
        self.assertEqual(found, ["negative, not to run", "replicate, to run", "duplicate, not to run", "run, to run", "stale, not to run", "refused", "refused", "refused"])
        self.assertIn("no success with other seeds", out)
        self.assertIn("two values for `commit`", out)
        self.assertEqual(self.call("plan", files[0], files[1])[0], 0)

    def test_a_list_has_every_field_of_an_entry(self):
        job = self.ran("negative")
        live = self.registry.add(spec(replicate=2)).jobs[0]
        status, out, _ = self.call("list", "--json", "--store", self.log)
        entries = [json.loads(line) for line in out.splitlines()]
        self.assertEqual([(e["job_id"], e["status"]) for e in entries], [(job, "negative"), (live, "queued")])
        self.assertLessEqual({"job_id", "commit", "artifact_digest", "binary_digest", "protocol", "flags", "seeds", "required_memory_gib", "required_disk_gib", "class", "expected_minutes", "created_at", "status"}, set(entries[0]))
        out = self.call("list", "--live", "--store", self.log)[1]
        self.assertIn(live, out)
        self.assertNotIn(job, out)

    def test_a_file_that_is_missing_or_damaged_is_said(self):
        for args in (["list", "--store", self.dir / "none"], ["plan", "--store", self.dir / "none", self.file("a.json", spec())], ["key", self.dir / "none.json"], ["list", "--store", self.file("x", "{}\n")]):
            status, out, err = self.call(*args)
            self.assertEqual((status, out), (1, ""))
            self.assertTrue(err.startswith("experiment_registry: "), err)
        job = self.ran("passed")
        self.assertEqual(self.call("check", "--store", self.log)[:2], (0, "4 records are whole; the evidence was not read (--evidence)\n"))
        (self.dir / f"{job}.json").unlink()
        self.assertEqual(self.call("check", "--store", self.log, "--evidence", self.dir)[:2], (1, f"{job}: evidence `{job}.json` is not there\n"))

    def test_the_key_of_a_gate_from_a_shell(self):
        env = {name: value for name, value in os.environ.items() if name not in ("CI", "GITHUB_ACTIONS", *er.TARGETS)}
        command = [sys.executable, "-IB", HERE / "experiment_registry.py", "gate-key", "--profile", "dev", "--features", "b,a", "--", "cargo", "test", "--", "--nocapture"]
        root = self.dir / "checkout"
        root.mkdir()
        for args in (["init", "-q"], ["-c", "user.name=x", "-c", "user.email=x@example.com", "commit", "--allow-empty", "-qm", "one"]):
            subprocess.run(["git", "-C", root, *args], check=True)
        done = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        identity = json.loads(done.stdout)["identity"]
        self.assertEqual((identity["command"], identity["features"]), (["cargo", "test", "--", "--nocapture"], ["a", "b"]))
        done = subprocess.run(command, cwd=root, env={**env, "CI": "true"}, capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stdout), (1, ""))
        self.assertIn("hosted CI", done.stderr)


if __name__ == "__main__":
    unittest.main()
