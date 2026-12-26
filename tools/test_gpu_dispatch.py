#!/usr/bin/env python3
"""CPU-only tests for the sprint dispatch prototype."""

import io
import json
import subprocess
import sys
import threading
import unittest
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

from sprint import gpu_dispatch as dispatch


NOW = dispatch.utc_time("2026-01-02T03:00:00Z")
CAPACITY = dispatch.Capacity(memory_gib=80, disk_gib=160)
SCRIPT = Path(dispatch.__file__)


def manifest(job_id="job", *, seed=1, job_class="screen", minutes=5, age=0, **changes):
    raw = {
        "job_id": job_id, "commit": "a" * 40, "artifact_digest": "sha256:" + "b" * 64,
        "binary_digest": "sha256:" + "c" * 64, "protocol": "trial-v1",
        "flags": {"--tokens": "32", "--fixed": None}, "seeds": [seed],
        "required_memory_gib": 60, "required_disk_gib": 142, "class": job_class,
        "expected_minutes": minutes,
        "created_at": dispatch.utc_text(NOW - timedelta(minutes=age)), "status": "queued",
    }
    return {**raw, **changes}


def snapshot(*jobs):
    return json.dumps({"schema_version": 1, "jobs": jobs}).encode()


def load(*jobs):
    return dispatch.load_snapshot(io.BytesIO(snapshot(*jobs)))


def statuses(records):
    return {record.job_id: (record.status, record.reason) for record in records}


class ManifestTests(unittest.TestCase):
    def test_canonical_flags_and_seeds(self):
        job, = load(manifest(seeds=[9, 0, (1 << 64) - 1]))
        self.assertEqual(job.flags, (("--fixed", None), ("--tokens", "32")))
        self.assertEqual(job.seeds, (0, 9, (1 << 64) - 1))

    def test_rejects_duplicate_ids_and_duplicate_workload_under_another_id(self):
        with self.assertRaisesRegex(dispatch.ManifestError, r"jobs\[1\]: duplicate job_id"):
            load(manifest(seed=1), manifest(seed=2))
        with self.assertRaisesRegex(dispatch.ManifestError, r"jobs\[1\]: duplicate workload"):
            load(manifest("first", seeds=[1, 2]),
                 manifest("second", seeds=[2, 1], flags={"--fixed": None, "--tokens": "32"}, status="succeeded"))

    def test_rejects_unsafe_multitype_and_missing_fields(self):
        cases = (
            ({"job_id": "../other"}, "invalid job_id"),
            ({"protocol": "$(anything)"}, "invalid protocol"),
            ({"commit": "aaaaaa"}, "invalid commit"),
            ({"artifact_digest": "b" * 64}, "invalid artifact_digest"),
            ({"binary_digest": "sha256:" + "C" * 64}, "invalid binary_digest"),
            ({"flags": {"--bad name": "1"}}, "invalid flag name"),
            ({"flags": {"--tokens": "1;anything"}}, "invalid flag value"),
            ({"flags": {"--tokens": "--other"}}, "invalid flag value"),
            ({"flags": {"--tokens": "dir/file"}}, "invalid flag value"),
            ({"flags": {"--tokens": "42\n"}}, "invalid flag value"),
            ({"flags": {"--tokens": True}}, "invalid flag value"),
            ({"flags": ["--fixed"]}, "flags must be an object"),
            ({"seeds": []}, "nonempty array"),
            ({"seeds": [True]}, "unsigned 64-bit"),
            ({"seeds": [1 << 64]}, "unsigned 64-bit"),
            ({"seeds": [1, 1]}, "duplicate seed"),
            ({"required_memory_gib": False}, "invalid required_memory_gib"),
            ({"required_disk_gib": -1}, "invalid required_disk_gib"),
            ({"expected_minutes": 1.5}, "invalid expected_minutes"),
            ({"created_at": "2026-02-31T03:00:00Z"}, "expected a UTC timestamp"),
            ({"created_at": "2026-01-02T03:00:00+00:00"}, "expected a UTC timestamp"),
            ({"class": "quick"}, "invalid class or status"),
            ({"status": "ready"}, "invalid class or status"),
            ({"command": "anything"}, "expected exactly the v1 job fields"),
        )
        for changes, reason in cases:
            with self.subTest(changes=changes), self.assertRaisesRegex(dispatch.ManifestError, reason):
                load(manifest(**changes))
        raw = manifest()
        del raw["seeds"]
        with self.assertRaisesRegex(dispatch.ManifestError, "expected exactly the v1 job fields"):
            load(raw)

    def test_rejects_entire_malformed_or_ambiguous_snapshot(self):
        cases = (
            (b"\xff", "invalid UTF-8 JSON"),
            (b"[", "invalid UTF-8 JSON"),
            (b"{" + b" " * dispatch.MAX_SNAPSHOT_BYTES, "snapshot exceeds 1 MiB"),
            (b'{"schema_version":true,"jobs":[]}', "expected schema_version 1"),
            (b'{"schema_version":1,"jobs":[],"jobs":[]}', "duplicate JSON key"),
            (snapshot(manifest()).replace(b'"--fixed": null', b'"--fixed": null, "--fixed": "1"'), "duplicate JSON key"),
        )
        for data, reason in cases:
            with self.subTest(reason=reason), self.assertRaisesRegex(dispatch.ManifestError, reason):
                dispatch.load_snapshot(io.BytesIO(data))


class PlanningTests(unittest.TestCase):
    def plan(self, *raw_jobs, now=NOW, reservation=None, capacity=CAPACITY):
        return dispatch.plan(load(*raw_jobs), now=now, capacity=capacity, reservation=reservation)

    def test_shortest_screen_then_falls_back_to_confirm_and_orders_output_by_id(self):
        confirm = manifest("confirm", seed=1, job_class="confirm", minutes=1, age=100)
        long = manifest("long", seed=2, minutes=10)
        short = manifest("short", seed=3, minutes=5)
        records = self.plan(short, confirm, long)
        self.assertEqual([record.job_id for record in records], ["confirm", "long", "short"])
        self.assertEqual(statuses(records), {
            "confirm": ("deferred", "behind_selected_job"), "long": ("deferred", "behind_selected_job"),
            "short": ("planned", None),
        })
        self.assertEqual(records, self.plan(long, short, confirm))
        self.assertEqual(statuses(self.plan(confirm))["confirm"], ("planned", None))
        self.assertTrue(all(record.started_at is None and record.ended_at is None for record in records))

    def test_aged_confirm_and_screen_use_fifo_with_job_id_as_tiebreaker(self):
        fresh = manifest("fresh", seed=1, minutes=1, age=1)
        confirm = manifest("a-confirm", seed=2, job_class="confirm", age=120)
        screen = manifest("b-screen", seed=3, age=120)
        records = self.plan(fresh, screen, confirm)
        self.assertEqual(statuses(records)["a-confirm"], ("planned", None))
        self.assertEqual(records[0].wait_seconds, 7200)
        before = self.plan(fresh, screen, confirm, now=NOW - timedelta(seconds=1))
        self.assertEqual(statuses(before)["fresh"], ("planned", None))
        oldest = manifest("z-oldest", seed=4, minutes=60, age=121)
        self.assertEqual(statuses(self.plan(fresh, confirm, oldest))["z-oldest"], ("planned", None))

    def test_capacity_future_and_completed_jobs(self):
        records = self.plan(
            manifest("mem", seed=1, required_memory_gib=81),
            manifest("disk", seed=2, required_disk_gib=161),
            manifest("both", seed=3, required_memory_gib=81, required_disk_gib=161),
            manifest("future", seed=4, age=-1),
            manifest("done", seed=5, status="succeeded"),
            manifest("fits", seed=6, required_memory_gib=80, required_disk_gib=160),
        )
        self.assertEqual(statuses(records), {
            "mem": ("deferred", "insufficient_memory"), "disk": ("deferred", "insufficient_disk"),
            "both": ("deferred", "insufficient_memory_and_disk"), "future": ("deferred", "created_in_future"),
            "done": ("skipped", "manifest_succeeded"), "fits": ("planned", None),
        })
        self.assertIsNone(next(record for record in records if record.job_id == "done").wait_seconds)

    def test_unresolved_attempt_defers_queue_even_when_capacity_is_available(self):
        for status in dispatch.IN_FLIGHT:
            with self.subTest(status=status):
                records = self.plan(manifest("active", seed=1, status=status), manifest("candidate", seed=2))
                self.assertEqual(statuses(records), {
                    "active": ("skipped", f"manifest_{status}"),
                    "candidate": ("deferred", "snapshot_has_unresolved_attempt"),
                })

    def test_half_open_reservation_protects_soak_and_allows_exact_fit(self):
        reservation = dispatch.Reservation(NOW + timedelta(minutes=5), NOW + timedelta(minutes=35))
        fits = manifest("fits", seed=1, minutes=5, age=5)
        crosses = manifest("crosses", seed=2, minutes=6, age=180)
        soak = manifest("soak", seed=3, job_class="soak", minutes=30, age=5)
        before = statuses(self.plan(fits, crosses, soak, reservation=reservation))
        self.assertEqual(before, {
            "crosses": ("deferred", "reserved_for_soak"), "fits": ("planned", None),
            "soak": ("deferred", "outside_soak_reservation"),
        })
        active = statuses(self.plan(fits, crosses, soak, now=reservation.start, reservation=reservation))
        self.assertEqual(active["soak"], ("planned", None))
        self.assertEqual(active["crosses"], ("deferred", "reserved_for_soak"))
        late = statuses(self.plan(fits, soak, now=reservation.start + timedelta(seconds=1), reservation=reservation))
        self.assertEqual(late, {"fits": ("deferred", "reserved_for_soak"),
                                "soak": ("deferred", "soak_exceeds_remaining_window")})
        after = statuses(self.plan(fits, soak, now=reservation.end, reservation=reservation))
        self.assertEqual(after, {"fits": ("planned", None), "soak": ("deferred", "outside_soak_reservation")})
        self.assertEqual(statuses(self.plan(soak))["soak"], ("deferred", "outside_soak_reservation"))


@contextmanager
def fake_lease(lock):
    acquired = lock.acquire(blocking=False)
    try:
        yield acquired
    finally:
        if acquired:
            lock.release()


class SimulationTests(unittest.TestCase):
    def test_held_lease_defers_without_releasing_holder_or_calling_worker(self):
        jobs = load(manifest("first", seed=1), manifest("second", seed=2))
        lock = threading.Lock()
        called = []
        with lock:
            records = dispatch.simulate_one(jobs, clock=lambda: NOW, capacity=CAPACITY,
                                            fake_lease=fake_lease(lock), fake_worker=called.append)
            self.assertTrue(lock.locked())
        self.assertEqual(called, [])
        self.assertEqual(statuses(records), {job.job_id: ("deferred", "lock_busy") for job in jobs})
        self.assertTrue(all(record.started_at is None and record.ended_at is None for record in records))

    def test_holds_lease_through_overrun_and_records_simulated_timeline(self):
        lock = threading.Lock()
        time = NOW
        jobs = load(manifest(age=10, minutes=5), manifest("soak", seed=2, job_class="soak", minutes=5))
        reservation = dispatch.Reservation(NOW + timedelta(minutes=5), NOW + timedelta(minutes=10))
        contested = []
        started = []

        def clock():
            return time

        def worker(job):
            nonlocal time
            started.append(job.job_id)
            for elapsed in (5, 11):
                time = NOW + timedelta(minutes=elapsed)
                contested.append(statuses(dispatch.simulate_one(
                    jobs, clock=clock, capacity=CAPACITY, fake_lease=fake_lease(lock), fake_worker=worker,
                    reservation=reservation,
                )))
            return 0

        record, soak = dispatch.simulate_one(jobs, clock=clock, capacity=CAPACITY,
                                             fake_lease=fake_lease(lock), fake_worker=worker, reservation=reservation)
        self.assertEqual(started, ["job"])
        self.assertFalse(lock.locked())
        self.assertEqual(soak.reason, "outside_soak_reservation")
        self.assertEqual(contested[0]["soak"], ("deferred", "lock_busy"))
        self.assertEqual(contested[1]["job"], ("deferred", "lock_busy"))
        self.assertEqual((record.wait_seconds, record.started_at, record.ended_at, record.status, record.reason),
                         (600, "2026-01-02T03:00:00Z", "2026-01-02T03:11:00Z", "succeeded", None))

    def test_worker_failure_is_recorded_and_lease_released(self):
        jobs = load(manifest())

        def raises(_job):
            raise RuntimeError("sensitive detail")

        for worker, reason in ((lambda job: 1, "fake_worker_failed"), (raises, "fake_worker_error")):
            with self.subTest(reason=reason):
                lock = threading.Lock()
                record, = dispatch.simulate_one(jobs, clock=lambda: NOW, capacity=CAPACITY,
                                                fake_lease=fake_lease(lock), fake_worker=worker)
                self.assertEqual((record.status, record.reason), ("failed", reason))
                self.assertEqual(record.started_at, "2026-01-02T03:00:00Z")
                self.assertEqual(record.ended_at, "2026-01-02T03:00:00Z")
                self.assertFalse(lock.locked())


class CliTests(unittest.TestCase):
    def cli(self, data, *args):
        return subprocess.run(
            [sys.executable, "-IB", str(SCRIPT), "--available-memory-gib", "80",
             "--available-disk-gib", "160", "--now", dispatch.utc_text(NOW), *args],
            input=data, capture_output=True, check=False,
        )

    def test_cli_only_plans_and_records_audit_fields(self):
        result = self.cli(snapshot(manifest(age=5)))
        self.assertEqual((result.returncode, result.stderr), (0, b""))
        self.assertEqual(json.loads(result.stdout), {
            "mode": "dry_run", "status": "evaluated", "reason": None,
            "decisions": [{"job_id": "job", "observed_at": dispatch.utc_text(NOW), "wait_seconds": 300,
                           "status": "planned", "reason": None, "started_at": None, "ended_at": None}],
        })
        unknown = self.cli(snapshot(manifest()), "--execute")
        self.assertEqual((unknown.returncode, unknown.stdout), (2, b""))

    def test_cli_refuses_entire_batch_and_invalid_reservation(self):
        valid = manifest()
        invalid = manifest("other", seed=2, protocol="unexpected\ninput")
        cases = (
            (self.cli(snapshot(valid, invalid)), "jobs[1]: invalid protocol"),
            (self.cli(snapshot(valid), "--soak-start", dispatch.utc_text(NOW)), "a reservation requires both soak timestamps"),
            (self.cli(snapshot(valid), "--soak-start", dispatch.utc_text(NOW), "--soak-end", dispatch.utc_text(NOW)),
             "soak end must follow soak start"),
        )
        for result, reason in cases:
            with self.subTest(reason=reason):
                self.assertEqual((result.returncode, result.stderr), (2, b""))
                self.assertEqual(json.loads(result.stdout), {
                    "mode": "dry_run", "status": "refused", "reason": reason, "decisions": [],
                })


if __name__ == "__main__":
    unittest.main()
