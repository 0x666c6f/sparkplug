#!/usr/bin/env python3
"""Plan one GPU dispatch from a versioned JSON snapshot on stdin."""

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import BinaryIO, Callable, ContextManager


MAX_SNAPSHOT_BYTES = 1 << 20
MAX_JOB_NUMBER = (1 << 31) - 1
AGE_AFTER = timedelta(hours=2)
JOB_FIELDS = frozenset({
    "job_id", "commit", "artifact_digest", "binary_digest", "protocol", "flags",
    "seeds", "required_memory_gib", "required_disk_gib", "class", "expected_minutes",
    "created_at", "status",
})
JOB_CLASSES = ("screen", "confirm", "soak")
IN_FLIGHT = ("claimed", "running", "interrupted")
JOB_STATUSES = ("queued", *IN_FLIGHT, "succeeded", "failed", "cancelled")
IDENTIFIER = r"[a-z0-9][a-z0-9_-]{0,63}"
DIGEST = r"sha256:[0-9a-f]{64}"


class ManifestError(ValueError):
    """The snapshot cannot be scheduled."""


@dataclass(frozen=True)
class Job:
    job_id: str
    commit: str
    artifact_digest: str
    binary_digest: str
    protocol: str
    flags: tuple[tuple[str, str | None], ...]
    seeds: tuple[int, ...]
    required_memory_gib: int
    required_disk_gib: int
    job_class: str
    expected_minutes: int
    created_at: datetime
    status: str

    @property
    def duration(self):
        return timedelta(minutes=self.expected_minutes)


@dataclass(frozen=True)
class Capacity:
    memory_gib: int
    disk_gib: int


@dataclass(frozen=True)
class Reservation:
    start: datetime
    end: datetime


@dataclass(frozen=True)
class Decision:
    job_id: str
    observed_at: str
    wait_seconds: int | None
    status: str
    reason: str | None
    started_at: str | None = None
    ended_at: str | None = None


def utc_time(value):
    if token(value, r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z"):
        try:
            return datetime.fromisoformat(value.removesuffix("Z")).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    raise ManifestError("expected a UTC timestamp in YYYY-MM-DDTHH:MM:SSZ form")


def utc_text(value):
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ManifestError("duplicate JSON key")
        fields[key] = value
    return fields


def token(value, pattern):
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def parse_job(raw):
    if not isinstance(raw, dict) or raw.keys() != JOB_FIELDS:
        raise ManifestError("expected exactly the v1 job fields")
    patterns = {"job_id": IDENTIFIER, "protocol": IDENTIFIER, "commit": r"[0-9a-f]{40}",
                "artifact_digest": DIGEST, "binary_digest": DIGEST}
    for field, pattern in patterns.items():
        if not token(raw[field], pattern):
            raise ManifestError(f"invalid {field}")
    if raw["class"] not in JOB_CLASSES or raw["status"] not in JOB_STATUSES:
        raise ManifestError("invalid class or status")
    for field in ("required_memory_gib", "required_disk_gib", "expected_minutes"):
        if type(raw[field]) is not int or not 1 <= raw[field] <= MAX_JOB_NUMBER:
            raise ManifestError(f"invalid {field}")

    flags = raw["flags"]
    if not isinstance(flags, dict):
        raise ManifestError("flags must be an object")
    for name, value in flags.items():
        if not token(name, r"--[a-z][a-z0-9-]{0,62}"):
            raise ManifestError("invalid flag name")
        if value is not None and not token(value, r"(?:[A-Za-z0-9]|-[0-9])[A-Za-z0-9_.+,-]{0,126}"):
            raise ManifestError("invalid flag value")

    seeds = raw["seeds"]
    if not isinstance(seeds, list) or not seeds or any(type(seed) is not int or not 0 <= seed < 1 << 64 for seed in seeds):
        raise ManifestError("seeds must be a nonempty array of unsigned 64-bit integers")
    if len(set(seeds)) != len(seeds):
        raise ManifestError("duplicate seed")

    return Job(
        raw["job_id"], raw["commit"], raw["artifact_digest"], raw["binary_digest"], raw["protocol"],
        tuple(sorted(flags.items())), tuple(sorted(seeds)), raw["required_memory_gib"], raw["required_disk_gib"],
        raw["class"], raw["expected_minutes"], utc_time(raw["created_at"]), raw["status"],
    )


def load_snapshot(stream: BinaryIO) -> tuple[Job, ...]:
    """Validate the entire snapshot before exposing any job to the scheduler."""
    data = stream.read(MAX_SNAPSHOT_BYTES + 1)
    if len(data) > MAX_SNAPSHOT_BYTES:
        raise ManifestError("snapshot exceeds 1 MiB")
    try:
        snapshot = json.loads(data.decode("utf-8"), object_pairs_hook=unique_fields)
    except ManifestError:
        raise
    except (ValueError, RecursionError) as error:
        raise ManifestError("invalid UTF-8 JSON snapshot") from error
    if (not isinstance(snapshot, dict) or snapshot.keys() != {"schema_version", "jobs"}
            or type(snapshot["schema_version"]) is not int or snapshot["schema_version"] != 1
            or not isinstance(snapshot["jobs"], list)):
        raise ManifestError("expected schema_version 1 and a jobs array")

    jobs = []
    job_ids = set()
    workloads = set()
    for index, raw in enumerate(snapshot["jobs"]):
        try:
            job = parse_job(raw)
            workload = (job.commit, job.artifact_digest, job.binary_digest, job.protocol, job.flags, job.seeds)
            if job.job_id in job_ids:
                raise ManifestError("duplicate job_id")
            if workload in workloads:
                raise ManifestError("duplicate workload")
        except ManifestError as error:
            raise ManifestError(f"jobs[{index}]: {error}") from error
        job_ids.add(job.job_id)
        workloads.add(workload)
        jobs.append(job)
    return tuple(jobs)


def defer_reason(job, now, capacity, reservation, in_flight):
    if in_flight:
        return "snapshot_has_unresolved_attempt"
    if job.created_at > now:
        return "created_in_future"
    memory_short = job.required_memory_gib > capacity.memory_gib
    disk_short = job.required_disk_gib > capacity.disk_gib
    if memory_short and disk_short:
        return "insufficient_memory_and_disk"
    if memory_short:
        return "insufficient_memory"
    if disk_short:
        return "insufficient_disk"

    in_reservation = reservation is not None and reservation.start <= now < reservation.end
    if job.job_class == "soak":
        if not in_reservation:
            return "outside_soak_reservation"
        if job.duration > reservation.end - now:
            return "soak_exceeds_remaining_window"
    elif in_reservation:
        return "reserved_for_soak"
    elif reservation is not None and now < reservation.start and job.duration > reservation.start - now:
        return "reserved_for_soak"
    return None


def priority(job, now):
    if job.job_class == "soak" or now - job.created_at >= AGE_AFTER:
        return (0, 0, job.created_at, job.job_id)
    if job.job_class == "screen":
        return (1, job.expected_minutes, job.created_at, job.job_id)
    return (2, 0, job.created_at, job.job_id)


def plan(
    jobs: tuple[Job, ...], *, now: datetime, capacity: Capacity, reservation: Reservation | None = None,
) -> list[Decision]:
    """Pick at most one job from a validated snapshot for a single device."""
    records = []
    eligible = []
    observed_at = utc_text(now)
    in_flight = any(job.status in IN_FLIGHT for job in jobs)
    for job in sorted(jobs, key=lambda job: job.job_id):
        if job.status != "queued":
            records.append(Decision(job.job_id, observed_at, None, "skipped", f"manifest_{job.status}"))
            continue
        wait = max(0, int((now - job.created_at).total_seconds()))
        reason = defer_reason(job, now, capacity, reservation, in_flight)
        if reason is None:
            eligible.append(job)
            reason = "behind_selected_job"
        records.append(Decision(job.job_id, observed_at, wait, "deferred", reason))

    if eligible:
        selected = min(eligible, key=lambda job: priority(job, now))
        return [replace(record, status="planned", reason=None) if record.job_id == selected.job_id else record
                for record in records]
    return records


def simulate_one(
    jobs: tuple[Job, ...], *, clock: Callable[[], datetime], capacity: Capacity,
    fake_lease: ContextManager[bool], fake_worker: Callable[[Job], int], reservation: Reservation | None = None,
) -> list[Decision]:
    """Exercise a single snapshot with an injected nonblocking lease and worker."""
    with fake_lease as acquired:
        start = clock()
        records = plan(jobs, now=start, capacity=capacity, reservation=reservation)
        if not acquired:
            return [replace(record, status="deferred", reason="lock_busy")
                    if record.status == "planned" or record.reason == "behind_selected_job" else record
                    for record in records]
        for index, record in enumerate(records):
            if record.status != "planned":
                continue
            job = next(job for job in jobs if job.job_id == record.job_id)
            try:
                status_code = fake_worker(job)
                reason = None if status_code == 0 else "fake_worker_failed"
            except Exception:
                reason = "fake_worker_error"
            records[index] = replace(
                record, status="succeeded" if reason is None else "failed", reason=reason,
                started_at=utc_text(start), ended_at=utc_text(clock()),
            )
            break
        return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available-memory-gib", required=True, type=int)
    parser.add_argument("--available-disk-gib", required=True, type=int)
    parser.add_argument("--now", help="UTC clock override for replay")
    parser.add_argument("--soak-start", help="start of the UTC soak reservation")
    parser.add_argument("--soak-end", help="end of the UTC soak reservation")
    args = parser.parse_args(argv)
    report = {"mode": "dry_run", "status": "evaluated", "reason": None, "decisions": []}
    try:
        capacity = Capacity(args.available_memory_gib, args.available_disk_gib)
        if capacity.memory_gib < 0 or capacity.disk_gib < 0:
            raise ManifestError("available resources must be nonnegative")
        reservation = None
        if args.soak_start is not None or args.soak_end is not None:
            if args.soak_start is None or args.soak_end is None:
                raise ManifestError("a reservation requires both soak timestamps")
            reservation = Reservation(utc_time(args.soak_start), utc_time(args.soak_end))
            if reservation.start >= reservation.end:
                raise ManifestError("soak end must follow soak start")
        jobs = load_snapshot(sys.stdin.buffer)
        now = utc_time(args.now) if args.now is not None else datetime.now(timezone.utc).replace(microsecond=0)
        report["decisions"] = [asdict(record) for record in plan(jobs, now=now, capacity=capacity, reservation=reservation)]
    except (ManifestError, OSError) as error:
        reason = str(error) if isinstance(error, ManifestError) else "cannot read manifest stdin"
        report.update(status="refused", reason=reason)
    print(json.dumps(report))
    return 2 if report["status"] == "refused" else 0


if __name__ == "__main__":
    sys.exit(main())
