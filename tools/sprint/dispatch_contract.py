"""File-backed claim/intent contract for an isolated dispatcher ledger.

The API records control-plane intent only. It never grants launch authority or
opens a device lock. Its observer must return fresh, trusted host evidence.
"""

from dataclasses import dataclass
import hashlib

import experiment_registry as ledger
import gpu_dispatch as dispatch

VERSION = 1
LOG_SCHEMA = 2  # independent of experiment key schema, which stays at v1
GIB = 1 << 30
PHASES = ("load", "warmup", "execute")


@dataclass(frozen=True)
class Peak:
    experiment_key: str
    load: int | None
    warmup: int | None
    execute: int | None
    observed_load_min: int = 0


@dataclass(frozen=True)
class Sample:
    now: str
    policy_epoch: int
    memory_bytes: int
    disk_bytes: int
    peaks: tuple[Peak, ...]
    reservation: dispatch.Reservation | None = None


@dataclass(frozen=True)
class Proposal:
    version: int
    revision: int
    job: str
    experiment_key: str
    replicate: int
    observed_at: str
    policy_epoch: int


@dataclass(frozen=True)
class Receipt:
    event: str
    job: str
    attempt: str | None
    replayed: bool
    resolution: str | None = None


@dataclass(frozen=True)
class LedgerWitness:
    """Local file identity and the exact synced prefix retained by the caller."""

    device: int
    inode: int
    size: int
    digest: str


def need(condition, reason):
    if not condition:
        raise ledger.Refused(reason)


def scheduling_row(entry, *, created_at):
    # The validated canonical registry entry owns flags and identity. The
    # planner takes only scheduling data; its v1 tuple dedup is not used here.
    fields = ("job_id", "commit", "artifact_digest", "binary_digest", "seeds",
              "required_memory_gib", "required_disk_gib", "class", "expected_minutes")
    try:
        return dispatch.parse_job({**{name: entry[name] for name in fields}, "protocol": "registry-v2",
                                   "flags": {}, "created_at": created_at, "status": "queued"})
    except (dispatch.ManifestError, KeyError) as error:
        raise ledger.Refused("entry cannot be scheduled by this contract") from error


def peak_refusal(entry, key, sample, peaks):
    if sample.memory_bytes < 60 * GIB:
        return "host memory floor"
    if sample.disk_bytes < 142 * GIB:
        return "host disk floor"
    if entry["protocol"]["name"] == "exact-374" and sample.memory_bytes < 118 * GIB:
        return "exact protocol baseline"
    evidence = peaks.get(key)
    if evidence is None:
        return "missing phase evidence"
    amounts = tuple(getattr(evidence, phase) for phase in PHASES)
    if any(type(amount) is not int or amount < 0 for amount in (*amounts, evidence.observed_load_min)):
        return "unknown phase bound"
    if evidence.load < evidence.observed_load_min:
        return "phase bound below observation"
    if sample.memory_bytes - max(amounts) < 60 * GIB:
        return "projected memory floor"
    return None


def selection(state, sample, *, target=None, intent_job=None):
    need(isinstance(sample, Sample), "missing resource or clock sample")
    need(all(type(n) is int and n >= 0 for n in (sample.policy_epoch, sample.memory_bytes, sample.disk_bytes)),
         "invalid resource sample")
    try:
        now = dispatch.utc_time(sample.now)
    except dispatch.ManifestError as error:
        raise ledger.Refused("invalid observation clock") from error
    need(isinstance(sample.peaks, tuple) and all(isinstance(p, Peak) and isinstance(p.experiment_key, str)
                                                  for p in sample.peaks), "invalid peak evidence")
    peaks = {peak.experiment_key: peak for peak in sample.peaks}
    need(len(peaks) == len(sample.peaks), "duplicate phase evidence")
    window = sample.reservation
    if window is not None:
        need(isinstance(window, dispatch.Reservation) and window.start.tzinfo is not None
             and window.end.tzinfo is not None and window.start < window.end, "invalid reservation")
    jobs = []
    for name, job in state.jobs.items():
        if job["key"] in state.futile or job["status"] != "queued":
            continue
        refusal = peak_refusal(job["entry"], job["key"], sample, peaks)
        if refusal:
            need(name != target, refusal)
            continue
        if name in state.active and name != intent_job:
            continue
        jobs.append(scheduling_row(job["entry"], created_at=job["entry"]["created_at"]))
    capacity = dispatch.Capacity(sample.memory_bytes // GIB, sample.disk_bytes // GIB)
    return next((decision.job_id for decision in dispatch.plan(tuple(jobs), now=now, capacity=capacity,
                                                               reservation=window)
                 if decision.status == "planned"), None)


class DispatchState(ledger.State):
    schema = LOG_SCHEMA
    strict = True

    def __init__(self):
        super().__init__()
        self.active = {}
        self.operations = {}
        self.futile = set()

    def apply_event(self, record):
        event = record["event"]
        if event == "job":
            ledger.fields(record, ("event", "at", "key", "entry"), where="dispatch job")
            need(record["key"] not in self.futile, "experiment futile")
            scheduling_row(record["entry"], created_at=record["entry"]["created_at"])
            super().apply_event(record)
            return
        parameters = {
            "claim": ("key", "replicate", "actor", "revision", "observed_at", "policy_epoch", "validated_at"),
            "intent": ("actor", "attempt", "validated_at", "revision", "policy_epoch"),
            "recover": ("attempt", "resolution"),
            "futility": ("reason",),
        }
        need(event in parameters, "unsupported dispatch event")
        ledger.fields(record, ("event", "at", "op", "job", *parameters[event]), where="dispatch event")
        op, name = record["op"], record["job"]
        need(ledger.fits(ledger.NAME, op) and op not in self.operations, "duplicate or invalid operation ID")
        job = self.job(name)
        active = self.active.get(name)
        attempt = record.get("attempt")
        if event == "claim":
            need(not self.active and job["status"] == "queued", "admission held")
            need(job["key"] not in self.futile, "experiment futile")
            need((record["key"], record["replicate"]) == (job["key"], job["entry"]["replicate"])
                 and type(record["replicate"]) is int, "run identity mismatch")
            need(type(record["revision"]) is int and record["revision"] == self.records, "stale revision")
            need(ledger.is_time(record["observed_at"]) and ledger.is_time(record["validated_at"])
                 and record["observed_at"] <= record["validated_at"], "invalid validation clock")
            need(type(record["policy_epoch"]) is int and record["policy_epoch"] >= 0, "invalid policy epoch")
            need(ledger.fits(ledger.NAME, record["actor"]), "invalid claimant")
            self.active[name] = {"attempt": op, "actor": record["actor"], "phase": "claimed",
                                 "validated_at": record["validated_at"], "policy_epoch": record["policy_epoch"]}
        elif event == "intent":
            need(active and active["attempt"] == attempt, "stale attempt ID")
            need(active["actor"] == record["actor"] and active["phase"] == "claimed", "intent refused")
            need(job["key"] not in self.futile, "experiment futile")
            need(ledger.is_time(record["validated_at"]) and record["validated_at"] >= active["validated_at"],
                 "clock moved backwards")
            need(type(record["revision"]) is int and record["revision"] == self.records, "stale intent revision")
            need(type(record["policy_epoch"]) is int and record["policy_epoch"] == active["policy_epoch"],
                 "intent policy mismatch")
            active["phase"] = "intent"
        elif event == "recover":
            need(active and active["attempt"] == attempt, "stale attempt ID")
            resolution = "queued" if active["phase"] == "claimed" else "interrupted"
            need(record["resolution"] == resolution, "invalid recovery resolution")
            if resolution == "queued":
                del self.active[name]
            else:
                active["phase"] = "interrupted"
        else:
            reason = record["reason"]
            need(isinstance(reason, str) and reason.strip() and ledger.plain(reason, "reason") == reason,
                 "futility needs a reason")
            self.futile.add(job["key"])
        self.operations[op] = record


class DispatchJournal(ledger.Registry):
    state_type = DispatchState

    def __init__(self, path, *, witness=None, **settings):
        super().__init__(path, **settings)
        self.witness = witness

    def _read(self, f):
        witness = self.witness
        info = self._check_path(f)
        need(witness is not None, "ledger witness required")
        need((info.st_dev, info.st_ino) == (witness.device, witness.inode), "ledger witness file identity mismatch")
        data = super()._read(f)
        need(len(data) >= witness.size, "ledger shorter than witnessed prefix")
        prefix = data[:witness.size]
        need(prefix.endswith(b"\n") and hashlib.sha256(prefix).hexdigest() == witness.digest,
             "ledger witnessed prefix mismatch")
        return data

    def _saved(self, f, data):
        info = self._check_path(f)
        self.witness = LedgerWitness(info.st_dev, info.st_ino, len(data), hashlib.sha256(data).hexdigest())


class DispatchContract:
    """Versioned control plane for an explicitly supplied, local ledger file."""

    def __init__(self, journal):
        self._journal = journal

    @classmethod
    def create(cls, path, **settings):
        return cls(DispatchJournal.create(path, **settings))

    @classmethod
    def open(cls, path, *, witness, **settings):
        need(isinstance(witness, LedgerWitness) and type(witness.device) is int and witness.device >= 0
             and type(witness.inode) is int and witness.inode > 0 and type(witness.size) is int and witness.size > 0
             and isinstance(witness.digest, str) and ledger.fits(ledger.DIGEST, "sha256:" + witness.digest),
             "invalid ledger witness")
        return cls(DispatchJournal(path, witness=witness, **settings))

    def checkpoint(self):
        """Return the last synced witness for the caller to retain independently."""
        return self._journal.witness

    def register(self, spec):
        need("created_at" not in spec, "creation time belongs to the ledger")
        scheduling_row(ledger.entry_of(spec), created_at="2000-01-01T00:00:00Z")
        decision = self._journal.add(spec)
        return decision.jobs[0] if decision.go else None

    def observe(self, sample):
        state = self._journal.state()
        if state.active:
            return None
        name = selection(state, sample)
        if name is None:
            return None
        job = state.job(name)
        return Proposal(VERSION, state.records, name, job["key"], job["entry"]["replicate"],
                        sample.now, sample.policy_epoch)

    def _change(self, request, validate):
        need(ledger.fits(ledger.NAME, request["op"]), "invalid operation ID")
        replayed = False

        def make(state, _at):
            nonlocal replayed
            saved = state.operations.get(request["op"])
            if saved is not None:
                need(all(saved.get(field) == value for field, value in request.items()), "operation ID conflict")
                replayed = True
                return None
            return {**request, **validate(state)}

        state = self._journal.change(make)
        record = state.operations[request["op"]]
        attempt = record["op"] if record["event"] == "claim" else record.get("attempt")
        return Receipt(record["event"], record["job"], attempt, replayed, record.get("resolution"))

    def claim(self, proposal, operation, actor, read_sample):
        need(isinstance(proposal, Proposal) and type(proposal.version) is int and proposal.version == VERSION,
             "unsupported proposal version")
        need(type(proposal.revision) is int and type(proposal.replicate) is int
             and type(proposal.policy_epoch) is int and ledger.is_time(proposal.observed_at), "invalid proposal")
        request = {"event": "claim", "op": operation, "job": proposal.job, "actor": actor,
                   "key": proposal.experiment_key, "replicate": proposal.replicate, "revision": proposal.revision,
                   "observed_at": proposal.observed_at, "policy_epoch": proposal.policy_epoch}

        def validate(state):
            need(state.records == proposal.revision, "stale revision")
            need(not state.active, "admission held")
            need(state.job(proposal.job)["key"] not in state.futile, "experiment futile")
            sample = read_sample()  # inside the same file lock as the durable claim
            need(isinstance(sample, Sample) and sample.policy_epoch == proposal.policy_epoch, "policy changed or unknown")
            need(ledger.is_time(sample.now) and sample.now >= proposal.observed_at, "clock moved backwards or unknown")
            need(selection(state, sample, target=proposal.job) == proposal.job, "selection changed")
            return {"validated_at": sample.now}

        return self._change(request, validate)

    def record_intent(self, job, attempt, operation, actor, read_sample):
        request = {"event": "intent", "op": operation, "job": job, "attempt": attempt, "actor": actor}

        def validate(state):
            active = state.active.get(job)
            need(active and active["attempt"] == attempt, "stale attempt ID")
            need(active["actor"] == actor and active["phase"] == "claimed", "intent refused")
            need(state.job(job)["key"] not in state.futile, "experiment futile")
            sample = read_sample()  # reobserve under the lock immediately before intent
            need(isinstance(sample, Sample) and sample.policy_epoch == active["policy_epoch"], "policy changed or unknown")
            need(ledger.is_time(sample.now) and sample.now >= active["validated_at"], "clock moved backwards or unknown")
            need(selection(state, sample, target=job, intent_job=job) == job, "selection changed")
            return {"validated_at": sample.now, "revision": state.records, "policy_epoch": sample.policy_epoch}

        return self._change(request, validate)

    def recover(self, job, attempt, operation):
        def validate(state):
            active = state.active.get(job)
            need(active and active["attempt"] == attempt, "stale attempt ID")
            return {"resolution": "queued" if active["phase"] == "claimed" else "interrupted"}

        return self._change({"event": "recover", "op": operation, "job": job, "attempt": attempt}, validate)

    def record_futility(self, job, operation, reason):
        """Record an externally established experiment-wide veto; never clears an active attempt."""
        return self._change({"event": "futility", "op": operation, "job": job, "reason": reason}, lambda _state: {})
