"""CPU-only regression tests with real subprocesses and temporary ledgers."""

from dataclasses import asdict, replace
from datetime import timedelta
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dispatch_contract as dc
import experiment_registry as er
import gpu_dispatch as dispatch

T0 = "2026-01-02T03:00:00Z"
AT = dispatch.utc_time(T0)


def spec(name, replicate=1, *, streams=1, protocol="toy"):
    commit = "a" * 40
    return {
        "job_id": name, "replicate": replicate, "class": "screen", "commit": commit,
        "tree": "b" * 40, "model": "toy", "recipe": "toy",
        "artifact_digest": "sha256:" + "c" * 64, "binary_digest": "sha256:" + "d" * 64,
        "binary": {"commit": commit, "dirty": False, "profile": "toy", "features": [], "toolchain": "toy"},
        "protocol": {"name": protocol, "version": 1, "replicates": 2}, "flags": {"--tokens": 32},
        "workload": {"name": "toy", "streams": streams}, "seeds": [1, 2],
        "hardware": {"gpu": "toy", "memory_gib": 120},
        "software": {"kernel": "toy", "driver": "absent", "cuda": "absent"}, "environment": {},
        "required_memory_gib": 60, "required_disk_gib": 142, "expected_minutes": 5,
    }


def key(entry):
    return er.experiment_key(er.entry_of(entry))


def sample(*entries):
    return dc.Sample(T0, 3, 118 * dc.GIB, 142 * dc.GIB,
                     tuple(dc.Peak(identity, 58 * dc.GIB, 54 * dc.GIB, 55 * dc.GIB)
                           for identity in sorted({key(entry) for entry in entries})))


def child(mode, path, actor, data, witness):
    contract = dc.DispatchContract.open(path, witness=dc.LedgerWitness(**witness), clock=lambda: T0, wait=5)
    observed = dc.Sample(**{**data, "peaks": tuple(dc.Peak(**peak) for peak in data["peaks"])})
    if mode == "lose-intent-ack":
        contract.record_intent("first", "claim", "intent", actor, lambda: observed)
        os._exit(76)  # process exits after fsync, before delivering any receipt
    proposal = contract.observe(observed)
    print(proposal.revision, flush=True)
    if sys.stdin.readline() != "go\n":
        raise AssertionError("missing race barrier")
    try:
        result = contract.claim(proposal, f"claim-{actor}", actor, lambda: observed)
    except er.Refused as error:
        print(str(error), flush=True)
    else:
        print(result.event, flush=True)


class ContractTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="dispatch-contract-", dir=HERE)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "control.jsonl"
        self.contract = dc.DispatchContract.create(self.path, clock=lambda: T0, wait=5)
        self.first = spec("first")
        self.second = spec("second", 2)
        self.policy = sample(self.first, self.second)
        self.assertEqual(self.contract.register(self.first), "first")
        self.assertEqual(self.contract.register(self.second), "second")

    def state(self):
        return dc.DispatchJournal(self.path, witness=self.contract.checkpoint()).state()

    def reopen(self, witness=None):
        return dc.DispatchContract.open(self.path, witness=self.contract.checkpoint() if witness is None else witness,
                                        clock=lambda: T0)

    def claim(self, policy=None, name="claim"):
        policy = self.policy if policy is None else policy
        ticket = self.contract.observe(policy)
        return ticket, self.contract.claim(ticket, name, "owner", lambda: policy)

    def child_process(self, mode, actor):
        args = [sys.executable, "-IBS", str(Path(__file__).resolve()), "--child", mode, str(self.path),
                actor, json.dumps(asdict(self.policy)), json.dumps(asdict(self.contract.checkpoint()))]
        process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"})
        self.addCleanup(self.close_child, process)
        return process

    @staticmethod
    def close_child(process):
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=5)

    def test_registration_replay_preserves_json_flag_types(self):
        for number in (0, 1):
            with self.subTest(number=number):
                name = f"typed-{number}"
                original = {**spec(name), "flags": {"--fixed": number}}
                same = {**original, "seeds": [2, 1], "flags": {"--fixed": float(number)}}
                changed = {**original, "flags": {"--fixed": bool(number)}}
                self.assertEqual(key(original), key(same))
                self.assertNotEqual(key(original), key(changed))
                self.assertEqual(self.contract.register(original), name)
                before = self.path.read_bytes(), self.contract.checkpoint()
                self.assertEqual(self.contract.register(same), name)
                for other in (changed, {**original, "replicate": 2}, {**original, "expected_minutes": 6}):
                    with self.assertRaisesRegex(er.Refused, "name of another job"):
                        self.contract.register(other)
                self.assertEqual((self.path.read_bytes(), self.contract.checkpoint()), before)

    def test_hash_identity_replicates_and_two_processes_same_revision(self):
        state = self.state()
        self.assertEqual(state.jobs["first"]["key"], state.jobs["second"]["key"])
        self.assertEqual([row["entry"]["replicate"] for row in state.jobs.values()], [1, 2])
        self.assertIsNone(self.contract.register(spec("duplicate")))
        a, b = [self.child_process("race", actor) for actor in ("a", "b")]
        self.assertEqual([p.stdout.readline().strip() for p in (a, b)], [str(state.records)] * 2)
        for process in (a, b):
            process.stdin.write("go\n")
            process.stdin.flush()
        results = []
        for process in (a, b):
            out, err = process.communicate(timeout=8)
            self.assertEqual((process.returncode, err), (0, ""))
            results.append(out.strip())
        self.assertCountEqual(results, ["claim", "stale revision"])
        after = self.state()
        self.assertEqual((list(after.active), after.records - state.records), (["first"], 1))
        print("race: two distinct processes, one shared revision, one durable claim", flush=True)

    def test_claim_and_intent_observe_inside_exclusive_lock_and_sync_before_return(self):
        def read_locked_sample():
            with self.path.open("rb") as other_description:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(other_description, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return self.policy

        ticket = self.contract.observe(self.policy)
        with mock.patch.object(er.os, "fsync", wraps=os.fsync) as sync:
            claim = self.contract.claim(ticket, "claim", "owner", read_locked_sample)
            intent = self.contract.record_intent("first", claim.attempt, "intent", "owner", read_locked_sample)
            self.assertEqual(sync.call_count, 2)
        self.assertEqual((intent.event, intent.replayed, self.state().active["first"]["phase"]),
                         ("intent", False, "intent"))

    def test_lost_intent_ack_process_exits_before_delivering_receipt(self):
        ticket, claim = self.claim()
        process = self.child_process("lose-intent-ack", "owner")
        self.assertEqual((*process.communicate(timeout=8), process.returncode), ("", "", 76))
        reopened = self.reopen()
        revision = self.state().records
        no_read = mock.Mock(side_effect=AssertionError("receipt replay must not reissue intent"))
        self.assertEqual(reopened.claim(ticket, "claim", "owner", no_read).attempt, claim.attempt)
        replay = reopened.record_intent("first", claim.attempt, "intent", "owner", no_read)
        self.assertTrue(replay.replayed)
        self.assertEqual(self.state().records, revision)
        self.assertEqual(no_read.call_count, 0)
        with self.assertRaisesRegex(er.Refused, "operation ID conflict"):
            reopened.record_intent("first", claim.attempt, "intent", "other", no_read)
        self.assertEqual(reopened.recover("first", claim.attempt, "recover").resolution, "interrupted")
        self.assertIsNone(reopened.observe(self.policy))
        blocked = replace(ticket, revision=self.state().records, job="second", replicate=2)
        with self.assertRaisesRegex(er.Refused, "admission held"):
            reopened.claim(blocked, "second-claim", "other", lambda: self.policy)
        with self.assertRaisesRegex(er.Refused, "intent refused"):
            reopened.record_intent("first", claim.attempt, "new-intent", "owner", lambda: self.policy)
        print("lost acknowledgment: committed intent replayed, interruption holds both replicates", flush=True)

    def test_pre_intent_requeue_changes_attempt_and_denies_old_claimant(self):
        ticket, first = self.claim()
        reopened = self.reopen()
        self.assertEqual(reopened.recover("first", first.attempt, "recover").resolution, "queued")
        self.assertTrue(reopened.recover("first", first.attempt, "recover").replayed)
        with self.assertRaisesRegex(er.Refused, "stale revision"):
            reopened.claim(ticket, "other-op", "other", lambda: self.policy)
        _, next_claim = self.claim(name="fresh-claim")
        self.assertNotEqual(first.attempt, next_claim.attempt)
        with self.assertRaisesRegex(er.Refused, "stale attempt ID"):
            reopened.record_intent("first", first.attempt, "old-intent", "owner", lambda: self.policy)
        with self.assertRaisesRegex(er.Refused, "intent refused"):
            reopened.record_intent("first", next_claim.attempt, "wrong-owner", "other", lambda: self.policy)

    def test_futility_after_claim_blocks_intent_and_other_replicate(self):
        other = spec("unrelated", streams=2)
        self.contract.register(other)
        policy = sample(self.first, other)
        ticket, claim = self.claim(policy)
        self.contract.record_futility("second", "veto", "toy protocol stop")
        baseline = self.path.read_bytes()
        with self.assertRaisesRegex(er.Refused, "experiment futile"):
            self.contract.record_intent("first", claim.attempt, "intent", "owner", lambda: policy)
        self.assertEqual(self.path.read_bytes(), baseline)
        self.assertEqual(self.contract.recover("first", claim.attempt, "recover").resolution, "queued")
        with self.assertRaisesRegex(er.Refused, "stale revision"):
            self.contract.claim(ticket, "stale-claim", "owner", lambda: policy)
        self.assertEqual(self.contract.observe(policy).job, "unrelated")

    def test_intent_revalidates_current_clock_policy_bytes_and_peak(self):
        reservation = dispatch.Reservation(AT + timedelta(minutes=5), AT + timedelta(minutes=35))
        policy = replace(self.policy, reservation=reservation)
        _, claim = self.claim(policy)
        later = dispatch.utc_text(AT + timedelta(seconds=1))
        before = self.path.read_bytes()
        cases = (
            (None, "policy changed or unknown"),
            (replace(policy, policy_epoch=4), "policy changed or unknown"),
            (replace(policy, disk_bytes=142 * dc.GIB - 1), "host disk floor"),
            (replace(policy, memory_bytes=118 * dc.GIB - 1), "projected memory floor"),
            (replace(policy, peaks=()), "missing phase evidence"),
            (replace(policy, peaks=(replace(policy.peaks[0], warmup=None),)), "unknown phase bound"),
            (replace(policy, peaks=(replace(policy.peaks[0], observed_load_min=58 * dc.GIB + 1),)),
             "phase bound below observation"),
            (replace(policy, now=later), "selection changed"),
        )
        for bad, reason in cases:
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(er.Refused, reason):
                    self.contract.record_intent("first", claim.attempt, "intent", "owner", lambda: bad)
                self.assertEqual(self.path.read_bytes(), before)
        valid_later = replace(policy, now=later, reservation=None)
        self.assertEqual(self.contract.record_intent("first", claim.attempt, "intent", "owner", lambda: valid_later).event,
                         "intent")
        self.assertEqual(self.state().operations["intent"]["validated_at"], later)
        print("intent: fail-closed revalidation inside the transaction, valid later sample accepted", flush=True)

    def test_exact_protocol_floor_holds_independently_of_phase_fit(self):
        exact = spec("exact", protocol="exact-374")
        self.contract.register(exact)
        policy = sample(exact)
        ticket = self.contract.observe(policy)
        self.assertEqual(ticket.job, "exact")
        claim = self.contract.claim(ticket, "exact", "owner", lambda: policy)
        lower_peak = replace(policy.peaks[0], load=58 * dc.GIB - 1)
        lower = replace(policy, memory_bytes=118 * dc.GIB - 1, peaks=(lower_peak,))
        with self.assertRaisesRegex(er.Refused, "exact protocol baseline"):
            self.contract.record_intent("exact", claim.attempt, "intent", "owner", lambda: lower)

    def test_failed_fsync_returns_no_success_and_replay_syncs_complete_frame(self):
        _, claim = self.claim()
        with mock.patch.object(er.os, "fsync", side_effect=OSError("injected sync failure")):
            with self.assertRaisesRegex(OSError, "injected sync failure"):
                self.contract.record_intent("first", claim.attempt, "intent", "owner", lambda: self.policy)
        with mock.patch.object(er.os, "fsync", wraps=os.fsync) as sync:
            result = self.contract.record_intent("first", claim.attempt, "intent", "owner", lambda: None)
            sync.assert_called_once()
        self.assertTrue(result.replayed)
        self.assertEqual(self.state().active["first"]["phase"], "intent")

    def test_torn_append_and_damaged_complete_frame_fail_closed(self):
        _, claim = self.claim()
        prefix = self.path.read_bytes()
        write = os.pwrite
        calls = 0

        def interrupted(fd, data, offset):
            nonlocal calls
            calls += 1
            if calls == 1:
                return write(fd, data[:11], offset)
            raise OSError("injected short write failure")

        with mock.patch.object(er.os, "pwrite", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "injected short write failure"):
                self.contract.record_intent("first", claim.attempt, "intent", "owner", lambda: self.policy)
        partial = self.path.read_bytes()
        self.assertEqual(partial[:len(prefix)], prefix)
        self.assertEqual(len(partial), len(prefix) + 11)
        with self.assertRaisesRegex(er.Damaged, "incomplete dispatch record"):
            self.contract.recover("first", claim.attempt, "recovery")
        self.assertEqual(self.path.read_bytes(), partial)
        # A separate valid ledger remains bound to its own witness.
        valid = self.root / "valid.jsonl"
        control = dc.DispatchContract.create(valid, clock=lambda: T0)
        control.register(self.first)
        control.claim(control.observe(self.policy), "claim", "owner", lambda: self.policy)
        witness = control.checkpoint()
        control.record_intent("first", claim.attempt, "intent", "owner", lambda: self.policy)
        content = valid.read_bytes()
        for bad in (content[:-1], content.replace(b'"event":"intent"', b'"event":"intend"')):
            valid.write_bytes(bad)
            with self.assertRaises(er.Damaged):
                dc.DispatchContract.open(valid, witness=witness).observe(self.policy)
            self.assertEqual(valid.read_bytes(), bad)
        print("storage: real short append, truncated newline and complete corruption all held", flush=True)

    def test_distinct_log_versions_fail_closed(self):
        legacy = self.root / "legacy.jsonl"
        self.assertEqual(er.Registry.create(legacy, clock=lambda: T0).state().records, 1)
        with self.assertRaisesRegex(er.Damaged, "schema"):
            er.load(legacy.read_bytes(), dc.DispatchState)
        with self.assertRaisesRegex(er.Damaged, "schema"):
            er.Registry(self.path).state()

    def test_witness_rejects_replaced_path_even_with_identical_bytes(self):
        witness = self.contract.checkpoint()
        reader = self.reopen(witness)
        ticket = reader.observe(self.policy)
        original = self.path.read_bytes()
        replacement = self.root / "replacement.jsonl"
        replacement.write_bytes(original)
        replacement.replace(self.path)
        sampler = mock.Mock(return_value=self.policy)
        for client in (reader, self.reopen(witness)):
            with self.assertRaisesRegex(er.Refused, "witness file identity mismatch"):
                client.claim(ticket, "claim", "owner", sampler)
        sampler.assert_not_called()
        self.assertEqual(self.path.read_bytes(), original)

    def test_intent_refuses_rename_during_observer_before_append(self):
        _, claim = self.claim()
        prefix = self.path.read_bytes()
        witness = self.contract.checkpoint()
        detached = self.root / "detached.jsonl"

        def replace_path():
            replacement = self.root / "replacement.jsonl"
            replacement.write_bytes(prefix)
            self.path.rename(detached)
            replacement.replace(self.path)
            return self.policy

        with self.assertRaisesRegex(er.Refused, "replaced by another file"):
            self.contract.record_intent("first", claim.attempt, "intent", "owner", replace_path)
        self.assertEqual(detached.read_bytes(), prefix)
        self.assertEqual(self.path.read_bytes(), prefix)
        self.assertEqual(self.contract.checkpoint(), witness)

    def test_rename_after_sync_refuses_acknowledgment_and_keeps_witness(self):
        _, claim = self.claim()
        witness = self.contract.checkpoint()
        prefix = self.path.read_bytes()
        detached = self.root / "detached.jsonl"
        replacement = self.root / "replacement.jsonl"
        replacement.write_bytes(prefix)
        fsync = os.fsync

        def detach_after_sync(fd):
            fsync(fd)
            self.path.rename(detached)
            replacement.replace(self.path)

        with mock.patch.object(er.os, "fsync", side_effect=detach_after_sync):
            with self.assertRaisesRegex(er.Refused, "replaced by another file"):
                self.contract.record_intent("first", claim.attempt, "intent", "owner", lambda: self.policy)
        self.assertEqual(self.contract.checkpoint(), witness)
        self.assertEqual(self.path.read_bytes(), prefix)
        state, _ = er.load(detached.read_bytes(), dc.DispatchState)
        self.assertEqual(state.active["first"]["phase"], "intent")
        with self.assertRaisesRegex(er.Refused, "witness file identity mismatch"):
            self.reopen(witness).recover("first", claim.attempt, "recover")

    def test_witnessed_intent_rejects_rollback_to_valid_claim(self):
        _, claim = self.claim()
        earlier = self.contract.checkpoint()
        prefix = self.path.read_bytes()
        self.contract.record_intent("first", claim.attempt, "intent", "owner", lambda: self.policy)
        witnessed = self.contract.checkpoint()
        self.assertGreater(witnessed.size, earlier.size)
        self.assertIsNone(self.reopen(earlier).observe(self.policy))  # valid growth, active intent holds
        self.assertTrue(self.reopen(witnessed).record_intent(
            "first", claim.attempt, "intent", "owner", lambda: self.fail("replay sampled")).replayed)
        self.path.write_bytes(prefix)  # discard precisely one complete record without changing the inode
        with self.assertRaisesRegex(er.Refused, "shorter than witnessed prefix"):
            self.reopen(witnessed).recover("first", claim.attempt, "recover")
        self.assertEqual(self.path.read_bytes(), prefix)
        self.assertEqual(self.reopen(earlier).checkpoint(), earlier)
        self.assertIsNone(self.reopen(earlier).observe(self.policy))  # old witness cannot see the missing intent

    def test_witness_rejects_different_valid_history_of_same_length(self):
        claimed = self.contract.checkpoint()
        self.contract.record_futility("first", "stop-a", "toy")
        witnessed = self.contract.checkpoint()
        with self.path.open("r+b") as file:
            file.truncate(claimed.size)
        alternative = self.reopen(claimed)
        alternative.record_futility("first", "stop-b", "toy")
        self.assertEqual(alternative.checkpoint().size, witnessed.size)
        self.assertTrue(alternative.record_futility("first", "stop-b", "toy").replayed)
        with self.assertRaisesRegex(er.Refused, "witnessed prefix mismatch"):
            self.reopen(witnessed).observe(self.policy)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3], sys.argv[4], json.loads(sys.argv[5]), json.loads(sys.argv[6]))
    else:
        unittest.main()
