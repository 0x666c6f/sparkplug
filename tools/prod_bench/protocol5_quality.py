"""Offline receipt consistency for the pinned Quality tasks. No suite imports."""
from datetime import datetime
import hashlib
import json
import re


# Identity of files that determine a known failure in the pinned hidden tests.
# Python and Node inject independent tests. Go also compiles public test code,
# so only the unmodified pair of files is covered by the Go checks.
ORIGINALS = {
    "python-expiry": {
        "expiry.py": "fb2c1366eb7c3613f8c810c78c2063a4c4de25238d0f0c7a64e397305ac8cdc5"},
    "node-idempotency": {
        "store.js": "5f49e7c893d4b118bb47e8f4cd795878d8eb4ef3e47395642251e547327fb585"},
    "go-worker-pool": {
        "pool.go": "fb3035d61a3441aa01dbaded8ccf3fa5f5ecf81db0d4f937ebc0037404c8068e",
        "pool_test.go": "88ee1a1221892951e98ba8c84d94ad390c552379c3dbffa00549928004ae5cc8"},
    "go-transfer-ledger": {
        "transfer.go": "a344d7f72b1545970f6bb9de7cb12e16bab55f9d90169fd15a06518d9661da9d",
        "transfer_test.go": "fa57bd899cf77c8e46c318c7478ec402e2168b49fb00f72cad7a804e99450e63"},
    "statement-redact": {
        "redact_statement.py": "5582ac3e3e6a905118ac3dc6d4cd408dc1304e2f529c58775d45dca9f0ba050d"},
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_originals(task, spec):
    for name, digest in ORIGINALS.get(task, {}).items():
        require(name in spec["editable"] and hashlib.sha256(spec["files"][name].encode()).hexdigest() == digest,
                "unexpected original: "+name)


def unchanged(r):
    # The child independently reconstructs these final diffs and hashes from
    # the tool calls. Do not infer a change from the number of writes.
    original = True
    for name, digest in ORIGINALS[r["task"]].items():
        change = r["changes"][name]
        same = change["sha256"] == digest
        require(isinstance(change["diff"], str) and same == (change["diff"] == "")
                and re.fullmatch("[0-9a-f]{64}", change["sha256"]), "original file identity: "+name)
        original &= same
    return original


def process_ok(result):
    require(type(result["exit_code"]) is int and type(result["timeout"]) is bool
            and isinstance(result["output"], str), "process evidence")
    return result["exit_code"] == 0 and not result["timeout"]


def grade_evidence(r, parse=json.loads):
    """Cross-check recorded outcomes. Never execute submitted code."""
    task, checks, result = r["task"], r["checks"], r["acceptance"]
    if task in ("python-expiry", "node-idempotency", "go-worker-pool", "go-transfer-ledger"):
        require(set(checks) == {"acceptance", "public_tests", "regression_test_added"}
                and checks["acceptance"] is process_ok(result)
                and checks["public_tests"] is process_ok(result["public_tests"]), "coding checks")
        require(not (unchanged(r) and checks["acceptance"]), "unchanged failing coding input")
    elif task == "statement-redact":
        stub = unchanged(r)
        rows = parse(result["output"])
        require(set(rows) == set(checks) == {"public", "hidden-1", "hidden-2"}
                and type(result["exit_code"]) is int and result["exit_code"] == int(not all(checks.values()))
                and type(result["timeout"]) is bool, "statement summary")
        timed_out = unknown_judge_timeout = False
        for name, row in rows.items():
            verdict = row.get("judge", {})
            executed = process_ok(row["execution"])
            require(not (stub and (executed or "judge" in row)), "unchanged statement stub: "+name)
            timed_out |= row["execution"]["timeout"]
            unknown_judge_timeout |= "judge" in row and not verdict
            require(set(row) in ({"execution"}, {"execution", "judge", "judge_error"})
                    and ("judge" not in row or (executed and isinstance(row["judge_error"], str)))
                    and isinstance(verdict, dict) and all(type(v) is bool for v in verdict.values())
                    and (not verdict or row["judge_error"] == "")
                    and checks[name] is (bool(verdict) and all(verdict.values())), "statement checks")
            if verdict and verdict != {"valid_pdf": False}:
                require(set(verdict) == {"valid_pdf", "transaction_count", "transaction_order",
                        "dates_amounts_balances", "other_text_preserved", "no_extractable_sender_names",
                        "no_visible_sender_names"} and verdict["valid_pdf"] is True, "statement verdict")
                # The eight unique keys in each fixed case use the same markers
                # for order and count. The visual check is independent.
                if not verdict["transaction_count"]:
                    require(not any(verdict[k] for k in ("transaction_order", "dates_amounts_balances",
                                "other_text_preserved", "no_extractable_sender_names")),
                            "inconsistent statement count: "+name)
        # A failed judge has no separate timeout field. Do not infer one.
        require(result["timeout"] == timed_out or (unknown_judge_timeout and result["timeout"]),
                "statement timeout")
    else:
        # The external validator also compares the entire pinned grade with these calls and answer.
        require(result is None, "unexpected acceptance record")
        authority = {"evidence-revisions": "approved-v2.txt", "multilingual-evidence": "seungin-ko-v2.txt"}
        if task in authority:
            read_authority = any(c["name"] == "read_file" and parse(c["arguments"]).get("path") == authority[task]
                                 for c in r["calls"])
            require(checks.get("read_authority") is read_authority, "authority call")


def utc_stamp(value):
    require(isinstance(value, str) and re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{6})?\+00:00", value),
        "quality UTC format")
    return datetime.fromisoformat(value)


def check_window(row, previous_finish=None):
    start, finish = utc_stamp(row.get("started_at")), utc_stamp(row.get("finished_at"))
    require(start <= finish, "quality UTC order")
    require(previous_finish is None or start >= previous_finish,
            "serial quality UTC discontinuity at "+row["task"]+" (clock change or mixed records)")
    return finish
