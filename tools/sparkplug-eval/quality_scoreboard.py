"""Offline checks for a frozen, normalized measurement ledger.

The caller supplies the protocol digest from before capture and joins raw sources
into the records described in QUALITY_SCOREBOARD.md. There are no live adapters
or promotion decisions here. All results are explicitly conditional on the supplied data.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from fractions import Fraction

from evalkit import mcnemar_exact

DECODE_TARGET = {1: 200, 8: 1600, 16: 3200}
DECODE_HALVES = {"solo": 1, "a": 8, "b": 8, "all": 16}
DECODE_IDS = 256
STRATA = ("code_repair", "tool_schema", "reasoning", "long_context")
ARTIFACT_FIELDS = {"artifact_payload": str, "artifact_index": str, "shortlist_rows": int, "shortlist_sha256": str}
CONTROL_FIELDS = (
    *ARTIFACT_FIELDS, "tokenizer",
    "concurrency_limit", "context_limit", "sampler", "draft_source", "head", "client", "grader",
    "environment", "clock", "settings",
)
TASK_CAP_US = 300_000_000
MAX_MODEL_ID = 2**32 - 1  # sparkplug-core TokenId is u32.
MAX_DRAFTS = 7  # The engine commits at most eight rows from a decode window.
FIXTURE_ONLY = {"evidence_scope": "conditional_fixture_arithmetic", "eligible_for_live_claim": False}


class InvalidEvidence(ValueError):
    """A missing field or failed join makes the comparison invalid."""


def field(record, name, kind):
    if not isinstance(record, dict) or name not in record:
        raise InvalidEvidence(f"missing {name}")
    value = record[name]
    if type(value) is not kind or kind is str and not value:
        raise InvalidEvidence(f"invalid {name}")
    return value


def uint(record, name):
    value = field(record, name, int)
    if value < 0:
        raise InvalidEvidence(f"invalid {name}")
    return value


def match(actual, expected, name):
    if type(actual) is not type(expected) or actual != expected:
        raise InvalidEvidence(f"{name} mismatch")


def keyed(rows, name):
    result = {}
    for row in rows:
        key = field(row, name, str)
        if key in result:
            raise InvalidEvidence(f"duplicate {name}: {key}")
        result[key] = row
    return result


def close(actual, expected, name):
    missing = expected.keys() - actual.keys()
    extra = actual.keys() - expected.keys()
    if missing or extra:
        raise InvalidEvidence(f"{name}: missing {sorted(missing)}, unexpected {sorted(extra)}")


def digest(protocol):
    return hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def pair_arms(protocol, pin, arms, attestation):
    match(pin, digest(protocol), "frozen protocol digest")
    match(uint(protocol, "schema"), 2, "schema")
    controls = field(protocol, "controls", dict)
    for key, kind in ARTIFACT_FIELDS.items():
        match(field(controls, key, kind), field(attestation, key, kind), f"attested {key}")
    builds = field(protocol, "builds", dict)
    records = keyed(arms, "arm")
    close(records, dict.fromkeys(("control", "candidate")), "arms")
    for arm, run in records.items():
        match(field(run, "protocol_sha256", str), pin, "run protocol_sha256")
        build = field(builds, arm, dict)
        for key in ("tree", "executable"):
            match(field(run, key, str), field(build, key, str), key)
        observed = field(run, "controls", dict)
        for key in CONTROL_FIELDS:
            kind = int if key in ("shortlist_rows", "concurrency_limit", "context_limit") else str
            match(field(observed, key, kind), field(controls, key, kind), key)
    label = field(protocol, "label", str)
    control, candidate = records["control"], records["candidate"]
    same_tree = control["tree"] == candidate["tree"]
    same_executable = control["executable"] == candidate["executable"]
    match(label, "A/A" if same_tree and same_executable else "A/B", "comparison label")
    if label == "A/B":
        if same_tree or same_executable:
            raise InvalidEvidence("source A/B requires different trees and executables")
        field(protocol, "single_change", str)
    if len({field(run, "process", str) for run in records.values()}) != 2:
        raise InvalidEvidence("reused process namespace")
    return records


def join_request(plan, run, row, seen, cell):
    """Check the identities and cache counts shared by client, engine and terminal records."""
    client = field(row, "client", dict)
    engine = field(row, "engine", dict)
    input_tokens = uint(plan, "input_tokens")
    if input_tokens == 0:
        raise InvalidEvidence("empty input_tokens")
    for record in (client, engine):
        match(uint(record, "input_tokens"), input_tokens, "observed input_tokens")
        match(field(record, "process", str), field(run, "process", str), "process")
        match(field(record, "cell", str), cell, "cell")
        for name in ("rendered_sha256", "prompt_sha256"):
            match(field(record, name, str), field(plan, name, str), name)
        match(uint(record, "seed"), uint(plan, "seed"), "seed")
        match(field(record, "case", str), field(plan, "case", str), "case")
    for name in ("attempt", "trace_span", "request"):
        client_id = field(client, name, str)
        match(field(engine, name, str), client_id, name)
        if (name, client_id) in seen:
            raise InvalidEvidence(f"reused {name}: {client_id}")
        seen.add((name, client_id))
    finish = field(engine, "terminal", dict)
    for name in ("process", "cell", "attempt", "trace_span", "request"):
        match(field(finish, name, str), field(engine, name, str), f"terminal {name}")
    match(uint(finish, "input_tokens"), input_tokens, "terminal input_tokens")
    cached = uint(client, "cached_tokens")
    match(cached, uint(finish, "cached_tokens"), "terminal cached_tokens")
    restore = field(engine, "restore", dict)
    match(cached, uint(restore, "cached_tokens"), "restore cached_tokens")
    match(cached, uint(restore, "restored_tokens"), "restore restored_tokens")
    shared_prefix = uint(restore, "shared_prefix")
    if shared_prefix < cached:
        raise InvalidEvidence("shared_prefix shorter than restored_tokens")
    if shared_prefix > input_tokens:
        raise InvalidEvidence("shared_prefix exceeds input_tokens")
    # Native restore leaves the final prompt token to produce logits.
    if cached >= input_tokens:
        raise InvalidEvidence("restore must leave the final input token")
    match(cached, uint(plan, "cached_tokens"), "expected cached_tokens")
    return client, engine, finish


def tokens(client, engine, terminal, expected):
    chunks = field(client, "deliveries", list)
    times, ids = [], []
    for chunk in chunks:
        times.append(uint(chunk, "at_us"))
        delivered = field(chunk, "ids", list)
        if not delivered or any(type(token) is not int or not 0 <= token <= MAX_MODEL_ID for token in delivered):
            raise InvalidEvidence("invalid delivery IDs")
        ids.extend(delivered)
    if not times or times != sorted(times):
        raise InvalidEvidence("missing or unordered delivery endpoints")
    match(len(ids), expected, "delivered ID count")
    match(uint(client, "completion_tokens"), len(ids), "completion_tokens")
    match(uint(terminal, "completion_tokens"), len(ids), "terminal completion_tokens")
    for name, record in (("client", client), ("terminal", terminal)):
        match(field(record, "finish", str), "length", f"{name} finish")
    emitted = field(engine, "n_emit", list)
    if not emitted or emitted[0] != 1 or any(type(n) is not int or n < 1 for n in emitted):
        raise InvalidEvidence("invalid n_emit")
    match(sum(emitted), len(ids), "n_emit total")
    steps = field(engine, "emit_steps", list)
    match(len(steps), len(emitted), "emission step count")
    position = 0
    for step, count in zip(steps, emitted, strict=True):
        k = uint(step, "k")
        if k > MAX_DRAFTS or count > k + 1:
            raise InvalidEvidence("impossible n_emit for recorded K")
        match(uint(step, "position"), position, "emission position")
        step_ids = field(step, "ids", list)
        if any(type(token) is not int or not 0 <= token <= MAX_MODEL_ID for token in step_ids):
            raise InvalidEvidence("invalid emission IDs")
        match(step_ids, ids[position:position + count], "emitted and delivered IDs")
        position += count
    return times, ids


def score_bits(client, count, top_count):
    match(field(client, "score_dtype", str), "f32-bits", "score_dtype")
    scores = field(client, "scores", list)
    match(len(scores), count, "score positions")

    def valid_bits(bits):
        return type(bits) is int and 0 <= bits < 2**32 and bits & 0x7f800000 != 0x7f800000

    for at, score in enumerate(scores):
        match(uint(score, "position"), at, "score position")
        top = field(score, "top", list)
        if (not valid_bits(field(score, "chosen", int)) or len(top) != top_count
                or any(not isinstance(item, list) or len(item) != 2 or type(item[0]) is not int
                       or not 0 <= item[0] <= MAX_MODEL_ID or not valid_bits(item[1]) for item in top)):
            raise InvalidEvidence("invalid score bits")
    return scores


def decode_cell(cell, run, rows, seen):
    plans = keyed(field(cell, "streams", list), "case")
    requests = keyed(field(rows, "requests", list), "case")
    close(requests, plans, "decode streams")
    solos = keyed(field(rows, "solo", list), "case")
    close(solos, plans, "solo streams")
    width = uint(cell, "width")
    match(len(plans), width, "decode width")
    controls = field(run, "controls", dict)
    if width > uint(controls, "concurrency_limit"):
        raise InvalidEvidence("decode width exceeds concurrency_limit")
    if len({field(plan, "rendered_sha256", str) for plan in plans.values()}) != width:
        raise InvalidEvidence("duplicate rendered prompt")
    endpoints, outputs, chunks = [], {}, 0
    solo_exact = True
    wave = field(cell, "wave", str)
    for case, plan in plans.items():
        match(uint(plan, "seed"), uint(cell, "seed"), "planned stream seed")
        if uint(plan, "input_tokens") + DECODE_IDS > uint(controls, "context_limit"):
            raise InvalidEvidence("decode input and output exceed context_limit")
        client, engine, terminal = join_request(plan, run, requests[case], seen, wave)
        times, ids = tokens(client, engine, terminal, DECODE_IDS)
        if len(times) < 2 or times[0] >= times[-1]:
            raise InvalidEvidence("missing separate decode endpoints")
        solo_plan = {**plan, "cached_tokens": uint(plan, "solo_cached_tokens")}
        solo, solo_engine, solo_terminal = join_request(solo_plan, run, solos[case], seen, f"{wave}/solo")
        _, solo_ids = tokens(solo, solo_engine, solo_terminal, DECODE_IDS)
        top_count = uint(plan, "top_count")
        if top_count == 0:
            raise InvalidEvidence("missing ordered top scores")
        scores = score_bits(client, DECODE_IDS, top_count)
        solo_scores = score_bits(solo, DECODE_IDS, top_count)
        solo_exact &= (ids, scores) == (solo_ids, solo_scores)
        key = (field(cell, "epoch", str), uint(cell, "seed"), field(plan, "rendered_sha256", str), uint(plan, "cached_tokens"))
        outputs[key] = (ids, scores)
        endpoints.append((times[0], times[-1]))
        chunks += len(times)
    elapsed = max(last for _, last in endpoints) - min(first for first, _ in endpoints)
    numerator = sum(len(ids) - 1 for ids, _ in outputs.values())
    match(uint(rows, "numerator_ids"), numerator, "numerator_ids")
    return {
        **FIXTURE_ONLY, "delivered_ids": width * DECODE_IDS, "chunks": chunks, "numerator_ids": numerator, "elapsed_us": elapsed,
        "rate": Fraction(numerator * 1_000_000, elapsed),
        "arithmetic_threshold_met": numerator * 1_000_000 >= DECODE_TARGET[width] * elapsed,
        "solo_ids_scores_equal": solo_exact,
    }, outputs


def validate_rosters(plans, scope):
    if scope not in ("isolated", "matched"):
        raise InvalidEvidence("invalid decode scope")
    blocks = {}
    for plan in plans.values():
        half = field(plan, "half", str)
        if half not in DECODE_HALVES:
            raise InvalidEvidence("invalid decode half")
        width = uint(plan, "width")
        match(width, DECODE_HALVES[half], "decode half width")
        epoch, seed = field(plan, "epoch", str), uint(plan, "seed")
        if "/" in epoch:
            raise InvalidEvidence("invalid epoch")
        match(field(plan, "wave", str), f"{epoch}/c{width}/{half}/{seed}", "canonical wave key")
        if scope == "isolated":
            continue
        key = epoch, seed
        group = blocks.setdefault(key, {})
        if half in group:
            raise InvalidEvidence("duplicate decode cohort")
        streams = keyed(field(plan, "streams", list), "case")
        group[half] = {
            case: (field(stream, "prompt_sha256", str), field(stream, "rendered_sha256", str), uint(stream, "input_tokens"))
            for case, stream in streams.items()
        }
    for group in blocks.values():
        close(group, DECODE_HALVES, "matched decode cohorts")
        if group["a"].keys() & group["b"].keys() or group["a"] | group["b"] != group["all"]:
            raise InvalidEvidence("c8/c16 roster mismatch")
        if group["solo"].items() - group["all"].items():
            raise InvalidEvidence("c1/c16 roster mismatch")


def decode_pair(protocol, pin, arms, attestation):
    plans = keyed(field(protocol, "waves", list), "wave")
    if not plans:
        raise InvalidEvidence("missing decode waves")
    records = pair_arms(protocol, pin, arms, attestation)
    scope = field(protocol, "decode_scope", str)
    validate_rosters(plans, scope)
    readings = {}
    for arm, run in records.items():
        waves = keyed(field(run, "waves", list), "wave")
        close(waves, plans, "decode waves")
        seen = set()
        readings[arm] = {key: decode_cell(plan, run, waves[key], seen) for key, plan in plans.items()}
    cross_cohort = None
    if scope == "matched":
        agrees, complete = True, True
        for waves in readings.values():
            by_input = {}
            occurrences = Counter()
            for _, outputs in waves.values():
                for identity, output in outputs.items():
                    agrees &= by_input.setdefault(identity, output) == output
                    occurrences[identity] += 1
            complete &= all(count >= 2 for count in occurrences.values())
        cross_cohort = agrees if complete or not agrees else None
    return {
        wave: {
            **FIXTURE_ONLY,
            **{arm: readings[arm][wave][0] for arm in readings},
            "label": protocol["label"], "scope": scope,
            "within_wave_ids_scores_equal": readings["control"][wave][1] == readings["candidate"][wave][1]
            and all(readings[arm][wave][0]["solo_ids_scores_equal"] for arm in readings),
            "cross_cohort_ids_scores_equal": cross_cohort,
            "unverified_live_joins": ("submission barrier", "lane occupancy", "full wave schedule", "full parity"),
        }
        for wave in plans
    }


def cold_case(plan, run, row, seen):
    case = field(plan, "case", str)
    client, engine, terminal = join_request(plan, run, row, seen, f"cold/{case}")
    tokens(client, engine, terminal, 1)
    restore = field(engine, "restore", dict)
    for name in ("cached_tokens", "shared_prefix", "restored_tokens"):
        match(uint(restore, name), 0, f"cold {name}")
    length = uint(plan, "input_tokens")
    if length < 2 or uint(field(run, "controls", dict), "context_limit") < length + 1:
        raise InvalidEvidence("cold context_limit")
    match(uint(plan, "cached_tokens"), 0, "cold planned cached_tokens")
    chunks = field(engine, "prefill_chunks", list)
    terminal_chunks = field(terminal, "prefill_chunks", list)
    for chunk in terminal_chunks:
        for name in ("start", "rows", "dur_us"):
            uint(chunk, name)
    match(terminal_chunks, chunks, "terminal prefill_chunks")
    parts = field(engine, "prefill_parts", list)
    keyed(parts, "span")
    start, service, last_end, chunk_at, chunk_time = 0, 0, 0, 0, 0
    for part in parts:
        match(field(part, "request", str), field(engine, "request", str), "prefill part request")
        begin, end = uint(part, "start_us"), uint(part, "end_us")
        if not last_end <= begin < end:
            raise InvalidEvidence("overlapping or empty prefill parts")
        last_end = end
        match(uint(part, "chunk_index"), chunk_at, "prefill part chunk_index")
        chunk_time += end - begin
        rows = uint(part, "committed_rows")
        if not rows:
            continue
        if chunk_at >= len(chunks):
            raise InvalidEvidence("missing committed chunk")
        chunk = chunks[chunk_at]
        match(uint(chunk, "start"), start, "committed chunk start")
        match(uint(chunk, "rows"), rows, "committed chunk rows")
        match(uint(chunk, "dur_us"), chunk_time, "committed chunk dur_us")
        start += rows
        service += chunk_time
        chunk_at += 1
        chunk_time = 0
    match(chunk_at, len(chunks), "committed chunk count")
    match(chunk_time, 0, "uncommitted prefill service")
    match(start, length - 1, "committed prefill coverage")
    match([chunk["rows"] for chunk in chunks], field(plan, "chunk_rows", list), "committed chunk shape")
    match(uint(engine, "prefill_us"), service, "prefill_us")
    match(uint(terminal, "prefill_us"), service, "terminal prefill_us")
    lane = field(plan, "lane", str)
    if lane not in ("accounting", "headline", "tail"):
        raise InvalidEvidence("invalid cold lane")
    if lane == "headline" and length not in (5960, 8139):
        raise InvalidEvidence("invalid cold headline input_tokens")
    if lane == "tail":
        match(uint(terminal, "prefill_row_cap"), uint(engine, "prefill_row_cap"), "terminal prefill_row_cap")
        match(uint(engine, "prefill_row_cap"), 8192, "tail prefill_row_cap")
        required_shape = {8193: [8192], 8194: [8192, 1]}
        if length not in required_shape:
            raise InvalidEvidence("invalid cold tail input_tokens")
        match([chunk["rows"] for chunk in chunks], required_shape[length], "8192-cap tail shape")
    if lane != "accounting" and len(parts) != len(chunks):
        raise InvalidEvidence("split prefill parts outside synthetic accounting lane")
    interval = uint(engine, "request_start_us"), uint(engine, "request_end_us")
    if interval[1] - interval[0] < last_end:
        raise InvalidEvidence("cold request interval does not cover prefill parts")
    return {
        **FIXTURE_ONLY, "lane": lane, "committed_rows": start, "service_us": service, "rows_per_second": Fraction(start * 1_000_000, service),
        "input_tokens_per_second": Fraction(length * 1_000_000, service),
        "row_arithmetic_threshold_met": start * 1_000_000 >= 10_000 * service,
        "input_arithmetic_threshold_met": length * 1_000_000 >= 10_000 * service,
    }, interval


def cold_pair(protocol, pin, arms, attestation):
    plans = keyed(field(protocol, "cold", list), "case")
    if not plans:
        raise InvalidEvidence("missing cold requests")
    readings, namespaces = {}, set()
    for arm, run in pair_arms(protocol, pin, arms, attestation).items():
        rows = keyed(field(run, "cold", list), "case")
        close(rows, plans, "cold requests")
        seen, intervals, spans = set(), [], set()
        readings[arm] = {}
        for case, plan in plans.items():
            namespace = field(rows[case], "cache_namespace", str)
            if namespace in namespaces:
                raise InvalidEvidence("reused cold cache_namespace")
            namespaces.add(namespace)
            result, interval = cold_case(plan, run, rows[case], seen)
            readings[arm][case] = result
            intervals.append(interval)
            engine = field(rows[case], "engine", dict)
            for part in field(engine, "prefill_parts", list):
                span = field(part, "span", str)
                if span in spans:
                    raise InvalidEvidence("reused cold prefill span in one process")
                spans.add(span)
        ordered = sorted(intervals)
        if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
            raise InvalidEvidence("overlapping cold requests in one process")
    return readings


def grade_attempt(plan, run, row, attempts, earliest):
    grade = field(row, "grade", dict)
    match(field(grade, "arm", str), field(run, "arm", str), "grade arm")
    match(field(grade, "grader", str), field(field(run, "controls", dict), "grader", str), "grade grader")
    for name in ("case", "snapshot", "family", "variant"):
        match(field(grade, name, str), field(plan, name, str), f"grade {name}")
    for name in ("attempt", "state_sha256"):
        match(field(grade, name, str), field(row, name, str), f"grade {name}")
    for name in ("input_sha256", "toolset_sha256"):
        observed = field(row, name, str)
        match(observed, field(plan, name, str), f"observed task {name}")
        match(field(grade, name, str), observed, f"grade {name}")
    attempt = field(row, "attempt", str)
    if attempt in attempts:
        raise InvalidEvidence("reused task attempt")
    attempts.add(attempt)
    graded = uint(grade, "graded_us")
    if not earliest <= uint(row, "started_us") <= uint(row, "ended_us") <= graded:
        raise InvalidEvidence("grade timing order")
    match(field(grade, "valid", bool), True, "grade valid")
    passed = field(grade, "passed", bool)
    timed_out = field(row, "timed_out", bool)
    if passed and timed_out:
        raise InvalidEvidence("timed-out attempt has a passing grade")
    return graded, passed, timed_out


def task_grade(plan, run, row, attempts):
    match(field(row, "reset_snapshot", str), field(plan, "snapshot", str), "reset_snapshot")
    match(field(row, "process", str), field(run, "process", str), "task process")
    begin = uint(row, "assigned_us")
    if uint(row, "reset_us") > begin:
        raise InvalidEvidence("reset follows task assignment")
    history = field(row, "attempts", list)
    if not history:
        raise InvalidEvidence("missing task attempts")
    graded, passed, timed_out = begin, False, False
    for attempt in history:
        if passed or timed_out or uint(attempt, "started_us") > begin + TASK_CAP_US:
            raise InvalidEvidence("attempt after a terminal task result")
        graded, passed, timed_out = grade_attempt(plan, run, attempt, attempts, graded)
    elapsed = graded - begin
    if (timed_out or elapsed > TASK_CAP_US) and run["arm"] == "control":
        raise InvalidEvidence("failed task control")
    status = "timeout" if timed_out else "late" if elapsed > TASK_CAP_US else "correct" if passed else "wrong"
    return {"passed": status == "correct", "status": status, "elapsed_us": elapsed,
            "capped_us": elapsed if status == "correct" else TASK_CAP_US, "retries": len(history) - 1}


def endpoint(families):
    count = len(families)
    losses = sum(families.values())
    upper = -math.expm1(math.log(0.01) / count) if count and not losses else None
    status = "fail" if losses else "pass" if upper is not None and upper < 0.01 else "inconclusive"
    return {**FIXTURE_ONLY, "declared_families": count, "losses": losses, "upper_loss_probability": upper, "conditional_verdict": status}


def task_pair(protocol, pin, arms, attestation):
    plans = keyed(field(protocol, "tasks", list), "case")
    readings, attempts, family_by_input = {}, set(), {}
    for plan in plans.values():
        identity = field(plan, "input_sha256", str), field(plan, "snapshot", str)
        family = field(plan, "family", str)
        match(family_by_input.setdefault(identity, family), family, "task input and snapshot family alias")
    for arm, run in pair_arms(protocol, pin, arms, attestation).items():
        rows = keyed(field(run, "tasks", list), "case")
        close(rows, plans, "task grades")
        readings[arm] = {case: task_grade(plan, run, rows[case], attempts) for case, plan in plans.items()}
    by_stratum = {label: {} for label in STRATA}
    labels = {}
    for case, plan in plans.items():
        family, stratum = field(plan, "family", str), field(plan, "stratum", str)
        if stratum not in by_stratum:
            raise InvalidEvidence("invalid task stratum")
        match(labels.setdefault(family, stratum), stratum, "family stratum")
        results = by_stratum[stratum]
        loss = readings["control"][case]["passed"] and not readings["candidate"][case]["passed"]
        results[family] = results.get(family, False) or loss
    endpoints = {"overall": endpoint({key: value for group in by_stratum.values() for key, value in group.items()})}
    endpoints.update({name: endpoint(group) for name, group in by_stratum.items()})
    states = {result["conditional_verdict"] for result in endpoints.values()}
    status = "fail" if "fail" in states else "inconclusive" if "inconclusive" in states else "pass"
    summaries = {
        arm: {"cases": len(rows), "correct": sum(result["passed"] for result in rows.values()),
              "timeouts": sum(result["status"] == "timeout" for result in rows.values()),
              "late": sum(result["status"] == "late" for result in rows.values()),
              "retries": sum(result["retries"] for result in rows.values())}
        for arm, rows in readings.items()
    }
    return {**FIXTURE_ONLY, "tasks": readings, "summaries": summaries, "endpoints": endpoints,
            "conditional_verdict": status, "unverified_live_joins": ("independent family sampling frame",)}


def legacy_numeric(controls, candidate, *, suite, control_id=None):
    """Synthetic G-Q1 numeric decision, kept separate from changed-output evidence."""
    records = keyed(controls, "id")
    eligible = [row for key, row in records.items() if (control_id is None or control_id == key) and row.get("suite") == suite]
    if len(eligible) != 1:
        raise InvalidEvidence("ambiguous legacy control" if eligible else "missing legacy control")
    control, = eligible
    match(field(control, "owner", str).casefold() == "sparkplug", False, "legacy control owner")
    match(field(candidate, "suite", str), suite, "legacy suite")
    match(uint(candidate, "concurrency"), 1, "legacy concurrency")
    match(field(candidate, "recipe", str), "w25-int4-mxfp8", "legacy recipe")
    base, trial = (keyed(field(record, "rows", list), "case") for record in (control, candidate))
    close(trial, base, "legacy items")
    match(len(base), 300, "legacy item count")
    counts = dict(both_correct=0, both_wrong=0, lost=0, gained=0)
    errors = 0
    for case, left in base.items():
        right = trial[case]
        match(field(right, "gold", str), field(left, "gold", str), "legacy gold")
        match(field(left, "error", bool), False, "legacy control error")
        before = field(left, "correct", bool)
        correct, error = field(right, "correct", bool), field(right, "error", bool)
        after = correct and not error
        errors += error
        counts[("both_wrong", "gained", "lost", "both_correct")[2 * before + after]] += 1
    p_value = mcnemar_exact(counts["lost"], counts["gained"])
    num_correct = counts["both_correct"] + counts["gained"]
    return {**FIXTURE_ONLY, **counts, "candidate_correct": num_correct, "candidate_errors": errors, "p_value": p_value,
            "conditional_numeric_pass": errors == 0 and num_correct >= 285 and p_value >= 0.05}
