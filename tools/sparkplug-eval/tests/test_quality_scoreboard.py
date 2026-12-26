"""Data-only regression fixtures. No transport, model files or client processes."""

import copy
import hashlib
import struct
import unittest
from fractions import Fraction

import support  # noqa: F401 - it makes the tools importable

import quality_scoreboard as board

INSTALLED_SHORTLIST = "3ef6292f9da190bd5a6f52004feb6332b39cd5c8f102deffcdd542fdc7237445"
PUBLIC_PREFIX = "4cb42c78c4a1f1fa49f3bc338ce304ae1fd6a7ba6ac1e1a32877d857674a6eb4"
PAYLOAD = "9b6db2ce59d1693b3f903734249d6eb5325848110431ee36f874cd6989a9c387"
INDEX = "75f443908a7b46bdcb603d2fc6eb083173d08c6eb944c43b1a7b27db2851d9b4"


def fixture_protocol(label="A/B", *, context_limit=8195, **lanes):
    controls = {key: f"fixture-{key}" for key in board.CONTROL_FIELDS}
    controls.update(artifact_payload=PAYLOAD, artifact_index=INDEX, shortlist_rows=44_800,
                    shortlist_sha256=INSTALLED_SHORTLIST, concurrency_limit=16, context_limit=context_limit)
    control = {"tree": "fixture-base-tree", "executable": "fixture-base-binary"}
    candidate = control.copy() if label == "A/A" else {"tree": "fixture-new-tree", "executable": "fixture-new-binary"}
    protocol = dict(schema=2, label=label, controls=controls, single_change="fixture source change",
                    builds={"control": control, "candidate": candidate}, **lanes)
    pin = board.digest(protocol)
    arms = [dict(arm=arm, process=f"process-{arm}", controls=controls.copy(), protocol_sha256=pin, **build)
            for arm, build in protocol["builds"].items()]
    attestation = dict(artifact_payload=PAYLOAD, artifact_index=INDEX, shortlist_rows=44_800,
                       shortlist_sha256=INSTALLED_SHORTLIST)
    return protocol, pin, arms, attestation


def prompt(case, seed, cached=12, *, input_tokens=512, **extra):
    rendered_sha256 = hashlib.sha256(f"{case}/{seed}".encode()).hexdigest()
    prompt_sha256 = hashlib.sha256(f"text/{case}/{seed}".encode()).hexdigest()
    return dict(case=case, seed=seed, prompt_sha256=prompt_sha256, rendered_sha256=rendered_sha256, cached_tokens=cached, input_tokens=input_tokens, **extra)


def request(plan, arm, cell, count=256, offset=0, last=1_275_000, coalesce=False):
    key = f"{arm['process']}/{cell}/{plan['case']}"
    identity = dict(process=arm["process"], cell=cell, attempt=f"attempt/{key}", trace_span=f"trace/{key}", request=f"req/{key}")
    facts = {name: plan[name] for name in ("case", "seed", "prompt_sha256", "rendered_sha256", "cached_tokens", "input_tokens")}
    ids = list(range(1, count + 1))
    if count > 1:
        ids[1] = ids[0]
    deliveries = [dict(at_us=offset if pos == 0 else last if pos == count - 1 else 600_000, ids=[token])
                  for pos, token in enumerate(ids)]
    if coalesce:
        deliveries[0]["ids"] += deliveries.pop(1)["ids"]
    scores = [dict(position=pos, chosen=0xbf000000, top=[[token, 0xbf000000], [token + 1, 0xbf400000]])
              for pos, token in enumerate(ids)]
    client = dict(**identity, **facts, deliveries=deliveries, completion_tokens=count, finish="length",
                  score_dtype="f32-bits", scores=scores)
    terminal = dict(**identity, input_tokens=plan["input_tokens"], cached_tokens=plan["cached_tokens"],
                    finish="length", completion_tokens=count)
    cached = plan["cached_tokens"]
    restore = dict(cached_tokens=cached, shared_prefix=cached, restored_tokens=cached)
    steps = [dict(position=pos, k=0, ids=[token]) for pos, token in enumerate(ids)]
    engine = dict(**identity, **facts, n_emit=[1] * count, emit_steps=steps, terminal=terminal, restore=restore)
    return dict(case=plan["case"], client=client, engine=engine)


def wave(seed, half, width, positions):
    return dict(wave=f"epoch-1/c{width}/{half}/{seed}", epoch="epoch-1", half=half, width=width, seed=seed,
                streams=[prompt(f"p{pos}", seed, solo_cached_tokens=12, top_count=2) for pos in positions])


def decode_fixture(waves, label="A/B", scope="isolated", *, context_limit=8195):
    protocol, pin, arms, attestation = fixture_protocol(label, waves=waves, decode_scope=scope,
                                                        context_limit=context_limit)
    for arm in arms:
        arm["waves"] = []
        for plan in waves:
            key = plan["wave"]
            streams = plan["streams"]
            requests = [request(p, arm, key, offset=pos, last=1_275_000 - (len(streams) - 1 - pos),
                                coalesce=pos == 0)
                        for pos, p in enumerate(streams)]
            solo = [request({**p, "cached_tokens": p["solo_cached_tokens"]}, arm, f"{key}/solo") for p in streams]
            arm["waves"].append(dict(wave=key, numerator_ids=len(streams) * 255, requests=requests, solo=solo))
    return protocol, pin, arms, attestation


def cold_fixture(case, length, shape, durations=None, *, cut_us=0, queue_us=0, lane="tail", context_limit=8195):
    plan = prompt(case, 42, 0, input_tokens=length, chunk_rows=shape, lane=lane)
    protocol, pin, arms, attestation = fixture_protocol(cold=[plan], context_limit=context_limit)
    if durations is None:
        durations = [rows * 100 for rows in shape]
    for arm in arms:
        row = request(plan, arm, f"cold/{case}", count=1)
        row["cache_namespace"] = f"fresh/{arm['process']}/{case}"
        row["client"]["input_tokens"] = length
        chunks, parts = [], []
        start, time = 0, 0
        for index, (rows, duration) in enumerate(zip(shape, durations, strict=True)):
            if cut_us and index == 0:
                parts.append(dict(span="early", start_us=0, end_us=cut_us, chunk_index=index, committed_rows=0))
                time += cut_us + queue_us
            parts.append(dict(span=f"commit/{index}", start_us=time, end_us=time + duration, chunk_index=index, committed_rows=rows))
            time += duration
            chunks.append(dict(start=start, rows=rows, dur_us=duration + (cut_us if index == 0 else 0)))
            start += rows
        for part in parts:
            part["request"] = row["engine"]["request"]
            part["span"] = f'{part["request"]}/{part["span"]}'
        row["engine"].update(input_tokens=length, prefill_us=sum(durations) + cut_us, prefill_row_cap=8192,
                             prefill_chunks=chunks, prefill_parts=parts, request_start_us=0, request_end_us=time)
        row["engine"]["terminal"].update(prefill_us=sum(durations) + cut_us, prefill_row_cap=8192,
                                         prefill_chunks=copy.deepcopy(chunks))
        arm["cold"] = [row]
    return protocol, pin, arms, attestation


def task(case, family=None, stratum="code_repair", variant="primary"):
    return dict(case=case, family=case if family is None else family, stratum=stratum, variant=variant,
                input_sha256=hashlib.sha256(case.encode()).hexdigest(), toolset_sha256="fixture-toolset", snapshot=f"snapshot/{case}")


def task_attempt(plan, arm, elapsed, passed, *, index=0, start=0, timeout=False):
    attempt = f"{arm['process']}/{plan['case']}/{index}"
    state = f"state/{attempt}"
    grade = dict(**plan, arm=arm["arm"], attempt=attempt, state_sha256=state, passed=passed, valid=True,
                 grader=arm["controls"]["grader"], graded_us=elapsed + 5)
    return dict(attempt=attempt, state_sha256=state, started_us=start + 5, ended_us=elapsed + 5,
                input_sha256=plan["input_sha256"], toolset_sha256=plan["toolset_sha256"], timed_out=timeout, grade=grade)


def task_fixture(plans, grades=None):
    protocol, pin, arms, attestation = fixture_protocol(tasks=plans)
    for arm in arms:
        arm["tasks"] = []
        for plan in plans:
            case = plan["case"]
            passed, elapsed = (True, 100_000_000) if grades is None else grades(arm["arm"], case)
            attempt = task_attempt(plan, arm, elapsed, passed)
            arm["tasks"].append(dict(case=case, process=arm["process"], reset_snapshot=plan["snapshot"],
                                     reset_us=4, assigned_us=5, attempts=[attempt]))
    return protocol, pin, arms, attestation


def legacy_fixture():
    def rows(correct):
        return [dict(case=str(pos), gold=str(pos), correct=pos < correct, error=False) for pos in range(300)]

    control = dict(id="historical", suite="gsm8k-fixed-300", owner="historical-runner", rows=rows(289))
    candidate = dict(suite=control["suite"], concurrency=1, recipe="w25-int4-mxfp8", rows=rows(285))
    return control, candidate


class DecodeFixtures(unittest.TestCase):
    def test_exact_boundary_all_waves_and_both_halves(self):
        waves = [wave(seed, half, width, positions) for seed in range(42, 47)
                 for half, width, positions in (("solo", 1, range(1)), ("a", 8, range(8)),
                                                ("b", 8, range(8, 16)), ("all", 16, range(16)))]
        verdicts = board.decode_pair(*decode_fixture(waves, "A/A", scope="matched"))
        self.assertEqual(len(verdicts), 20)
        counts = {width: 0 for width in (1, 8, 16)}
        for cell, result in zip(waves, verdicts.values(), strict=True):
            width = cell["width"]
            self.assertTrue(result["within_wave_ids_scores_equal"])
            self.assertEqual(result["label"], "A/A")
            for arm in ("control", "candidate"):
                row = result[arm]
                self.assertEqual(row["delivered_ids"], width * 256)
                self.assertEqual(row["chunks"], width * 256 - 1)
                self.assertEqual(row["numerator_ids"], {1: 255, 8: 2040, 16: 4080}[width])
                self.assertEqual(row["elapsed_us"], 1_275_000)
                self.assertEqual(row["rate"], {1: 200, 8: 1600, 16: 3200}[width])
                self.assertTrue(row["arithmetic_threshold_met"])
            counts[width] += result["candidate"]["numerator_ids"]
        self.assertEqual(counts, {1: 1275, 8: 20400, 16: 20400})

    def test_same_size_public_prefix_cannot_replace_installed_shortlist(self):
        public = struct.pack("<44800I", *range(44_800))
        self.assertEqual(hashlib.sha256(public).hexdigest(), PUBLIC_PREFIX)
        protocol, pin, arms, attestation = decode_fixture([wave(42, "solo", 1, range(1))])
        self.assertEqual(arms[0]["controls"]["shortlist_rows"], arms[1]["controls"]["shortlist_rows"])
        for name, substitute in (("shortlist_sha256", PUBLIC_PREFIX), ("artifact_payload", INDEX), ("artifact_index", PAYLOAD)):
            with self.subTest(field=name):
                observed = arms[1]["controls"]
                observed[name] = substitute
                with self.assertRaisesRegex(board.InvalidEvidence, name):
                    board.decode_pair(protocol, pin, arms, attestation)
                observed[name] = attestation[name]

    def test_consistent_but_unattested_identity_and_missing_attestation(self):
        protocol, _, arms, attestation = decode_fixture([wave(42, "solo", 1, range(1))], "A/A")
        observed = board.decode_pair(protocol, board.digest(protocol), arms, attestation)
        self.assertTrue(next(iter(observed.values()))["within_wave_ids_scores_equal"])
        del attestation["shortlist_sha256"]
        with self.assertRaisesRegex(board.InvalidEvidence, "missing shortlist_sha256"):
            board.decode_pair(protocol, board.digest(protocol), arms, attestation)
        attestation["shortlist_sha256"] = INSTALLED_SHORTLIST
        protocol["controls"]["shortlist_sha256"] = PUBLIC_PREFIX
        pin = board.digest(protocol)
        for arm in arms:
            arm["protocol_sha256"] = pin
            arm["controls"]["shortlist_sha256"] = PUBLIC_PREFIX
        with self.assertRaisesRegex(board.InvalidEvidence, "attested shortlist_sha256"):
            board.decode_pair(protocol, pin, arms, attestation)

    def test_terminal_usage_emission_and_finish_contradictions(self):
        for record, field, value, message in (
            ("client", "completion_tokens", 255, "completion_tokens mismatch"),
            ("terminal", "completion_tokens", 255, "terminal completion_tokens"),
            ("engine", "n_emit", [1, 254], "n_emit total"),
            ("terminal", "finish", "stop", "terminal finish"),
        ):
            with self.subTest(field=field, record=record):
                args = decode_fixture([wave(42, "a", 8, range(8))])
                row = args[2][1]["waves"][0]["requests"][0]
                target = row["engine"]["terminal"] if record == "terminal" else row[record]
                target[field] = value
                with self.assertRaisesRegex(board.InvalidEvidence, message):
                    board.decode_pair(*args)

    def test_first_delivery_counts_all_ids_and_slowest_stream_sets_window(self):
        for width, half, numerator in ((1, "solo", 255), (8, "a", 2040), (16, "all", 4080)):
            with self.subTest(width=width):
                args = decode_fixture([wave(42, half, width, range(width))])
                requests = args[2][1]["waves"][0]["requests"]
                first = requests[0]["client"]["deliveries"][0]
                self.assertEqual(first["ids"], [1, 1])
                slow = requests[-1]["client"]["deliveries"]
                if width > 1:
                    self.assertGreater(slow[0]["at_us"], first["at_us"])
                slow[-1]["at_us"] = 1_275_001
                verdict, = board.decode_pair(*args).values()
                self.assertEqual(verdict["candidate"]["numerator_ids"], numerator)
                self.assertEqual(verdict["candidate"]["elapsed_us"], 1_275_001)
                self.assertFalse(verdict["candidate"]["arithmetic_threshold_met"])

    def test_keyed_permutation_and_observed_seed_or_prompt_substitution(self):
        args = decode_fixture([wave(42, "a", 8, range(8)), wave(43, "a", 8, range(8))])
        expected = board.decode_pair(*args)
        waves = args[2][1]["waves"]
        waves.reverse()
        for row in waves:
            row["requests"].reverse()
            row["solo"].reverse()
        self.assertEqual(board.decode_pair(*args), expected)
        client = waves[0]["requests"][0]["client"]
        for name, substitute in (("seed", 44), ("rendered_sha256", "different rendered prompt")):
            before = client[name]
            client[name] = substitute
            with self.assertRaisesRegex(board.InvalidEvidence, name):
                board.decode_pair(*args)
            client[name] = before

    def test_matched_cohorts_require_same_roster_even_with_unique_prompts(self):
        waves = [wave(42, "solo", 1, range(1)), wave(42, "a", 8, range(8)),
                 wave(42, "b", 8, range(8, 16)), wave(42, "all", 16, range(16))]
        waves[2]["streams"][-1] = prompt("different stream", 42, solo_cached_tokens=12, top_count=2)
        with self.assertRaisesRegex(board.InvalidEvidence, "c8/c16 roster"):
            board.decode_pair(*decode_fixture(waves, scope="matched"))

    def test_aa_signed_zero_and_missing_evidence(self):
        args = decode_fixture([wave(42, "solo", 1, range(1))], "A/A")
        for arm in args[2]:
            measured = arm["waves"][0]
            for stream in ("requests", "solo"):
                measured[stream][0]["client"]["scores"][0]["chosen"] = 0x00000000
        candidate = args[2][1]["waves"][0]["requests"][0]["client"]
        candidate["scores"][0]["chosen"] = 0x80000000
        verdict, = board.decode_pair(*args).values()
        self.assertEqual(verdict["label"], "A/A")
        self.assertTrue(verdict["candidate"]["arithmetic_threshold_met"])
        self.assertFalse(verdict["within_wave_ids_scores_equal"])
        for arm in args[2]:
            del arm["waves"][0]["requests"][0]["client"]["scores"]
        with self.assertRaisesRegex(board.InvalidEvidence, "missing scores"):
            board.decode_pair(*args)

    def test_missing_completion_invalidates_whole_wave(self):
        args = decode_fixture([wave(42, "all", 16, range(16))])
        del args[2][1]["waves"][0]["requests"][-1]["engine"]["terminal"]
        with self.assertRaisesRegex(board.InvalidEvidence, "missing terminal"):
            board.decode_pair(*args)

    def test_missing_request_and_duplicate_rendered_prompt(self):
        plan = wave(42, "all", 16, range(16))
        args = decode_fixture([plan])
        args[2][1]["waves"][0]["requests"].pop()
        with self.assertRaisesRegex(board.InvalidEvidence, "decode streams: missing"):
            board.decode_pair(*args)
        plan["streams"][-1]["rendered_sha256"] = plan["streams"][0]["rendered_sha256"]
        with self.assertRaisesRegex(board.InvalidEvidence, "duplicate rendered prompt"):
            board.decode_pair(*decode_fixture([plan]))

    def test_wrong_chunk_derived_numerator_and_missing_cache(self):
        args = decode_fixture([wave(42, "solo", 1, range(1))])
        row = args[2][1]["waves"][0]
        row["numerator_ids"] = len(row["requests"][0]["client"]["deliveries"]) - 1
        with self.assertRaisesRegex(board.InvalidEvidence, "numerator_ids"):
            board.decode_pair(*args)
        row["numerator_ids"] = 255
        del row["requests"][0]["client"]["cached_tokens"]
        with self.assertRaisesRegex(board.InvalidEvidence, "missing cached_tokens"):
            board.decode_pair(*args)

    def test_stale_terminal_and_swapped_engine_at_equal_counts(self):
        args = decode_fixture([wave(42, "a", 8, range(8))])
        requests = args[2][1]["waves"][0]["requests"]
        original = requests[0]["engine"]["terminal"]
        requests[0]["engine"]["terminal"] = requests[1]["engine"]["terminal"]
        with self.assertRaisesRegex(board.InvalidEvidence, "terminal attempt"):
            board.decode_pair(*args)
        requests[0]["engine"]["terminal"] = original
        requests[0]["engine"], requests[1]["engine"] = requests[1]["engine"], requests[0]["engine"]
        with self.assertRaisesRegex(board.InvalidEvidence, "rendered_sha256"):
            board.decode_pair(*args)

    def test_same_prompt_and_seed_cannot_reuse_another_waves_attempt(self):
        args = decode_fixture([wave(42, "solo", 1, range(1)), wave(42, "a", 8, range(8))])
        waves = args[2][1]["waves"]
        waves[1]["requests"][0] = waves[0]["requests"][0]
        with self.assertRaisesRegex(board.InvalidEvidence, "cell mismatch"):
            board.decode_pair(*args)

    def test_one_microsecond_misses_and_one_solo_score_bit_fails_exactness(self):
        args = decode_fixture([wave(42, "solo", 1, range(1))])
        row = args[2][1]["waves"][0]
        row["requests"][0]["client"]["deliveries"][-1]["at_us"] += 1
        row["solo"][0]["client"]["scores"][17]["top"][0][1] ^= 1
        verdict, = board.decode_pair(*args).values()
        self.assertTrue(verdict["control"]["arithmetic_threshold_met"])
        self.assertFalse(verdict["candidate"]["arithmetic_threshold_met"])
        self.assertEqual(verdict["candidate"]["elapsed_us"], 1_275_001)
        self.assertFalse(verdict["candidate"]["solo_ids_scores_equal"])
        self.assertFalse(verdict["within_wave_ids_scores_equal"])

    def test_freeze_is_external_and_must_precede_capture(self):
        args = decode_fixture([wave(42, "solo", 1, range(1))], "A/A")
        args[0]["controls"]["client"] = "post-hoc adjustment"
        with self.assertRaisesRegex(board.InvalidEvidence, "frozen protocol digest"):
            board.decode_pair(*args)


class ColdFixtures(unittest.TestCase):
    def test_8193_is_full_chunk_8194_is_full_chunk_and_tail(self):
        for length, chunks in ((8193, [8192]), (8194, [8192, 1])):
            with self.subTest(length=length):
                verdict = board.cold_pair(*cold_fixture("tail", length, chunks))["candidate"]["tail"]
                self.assertEqual(verdict["committed_rows"], length - 1)
                self.assertEqual(verdict["service_us"], (length - 1) * 100)
                self.assertTrue(verdict["row_arithmetic_threshold_met"])
                self.assertFalse(verdict["eligible_for_live_claim"])
        with self.assertRaisesRegex(board.InvalidEvidence, "committed prefill coverage"):
            board.cold_pair(*cold_fixture("tail", 8193, [8192, 1]))
        with self.assertRaisesRegex(board.InvalidEvidence, "committed prefill coverage"):
            board.cold_pair(*cold_fixture("tail", 8194, [8192]))
        args = cold_fixture("tail", 8194, [8192, 1])
        engine = args[2][1]["cold"][0]["engine"]
        engine.update(prefill_chunks=[dict(start=0, rows=8193, dur_us=819_300)],
                      prefill_parts=[dict(span="combined", request=engine["request"], start_us=0, end_us=819_300,
                                          chunk_index=0, committed_rows=8193)])
        engine["terminal"]["prefill_chunks"] = copy.deepcopy(engine["prefill_chunks"])
        with self.assertRaisesRegex(board.InvalidEvidence, "committed chunk shape"):
            board.cold_pair(*args)
        with self.assertRaisesRegex(board.InvalidEvidence, "invalid cold headline"):
            board.cold_pair(*cold_fixture("tail", 8194, [8192, 1], lane="headline"))

    def test_headline_lengths_count_actual_rows(self):
        for length in (5960, 8139):
            verdict = board.cold_pair(*cold_fixture("headline", length, [length - 1], lane="headline"))
            self.assertEqual(verdict["control"]["headline"]["committed_rows"], length - 1)

    def test_headline_row_thresholds_at_equality_and_one_microsecond_late(self):
        for length, service_us in ((5960, 595_900), (8139, 813_800)):
            for extra in (0, 1):
                with self.subTest(length=length, extra=extra):
                    fixture = cold_fixture("headline", length, [length - 1], [service_us + extra], lane="headline")
                    verdict = board.cold_pair(*fixture)["candidate"]["headline"]
                    self.assertEqual(verdict["service_us"], service_us + extra)
                    self.assertEqual(verdict["row_arithmetic_threshold_met"], extra == 0)
                    self.assertTrue(verdict["input_arithmetic_threshold_met"])

    def test_row_hole_overlap_and_insufficient_tail_context(self):
        args = cold_fixture("headline", 5960, [3000, 2959], lane="headline")
        engine = args[2][1]["cold"][0]["engine"]
        second = engine["prefill_chunks"][1]
        for offset in (-1, 1):
            with self.subTest(offset=offset):
                second["start"] = 3000 + offset
                engine["terminal"]["prefill_chunks"][1]["start"] = second["start"]
                with self.assertRaisesRegex(board.InvalidEvidence, "committed chunk start"):
                    board.cold_pair(*args)
        with self.assertRaisesRegex(board.InvalidEvidence, "context_limit"):
            board.cold_pair(*cold_fixture("tail", 8194, [8192, 1], context_limit=8194))

    def test_700ms_includes_earlier_cut_once(self):
        args = cold_fixture("cut", 5960, [5959], [300_000], cut_us=400_000, queue_us=27_000, lane="accounting")
        verdict = board.cold_pair(*args)["candidate"]["cut"]
        self.assertEqual(verdict["service_us"], 700_000)
        self.assertEqual(verdict["committed_rows"], 5959)
        self.assertEqual(verdict["rows_per_second"], Fraction(59590, 7))
        self.assertEqual(verdict["input_tokens_per_second"], Fraction(59600, 7))
        self.assertFalse(verdict["row_arithmetic_threshold_met"])
        self.assertFalse(verdict["input_arithmetic_threshold_met"])
        for incorrect_us in (300_000, 1_100_000):
            args[2][1]["cold"][0]["engine"]["prefill_us"] = incorrect_us
            with self.assertRaisesRegex(board.InvalidEvidence, "prefill_us"):
                board.cold_pair(*args)
        engine = args[2][1]["cold"][0]["engine"]
        engine["prefill_us"] = 700_000
        engine["prefill_parts"][1]["span"] = engine["prefill_parts"][0]["span"]
        with self.assertRaisesRegex(board.InvalidEvidence, "duplicate span"):
            board.cold_pair(*args)
        with self.assertRaisesRegex(board.InvalidEvidence, "outside synthetic accounting"):
            board.cold_pair(*cold_fixture("cut", 5960, [5959], [300_000], cut_us=400_000, lane="headline"))

    def test_reported_zero_does_not_override_shared_prefix_or_missing_restore(self):
        args = cold_fixture("cold", 5960, [5959], lane="headline")
        restore = args[2][1]["cold"][0]["engine"]["restore"]
        restore["shared_prefix"] = 60
        with self.assertRaisesRegex(board.InvalidEvidence, "cold shared_prefix"):
            board.cold_pair(*args)
        restore["shared_prefix"], restore["restored_tokens"] = 0, 60
        with self.assertRaisesRegex(board.InvalidEvidence, "restore restored_tokens"):
            board.cold_pair(*args)
        restore["restored_tokens"] = 0
        del restore["shared_prefix"]
        with self.assertRaisesRegex(board.InvalidEvidence, "missing shared_prefix"):
            board.cold_pair(*args)


class QualityFixtures(unittest.TestCase):
    def test_fast_incorrect_grade_charged_at_cap(self):
        args = task_fixture([task("repair")], lambda arm, _: (True, 100_000_000) if arm == "control" else (False, 20_000_000))
        result = board.task_pair(*args)
        self.assertEqual(result["tasks"]["candidate"]["repair"], dict(passed=False, status="wrong", elapsed_us=20_000_000, capped_us=300_000_000, retries=0))
        self.assertEqual(result["tasks"]["control"]["repair"]["capped_us"], 100_000_000)
        self.assertEqual(result["conditional_verdict"], "fail")
        wrong_grade = copy.deepcopy(args[2][0]["tasks"][0]["attempts"][0]["grade"])
        args[2][1]["tasks"][0]["attempts"][0]["grade"] = wrong_grade
        with self.assertRaisesRegex(board.InvalidEvidence, "grade arm"):
            board.task_pair(*args)

    def test_ambiguous_baselines_in_either_order(self):
        control, candidate = legacy_fixture()
        candidate["saved_pairing"] = {"numeric_pass": True, "p_value": 0.125}
        other = {**control, "id": "second-historical"}
        for order in ([control, other], [other, control]):
            with self.assertRaisesRegex(board.InvalidEvidence, "ambiguous legacy control"):
                board.legacy_numeric(order, candidate, suite=control["suite"])
            self.assertTrue(board.legacy_numeric(order, candidate, suite=control["suite"], control_id=control["id"])["conditional_numeric_pass"])
        with self.assertRaisesRegex(board.InvalidEvidence, "legacy control owner"):
            board.legacy_numeric([{**control, "owner": "sparkplug"}], candidate, suite=control["suite"])

    def test_four_losses_pass_legacy_numbers_but_fail_new_quality(self):
        control, candidate = legacy_fixture()
        legacy = board.legacy_numeric([control], candidate, suite=control["suite"])
        self.assertEqual(legacy, dict(**board.FIXTURE_ONLY, both_correct=285, both_wrong=11, lost=4, gained=0, candidate_correct=285,
                                      candidate_errors=0, conditional_numeric_pass=True, p_value=0.125))
        with self.assertRaisesRegex(board.InvalidEvidence, "legacy recipe"):
            board.legacy_numeric([control], {**candidate, "recipe": "mxfp4"}, suite=control["suite"])
        plans = [task(str(i)) for i in range(300)]
        result = board.task_pair(*task_fixture(plans, lambda arm, case: (int(case) < (289 if arm == "control" else 285), 100)))
        self.assertEqual(result["endpoints"]["overall"]["losses"], 4)
        self.assertEqual(result["conditional_verdict"], "fail")

    def test_zero_loss_boundary_and_repeated_variants(self):
        independent = [task(str(i)) for i in range(458)]
        repeated = [task("repeat", family="0", variant="alternate")]
        new = [task("new-family")]
        for extra, count, status, bound in (([], 458, "inconclusive", 0.010004574665),
                                            (repeated, 458, "inconclusive", 0.010004574665),
                                            (new, 459, "pass", 0.009982887366)):
            with self.subTest(extra=extra):
                result = board.task_pair(*task_fixture(independent + extra))
                endpoint = result["endpoints"]["code_repair"]
                self.assertEqual((endpoint["declared_families"], endpoint["losses"], endpoint["conditional_verdict"]), (count, 0, status))
                self.assertAlmostEqual(endpoint["upper_loss_probability"], bound, places=11)
                self.assertEqual(result["conditional_verdict"], "inconclusive")
        all_strata = [task(f"{stratum}/{i}", stratum=stratum) for stratum in board.STRATA for i in range(459)]
        full = board.task_pair(*task_fixture(all_strata))
        self.assertEqual(full["endpoints"]["overall"]["declared_families"], 1836)
        self.assertEqual(full["conditional_verdict"], "pass")
        self.assertFalse(full["eligible_for_live_claim"])

    def test_failed_controls_and_unverified_grades_cannot_count_as_no_loss(self):
        args = task_fixture([task("repair")])
        args[2][0]["tasks"][0]["attempts"][0]["timed_out"] = True
        args[2][0]["tasks"][0]["attempts"][0]["grade"]["passed"] = False
        with self.assertRaisesRegex(board.InvalidEvidence, "failed task control"):
            board.task_pair(*args)
        args[2][0]["tasks"][0]["attempts"][0]["timed_out"] = False
        args[2][0]["tasks"][0]["attempts"][0]["grade"]["passed"] = True
        args[2][1]["tasks"][0]["attempts"][0]["grade"]["valid"] = False
        with self.assertRaisesRegex(board.InvalidEvidence, "grade valid"):
            board.task_pair(*args)

    def test_grade_denominator_timeout_late_confirmation_and_recovery(self):
        plans = [task(case) for case in ("wrong", "timeout", "late", "recovered")]
        args = task_fixture(plans, lambda arm, _: (arm == "control", 20_000_000))
        arm = args[2][1]
        wrong, timeout, late, recovered = arm["tasks"]
        timeout["attempts"] = [task_attempt(plans[1], arm, 300_000_000, False, timeout=True)]
        late["attempts"] = [task_attempt(plans[2], arm, 300_000_001, True)]
        late["attempts"][0]["ended_us"] = 290_000_005
        recovered["attempts"].append(task_attempt(plans[3], arm, 90_000_000, True, index=1, start=25_000_000))
        result = board.task_pair(*args)
        self.assertEqual(result["summaries"]["candidate"], dict(cases=4, correct=1, timeouts=1, late=1, retries=1))
        actual = result["tasks"]["candidate"]
        for case in (wrong["case"], timeout["case"], late["case"]):
            self.assertEqual(actual[case]["status"], case)
            self.assertEqual(actual[case]["capped_us"], 300_000_000)
        self.assertEqual(actual["recovered"], dict(passed=True, status="correct", elapsed_us=90_000_000,
                                                   capped_us=90_000_000, retries=1))

    def test_passing_overall_does_not_override_458_stratum_or_observed_loss(self):
        plans = [task(f"{stratum}/{i}", stratum=stratum) for stratum in board.STRATA for i in range(459)]
        underpowered = board.task_pair(*task_fixture(plans[1:]))
        self.assertEqual(underpowered["endpoints"]["overall"]["conditional_verdict"], "pass")
        self.assertEqual(underpowered["endpoints"]["code_repair"]["declared_families"], 458)
        self.assertEqual(underpowered["conditional_verdict"], "inconclusive")

        def grades(arm, case):
            if case == "code_repair/0":
                return arm == "control", 100
            if case in ("reasoning/0", "reasoning/1"):
                return arm == "candidate", 100
            return True, 100

        gains = board.task_pair(*task_fixture(plans, grades))
        self.assertGreater(gains["summaries"]["candidate"]["correct"], gains["summaries"]["control"]["correct"])
        self.assertEqual(gains["endpoints"]["overall"]["losses"], 1)
        self.assertEqual(gains["conditional_verdict"], "fail")

    def test_changed_gold_or_grader_invalidates_same_case_ids_and_grades(self):
        control, candidate = legacy_fixture()
        candidate["rows"][0]["gold"] = "different gold"
        with self.assertRaisesRegex(board.InvalidEvidence, "legacy gold"):
            board.legacy_numeric([control], candidate, suite=control["suite"])
        args = task_fixture([task("repair")])
        args[2][1]["tasks"][0]["attempts"][0]["grade"]["grader"] = "different grader"
        with self.assertRaisesRegex(board.InvalidEvidence, "grade grader"):
            board.task_pair(*args)

    def test_equal_count_grade_swaps_fail_the_attempt_join(self):
        args = task_fixture([task("repair")])
        grade = args[2][1]["tasks"][0]["attempts"][0]["grade"]
        grade["attempt"] += "/stale"
        with self.assertRaisesRegex(board.InvalidEvidence, "grade attempt"):
            board.task_pair(*args)


def matched_seed():
    return [wave(42, "solo", 1, range(1)), wave(42, "a", 8, range(8)),
            wave(42, "b", 8, range(8, 16)), wave(42, "all", 16, range(16))]


class HoldWitnesses(unittest.TestCase):
    def test_serial_c16_arithmetic_cannot_qualify_a_barrier_wave(self):
        plan = matched_seed()
        args = decode_fixture(plan, scope="matched")
        for index, row in enumerate(args[2][1]["waves"][-1]["requests"]):
            deliveries = row["client"]["deliveries"]
            for position, event in enumerate(deliveries):
                event["at_us"] = index * 80_000 + position * 75_000 // (len(deliveries) - 1)
        result = board.decode_pair(*args)[plan[-1]["wave"]]
        self.assertEqual(result["candidate"]["elapsed_us"], 1_275_000)
        self.assertEqual(result["candidate"]["numerator_ids"], 4080)
        self.assertTrue(result["candidate"]["arithmetic_threshold_met"])
        self.assertFalse(result["candidate"]["eligible_for_live_claim"])
        self.assertFalse(result["eligible_for_live_claim"])
        self.assertNotIn("target_met", result["candidate"])
        self.assertIn("submission barrier", result["unverified_live_joins"])

    def test_warm_decode_cannot_claim_unrestored_tokens(self):
        args = decode_fixture([wave(42, "solo", 1, range(1))])
        restore = args[2][1]["waves"][0]["requests"][0]["engine"]["restore"]
        restore.update(restored_tokens=0, shared_prefix=0)
        with self.assertRaisesRegex(board.InvalidEvidence, "restore restored_tokens"):
            board.decode_pair(*args)
        del restore["restored_tokens"]
        with self.assertRaisesRegex(board.InvalidEvidence, "missing restored_tokens"):
            board.decode_pair(*args)

    def test_fixed_total_cannot_hide_impossible_emissions_or_non_u32_id(self):
        args = decode_fixture([wave(42, "all", 16, range(16))])
        row = args[2][1]["waves"][0]["requests"][0]
        ids = [token for delivery in row["client"]["deliveries"] for token in delivery["ids"]]
        row["engine"].update(n_emit=[1, 255], emit_steps=[dict(position=0, k=0, ids=ids[:1]),
                                                         dict(position=1, k=7, ids=ids[1:])])
        with self.assertRaisesRegex(board.InvalidEvidence, "impossible n_emit"):
            board.decode_pair(*args)

        for out_of_range in (True, False):
            with self.subTest(out_of_range=out_of_range):
                args = decode_fixture([wave(42, "all", 16, range(16))])
                for arm in args[2]:
                    for key in ("requests", "solo"):
                        row = arm["waves"][0][key][0]
                        row["client"]["deliveries"][-1]["ids"][0] = 2**32 if out_of_range else 999
                reason = "invalid delivery IDs" if out_of_range else "emitted and delivered IDs"
                with self.assertRaisesRegex(board.InvalidEvidence, reason):
                    board.decode_pair(*args)

    def test_identical_local_solos_cannot_hide_cross_cohort_divergence(self):
        plan = matched_seed()
        args = decode_fixture(plan, scope="matched")
        for arm in args[2]:
            c16 = arm["waves"][-1]
            for key in ("requests", "solo"):
                row = c16[key][0]
                row["client"]["deliveries"][-1]["ids"][0] = 999
                row["engine"]["emit_steps"][-1]["ids"][0] = 999
        results = board.decode_pair(*args)
        self.assertTrue(all(result["within_wave_ids_scores_equal"] for result in results.values()))
        self.assertTrue(all(result["cross_cohort_ids_scores_equal"] is False for result in results.values()))
        self.assertTrue(all("lossless" not in result and not result["eligible_for_live_claim"] for result in results.values()))

    def test_simultaneous_cold_solo_records_fail_with_correct_terminal_summaries(self):
        first = cold_fixture("first", 5960, [5959], lane="headline")
        second = cold_fixture("second", 8139, [8138], lane="headline")
        protocol, _, arms, attestation = first
        protocol["cold"].extend(second[0]["cold"])
        pin = board.digest(protocol)
        for arm, source in zip(arms, second[2], strict=True):
            arm["protocol_sha256"] = pin
            arm["cold"].extend(source["cold"])
        control = arms[0]["cold"][1]["engine"]
        control["request_start_us"] += 595_900
        control["request_end_us"] += 595_900
        with self.assertRaisesRegex(board.InvalidEvidence, "overlapping cold requests"):
            board.cold_pair(protocol, pin, arms, attestation)

    def test_authoritative_cold_terminal_and_8192_cap_disagree_with_wrapper(self):
        args = cold_fixture("first", 5960, [5959], lane="headline")
        terminal = args[2][1]["cold"][0]["engine"]["terminal"]
        terminal["prefill_us"] = 900_000
        with self.assertRaisesRegex(board.InvalidEvidence, "terminal prefill_us"):
            board.cold_pair(*args)
        terminal["prefill_us"] = 595_900
        terminal["prefill_chunks"][0]["dur_us"] += 1
        with self.assertRaisesRegex(board.InvalidEvidence, "terminal prefill_chunks"):
            board.cold_pair(*args)
        with self.assertRaisesRegex(board.InvalidEvidence, "8192-cap tail shape"):
            board.cold_pair(*cold_fixture("tail", 8194, [8193]))
        args = cold_fixture("tail", 8194, [8192, 1])
        engine = args[2][1]["cold"][0]["engine"]
        engine["prefill_row_cap"] = engine["terminal"]["prefill_row_cap"] = 8193
        with self.assertRaisesRegex(board.InvalidEvidence, "tail prefill_row_cap"):
            board.cold_pair(*args)

    def test_distinct_families_do_not_excuse_wrong_observed_task_input(self):
        plans = [task(f"{stratum}/{i}", stratum=stratum) for stratum in board.STRATA for i in range(459)]
        args = task_fixture(plans)
        attempt = args[2][1]["tasks"][0]["attempts"][0]
        attempt["input_sha256"] = attempt["grade"]["input_sha256"] = plans[1]["input_sha256"]
        with self.assertRaisesRegex(board.InvalidEvidence, "observed task input_sha256"):
            board.task_pair(*args)
        attempt["input_sha256"] = plans[0]["input_sha256"]
        with self.assertRaisesRegex(board.InvalidEvidence, "grade input_sha256"):
            board.task_pair(*args)

    def test_family_aliases_cannot_turn_four_inputs_into_1836(self):
        plans = [dict(task(f"{stratum}/{i}", stratum=stratum),
                      input_sha256=hashlib.sha256(stratum.encode()).hexdigest(), snapshot=f"snapshot/{stratum}")
                 for stratum in board.STRATA for i in range(459)]
        self.assertEqual(len({plan["family"] for plan in plans}), 1836)
        self.assertEqual(len({plan["input_sha256"] for plan in plans}), 4)
        with self.assertRaisesRegex(board.InvalidEvidence, "task input and snapshot family alias"):
            board.task_pair(*task_fixture(plans))


class NormalizedControlWitnesses(unittest.TestCase):
    def test_matched_decode_must_fit_frozen_concurrency_and_context(self):
        for name, value in (("concurrency_limit", 1), ("context_limit", 1), ("context_limit", 767)):
            with self.subTest(control=name, value=value):
                protocol, _, arms, attestation = decode_fixture(matched_seed(), scope="matched")
                protocol["controls"][name] = value
                pin = board.digest(protocol)
                for arm in arms:
                    arm["controls"][name] = value
                    arm["protocol_sha256"] = pin
                with self.assertRaisesRegex(board.InvalidEvidence, name):
                    board.decode_pair(protocol, pin, arms, attestation)

    def test_matched_decode_cache_prefix_fits_joined_input(self):
        cases = (
            (511, 512, None),
            (12, 512, None),
            (512, 512, "restore must leave the final input token"),
            (513, 513, "shared_prefix exceeds input_tokens"),
            (12, 513, "shared_prefix exceeds input_tokens"),
        )
        for cached, shared, error in cases:
            with self.subTest(cached=cached, shared=shared):
                waves = matched_seed()
                cell = next(wave for wave in waves if wave["width"] == 16)
                cell["streams"][0]["cached_tokens"] = cached
                args = decode_fixture(waves, scope="matched", context_limit=768)
                for arm in args[2]:
                    observed = next(wave for wave in arm["waves"] if wave["wave"] == cell["wave"])
                    observed["requests"][0]["engine"]["restore"]["shared_prefix"] = shared
                if error is not None:
                    with self.assertRaisesRegex(board.InvalidEvidence, error):
                        board.decode_pair(*args)
                else:
                    verdict = board.decode_pair(*args)[cell["wave"]]
                    self.assertEqual(verdict["candidate"]["numerator_ids"], 4080)
                    self.assertTrue(verdict["candidate"]["arithmetic_threshold_met"])
                    self.assertFalse(verdict["eligible_for_live_claim"])

    def test_one_token_decode_input_cannot_restore_any_tokens(self):
        for cached in (0, 1):
            with self.subTest(cached=cached):
                cell = wave(42, "solo", 1, range(1))
                cell["streams"][0].update(input_tokens=1, cached_tokens=cached, solo_cached_tokens=0)
                args = decode_fixture([cell], context_limit=257)
                for arm in args[2]:
                    arm["waves"][0]["requests"][0]["engine"]["restore"]["shared_prefix"] = 1
                if cached:
                    with self.assertRaisesRegex(board.InvalidEvidence, "restore must leave the final input token"):
                        board.decode_pair(*args)
                else:
                    verdict = board.decode_pair(*args)[cell["wave"]]
                    self.assertEqual(verdict["candidate"]["numerator_ids"], 255)
                    self.assertFalse(verdict["eligible_for_live_claim"])

    def test_extra_build_metadata_cannot_disguise_a_a_as_source_a_b(self):
        protocol, _, arms, attestation = decode_fixture([wave(42, "solo", 1, range(1))], "A/A")
        protocol["builds"]["candidate"]["note"] = "metadata only"
        pin = board.digest(protocol)
        for arm in arms:
            arm["protocol_sha256"] = pin
        verdict, = board.decode_pair(protocol, pin, arms, attestation).values()
        self.assertEqual(verdict["label"], "A/A")
        protocol["label"] = "A/B"
        pin = board.digest(protocol)
        for arm in arms:
            arm["protocol_sha256"] = pin
        with self.assertRaisesRegex(board.InvalidEvidence, "comparison label"):
            board.decode_pair(protocol, pin, arms, attestation)

    def test_wave_key_must_match_frozen_typed_identity(self):
        waves = matched_seed()
        waves[0]["wave"] = "epoch-other/c16/all/99"
        with self.assertRaisesRegex(board.InvalidEvidence, "canonical wave key"):
            board.decode_pair(*decode_fixture(waves, scope="matched"))


if __name__ == "__main__":
    unittest.main()
