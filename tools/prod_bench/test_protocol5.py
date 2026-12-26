"""Offline fixtures only. No official code, corpus, Docker, server or weights in CI."""
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import subprocess
import urllib.request
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol5 as p  # noqa: E402
from protocol5_capture import Observe, write_all  # noqa: E402
from protocol5_external import EditableFiles, replay_turns  # noqa: E402

MODEL = "fixture"
PINS = p.manifest()
TRIAL = "d" * 24


def original_changes(task):
    return {name: dict(diff="", sha256=value) for name, value in p.evidence.ORIGINALS[task].items()}


def changed_file():
    return dict(sha256=p.sha(b"fixture\n"), diff="+fixture\n")


def quality_cli(root):
    script = root / "upstream/rigmark-quality/rigmark"
    script.parent.mkdir(parents=True)
    script.write_text("#!/usr/bin/env python3\nimport urllib.request\n"
                      "assert any(type(h).__name__ == 'Observe' for h in urllib.request._opener.handlers)\n")
    script.chmod(0o700)


def metadata():
    return dict(model="mistralai/NemoChonk-Nano-95B-A7B-Preview", model_revision="d"*40,
                artifact_sha256="b"*64, tokenizer_sha256="c"*64, binary_sha256="a"*64,
                engine_revision="e"*40, hardware="mock", topology="mock", quantisation="mxfp4",
                kv_cache_dtype="mock", serving_engine="mock", competing_traffic="none",
                clock_policy="mock", k_policy="auto", flags="mock", baseline="public-first44800",
                source="live", mtp_k=2, slots=8, max_concurrency=8, context_limit=262152, quality_image="sha256:"+"f"*64,
                shortlist_ids_le_blake3=PINS["prefix_ids_le_blake3"])


def echo(i=0):
    text = str(i).zfill(63)
    q = dict(model=MODEL, prompt=text, temperature=0, echo=True, max_tokens=1, logprobs=1)
    lp = dict(tokens=["<s>", *text, "!"], text_offset=[0, *range(64)],
              token_logprobs=[None] + [-1.0]*64, top_logprobs=[None] + [{v: -1.0} for v in text+"!"])
    answer = dict(model=MODEL, choices=[dict(index=0, finish_reason="length", text=text+"!", logprobs=lp)],
                  usage=dict(prompt_tokens=64, completion_tokens=1, total_tokens=65,
                             prompt_tokens_details=dict(cached_tokens=0)))
    row = dict(id=str(i), category="fixture", bucket="long_32k" if i == 46 else "short", prompt_tokens=64, scored_tokens=32,
               nll_sum=32.0, mean_nll=1.0, non_finite=0, ppl=2.7183, wall_s=.1)
    return q, answer, text, MODEL, row


def stream(n):
    elapsed = (n-1)/1000.
    return dict(prompt_tokens=100, cached_prompt_tokens=0, completion_tokens=n, stream_done_marker=True,
                output="ok", output_sha256=p.sha(b"ok"), finish_reason="stop",
                ttft_seconds=1., time_to_first_visible_seconds=1., decode_tokens_per_second=1000. if n > 1 else 0.,
                measured_sse_events=n, decode_seconds=elapsed, time_to_last_output_seconds=1.+elapsed,
                wall_seconds=1.+elapsed, response_tail_seconds=0.)


def sse(row):
    row.update(output="x"*row["completion_tokens"], reasoning_characters=0, reasoning_sha256=p.sha(b""))
    row["output_characters"] = len(row["output"])
    row["stream_sha256"] = row["output_sha256"] = p.sha(row["output"].encode())
    chunks = [dict(model=MODEL, choices=[dict(index=0, text=ch)]) for ch in row["output"]]
    chunks[-1]["choices"][0]["finish_reason"] = row["finish_reason"]
    usage = dict(prompt_tokens=row["prompt_tokens"], completion_tokens=row["completion_tokens"],
                 total_tokens=row["prompt_tokens"]+row["completion_tokens"],
                 prompt_tokens_details=dict(cached_tokens=row["cached_prompt_tokens"]))
    chunks.append(dict(model=MODEL, choices=[], usage=usage))
    return "".join("data: "+json.dumps(x)+"\n\n" for x in chunks) + "data: [DONE]\n\n"


def flat(value):
    return dict(median=value, minimum=value, maximum=value, p90=value)


def pairs(depth, count):
    bodies, raw = [], {}
    for lane in ("cold", "warm_replay"):
        rows = []
        for i in range(count):
            salt = f"{depth}-{i}"
            if lane == "cold":
                q = dict(model=MODEL, prompt=[i]*depth, cache_salt=salt, ignore_eos=True,
                         add_special_tokens=False, stream=True, temperature=0., max_tokens=8,
                         stream_options=dict(include_usage=True))
                bodies.extend([json.dumps(q)]*2)
            row = stream(8)
            row.update(prompt_tokens=depth, requested_prompt_tokens=depth, run=i+1,
                       cached_prompt_tokens=0 if lane == "cold" else depth-1,
                       cache_salt_sha256=p.sha(salt.encode()), effective_prefill_tokens_per_second=float(depth))
            rows.append(row)
        raw[lane] = dict(runs=rows, ttft_seconds=flat(1.),
                         effective_prefill_tokens_per_second=flat(float(depth)))
    return raw, bodies, depth, count, MODEL, set()


def sweep():
    raw, summary = {}, {}
    for c in (1, 2, 4, 8):
        raw[str(c)] = dict(per_stream_decode_tokens_per_second=flat(1000.), per_stream_ttft_seconds=flat(1.),
                           aggregate_end_to_end_tokens_per_second=flat(128.*c),
                           rounds=[dict(round=i+1, wall_seconds=2., completion_tokens=256*c,
                                        aggregate_end_to_end_tokens_per_second=128.*c,
                                        streams=[stream(256) for _ in range(c)]) for i in range(3)])
        summary[str(c)] = dict(aggregate_tokens_s=128.*c, stream_tokens_s=1000., stream_ttft_s=1.,
                               output_tokens=[256*c]*3)
    return raw, summary


class Contract(unittest.TestCase):
    def test_strict_json(self):
        for bad in ['{"trial":1,"trial":2}', 'NaN', 'Infinity', '-1e900']:
            with self.assertRaises(ValueError):
                p.parse(bad)

    def test_cannot_mix_baselines(self):
        p.metadata(metadata(), True, PINS)
        for k, v in (("source", "synthetic"), ("slots", 7), ("context_limit", 262151),
                     ("baseline", "historical"), ("shortlist_ids_le_blake3", "0"*64),
                     ("mtp_k", True), ("artifact_sha256", None), ("model_revision", "main")):
            with self.subTest(k=k), self.assertRaises((ValueError, TypeError)):
                p.metadata({**metadata(), k: v}, True, PINS)

    def test_partial_or_misaligned(self):
        p.echo(*echo())
        for field, value in (("token_logprobs", None), ("token_logprobs", -9999),
                             ("token_logprobs", float("nan")), ("text_offset", 42),
                             ("tokens", "x"), ("top_logprobs", {})):
            args = echo()
            args[1]["choices"][0]["logprobs"][field][3] = value
            with self.subTest(field=field), self.assertRaises((ValueError, KeyError)):
                p.echo(*args)
        args = echo()
        for col in args[1]["choices"][0]["logprobs"].values():
            col.pop()
        with self.assertRaises(ValueError):
            p.echo(*args)

    def test_generated_token_rendering(self):
        args = echo()
        choice = args[1]["choices"][0]
        for token, suffix, reason in (("!", "!", "length"), ("</s>", "", "stop"),
                                      ("[THINK]", "", "length"), (r"bytes:\xc3", "�", "length")):
            choice["finish_reason"] = reason
            choice["logprobs"]["tokens"][-1] = token
            choice["logprobs"]["top_logprobs"][-1] = {token: -1.0}
            choice["text"] = args[2] + suffix
            p.echo(*args)
            choice["text"] = args[2] + "?"
            with self.assertRaisesRegex(ValueError, "suffix"):
                p.echo(*args)

    def test_explicit_counters_required(self):
        args = echo()
        del args[1]["usage"]["prompt_tokens_details"]
        with self.assertRaises(KeyError):
            p.echo(*args)
        for value in (None, -1, 0., True, 100):
            with self.assertRaises(ValueError):
                p.stream(dict(stream(256), cached_prompt_tokens=value), 256)
        with self.assertRaises(ValueError):
            p.stream(dict(stream(10), finish_reason="length"), 256)

    def test_short_and_long(self):
        x = [echo(i) for i in range(47)]
        rows = [e[-1] for e in x]
        items = [dict(id=str(i), text=e[2], category="fixture") for i, e in enumerate(x)]
        corpus = dict(short=items[:-1], long_32k=items[-1])
        def group(n):
            return dict(chunks=n, non_finite=0, scored_tokens=32*n, mean_nll=1., ppl=2.7183, wall_s=round(.1*n, 2))
        long = {k: v for k, v in rows[-1].items() if k not in ("id", "category", "bucket", "nll_sum")}
        s = dict(supported=True, api_mode="echo", corpus_sha256=PINS["corpus_sha256"],
                 skip_tokens=32, short=group(46), long_32k=long, overall=group(47))
        args = dict(chunks=rows, summary=s), s, corpus, [a[:2] for a in x], MODEL, PINS
        p.fidelity(*args)
        s["short"]["ppl"] = 0.
        with self.assertRaises(ValueError):
            p.fidelity(*args)
        s["short"] = group(46)
        rows[-1]["ppl"] = long["ppl"] = -1.
        with self.assertRaises(ValueError):
            p.fidelity(*args)
        rows.pop()
        with self.assertRaises(ValueError):
            p.fidelity(*args)

    def test_split_utf8_offsets(self):
        q, reply, text, model, score = echo()
        text = "é" + text[2:]
        q["prompt"] = text
        choice = reply["choices"][0]
        choice["text"] = text + "!"
        cols = choice["logprobs"]
        cols["tokens"][1:3] = [r"bytes:\xc3", r"bytes:\xa9"]
        cols["top_logprobs"][1:3] = [{v: -1.0} for v in cols["tokens"][1:3]]
        cols["text_offset"] = [0, 0, *range(63)]
        p.echo(q, reply, text, model, score)
        cols["text_offset"][2] = 1
        with self.assertRaisesRegex(ValueError, "offsets"):
            p.echo(q, reply, text, model, score)

    def test_pair_identity(self):
        p.prefill(*pairs(8192, 3))
        args = pairs(8192, 3)
        args[0]["cold"]["runs"][1]["effective_prefill_tokens_per_second"] = 999999.
        with self.assertRaises(ValueError):
            p.prefill(*args)
        for value in (None, False, 0., -1, 1, 8192):
            args = pairs(64, 1)
            args[0]["cold"]["runs"][0]["cached_prompt_tokens"] = value
            with self.assertRaises(ValueError):
                p.prefill(*args)
        args = pairs(64, 1)
        del args[0]["warm_replay"]["runs"][0]["cached_prompt_tokens"]
        with self.assertRaises(KeyError):
            p.prefill(*args)
        args = pairs(64, 2)
        args[1][1] = args[1][2]
        with self.assertRaises(ValueError):
            p.prefill(*args)
        args = pairs(64, 2)
        args[1][2:] = args[1][:2]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            p.prefill(*args)

    def test_sweep(self):
        r, s = sweep()
        p.concurrency(r, s)
        r["8"]["rounds"][0]["wall_seconds"] = 1.5
        with self.assertRaisesRegex(ValueError, "aggregate"):
            p.concurrency(r, s)
        r, s = sweep()
        r["4"]["rounds"][1]["streams"][-1]["stream_done_marker"] = False
        with self.assertRaises(ValueError):
            p.concurrency(r, s)
        r, s = sweep()
        r["1"]["rounds"][0]["streams"][0]["decode_tokens_per_second"] = 10.
        with self.assertRaisesRegex(ValueError, "timing"):
            p.concurrency(r, s)
        p.stream(stream(1), 256)

    def test_staggered(self):
        requests = [dict(stream=i, scheduled_s=i, start_s=i+.25, end_s=i+7.25, complete=True, done=True, ttft_s=.5,
                         events=[dict(visible=True, s=i+.75)], finish_reason="length", max_visible_gap_s=None,
                         prompt_sha256=str(i), usage=dict(prompt_tokens=12000, completion_tokens=400, total_tokens=12400,
                                                         prompt_tokens_details=dict(cached_tokens=0)))
                    for i in range(4)]
        raw = dict(salt=TRIAL+"-0", portable=False, wall_s=10., requests=requests, complete=True)
        s = dict(wall_s=10., complete=True, streams=[
            {k: row[k] for k in ("ttft_s", "max_visible_gap_s", "usage")} for row in requests])
        p.staggered(raw, s, TRIAL, 0, [])
        requests[0]["max_visible_gap_s"] = .5
        with self.assertRaises(ValueError):
            p.staggered(raw, s, TRIAL, 0, [])
        requests[0]["max_visible_gap_s"] = None
        requests[-1]["start_s"] = 99.
        with self.assertRaises(ValueError):
            p.staggered(raw, s, TRIAL, 0, [])
        requests[-1]["start_s"] = 3.25
        requests[-1]["scheduled_s"] = 0
        with self.assertRaises(ValueError):
            p.staggered(raw, s, TRIAL, 0, [])

    def test_quality_failure_is_distinct_from_unfinished(self):
        image = metadata()["quality_image"]
        task = "python-expiry"
        result = dict(exit_code=0, timeout=False, output="")
        r = dict(requested_model=MODEL, task=task, model_match=True, runtime_image_id=image,
                 changes={"expiry.py": changed_file(), "test_expiry.py": changed_file()},
                 started_at="2026-12-26T17:00:00+00:00", finished_at="2026-12-26T17:00:20.001000+00:00",
                 request=dict(max_tokens=16384, task_seconds=300, reasoning_effort="low", temperature=0,
                              top_p=1, seed=20261011, thinking="default", max_steps=0),
                 run_group="a"*32, observed_models=[MODEL], passed=False,
                 checks=dict(acceptance=False, public_tests=True, regression_test_added=True),
                 acceptance=dict(result, exit_code=1, public_tests=result),
                 usage=dict(completion_tokens=10, prompt_tokens=100, reasoning_tokens=2),
                 conversation_finished=True, artefact_passed=False, elapsed_seconds=20., failure=None,
                 events=[dict(step=1, message=dict(content="wrong"),
                              usage=dict(prompt_tokens=100, prompt_tokens_details=dict(cached_tokens=0),
                                         completion_tokens=10, total_tokens=110,
                                         completion_tokens_details=dict(reasoning_tokens=2)),
                              finish_reason="stop")], answer="wrong", steps=1)
        s = dict(passed=False, finished=True, wall_s=20., failure=None, tokens=10)
        p.quality(r, s, task, MODEL, image)
        for value in (None, "2026-12-26T16:59:40+00:00", "2026-12-26T17:00:20",
                      "2026-12-26T18:00:20+01:00", "not a time"):
            with self.assertRaisesRegex(ValueError, "UTC"):
                p.quality(dict(r, finished_at=value), s, task, MODEL, image)
        with self.assertRaisesRegex(ValueError, "UTC"):
            p.quality({k: v for k, v in r.items() if k != "started_at"}, s, task, MODEL, image)
        with self.assertRaises(ValueError):
            p.quality(dict(r, conversation_finished=False), s, task, MODEL, image)
        r.update(artefact_passed=True, passed=True)
        r["checks"]["acceptance"] = s["passed"] = True
        r["acceptance"]["exit_code"] = 0
        p.quality(r, s, task, MODEL, image)
        for target in (r["acceptance"], result):
            for k, v in (("exit_code", 1), ("exit_code", False), ("timeout", True)):
                with patch.dict(target, {k: v}), self.assertRaisesRegex(ValueError, "coding|process"):
                    p.quality(r, s, task, MODEL, image)
        for key in ("prompt_tokens", "reasoning_tokens"):
            with patch.dict(r["usage"], {key: 0}), self.assertRaisesRegex(ValueError, "totals"):
                p.quality(r, s, task, MODEL, image)
        with patch.dict(r["events"][0]["usage"], total_tokens=0), self.assertRaises(ValueError):
            p.quality(r, s, task, MODEL, image)
        with self.assertRaisesRegex(ValueError, "coding"):
            p.quality(dict(r, checks={"acceptance": True}), s, task, MODEL, image)
        with self.assertRaisesRegex(ValueError, "unfinished"):
            p.quality(dict(r, failure="task deadline exceeded", passed=False),
                      dict(s, failure="task deadline exceeded"), task, MODEL, image)

    def test_serial_quality_windows(self):
        first = dict(task="python-expiry", started_at="2026-12-26T10:00:00+00:00",
                     finished_at="2026-12-26T10:00:20+00:00")
        previous = p.evidence.check_window(first)
        second = dict(task="node-idempotency", started_at=first["finished_at"],
                      finished_at="2026-12-26T10:00:40+00:00")
        p.evidence.check_window(second, previous)
        for start in ("2026-12-26T09:59:00+00:00", "2026-12-26T10:00:19.999999+00:00"):
            with self.assertRaisesRegex(ValueError, "serial quality UTC discontinuity"):
                p.evidence.check_window(dict(second, started_at=start), previous)

    def test_test_only_edit_cannot_fix_independent_acceptance(self):
        success = dict(exit_code=0, timeout=False, output="")
        for task, source, test in (("python-expiry", "expiry.py", "test_expiry.py"),
                                   ("node-idempotency", "store.js", "store.test.js")):
            changes = original_changes(task)
            changes[test] = changed_file()
            r = dict(task=task, changes=changes, acceptance=dict(success, public_tests=success),
                     checks=dict(acceptance=True, public_tests=True, regression_test_added=True))
            with self.assertRaisesRegex(ValueError, "unchanged failing coding"):
                p.grade_evidence(r)
            with patch.dict(changes, {source: changed_file()}):
                p.grade_evidence(r)
            r["checks"]["acceptance"] = False
            r["acceptance"]["exit_code"] = 1
            p.grade_evidence(r)
            with patch.dict(changes[source], diff="+forged"), self.assertRaisesRegex(ValueError, "identity"):
                p.grade_evidence(r)

    def test_unchanged_go_inputs(self):
        for task in ("go-worker-pool", "go-transfer-ledger"):
            success = dict(exit_code=0, timeout=False, output="")
            r = dict(task=task, changes=original_changes(task), acceptance=dict(success, public_tests=success),
                     checks=dict(acceptance=True, public_tests=True, regression_test_added=False))
            with self.assertRaisesRegex(ValueError, "unchanged failing coding"):
                p.grade_evidence(r)
            r["acceptance"]["timeout"] = True
            r["checks"]["acceptance"] = False
            p.grade_evidence(r)

    def test_original_after_noop_or_restore(self):
        # Test final identity after real in-memory writes, with a synthetic pin.
        task, name = "python-expiry", "expiry.py"
        spec = dict(editable=[name], files={name: "original\n"})
        with patch.dict(p.evidence.ORIGINALS, {task: {name: p.sha(b"original\n")}}):
            p.evidence.check_originals(task, spec)
            with self.assertRaisesRegex(ValueError, "unexpected original"):
                p.evidence.check_originals(task, dict(spec, files={name: "another"}))
            workspace = EditableFiles(spec)
            success = dict(exit_code=0, timeout=False, output="")
            row = dict(task=task, changes=original_changes(task), acceptance=dict(success, public_tests=success),
                       checks=dict(acceptance=True, public_tests=True, regression_test_added=False))
            for writes in ([], ["original\n"], ["changed\n", "original\n"]):
                for content in writes:
                    (workspace / name).write_text(content)
                workspace.verify(row, spec)
                with self.assertRaisesRegex(ValueError, "unchanged failing coding"):
                    p.grade_evidence(row)

    def test_recorded_regression(self):
        name = "test_expiry.py"
        spec = dict(files={name: "line\n", "expiry.py": "impl\n"}, editable=[name, "expiry.py"])
        workspace = EditableFiles(spec)
        changes = {k: dict(sha256=p.sha(v.encode()), diff="") for k, v in spec["files"].items()}
        row = dict(task="python-expiry", changes=changes, checks=dict(regression_test_added=False))
        workspace.verify(row, spec)
        with self.assertRaisesRegex(ValueError, "roster"):
            workspace.verify(dict(row, changes={name: changes[name]}), spec)
        for key in ("sha256", "diff"):
            with patch.dict(changes["expiry.py"], {key: "corrupt"}), self.assertRaisesRegex(ValueError, "expiry.py"):
                workspace.verify(row, spec)
        extra = "regression fixture line\n"
        diff = f"--- original/{name}\n+++ candidate/{name}\n@@ -1 +1,2 @@\n line\n+"+extra
        changes[name] = dict(diff=diff, sha256=p.sha(("line\n"+extra).encode()))
        row["checks"]["regression_test_added"] = True
        with self.assertRaisesRegex(ValueError, "unexplained"):
            workspace.verify(row, spec)
        editor, guard = Mock(), Mock()
        guard.notices = []
        guard.observe.return_value = guard.exploration.return_value = (None, None)
        guard.digest.side_effect = [b"old", b"new"]
        def write(op, args):
            self.assertEqual(op, "write_file")
            data = json.loads(args)
            (workspace / data["path"]).write_text(data["content"])
            return dict(written=data["path"])
        editor.call.side_effect = write
        fn = dict(name="write_file", arguments=json.dumps(dict(path=name, content="line\r\n"+extra)))
        row.update(calls=[dict(fn, result=dict(written=name))], governor_notices=[],
                   events=[dict(message=dict(tool_calls=[dict(function=fn)])), dict(message=dict(content="done"))])
        replay_turns(row, [dict(messages=[{}]), dict(messages=[{}]*3)], editor, guard)
        guard.exploration.assert_called_once_with(1, True)
        workspace.verify(row, spec)
        row["checks"]["regression_test_added"] = False
        with self.assertRaisesRegex(ValueError, "regression"):
            workspace.verify(row, spec)
        row["calls"][0]["result"]["written"] = "elsewhere"
        guard.digest.side_effect = [b"old"]
        with self.assertRaisesRegex(ValueError, "edit result"):
            replay_turns(row, [dict(messages=[{}]), dict(messages=[{}]*3)], editor, guard)

    def test_quality_mandatory_stop_and_reminder(self):
        # Script outcomes only. The external child uses the actual pinned governor.
        note = dict(kind="repeated_read", message="fixture reminder")
        def replay(n, turn, supplied=note, text=note["message"]):
            guard, editor = Mock(), Mock()
            guard.notices = [note]
            guard.digest.return_value = b"unchanged"
            guard.observe.side_effect = [(None, None), (None, None), (note["message"], None), (None, "stop")]
            guard.exploration.return_value = (None, None)
            fn = dict(name="list_files", arguments="{}")
            calls = [dict(fn, result={"files": []}) for _ in range(n)]
            events = [dict(message=dict(tool_calls=[dict(function=fn)])) for _ in calls]
            events.append(dict(message=dict(content="done")))
            row = dict(calls=calls, events=events, governor_notices=[supplied])
            requests = [dict(messages=[{}])]
            for i in range(1, n+1):
                history = requests[-1]["messages"] + [{}, {}]
                if turn == i:
                    history.append(dict(role="user", content=text))
                requests.append(dict(messages=history))
            replay_turns(row, requests, editor, guard)
            editor.call.assert_not_called()
        replay(3, 3)
        for turn in (1, 2, None):
            with self.assertRaisesRegex(ValueError, "reminder"):
                replay(3, turn)
        with self.assertRaisesRegex(ValueError, "mandatory"):
            replay(4, 3)
        with self.assertRaisesRegex(ValueError, "notice record"):
            replay(3, 3, dict(note, kind="other"))
        with self.assertRaisesRegex(ValueError, "reminder"):
            replay(3, 3, dict(note, message="invented"), "invented")

    def test_last_notice_and_exploration_priority(self):
        guard = Mock()
        guard.notices = [dict(kind=k, message=k) for k in ("one", "two", "three")]
        guard.observe.side_effect = [("one", None), ("two", None)]
        guard.exploration.return_value = ("three", None)
        guard.digest.return_value = "same"
        fn = dict(name="run_tests", arguments="{}")
        calls = [dict(fn, result=dict(exit_code=0, timeout=False, output=""))]*2
        row = dict(calls=calls, events=[dict(message=dict(tool_calls=[dict(function=fn)]*2)),
                                        dict(message=dict(content="done"))], governor_notices=guard.notices)
        editor = Mock()
        replay_turns(row, [dict(messages=[{}]), dict(messages=[{}]*4+[dict(role="user", content="three")])],
                     editor, guard)
        editor.call.assert_not_called()
        guard.exploration.assert_called_once_with(1, False)

    def test_recorded_authority_and_pdf(self):
        r = dict(task="evidence-revisions", calls=[], acceptance=None, checks=dict(read_authority=True))
        with self.assertRaisesRegex(ValueError, "authority"):
            p.grade_evidence(r)
        r["calls"].append(dict(name="read_file", arguments='{"path":"approved-v2.txt"}'))
        p.grade_evidence(r)
        cases = {k: dict(execution=dict(exit_code=1, timeout=False, output=""))
                 for k in ("public", "hidden-1", "hidden-2")}
        r = dict(task="statement-redact", checks=dict.fromkeys(cases, False),
                 changes=original_changes("statement-redact"),
                 acceptance=dict(exit_code=1, timeout=False, output=json.dumps(cases)))
        p.grade_evidence(r)
        with patch.dict(r["acceptance"], timeout=True), self.assertRaisesRegex(ValueError, "timeout"):
            p.grade_evidence(r)
        cases["public"]["execution"]["timeout"] = True
        r["acceptance"]["output"] = json.dumps(cases)
        with self.assertRaisesRegex(ValueError, "timeout"):
            p.grade_evidence(r)
        r["acceptance"]["timeout"] = True
        p.grade_evidence(r)
        r["checks"]["public"] = True
        with self.assertRaisesRegex(ValueError, "statement"):
            p.grade_evidence(r)

    def test_pdf_judge_consistency(self):
        verdict = dict(valid_pdf=True, transaction_count=True, transaction_order=True, dates_amounts_balances=True,
                       other_text_preserved=True, no_extractable_sender_names=True, no_visible_sender_names=True)
        cases = {k: dict(execution=dict(exit_code=0, timeout=False, output=""), judge=verdict, judge_error="")
                 for k in ("public", "hidden-1", "hidden-2")}
        r = dict(task="statement-redact", checks=dict.fromkeys(cases, True),
                 changes={"redact_statement.py": changed_file()},
                 acceptance=dict(exit_code=0, timeout=False, output=json.dumps(cases)))
        p.grade_evidence(r)
        with self.assertRaisesRegex(ValueError, "unchanged statement stub"):
            p.grade_evidence(dict(r, changes=original_changes(r["task"])))
        cases["public"]["judge_error"] = "failure"
        r["acceptance"]["output"] = json.dumps(cases)
        with self.assertRaisesRegex(ValueError, "statement"):
            p.grade_evidence(r)
        cases["public"]["judge"] = {}
        r["checks"]["public"] = False
        r["acceptance"].update(exit_code=1, output=json.dumps(cases))
        for timeout in (True, False):
            r["acceptance"]["timeout"] = timeout
            p.grade_evidence(r)

    def test_pdf_stub_single_success_and_count_dependencies(self):
        success = dict(exit_code=0, timeout=False, output="")
        cases = dict(public=dict(execution=success),
                     **{"hidden-1": dict(execution=dict(success, exit_code=1)),
                        "hidden-2": dict(execution=dict(success, exit_code=1))})
        row = dict(task="statement-redact", changes=original_changes("statement-redact"),
                   checks=dict.fromkeys(cases, False), acceptance=dict(success, exit_code=1))

        def verify():
            row["acceptance"]["output"] = json.dumps(cases)
            p.grade_evidence(row)

        with self.assertRaisesRegex(ValueError, "unchanged statement stub"):
            verify()
        flags = ("transaction_order", "dates_amounts_balances", "other_text_preserved",
                 "no_extractable_sender_names")
        verdict = dict.fromkeys(flags, True)
        verdict.update(valid_pdf=True, transaction_count=True, no_visible_sender_names=True)
        cases["public"].update(judge=verdict, judge_error="")
        row["checks"]["public"] = True
        with self.assertRaisesRegex(ValueError, "unchanged statement stub"):
            verify()
        row["changes"]["redact_statement.py"] = changed_file()
        verify()
        cases["hidden-1"] = dict(execution=success, judge=dict(valid_pdf=False), judge_error="")
        row["checks"]["public"] = False
        verdict.update(transaction_count=False, **dict.fromkeys(flags, False))
        for visible in (True, False):
            verdict["no_visible_sender_names"] = visible
            verify()
            for flag in flags:
                with patch.dict(verdict, {flag: True}), self.assertRaisesRegex(ValueError, "statement count"):
                    verify()

    def test_needle_coverage(self):
        depths = [16384, 32768, 65536, 131072]
        cases = [dict(depth=d, table=t, query=q, passed=False, error=None, finish_reason="stop",
                      key="key", code="code", expected="12345678", got="87654321", wall_s=.1,
                      prompt_tokens=d, cached_prompt_tokens=0, completion_tokens=1, output_tail="wrong")
                 for d in depths for t in range(2) for q in range(3)]
        s = dict(total=24, passed=0, pass_rate=0., depths={str(d): dict(total=6, passed=0) for d in depths})
        raw = dict(summary=s, cases=cases)
        p.needles(raw, s)
        cases[0]["passed"] = True
        s.update(passed=1, pass_rate=round(1/24, 4))
        s["depths"]["16384"]["passed"] = 1
        with self.assertRaisesRegex(ValueError, "identity"):
            p.needles(raw, s)
        cases[0]["passed"] = False
        s.update(passed=0, pass_rate=0.)
        s["depths"]["16384"]["passed"] = 0
        cases[-1] = cases[0]
        with self.assertRaises(ValueError):
            p.needles(raw, s)

    def test_decode_requests(self):
        raw, s, requests = dict(decode={}, trial=TRIAL), {}, []
        for k in ("code", "prose", "structured"):
            s[k] = dict(gate=dict(passed=5, total=5))
            rows = [dict(**stream(50), run=i, request=dict(messages=[dict(content=k+str(i))]),
                         completion_validation=dict(valid=True)) for i in range(1, 6)]
            raw["decode"][k] = dict(runs=rows)
            requests.extend(row["request"] for row in rows)
        labels = [f"{k}/{i}" for k in raw["decode"] for i in range(1, 6)]
        raw["duplicate_outputs"] = [list(pair) for pair in zip(labels, labels[1:])]
        review = p.decode(raw, s, requests, TRIAL)
        self.assertEqual(len(review), 14)
        self.assertEqual(len(set(review[0]["prompt_sha256"])), 2)
        # A completed but wrong structured answer retains its original negative grade.
        rows[0]["completion_validation"]["valid"] = False
        s["structured"]["gate"]["passed"] = 4
        p.decode(raw, s, requests, TRIAL)
        with self.assertRaisesRegex(ValueError, "warnings"):
            p.decode(dict(raw, duplicate_outputs=[]), s, requests, TRIAL)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            p.decode(raw, s, [requests[1]] + requests[1:], TRIAL)
        with self.assertRaises(ValueError):
            p.decode(raw, s, requests, "other")
        rows[0]["finish_reason"] = "length"
        with self.assertRaises(ValueError):
            p.decode(raw, s, requests, TRIAL)

    def test_cli_no_accidental_launch(self):
        for url, flag in (("http://127.0.0.1:8000", []), ("https://example.org", ["--execute"])):
            argv = ["adapter", "full", "--suite", "./suite", "--out", tempfile.gettempdir(), "--base-url", url] + flag
            with patch.object(p, "checkout", return_value=({}, {})), patch.object(p, "collect") as call, \
                    patch.object(sys, "argv", argv), self.assertRaisesRegex(ValueError, "loopback"):
                p.main()
            call.assert_not_called()
        with patch.object(sys, "argv", argv[:-1]+["--exec"]), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            p.main()
        with patch.object(p, "checkout", return_value=({}, {})), patch.object(sys, "argv", argv+["--out", str(p.HERE)]), \
                self.assertRaisesRegex(ValueError, "outside both"):
            p.main()

    def test_exact_lane_selection_includes_sweep(self):
        run = dict(base="http://127.0.0.1:8000", mode="full", model=MODEL, trial=TRIAL)
        with tempfile.TemporaryDirectory() as work, patch.object(p.subprocess, "run") as invoke:
            invoke.return_value = subprocess.CompletedProcess([], 0)
            quality_cli(Path(work))
            p.collect(Path(work), Path(work), run, PINS)
            argv, = invoke.call_args.args
            self.assertEqual(argv[:5], [sys.executable, "-IB", str(p.HERE / "protocol5_capture.py"),
                                        "client", str(Path(work) / "run.py")])
            self.assertEqual(argv[argv.index("--lanes")+1:],
                             ["decode", "prefill", "c4", "quality", "needles", "fidelity", "concurrency"])
            self.assertEqual(argv[argv.index("--trial")+1], TRIAL)
            self.assertNotIn("--portable", argv)
            self.assertNotIn("OPENAI_API_KEY", invoke.call_args.kwargs["env"])
            self.assertEqual(p.read(Path(work) / "client.json")["returncode"], 0)

    def test_failed_cli_retains_original_files(self):
        with tempfile.TemporaryDirectory() as work:
            checkout, out = Path(work) / "external", Path(work) / "failed"
            checkout.mkdir()
            quality_cli(checkout)
            (checkout / "run.py").write_text("""
import pathlib
import subprocess
import sys
import urllib.request
out = pathlib.Path(sys.argv[sys.argv.index('--out')+1])
out.mkdir()
(out / 'partial.bin').write_bytes(bytes([255]))
print('child failure', file=sys.stderr)
assert any(type(h).__name__ == 'Observe' for h in urllib.request._opener.handlers)
subprocess.run([pathlib.Path(__file__).parent / 'upstream/rigmark-quality/rigmark'], check=True)
sys.exit(9)
""")
            meta = Path(work) / "metadata.json"
            p.save(meta, metadata())
            args = ["adapter", "full", "--suite", str(checkout), "--out", str(out), "--model", MODEL,
                    "--metadata", str(meta), "--base-url", "http://127.0.0.1:8000", "--execute"]
            old = p.os.umask(0o077)
            self.addCleanup(p.os.umask, old)
            with patch.object(p, "checkout", return_value=({}, {})), patch.object(sys, "argv", args), \
                    patch.object(p.subprocess, "check_output", return_value=metadata()["quality_image"]), \
                    self.assertRaises(subprocess.CalledProcessError):
                p.main()
            self.assertEqual(p.read(out / "client.json")["returncode"], 9)
            self.assertEqual((out / "client.ready").read_text(), str(checkout / "run.py"))
            self.assertEqual((out / "quality.ready").read_text(), str(checkout / "upstream/rigmark-quality/rigmark"))
            self.assertIn("child failure", (out / "client.log").read_text())
            self.assertEqual((out / "official/partial.bin").read_bytes(), b"\xff")
            self.assertEqual(p.read(out / "exit.json")["stage"], "collection")
            self.assertEqual(p.read(out / "inventory.json"), p.files(out, "inventory.json"))
            with self.assertRaisesRegex(ValueError, "failed run"):
                p.verify(checkout, out, PINS, {}, {})

    def test_recorder_paths_and_short_writes(self):
        with patch.object(p.subprocess, "run") as invoke, self.assertRaisesRegex(ValueError, "separator"):
            p.collect(Path("suite"), Path("a:b/result"), {}, PINS)
        invoke.assert_not_called()
        class Short(BytesIO):
            def write(self, data):
                return super().write(data[:2])
        target = Short()
        write_all(target, b"abcde")
        self.assertEqual(target.getvalue(), b"abcde")
        with patch.object(target, "write", return_value=0), self.assertRaises(OSError):
            write_all(target, b"xx")

    def test_unsealed_is_failure(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work)
            with patch.object(p, "files", side_effect=OSError("inventory")), self.assertRaises(OSError):
                p.seal(out, dict(collection=True, validation=True, success=False))
            self.assertEqual(p.read(out / "exit.json"), dict(collection=True, validation=True,
                             sealed=False, success=False, seal_error="OSError", seal_reason="inventory", stage="seal"))

    def test_trial_and_original_inventory(self):
        plan = dict(version=5, prefill_depths=[8192], quality_tasks=["sample"])
        run = dict(model=MODEL, trial=TRIAL)
        lanes = {k: {} for k in PINS["lanes"]}
        result = {k: PINS[k] for k in ("suite", "upstreams", "comparison_id", "effort")}
        result.update(run, requested=PINS["lanes"], protocol=plan, appliance=metadata(),
                      lanes=lanes, errors={}, portable=False)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            card = root / "CARD.md"
            card.write_text("synthetic")
            (root / "quality").mkdir()
            for name in ("concurrency", "fidelity", "needles", "rigmark", "quality/fixture-sample",
                         "prefill-8192", "c4-0", "c4-1", "c4-2", "c4-3"):
                p.save(root / (name+".json"), {})
            def seal(**override):
                (root / "result.json").write_text(json.dumps({**result, **override}))
                (root / "SHA256SUMS").write_text("".join(
                    f"{p.checksum(f)}  {f.relative_to(root)}\n" for f in sorted(root.rglob("*"))
                    if f.is_file() and f.name != "SHA256SUMS"))

            args = root, run, PINS, plan, metadata()
            seal()
            self.assertEqual(p.trial_result(*args), lanes)
            card.write_text("changed")
            with self.assertRaisesRegex(ValueError, "checksums"):
                p.trial_result(*args)
            for change in (dict(protocol={"version": 4}), dict(trial="other"), dict(experimental=True),
                           dict(upstreams={}), dict(portable=True), dict(errors={"c4": "timeout"}),
                           dict(lanes={}), dict(requested=PINS["lanes"][:-1]), dict(appliance={})):
                seal(**change)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    p.trial_result(*args)
            (root / "rigmark.json").unlink()
            seal()
            with self.assertRaisesRegex(ValueError, "roster"):
                p.trial_result(*args)

    def test_failed_transport_saved_as_bytes(self):
        base = "http://127.0.0.1:8000"
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            recorder = Observe(base, root)
            first = urllib.request.Request(base + "/tokenize", data=b"bad")
            recorder.http_request(first)
            self.assertEqual((first.capture / "request.bin").read_bytes(), b"bad")
            self.assertFalse((first.capture / "response.bin").exists())
            second = urllib.request.Request(base + "/v1/completions", data=b"{}")
            recorder.http_request(second)
            body = BytesIO(b"\xff")
            body.status, body.headers = 400, {}
            with recorder.http_response(second, body) as received:
                self.assertEqual(received.read(), b"\xff")
            self.assertEqual((second.capture / "response.bin").read_bytes(), b"\xff")
            self.assertEqual(p.read(second.capture / "response.json")["status"], 400)

    def test_stream_evidence(self):
        row = stream(8)
        body = sse(row)
        p.match_stream(body, MODEL, row)
        for bad in (body.split("data: [DONE]")[0], body.replace('"x"', '"y"'),
                    body.replace('"cached_tokens": 0', '"cached_tokens": 1'),
                    body.replace('"cached_tokens": 0', '"cached_tokens": null'),
                    body + "data: [DONE]\n"):
            with self.assertRaises(ValueError):
                p.match_stream(bad, MODEL, row)

    def test_unicode_sse_physical_lines(self):
        for sep in (" ", "\u0085", "\u2028", "\u2029"):
            row = stream(2)
            body = sse(row)
            text = "A"+sep+"B"
            row.update(output=text, output_characters=len(text),
                       output_sha256=p.sha(text.encode()), stream_sha256=p.sha(text.encode()))
            p.stream(row, 2)
            for ascii_only in (True, False):
                encoded = json.dumps("A"+sep, ensure_ascii=ascii_only)
                data = body.replace('"x"', encoded, 1).replace('"x"', '"B"')
                for newline in ("\n", "\r\n"):
                    wire = data.replace("\n", newline)
                    p.match_stream(wire, MODEL, row)
                    with self.assertRaisesRegex(ValueError, "stream receipt"):
                        p.match_stream(wire.replace('"B"', '"C"'), MODEL, row)

    def test_usage_and_event_boundaries(self):
        row = dict(stream(8), prompt_tokens=8192)
        body = sse(row)
        p.match_stream(body, MODEL, row)
        with self.assertRaises(ValueError):
            p.match_stream(body.replace('"total_tokens": 8200', '"total_tokens": 0'), MODEL, row)
        for first in (99., 1.001, None):
            with self.assertRaises(ValueError):
                p.match_stream(body, MODEL, dict(row, time_to_first_visible_seconds=first))
        with self.assertRaisesRegex(ValueError, "single event"):
            p.stream(dict(stream(1), decode_seconds=1., wall_seconds=2., time_to_last_output_seconds=2.), 256)

    def test_quality_response(self):
        q = dict(stream=False, top_p=1, seed=20261011, reasoning_effort="low",
                 max_tokens=16384, messages=[dict(content="task")])
        answer = dict(message=dict(content="incorrect"), finish_reason="stop")
        usage = dict(prompt_tokens=5, completion_tokens=1, total_tokens=6, prompt_tokens_details=dict(cached_tokens=0))
        event = dict(answer, usage=usage)
        response = json.dumps(dict(model=MODEL, choices=[answer], usage=usage))
        p.match_quality([event], [(q, response)], MODEL)
        with self.assertRaisesRegex(ValueError, "reply"):
            p.match_quality([event], [(q, response.replace("incorrect", "correct"))], MODEL)

    def test_smoke_entrypoint_and_offline_replay(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "external"
            perf = root / "upstream/rigmark"
            perf.mkdir(parents=True)
            p.save(perf / "prompts.json", {"prefill_unit": "unit"})
            p.save(root / "protocol.json", {})
            # No upstream imports in the adapter. Only the child sees this local stand-in.
            (perf / "bench.py").write_text("""
import json

def load_prompts(path):
    return json.loads(path.read_bytes()), None

def nonce(*args):
    return 'sample'

def exact_token_ids(client, model, depth, unit, nonce):
    prefix, repeated = [client.json('/tokenize', {'prompt': t})['tokens'] for t in (nonce, unit)]
    return prefix + repeated * (depth-1)
""")
            out = Path(work) / "result"
            q, reply, text, _, score = echo()
            raw, bodies, *_ = pairs(8192, 1)
            meta = Path(work) / "synthetic.json"
            p.save(meta, dict(metadata(), source="synthetic", baseline="unit", fixture_artifact_blake3="b"*64,
                              tokenizer_source_sha256="c"*64))
            wire = [["/v1/completions", json.dumps(q), json.dumps(reply)]]
            wire += [["/tokenize", json.dumps(dict(prompt=t)), '{"tokens":[0]}'] for t in ("sample", "unit")]
            wire += [["/v1/completions", b, sse(raw[arm]["runs"][0])]
                     for b, arm in zip(bodies, ("cold", "warm_replay"))]

            def collect(_root, dest, _run, _pins):
                (dest / "client.log").touch()
                (dest / "client.ready").write_text(str(p.HERE / "protocol5_external.py"))
                p.save(dest / "client.json", dict(returncode=0, suite=str(_root), out=str(dest), adapter=str(p.HERE),
                       argv=p.command(_root, dest, _run, _pins)))
                recorder = Observe(_run["base"], dest / "transport")
                recorder.directory.mkdir()
                for path, data, reply_body in wire:
                    req = urllib.request.Request(_run["base"] + path, data=data.encode())
                    recorder.http_request(req)
                    reply_io = BytesIO(reply_body.encode())
                    reply_io.status, reply_io.headers = 200, {}
                    with recorder.http_response(req, reply_io) as response:
                        if reply_body.startswith("data:"):
                            self.assertEqual(b"".join(response), reply_body.encode())
                        else:
                            self.assertEqual(response.read(), reply_body.encode())
                p.save(dest / "short.json", score)
                p.save(dest / "pair.json", raw)

            corpus = {"short": [dict(text=text)]}
            args = ["--suite", str(root), "--out", str(out)]
            smoke = ["adapter", "smoke", *args, "--model", MODEL, "--metadata", str(meta),
                     "--base-url", "http://127.0.0.1:8000", "--execute"]
            old = p.os.umask(0o077)
            self.addCleanup(p.os.umask, old)
            with patch.object(p, "checkout", return_value=({}, corpus)), patch.object(p, "collect", collect), \
                    patch.object(sys, "argv", smoke), \
                    redirect_stdout(StringIO()) as output:
                p.main()
                with self.assertRaises(FileExistsError):
                    p.main()
                sys.argv = ["adapter", "verify", *args]
                p.main()
                lines = output.getvalue().splitlines()
                self.assertEqual(len(lines), 2)
                for line in lines:
                    self.assertEqual(json.loads(line), dict(status="evidence_checked", rankable=False,
                                     source="synthetic", inventory_sha256=p.checksum(out / "inventory.json"),
                                     check="smoke", scored=32, cold=[0], replay=[8191]))
                client = p.read(out / "client.json")
                client["argv"][4] = "/another/protocol5_external.py"
                (out / "client.json").write_text(json.dumps(client))
                with self.assertRaisesRegex(ValueError, "client exit"):
                    p.validate(root, out, PINS, {}, corpus, replay=True)
                log = out / "client.log"
                log.unlink()
                log.mkdir()
                with self.assertRaisesRegex(ValueError, "irregular"):
                    p.validate(root, out, PINS, {}, corpus, replay=True)
                wire[1][2] = '{"tokens":[1]}'
                (out / "pair.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "changed"):
                    p.main()
                sys.argv = smoke.copy()
                failed = Path(work) / "failed"
                sys.argv[sys.argv.index("--out")+1] = str(failed)
                with self.assertRaises(subprocess.CalledProcessError):
                    p.main()
                self.assertIn("prefill token IDs", (failed / "validator.log").read_text())
                self.assertFalse(p.read(failed / "exit.json")["success"])
                self.assertEqual(p.read(failed / "exit.json")["stage"], "validation")
                self.assertEqual(p.read(failed / "inventory.json"), p.files(failed, "inventory.json"))


if __name__ == "__main__":
    unittest.main()
