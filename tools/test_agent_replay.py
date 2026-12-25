#!/usr/bin/env python3
"""Tests of agent_replay.py on a small data set and against a server that has no model: only slots, and the rule by which
`sparkplug serve` gives them up.

Offline, standard library only, no GPU.

Usage:
    python3 -IB tools/test_agent_replay.py
"""
import argparse
import contextlib
import gzip
import hashlib
import io
import json
import shlex
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_replay as replay  # noqa: E402


# --- A server -----------------------------------------------------------------------------------


class Slots:
    """What a prompt finds: the longest beginning, in blocks, that a slot has. The slot used longest ago goes first, one that
    is kept after all others."""

    def __init__(self, count, heeds):
        self.slots, self.count, self.heeds, self.lock, self.clock = [], count, heeds, threading.Lock(), 0

    def take(self, ids, keep):
        def common(slot):
            return next((i for i, (a, b) in enumerate(zip(slot["ids"], ids)) if a != b), min(len(slot["ids"]), len(ids)))

        with self.lock:
            self.clock += 1
            best = max(self.slots, key=common, default=None)
            cached = common(best) // replay.BLOCK * replay.BLOCK if best else 0
            if cached and common(best) == len(best["ids"]):
                self.slots.remove(best)
            elif len(self.slots) == self.count:
                self.slots.remove(min(self.slots, key=lambda slot: (slot["keep"], slot["used"])))
            self.slots.append({"ids": ids, "keep": keep and self.heeds, "used": self.clock})
            return min(cached, len(ids) - 1)


class Fake(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def answer(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        s = self.server
        if self.path == "/v1/models":
            self.answer(200, "application/json", json.dumps({"data": [{"id": "toy", "max_model_len": s.a.context}]}).encode())
        else:
            s.scraped += 1
            page = f'# HELP x y\nsparkplug_stream_pauses_total{{cause="prompt"}} {s.scraped}\nsparkplug_prefix_cache_lookups_total{{result="miss"}} {s.missed}\nsparkplug_other_total 9\nsparkplug_kv_on_demand_mapped_bytes 4096\n'
            self.answer(200, "text/plain", page.encode())

    def do_POST(self):
        s, body = self.server, json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ids, budget = body["prompt"], body["max_tokens"]
        with open(s.a.log, "a", encoding="utf-8") as file:
            file.write(json.dumps({**body, "prompt": len(ids), "first": ids[:2]}) + "\n")
        if len(ids) == s.a.refuse:
            return self.answer(429, "application/json", b'{"error": {}}')
        cached = s.slots.take(ids, "prompt_cache_retention" in body)
        s.missed += not cached
        time.sleep(s.a.hang if len(ids) == s.a.slow else 0.002)
        usage = {"prompt_tokens": len(ids), "completion_tokens": budget - (len(ids) == s.a.short), "prompt_tokens_details": {"cached_tokens": cached}}
        events = [{"choices": [{"index": 0, "text": text, "finish_reason": None}]} for text in ("", "a", "b")]
        events += [{"choices": [{"index": 0, "text": "", "finish_reason": "length"}]}, {"choices": [], "usage": usage}]
        with contextlib.suppress(OSError):
            self.answer(200, "text/event-stream", b"".join(b"data: %s\n\n" % json.dumps(e).encode() for e in events) + b"data: [DONE]\n\n")


def serve(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--log")
    p.add_argument("--slots", type=int, default=8)
    p.add_argument("--context", type=int, default=128_000)
    p.add_argument("--heeds", action="store_true")
    p.add_argument("--hang", type=float, default=30)
    for flag in ("--refuse", "--slow", "--short"):
        p.add_argument(flag, type=int, default=-1, help="the length of the prompts this happens to")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    server.daemon_threads, server.a, server.missed, server.scraped = True, p.parse_args(argv), 0, 0
    server.slots = Slots(server.a.slots, server.a.heeds)
    print(f"listening on 127.0.0.1:{server.server_port}", file=sys.stderr, flush=True)
    server.serve_forever()


# --- The data -----------------------------------------------------------------------------------

# A conversation whose prompts grow, one that is long, and one that shares its beginning with the first and starts over.
NODES = [[-1, 128], [0, 128], [1, 64], [-1, 64_000], [0, 192], [-1, 256]]
EPISODES = [
    [0, [[0, 150, 5, 0], [20, 300, 5, 1], [30, 330, 5, 2]]],
    [100, [[0, 64_010, 5, 3], [10, 64_020, 70_000, 3]]],
    [200, [[0, 330, 5, 4], [10, 335, 5, 4], [10, 256, 5, 5]]],
]
# A conversation that waits for two sub-agents.
FORK = [[[-1, 128], [-1, 64], [2 - 1, 64], [-1, 128], [0, 64]], [0, 140, 5, 0], [[[10, 70, 5, 1], [0, 130, 5, 2]], [[20, 129, 5, 3]]], [15, 200, 5, 4]]


def data(cache):
    """The files of a small data set in the cache, and the checksums they are held to."""
    window = gzip.compress(json.dumps([NODES, EPISODES]).encode())
    manifest = json.dumps({"windows": [{"window": 1, "first_episode": 1, "sha256": hashlib.sha256(window).hexdigest()}]}).encode()
    forks = json.dumps([FORK]).encode()
    for name, text in {"manifest.json": manifest, "data/window-001.json.gz": window, "parallel/graphs.json": forks}.items():
        file = cache / replay.COMMIT / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(text)
    return {"MANIFEST_SHA256": hashlib.sha256(manifest).hexdigest(), "FORKS_SHA256": hashlib.sha256(forks).hexdigest()}


def common(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


class Case(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        patch = mock.patch.multiple(replay, **data(self.dir / "cache"))
        patch.start()
        self.addCleanup(patch.stop)
        network = mock.patch.object(replay.urllib.request, "urlopen", side_effect=OSError("no network in a test"))
        self.network = network.start()
        self.addCleanup(network.stop)

    def server(self, name, *flags):
        return " ".join(map(shlex.quote, [sys.executable, "-IB", __file__, "serve", "--log", str(self.dir / f"{name}.requests"), *flags]))

    def requests(self, name):
        """What an arm was asked, but for the call that warms it up."""
        return [r for r in map(json.loads, (self.dir / f"{name}.requests").read_text().splitlines()) if r["prompt"] != 8]

    def replay(self, *args, out="out"):
        """(exit status, table, what was said on stderr)."""
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                status = replay.main(["--cache", str(self.dir / "cache"), "--out", str(self.dir / out), "--rate", "10", *map(str, args)])
            except SystemExit as e:
                status = e.code
        return status, stdout.getvalue(), stderr.getvalue()

    def lines(self, out="out"):
        return json.loads((self.dir / out / "summary.json").read_text())["lines"]


class TheData(Case):
    def window(self):
        return replay.Window(1, 1, NODES, EPISODES)

    def test_the_ids_are_those_of_tracebench(self):
        """Prompt 0-0 of window 24 and prompt 1-2 of case 14, made by TraceBench's own code at the pinned commit."""
        window = replay.Window(24, 0, [], [])
        self.assertEqual(replay.Prompts(window, False).ids("node:tb_input_verified_0", 6), [2419, 5433, 15191, 10272, 22675, 9288])
        ids = replay.Prompts(self.window(), False).ids("tail:s00001-t0000", 5_000)
        self.assertTrue(all(1_000 <= i < 30_000 for i in ids) and max(ids) > 29_900 and min(ids) < 1_100)

    def test_a_prompt_has_its_length_and_shares_what_the_tree_says(self):
        window = self.window()
        for carry in (False, True):
            prompts = replay.Prompts(window, carry)
            for e, (_, turns) in enumerate(EPISODES):
                written = [json.loads(prompts.prompt(e, t)) for t in range(len(turns))]
                self.assertEqual([len(p) for p in written], [t[1] for t in turns])
                for t in range(1, len(turns)):
                    blocks = common(written[t - 1], written[t]) // 64 * 64
                    self.assertEqual(blocks, window.shared(turns[t - 1][3], turns[t][3]), (carry, e, t))
        self.assertEqual([window.shared(1, 4), window.shared(2, 1), window.shared(0, 5), window.shared(-1, 1)], [128, 256, 0, 0])

    def test_a_carried_tail_makes_the_next_prompt_repeat_the_whole_last_one(self):
        def repeated(carry):
            prompts = replay.Prompts(self.window(), carry)
            a, b, c = (json.loads(prompts.prompt(0, t)) for t in range(3))
            d, e, f = (json.loads(prompts.prompt(2, t)) for t in range(3))
            return [common(a, b) == len(a), common(b, c) == len(b), common(d, e) == len(d), common(e, f)]

        self.assertEqual(repeated(True), [True, True, True, 0], "and one that starts over shares nothing")
        self.assertEqual(repeated(False), [False, False, False, 0])

    def test_another_cycle_has_other_ids_from_the_first_on(self):
        prompts = replay.Prompts(self.window(), True)
        cycles = [json.loads(prompts.prompt(0, 1, cycle)) for cycle in (0, 1, 29_000)]
        self.assertEqual([len(c) for c in cycles], [300] * 3)
        self.assertEqual(len({tuple(c[:2]) for c in cycles}), 3)
        self.assertTrue(all(c[2:] == cycles[0][2:] and 1_000 <= min(c) and max(c) < 30_000 for c in cycles))

    def test_a_session_that_is_too_long_is_left_out_whole(self):
        count = lambda limit: [episode for _, episode in replay.sessions(self.dir / "cache", limit)]  # noqa: E731
        self.assertEqual((count(200_000), count(128_000), count(337), count(100)), ([0, 1, 2], [0, 2], [0], []))
        self.assertEqual([len(replay.forks(self.dir / "cache", limit)) for limit in (205, 204)], [1, 0])

    def test_a_file_with_another_checksum_is_not_used(self):
        kept = self.dir / "cache" / replay.COMMIT / "manifest.json"
        good = kept.read_bytes()
        kept.write_bytes(good + b" ")
        self.assertEqual((self.replay("--dry-run")[0], self.network.call_count), (2, 1))
        self.network.side_effect = lambda *_, **__: io.BytesIO(good + b"  ")
        status, _, err = self.replay("--dry-run")
        self.assertEqual((status, "its checksum is another one" in err), (2, True), err)
        self.network.side_effect = lambda *_, **__: io.BytesIO(good)
        self.assertEqual((self.replay("--dry-run")[0], kept.read_bytes()), (0, good), "downloaded again, and kept")


class Runs(Case):
    def test_the_arms_take_turns_with_the_same_calls_and_the_hint_is_the_ones_who_have_it(self):
        hint = '{"prompt_cache_key": "{session}", "prompt_cache_retention": "1h"}'
        arms = ["--arm", "a", self.server("a"), "--arm", "b", self.server("b"), "--hint", "b", hint]
        status, table, err = self.replay(*arms, "--clients", "1,2", "--episodes", 1, "--seconds", 20)
        self.assertEqual(status, 0, err)
        legs = [json.loads(line) for line in (self.dir / "out" / "legs.jsonl").read_text().splitlines()]
        self.assertEqual([(leg["clients"], leg["round"], leg["arm"]) for leg in legs], [(c, r, arm) for c in (1, 2) for r in (1, 2) for arm in "ab"])
        plain = {"model": "toy", "temperature": 0, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
        sent = {arm: self.requests(arm) for arm in "ab"}
        self.assertTrue(all(request.items() >= plain.items() for arm in "ab" for request in sent[arm]))
        self.assertEqual(*(sorted((r["prompt"], r["max_tokens"], r["first"]) for r in sent[arm]) for arm in "ab"))
        self.assertEqual({r.get("prompt_cache_key") for r in sent["a"]}, {None})
        self.assertEqual({r.get("prompt_cache_key") for r in sent["b"]}, {"replay-0-0", "replay-1-0"})
        lines = self.lines()
        self.assertEqual([(x["clients"], x["arm"], x["legs"], x["calls"], x["episodes"]) for x in lines], [(1, "a", 2, 3, [2, 2]), (1, "b", 2, 3, [2, 2]), (2, "a", 2, 6, [4, 4]), (2, "b", 2, 6, [4, 4])])
        self.assertTrue(all(x["losses"]["gone"] == 0 and x["status"] == {"ok": x["calls"] * 2} for x in lines))
        self.assertIn(replay.NOT_A_SCORE, table)
        self.assertIn(replay.SAYS_NOTHING, table)
        self.assertEqual(table.count("\n| "), 5)
        self.assertEqual(lines[0]["server"], {'prefix_cache_lookups_total{result="miss"}': lines[0]["server"]['prefix_cache_lookups_total{result="miss"}'], 'stream_pauses_total{cause="prompt"}': 2, "kv_on_demand_mapped_bytes": 8192})

    def test_a_conversation_that_waits_keeps_its_slot_only_where_its_hint_is_heeded(self):
        """Two slots and three conversations: the main one is the one used longest ago."""
        arms = ["--arm", "a", self.server("a", "--slots", "2"), "--arm", "b", self.server("b", "--slots", "2", "--heeds"), "--hint", "b", '{"prompt_cache_retention": "1h"}']
        status, table, err = self.replay(*arms, "--workload", "forks", "--clients", 1, "--episodes", 1, "--rounds", 1)
        self.assertEqual(status, 0, err)
        self.assertEqual([("prompt_cache_retention" in r, r["prompt"]) for r in sorted(self.requests("b"), key=lambda r: r["prompt"])], [(False, 70), (False, 129), (False, 130), (True, 140), (True, 200)])
        a, b = (json.loads(line) for line in (self.dir / "out" / "legs.jsonl").read_text().splitlines())
        back = [next(r for r in leg["rows"] if (r["episode"], r["turn"]) == (0, 1)) for leg in (a, b)]
        self.assertEqual([(r["shared"], r["cached"], r["between"]) for r in back], [(128, 0, 3), (128, 128, 3)])
        for leg in (a, b):
            ends = [r["end"] for r in leg["rows"] if not r["main"]]
            self.assertLess(max(ends), next(r["sent"] for r in leg["rows"] if r["main"] and r["turn"]), "it has to wait for both")
        self.assertIn("gone after", table)
        self.assertEqual([(x["main"]["kept"], x["main"]["again"], x["losses"]["again"]) for x in self.lines()], [(0, 1, 2), (1, 1, 2)])

    def test_the_server_is_asked_for_its_metrics_while_a_leg_runs_and_the_first_and_last_page_are_kept(self):
        """A server knows why its streams paused for about a minute: asked only at the end of a leg, it says the last of it."""
        status, _, err = self.replay("--arm", "a", self.server("a", "--slow", "330", "--hang", "1"), "--clients", 1, "--episodes", 1, "--rounds", 1, "--scrape", 0.1)
        self.assertEqual(status, 0, err)
        before, after = (replay.parse_metrics((self.dir / "out" / f"1-1-a.{when}.prom").read_text()) for when in ("before", "after"))
        asked = after['sparkplug_stream_pauses_total{cause="prompt"}'] - before['sparkplug_stream_pauses_total{cause="prompt"}']
        self.assertGreaterEqual(asked, 4)
        self.assertEqual(self.lines()[0]["server"]['stream_pauses_total{cause="prompt"}'], asked)

    def test_a_failed_call_ends_its_conversation_and_is_in_the_exit_status(self):
        for flag, label in (("--refuse", "http_429"), ("--short", "wrong_length")):
            with self.subTest(label):
                arms = ["--arm", "a", self.server(label, flag, "300")]
                status, table, err = self.replay(*arms, "--clients", 1, "--episodes", 2, "--rounds", 1, out=label)
                self.assertEqual(status, 1, err)
                (line,) = self.lines(label)
                self.assertEqual((line["status"], line["episodes"]), ({"ok": 4, label: 1}, [1, 2]))
                self.assertNotIn(330, [r["prompt"] for r in self.requests(label) if r["first"] == self.requests(label)[0]["first"]][3:])
                self.assertIn(f"'{label}': 1", table)

    def test_a_call_that_is_still_running_at_the_end_is_cut_and_one_that_takes_too_long_is_not(self):
        for name, options, label, code in (("cut", ("--seconds", 1, "--drain", 0.2), "cut", 0), ("slow", ("--timeout", 0.5), "timeout", 1)):
            with self.subTest(name):
                began = time.monotonic()
                status, _, err = self.replay("--arm", "a", self.server(name, "--slow", "335"), "--clients", 1, "--episodes", 1, "--rounds", 1, *options, out=name)
                self.assertEqual((status, self.lines(name)[0]["status"][label]), (code, 1), err)
                self.assertLess(time.monotonic() - began, 15)

    def test_a_level_at_which_no_call_ended_well_is_no_success(self):
        """The first call hangs in one arm, and is cut: nothing failed, and there is nothing to compare."""
        arms = ["--arm", "a", self.server("a"), "--arm", "b", self.server("b", "--slow", "330")]
        status, table, err = self.replay(*arms, "--clients", 1, "--episodes", 1, "--rounds", 1, "--seconds", 1, "--drain", 0.2)
        self.assertEqual([(x["calls"], x["status"]) for x in self.lines()], [(0, {"ok": 3}), (0, {"cut": 1})])
        self.assertEqual((status, "left out: 1 clients: no call ended well in every leg" in table), (1, True), err)

    def test_what_does_not_fit_into_the_budget_is_left_out_and_said(self):
        """A round may take 2 · (5 + 1) s, and takes 1.6 s at least."""
        arms = [x for arm in "ab" for x in ("--arm", arm, self.server(arm, "--slow", "330", "--hang", "0.8"))]
        status, table, _ = self.replay(*arms, "--clients", 1, "--episodes", 1, "--rounds", 2, "--seconds", 5, "--drain", 1, "--budget", 13.4)
        self.assertEqual((status, self.lines()[0]["legs"]), (1, 1))
        self.assertIn("left out: 1 clients, round 2: no time left", table)

    def test_a_server_that_cannot_be_measured_ends_the_run_with_what_there_is(self):
        good = ["--arm", "a", self.server("a"), "--clients", 1, "--episodes", 1, "--rounds", 1]
        for name, command, why in (
            ("small", self.server("c", "--context", "1000"), "has 1000 tokens"),
            ("ends", f"{sys.executable} -c pass", "does not listen"),
            ("nothing", "/nobody/has/this", "cannot start"),
        ):
            with self.subTest(name):
                status, table, err = self.replay(*good, "--arm", "z", command, out=name)
                self.assertEqual((status, why in err, "everything after this" in table), (1, True, True), err)

    def test_options_that_make_no_sense(self):
        arm = ["--arm", "a", "x"]
        for args in ([], [*arm, "--hint", "b", "{}"], [*arm, "--hint", "a", "7"], [*arm, *arm], [*arm, "--clients", "0"], [*arm, "--rate", "0"], [*arm, "--scrape", "0"], [*arm, "--clients", "x"]):
            with self.subTest(args):
                self.assertEqual(self.replay(*args)[0], 2)
        (self.dir / "full").mkdir()
        (self.dir / "full" / "table.md").write_text("of another run")
        self.assertEqual(self.replay(*arm, out="full")[0], 2)
        self.assertEqual(self.replay("--dry-run", "--max-context", 100)[0], 2, "no session is that short")


class Figures(unittest.TestCase):
    def row(self, **more):
        row = {"client": 0, "play": 0, "episode": 0, "turn": 1, "main": True, "status": "ok", "tokens": 1_000, "cached": 640, "shared": 640}
        return row | {"sent": 10.0, "end": 12.0, "ttft_ms": 100.0, "late_ms": 0.0, "waited_s": 4.0, "between": 2} | more

    def leg(self, arm, *rows):
        return {"arm": arm, "clients": 1, "server": {}, "played": [{"finished": True}], "rows": list(rows)}

    def test_quantiles_are_values_that_were_measured(self):
        self.assertEqual([replay.quantile(range(1, 11), p) for p in (0, 50, 90, 99, 100)], [1, 5, 9, 10, 10])
        self.assertIsNone(replay.quantile([], 50))

    def test_both_arms_are_judged_by_the_calls_that_both_finished(self):
        slow = self.row(turn=2, ttft_ms=9_000.0, cached=0)
        a, b = replay.summary([self.leg("a", self.row(), slow), self.leg("b", self.row(ttft_ms=50.0), self.row(turn=2, status="cut", ttft_ms=None, cached=None))])
        self.assertEqual((a["calls"], a["ttft_ms"], b["ttft_ms"]), (1, [100.0] * 3, [50.0] * 3))
        self.assertEqual((a["cached"], a["shared"], a["losses"]["gone"], a["sent"], b["status"]), (0.64, 0.64, 0, 2, {"ok": 1, "cut": 1}))

    def test_what_became_of_a_beginning(self):
        rows = [self.row(cached=c) for c in (704, 640, 576, 575, 0)] + [self.row(cached=None), self.row(shared=None, cached=0), self.row(shared=0, cached=0)]
        rows[4] |= {"waited_s": 30.0, "between": 9}
        self.assertEqual(replay.losses(rows), {"again": 5, "kept": 3, "part": 1, "gone": 1, "tokens": 65 + 640, "waited_s": 30.0, "between": 9})

    def test_the_calls_in_between_are_those_sent_while_it_waited(self):
        rows = [self.row(sent=s, waited_s=w) for s, w in ((1.0, None), (3.0, None), (5.0, None), (6.0, 3.0), (6.5, 0.5))]
        for row in rows:
            row.pop("between")
        replay.between(rows)
        self.assertEqual([row.get("between") for row in rows], [None, None, None, 2, 1])

    def test_what_the_server_counted(self):
        page = 'sparkplug_prefix_cache_lookups_total{result="miss"} 3\nsparkplug_ram_tier_restores_total 2\nsparkplug_requests_total 4\n# x 1\nbad line\n'
        before = replay.parse_metrics(page)
        after = before | {'sparkplug_prefix_cache_lookups_total{result="miss"}': 5.0, "sparkplug_requests_total": 9.0}
        self.assertEqual(replay.said(before, after), {'prefix_cache_lookups_total{result="miss"}': 2.0})
        why = {'prefix_cache_read_tokens_total{reason="evicted_slot"}': 64.0, 'prefix_cache_losses_total{reason="evicted_slot"}': 1.0}
        why |= {'stream_pauses_total{cause="prompt"}': 3.0, 'stream_pause_lost_seconds_total{cause="prompt"}': 1.5, "stream_pause_spans_missed_total": 7.0}
        self.assertEqual(replay.said({}, {f"sparkplug_{name}": value for name, value in why.items()}), why)

    def test_a_stream_is_held_to_its_budget(self):
        usage = {"prompt_tokens": 7, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 3}}
        text, end, tail = {"choices": [{"text": "a"}]}, {"choices": [{"text": "", "finish_reason": "length"}]}, {"choices": [], "usage": usage}
        read = lambda *events, done=True: replay.read_stream([b"data: %s\n" % json.dumps(e).encode() for e in events] + [b"data: [DONE]\n"] * done, 7, 2, 1e18)  # noqa: E731
        self.assertEqual(read(text, end, tail)[1], 3)
        early = {"choices": [{"text": "", "finish_reason": "stop"}]}
        for events, done, why in (
            ((text, end), True, "wrong_length"), ((text, early, tail), True, "wrong_length"), ((end, tail), True, "no_text"),
            ((text, end, tail), False, "no_end"), ((text, {"error": {"code": "x"}}), True, "server_error"),
        ):
            with self.subTest(why), self.assertRaisesRegex(replay.Broken, f"^{why}$"):
                read(*events, done=done)


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve"]:
        serve(sys.argv[2:])
    else:
        unittest.main()
