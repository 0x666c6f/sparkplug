#!/usr/bin/env python3
"""metrics.py: scrapes, their differences, and the acceptance and rate figures computed from them."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics  # noqa: E402
from metrics import MetricsError  # noqa: E402


def scrape(steps=(), totals=None, decode_tokens=None, all_steps=None):
    """A /metrics text. `steps`: (streams, k, source, n, drafted per position, accepted per position)."""
    out = ["# HELP sparkplug_decode_step_by_shape_seconds One decode step of one slot.", "# TYPE sparkplug_decode_step_by_shape_seconds histogram"]
    for streams, k, source, n, drafted, accepted in steps:
        labels = f'streams="{streams}",k="{k}",source="{source}"'
        out.append(f'sparkplug_decode_step_by_shape_seconds_bucket{{{labels},le="0.02"}} {n}')
        out.append(f'sparkplug_decode_step_by_shape_seconds_bucket{{{labels},le="+Inf"}} {n}')
        out.append(f"sparkplug_decode_step_by_shape_seconds_sum{{{labels}}} {n * 0.0171}")
        out.append(f"sparkplug_decode_step_by_shape_seconds_count{{{labels}}} {n}")
        for p, v in enumerate(drafted):
            out.append(f'sparkplug_draft_tokens_total{{{labels},position="{p}"}} {v}')
        for p, v in enumerate(accepted):
            out.append(f'sparkplug_draft_tokens_accepted_total{{{labels},position="{p}"}} {v}')
    if totals:
        for p, (d, a) in enumerate(totals):
            out.append(f'sparkplug_mtp_drafted_total{{position="{p}"}} {d}')
            out.append(f'sparkplug_mtp_accepted_total{{position="{p}"}} {a}')
    if decode_tokens is not None:
        out.append(f"sparkplug_decode_tokens_total {decode_tokens}")
    if all_steps is not None:
        out.append(f"sparkplug_decode_step_seconds_count {all_steps}")
    out += ["sparkplug_mean_accepted_tokens 2.25", "sparkplug_decode_tokens_per_second 117.5", ""]
    return "\n".join(out)


EMPTY = metrics.snapshot("")


def accept(text, before=EMPTY):
    return metrics.acceptance(metrics.delta(before, metrics.snapshot(text)))


class Parse(unittest.TestCase):
    def test_samples_with_and_without_labels(self):
        got = metrics.parse('# HELP a b\n# TYPE a counter\na 3\nb{x="1",y="two words"} 4.5\nc{le="+Inf"} 7 1700000000000\n\n')
        self.assertEqual(got, {("a", ()): 3.0, ("b", (("x", "1"), ("y", "two words"))): 4.5, ("c", (("le", "+Inf"),)): 7.0})

    def test_escapes_in_a_label_value(self):
        got = metrics.parse('a{path="C:\\\\x",say="\\"hi\\", she said",nl="a\\nb"} 1')
        self.assertEqual(dict(next(iter(got))[1]), {"path": "C:\\x", "say": '"hi", she said', "nl": "a\nb"})

    def test_special_numbers(self):
        got = metrics.parse("a NaN\nb +Inf\nc 1e3")
        self.assertEqual(got[("c", ())], 1000.0)
        self.assertEqual(got[("b", ())], float("inf"))
        self.assertNotEqual(got[("a", ())], got[("a", ())])

    def test_what_is_no_exposition_is_refused(self):
        for text in ("<html>not found</html>", "a{x=1} 2", "a one"):
            with self.assertRaises(MetricsError):
                metrics.parse(text)


class Snapshot(unittest.TestCase):
    def test_steps_and_drafts_are_added_over_the_streams_of_a_step(self):
        s = metrics.snapshot(scrape([(1, 2, "mtp", 10, [10, 10], [6, 3]), (8, 2, "mtp", 5, [5, 5], [4, 1]), (1, 0, "none", 2, [], [])]))
        self.assertEqual(s["steps"], {("mtp", 2): 15, ("none", 0): 2})
        self.assertEqual(s["drafted"], {("mtp", 2, 1): 15, ("mtp", 2, 2): 15})
        self.assertEqual(s["accepted"], {("mtp", 2, 1): 10, ("mtp", 2, 2): 4})
        self.assertEqual((s["mean_accepted_tokens"], s["decode_tokens_per_second"], s["decode_tokens"]), (2.25, 117.5, None))

    def test_positions_of_the_totals_count_from_one_whatever_the_server_starts_at(self):
        from_zero = metrics.snapshot('sparkplug_mtp_drafted_total{position="0"} 9\nsparkplug_mtp_drafted_total{position="1"} 8\n')
        from_one = metrics.snapshot('sparkplug_mtp_drafted_total{pos="1"} 9\nsparkplug_mtp_drafted_total{pos="2"} 8\n')
        self.assertEqual(from_zero["mtp_drafted"], {1: 9, 2: 8})
        self.assertEqual(from_one["mtp_drafted"], {1: 9, 2: 8})

    def test_a_label_that_is_no_number_is_an_error(self):
        with self.assertRaises(MetricsError):
            metrics.snapshot('sparkplug_draft_tokens_total{streams="1",k="two",source="mtp",position="0"} 1')


class Delta(unittest.TestCase):
    def test_only_what_happened_between_two_scrapes_counts(self):
        before = metrics.snapshot(scrape([(1, 2, "mtp", 100, [100, 100], [70, 40])], decode_tokens=500))
        after = metrics.snapshot(scrape([(1, 2, "mtp", 110, [110, 110], [78, 44]), (1, 1, "mtp", 4, [4], [1])], decode_tokens=527))
        d = metrics.delta(before, after)
        self.assertEqual(d["steps"], {("mtp", 2): 10, ("mtp", 1): 4})
        self.assertEqual(d["accepted"], {("mtp", 2, 1): 8, ("mtp", 2, 2): 4, ("mtp", 1, 1): 1})
        self.assertEqual(d["decode_tokens"], 27)

    def test_a_counter_that_went_down_means_another_server_process(self):
        before = metrics.snapshot(scrape([(1, 2, "mtp", 100, [100, 100], [70, 40])]))
        after = metrics.snapshot(scrape([(1, 2, "mtp", 3, [3, 3], [1, 1])]))
        with self.assertRaises(MetricsError) as e:
            metrics.delta(before, after)
        self.assertIn("the server was restarted during the run", str(e.exception))

    def test_deltas_add_up(self):
        a = metrics.delta(EMPTY, metrics.snapshot(scrape([(1, 2, "mtp", 10, [10, 10], [6, 3])], decode_tokens=19)))
        b = metrics.delta(EMPTY, metrics.snapshot(scrape([(1, 2, "mtp", 5, [5, 5], [5, 5]), (1, 0, "none", 5, [], [])], decode_tokens=20)))
        total = metrics.add([a, b])
        self.assertEqual(total["steps"], {("mtp", 2): 15, ("none", 0): 5})
        self.assertEqual(total["accepted"], {("mtp", 2, 1): 11, ("mtp", 2, 2): 8})
        self.assertEqual(total["decode_tokens"], 39)
        self.assertEqual(metrics.acceptance(total)["acceptance_length"], 1 + 19 / 20)


class Acceptance(unittest.TestCase):
    def test_a_fixed_draft_length(self):
        # 100 steps of two drafts: 60 times the first was accepted, 30 times both.
        a = accept(scrape([(1, 2, "mtp", 100, [100, 100], [60, 30])], decode_tokens=190))
        self.assertEqual((a["source"], a["gamma"], a["verify_steps"], a["drafted_steps"]), ("by_shape", 2, 100, 100))
        self.assertEqual((a["proposed_draft_tokens"], a["accepted_draft_tokens"]), (200, 90))
        p1, p2 = a["positions"]
        self.assertEqual(p1, {"position": 1, "drafted": 100, "accepted": 60, "reached": 100, "conditional": 0.6, "joint": 0.6, "eq1_product": 0.6})
        self.assertEqual(p2, {"position": 2, "drafted": 100, "accepted": 30, "reached": 60, "conditional": 0.5, "joint": 0.3, "eq1_product": 0.3})
        # Eq. 1: AL = 1 + AR_1 + AR_1 AR_2 = 1 + accepted ÷ steps.
        self.assertAlmostEqual(a["acceptance_length"], 1.9)
        self.assertAlmostEqual(a["acceptance_length_eq1"], 1.9)
        self.assertAlmostEqual(a["acceptance_length_drafted_steps"], 1.9)
        self.assertEqual(a["acceptance_rate"], 0.45)
        self.assertTrue(a["exact"])
        self.assertEqual(a["steps_by_k"], {"2": 100})
        self.assertEqual((a["server_decode_tokens"], a["server_mean_accepted_tokens"], a["server_decode_tokens_per_second"]), (190, 2.25, 117.5))

    def test_the_joint_rate_is_the_product_of_the_conditional_ones(self):
        a = accept(scrape([(1, 4, "mtp", 1000, [1000] * 4, [800, 560, 280, 70])]))
        cond = [p["conditional"] for p in a["positions"]]
        self.assertEqual(cond, [0.8, 0.7, 0.5, 0.25])
        product = 1.0
        for p, c in zip(a["positions"], cond):
            product *= c
            self.assertAlmostEqual(p["joint"], product)
            self.assertAlmostEqual(p["eq1_product"], product)
        self.assertAlmostEqual(a["acceptance_length"], 1 + 0.8 + 0.56 + 0.28 + 0.07)

    def test_without_drafts_every_step_makes_one_token(self):
        a = accept(scrape([(1, 0, "none", 40, [], [])]))
        self.assertEqual((a["acceptance_length"], a["gamma"], a["positions"], a["drafted_steps"], a["verify_steps"]), (1.0, 0, [], 0, 40))
        self.assertIsNone(a["acceptance_rate"])
        self.assertIsNone(a["acceptance_length_eq1"])
        self.assertEqual(a["by_source"], {})

    def test_steps_of_different_depths_keep_their_own_denominators(self):
        # The engine picked K for each step: 50 steps without drafts, 100 with one, 100 with two.
        a = accept(scrape([(1, 0, "none", 50, [], []), (1, 1, "mtp", 100, [100], [50]), (1, 2, "mtp", 100, [100, 100], [80, 40])]))
        p1, p2 = a["positions"]
        self.assertEqual((p1["drafted"], p1["accepted"], p1["reached"], p1["conditional"]), (200, 130, 200, 0.65))
        # Draft 2 was verified in the windows of two drafts only, behind 80 accepted first drafts: not behind all 130.
        self.assertEqual((p2["drafted"], p2["accepted"], p2["reached"], p2["conditional"], p2["joint"]), (100, 40, 80, 0.5, 0.4))
        self.assertTrue(a["exact"])
        self.assertAlmostEqual(a["acceptance_length"], 1 + 170 / 250)
        self.assertAlmostEqual(a["acceptance_length_drafted_steps"], 1 + 170 / 200)
        # What two drafts in every step would make at these rates.
        self.assertAlmostEqual(a["acceptance_length_eq1"], 1 + 0.65 + 0.65 * 0.5)
        self.assertEqual(a["steps_by_k"], {"0": 50, "1": 100, "2": 100})
        self.assertEqual({k: round(ms, 6) for k, ms in a["step_ms_by_k"].items()}, {"0": 17.1, "1": 17.1, "2": 17.1})

    def test_the_time_of_a_step_is_that_between_the_scrapes(self):
        name = 'sparkplug_decode_step_by_shape_seconds_{}{{streams="1",k="{}",source="mtp"}} {}\n'
        before = metrics.snapshot(name.format("count", 1, 10) + name.format("sum", 1, 5.0))
        after = metrics.snapshot(name.format("count", 1, 14) + name.format("sum", 1, 5.08) + name.format("count", 2, 2) + name.format("sum", 2, 0.06))
        d = metrics.delta(before, after)
        self.assertEqual({k: round(ms, 6) for k, ms in metrics.acceptance(d)["step_ms_by_k"].items()}, {"1": 20.0, "2": 30.0})
        twice = metrics.acceptance(metrics.add([d, d]))
        self.assertEqual({k: round(ms, 6) for k, ms in twice["step_ms_by_k"].items()}, {"1": 20.0, "2": 30.0})
        self.assertEqual(twice["steps_by_k"], {"1": 8, "2": 4})

    def test_each_drafter_has_its_own_view(self):
        a = accept(scrape([(1, 2, "mtp", 100, [100, 100], [60, 30]), (1, 7, "lookup", 10, [10] * 7, [9, 9, 8, 8, 8, 7, 7]), (1, 0, "none", 10, [], [])]))
        self.assertEqual(sorted(a["by_source"]), ["lookup", "mtp"])
        mtp, lookup = a["by_source"]["mtp"], a["by_source"]["lookup"]
        self.assertEqual((mtp["gamma"], mtp["accepted_draft_tokens"], mtp["positions"][1]["conditional"]), (2, 90, 0.5))
        self.assertEqual((lookup["gamma"], lookup["accepted_draft_tokens"], lookup["drafted_steps"]), (7, 56, 10))
        # A source's acceptance length is what it added to every step of the run.
        self.assertAlmostEqual(mtp["acceptance_length"], 1 + 90 / 120)
        self.assertAlmostEqual(lookup["acceptance_length"], 1 + 56 / 120)
        self.assertAlmostEqual(a["acceptance_length"], 1 + 146 / 120)
        self.assertEqual(a["gamma"], 7)
        self.assertEqual(a["positions"][0]["drafted"], 110)

    def test_the_totals_of_the_mtp_drafter_are_the_fallback(self):
        a = accept(scrape(totals=[(100, 60), (100, 30)], all_steps=100))
        self.assertEqual((a["source"], a["verify_steps"], a["steps_by_k"], a["step_ms_by_k"]), ("mtp_totals", 100, None, None))
        self.assertEqual([p["conditional"] for p in a["positions"]], [0.6, 0.5])
        self.assertAlmostEqual(a["acceptance_length"], 1.9)
        self.assertTrue(a["exact"])

    def test_totals_of_mixed_depths_say_that_they_are_not_exact(self):
        # 100 steps with a first draft, 40 of them with a second one: who reached draft 2 is not in the totals.
        a = accept(scrape(totals=[(100, 60), (40, 10)]))
        self.assertFalse(a["exact"])
        self.assertEqual(a["positions"][1]["reached"], 60)
        self.assertIsNone(a["acceptance_length"], "no count of steps, no length over all steps")
        self.assertAlmostEqual(a["acceptance_length_drafted_steps"], 1.7)

    def test_a_scrape_without_any_of_the_series_gives_no_acceptance(self):
        a = accept("process_cpu_seconds_total 3\n")
        self.assertEqual((a["source"], a["acceptance_length"], a["verify_steps"], a["positions"]), (None, None, None, []))

    def test_no_request_no_rates(self):
        a = accept(scrape([(1, 2, "mtp", 7, [7, 7], [3, 1])]), before=metrics.snapshot(scrape([(1, 2, "mtp", 7, [7, 7], [3, 1])])))
        self.assertEqual((a["source"], a["positions"], a["acceptance_length"]), (None, [], None))


class Timing(unittest.TestCase):
    def test_quantiles_interpolate(self):
        self.assertEqual(metrics.quantile([4, 1, 3, 2], 0.5), 2.5)
        self.assertEqual(metrics.quantile([1, 2, 3, 4, 5], 0.25), 2)
        self.assertIsNone(metrics.quantile([], 0.5))
        s = metrics.spread([10.0, None, 20.0, 30.0])
        self.assertEqual((s["n"], s["mean"], s["median"], s["min"], s["max"], s["p25"], s["p75"]), (3, 20.0, 20.0, 10.0, 30.0, 15.0, 25.0))
        self.assertIsNone(metrics.spread([None]))

    def test_the_union_of_intervals_counts_overlaps_once(self):
        self.assertEqual(metrics.union_length([(0, 2), (1, 3), (5, 6), (5.5, 5.75), (9, 9)]), 4)
        self.assertEqual(metrics.union_length([]), 0)

    def test_the_first_chunk_is_taken_to_hold_as_many_tokens_as_the_others(self):
        self.assertEqual(metrics.stream_decode_tokens(100, 100), 99, "a token a chunk: tokens - 1")
        self.assertEqual(metrics.stream_decode_tokens(100, 50), 98, "two tokens a chunk: the first chunk's two do not count")
        self.assertIsNone(metrics.stream_decode_tokens(100, 1))
        self.assertIsNone(metrics.stream_decode_tokens(None, 5))

    def test_rates_of_one_stream(self):
        r = {"ok": True, "completion_tokens": 100, "prompt_tokens": 20, "cached_tokens": 4, "chunks": 50, "sent": 10.0, "first": 10.5, "last": 12.5, "done": 12.6,
             "finish_reason": "length"}
        t = metrics.timing([r], 2.6)
        self.assertEqual((t["requests"], t["errors"], t["truncated"], t["prompt_tokens"], t["cached_prompt_tokens"], t["completion_tokens"]), (1, 0, 1, 20, 4, 100))
        self.assertAlmostEqual(t["output_tps"], 100 / 2.6)
        self.assertAlmostEqual(t["decode_output_tps"], 98 / 2.0)
        self.assertAlmostEqual(t["stream_decode_tps"]["median"], 49.0)
        self.assertAlmostEqual(t["ttft_s"]["median"], 0.5)
        self.assertAlmostEqual(t["mean_active_streams"], 1.0)
        self.assertAlmostEqual(t["decode_s"], 2.0)

    def test_rates_of_streams_side_by_side(self):
        def stream(sent, first, last):
            return {"ok": True, "completion_tokens": 60, "prompt_tokens": 5, "chunks": 60, "sent": sent, "first": first, "last": last, "done": last, "finish_reason": "stop"}

        # Two streams decode during the same two seconds, a third one alone for one second after a second of nothing.
        t = metrics.timing([stream(0, 1, 3), stream(0, 1, 3), stream(3, 4, 5), {"ok": False, "sent": 0, "done": 1}], 5.0)
        self.assertEqual((t["requests"], t["errors"], t["completion_tokens"]), (4, 1, 180))
        self.assertAlmostEqual(t["output_tps"], 36.0)
        self.assertAlmostEqual(t["decode_s"], 3.0)
        self.assertAlmostEqual(t["decode_output_tps"], 59 * 3 / 3.0)
        self.assertAlmostEqual(t["mean_active_streams"], 5 / 3)
        self.assertEqual((t["stream_decode_tps"]["n"], t["stream_decode_tps"]["min"], t["stream_decode_tps"]["max"]), (3, 29.5, 59.0))

    def test_answers_without_a_stream_have_only_the_rate_over_the_wall_clock(self):
        r = {"ok": True, "completion_tokens": 40, "prompt_tokens": 9, "chunks": 0, "sent": 0.0, "first": None, "last": None, "done": 2.0, "finish_reason": "stop"}
        t = metrics.timing([r], 2.0)
        self.assertEqual((t["output_tps"], t["decode_output_tps"], t["stream_decode_tps"], t["ttft_s"], t["decode_s"]), (20.0, None, None, None, None))

    def test_nothing_at_all(self):
        t = metrics.timing([], 0.0)
        self.assertEqual((t["requests"], t["completion_tokens"], t["output_tps"]), (0, 0, None))


if __name__ == "__main__":
    unittest.main()
