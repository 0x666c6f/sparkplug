#!/usr/bin/env python3
"""The dashboard, the alert rules and their README: whether they can be read, and whether the server has what they name.

crates/sparkplug-server/tests/metrics.rs holds the two files to a real page of /metrics. These tests need no build: they
take the names from the Rust source.

    python3 -B -m unittest discover -s tests -p 'test_observability.py'
"""
import collections
import json
import re
import shutil
import subprocess
import unittest

import promql
from support import OBSERVABILITY, TESTS, flags, read, rust, series

BOARD = OBSERVABILITY / "grafana/sparkplug.json"
RULES = OBSERVABILITY / "prometheus/sparkplug.rules.yml"
README = OBSERVABILITY / "README.md"
SCENARIOS = TESTS / "sparkplug.rules.test.yml"
# What Prometheus adds to every series, and the bounds of a histogram's buckets.
OF_PROMETHEUS = {"instance", "job", "le"}


def once(pairs):
    """A JSON object in which no key stands twice."""
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError(f"a key stands twice in {[key for key, _ in pairs]}")
    return found


board = json.loads(read(BOARD), object_pairs_hook=once)
rules = promql.yaml(read(RULES))["groups"][0]["rules"]
panels = [panel for panel in board["panels"] if panel["type"] != "row"]


def queries():
    """Every expression of the two files: the place where it stands, and what it says."""
    for mark in board["annotations"]["list"]:
        yield f"dashboard, marks {mark['name']!r}", mark["expr"]
    for panel in panels:
        for target in panel["targets"]:
            yield f"dashboard, panel {panel['title']!r}, query {target['refId']}", target["expr"]
    for rule in rules:
        yield f"rule {rule['alert']}", rule["expr"]


def is_of_a_histogram(name):
    """`itl_seconds` for `itl_seconds_bucket`; None for a series that is what its name says."""
    base, _, part = name.rpartition("_")
    return base if part in ("bucket", "count", "sum") and series().get(base) == "histogram" else None


def bare(name):
    """`itl_seconds_bucket` for `sparkplug_itl_seconds_bucket`."""
    return name[len("sparkplug_") :] if name.startswith("sparkplug_") else None


class Queries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A ValueError here names the query that cannot be read, and what is wrong with it.
        cls.queries = [(place, promql.Query(text)) for place, text in queries()]
        cls.selectors = [(place, selector) for place, query in cls.queries for selector in query.selectors]

    def test_there_are_some(self):
        self.assertGreater(len(self.queries), 60)
        # Fewer series than in December 2026: `support.series` no longer knows how the source writes them.
        self.assertGreater(len(series()), 115)
        self.assertEqual(set(series().values()), {"counter", "gauge", "histogram"})
        # A test may name what no server has.
        self.assertEqual([file for file, text in rust().items() if re.search(r"^\s*#\[test\]$", text, re.M)], [])

    def test_the_server_has_every_series(self):
        for place, selector in self.selectors:
            name = bare(selector.name)
            if selector.name != "up":
                self.assertTrue(name in series() or name and is_of_a_histogram(name), f"{place}: crates/ has no {selector.name}")
                self.assertNotEqual(series().get(name), "histogram", f"{place}: {name} is there as _bucket, _sum and _count")

    def test_only_counters_have_a_rate(self):
        for place, selector in self.selectors:
            if selector.function in ("rate", "increase", "resets"):
                name = bare(selector.name)
                self.assertTrue(is_of_a_histogram(name) or series()[name] == "counter", f"{place}: {selector.function}() of {name}")

    def test_labels_and_their_values_are_in_the_source(self):
        source = "\n".join(rust().values())
        known = set(re.findall(r'(\w+)=\\"', source)) | OF_PROMETHEUS
        for place, selector in self.selectors:
            for label, operator, value in selector.matchers:
                self.assertIn(label, known, place)
                for one in value.split("|") if "~" in operator else [value]:
                    there = label in OF_PROMETHEUS or one.isdigit() or re.search(rf'"{re.escape(one)}\\?"', source)
                    self.assertTrue(there, f"{place}: crates/ has no {label}={one}")
        for place, query in self.queries:
            for kept, _ in query.kept:
                self.assertLessEqual(set(kept), known, place)

    def test_no_bucket_is_named_by_its_bound(self):
        # Prometheus 3 stores le="1" as le="1.0", and Prometheus 2 as it stands: what finds one finds nothing in the other.
        for place, selector in self.selectors:
            self.assertNotIn("le", [label for label, _, _ in selector.matchers], place)

    def test_a_quantile_is_taken_of_buckets(self):
        taken = 0
        for place, query in self.queries:
            for inside in query.quantiles:
                for selector in query.selectors[inside]:
                    taken += 1
                    self.assertTrue(selector.name.endswith("_bucket"), f"{place}: {selector.name}")
                for kept, around in query.kept:
                    if inside.start <= around.start and around.stop <= inside.stop:
                        self.assertIn("le", kept, f"{place}: the sum has no buckets left")
        self.assertGreater(taken, 5)


class Dashboard(unittest.TestCase):
    def test_it_can_be_imported(self):
        self.assertEqual((board["uid"], board["title"]), ("sparkplug", "sparkplug"))
        self.assertGreaterEqual(board["schemaVersion"], 36)
        # The number that a Grafana has given it would collide with one of another Grafana.
        self.assertIsNone(board.get("id"))
        self.assertEqual([v["name"] for v in board["templating"]["list"]], ["datasource", "instance"])

    def test_it_takes_the_data_source_that_was_chosen(self):
        def sources(node):
            if isinstance(node, dict):
                if "datasource" in node:
                    yield node["datasource"]
                for value in node.values():
                    yield from sources(value)
            elif isinstance(node, list):
                for value in node:
                    yield from sources(value)

        found = list(sources(board))
        self.assertGreater(len(found), len(panels))
        for source in found:
            self.assertEqual(source, {"type": "prometheus", "uid": "${datasource}"})

    def test_it_uses_no_variable_that_is_not_there(self):
        own = {variable["name"] for variable in board["templating"]["list"]}
        used = set(re.findall(r"\$\{?(\w+)", read(BOARD)))
        self.assertEqual(used, own | {"__rate_interval", "__range"})

    def test_a_panel_has_a_number_a_title_and_a_word_about_itself(self):
        numbers = collections.Counter(panel["id"] for panel in board["panels"])
        self.assertEqual([number for number, n in numbers.items() if n > 1], [])
        for panel in board["panels"]:
            with self.subTest(panel["id"]):
                self.assertTrue(panel["title"].strip())
                if panel["type"] == "row":
                    self.assertEqual((panel["collapsed"], panel["panels"]), (False, []))
                else:
                    self.assertGreater(len(panel["description"]), 20)
                    names = [target["refId"] for target in panel["targets"]]
                    self.assertTrue(names and len(set(names)) == len(names), names)

    def test_panels_lie_side_by_side(self):
        taken = {}
        for panel in board["panels"]:
            at = panel["gridPos"]
            self.assertTrue(at["w"] > 0 and at["h"] > 0 and at["x"] >= 0 and at["x"] + at["w"] <= 24, panel["title"])
            for cell in ((x, y) for x in range(at["x"], at["x"] + at["w"]) for y in range(at["y"], at["y"] + at["h"])):
                self.assertNotIn(cell, taken, f"{panel['title']} lies on {taken.get(cell)}")
                taken[cell] = panel["title"]

    def test_every_query_asks_the_server_that_was_chosen(self):
        for place, text in queries():
            if place.startswith("dashboard"):
                for selector in promql.Query(text).selectors:
                    self.assertIn(("instance", "=", "$instance"), selector.matchers, place)

    def test_the_marks_are_what_the_scenarios_try(self):
        # Whether an expression gives one mark for each restart shows only over time (sparkplug.rules.test.yml).
        (marks,) = board["annotations"]["list"]
        self.assertIn(f"({marks['expr']})[".replace("$instance", "a"), read(SCENARIOS))

    def test_a_legend_names_labels_that_the_query_keeps(self):
        source = set(re.findall(r'(\w+)=\\"', "\n".join(rust().values())))
        for panel in panels:
            for target in panel["targets"]:
                named = set(re.findall(r"\{\{\s*(\w+)\s*\}\}", target.get("legendFormat", "")))
                query = promql.Query(target["expr"])
                kept = {label for labels, _ in query.kept for label in labels} if query.kept else source | {"le"}
                self.assertLessEqual(named, kept, f"{panel['title']}: {target['expr']}")


class Rules(unittest.TestCase):
    def test_pyyaml_reads_the_same(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("no PyYAML")
        self.assertEqual(yaml.safe_load(read(RULES)), promql.yaml(read(RULES)))

    def test_every_rule_has_what_an_alert_needs(self):
        names = [rule["alert"] for rule in rules]
        self.assertEqual(len(set(names)), len(names))
        for rule in rules:
            with self.subTest(rule["alert"]):
                self.assertRegex(rule["alert"], r"^Sparkplug[A-Z]\w+$")
                self.assertEqual(set(rule) - {"for"}, {"alert", "expr", "labels", "annotations"})
                self.assertRegex(rule.get("for", "1m"), r"^\d+[mh]$")
                self.assertEqual(set(rule["labels"]), {"severity"})
                self.assertIn(rule["labels"]["severity"], ("critical", "warning", "info"))
                self.assertEqual(set(rule["annotations"]), {"summary", "description"})
                self.assertNotIn("$", rule["expr"], "a variable of Grafana")

    def test_an_expression_is_a_condition(self):
        # One without a comparison fires for as long as the series exists.
        for rule in rules:
            self.assertRegex(rule["expr"], r"(==|[<>]=?) ", rule["alert"])

    def test_a_text_names_only_what_the_alert_has(self):
        for rule in rules:
            query, text = promql.Query(rule["expr"]), " ".join(rule["annotations"].values())
            with self.subTest(rule["alert"]):
                self.assertIn("{{ $labels.instance }}", rule["annotations"]["summary"])
                for inside in re.findall(r"\{\{(.*?)\}\}", text):
                    self.assertRegex(inside, r"^ \$(labels\.\w+|value( \| humanize(1024|Percentage|Duration)?)?) $")
                for kept, _ in query.kept:
                    self.assertIn("instance", kept, "the sum mixes servers")
                self.assertEqual(text.count("{{"), text.count("}}"))

    @unittest.skipUnless(shutil.which("promtool"), "no promtool")
    def test_prometheus_takes_them_and_they_fire_when_they_should(self):
        for command in (["check", "rules", str(RULES)], ["test", "rules", str(SCENARIOS)]):
            done = subprocess.run(["promtool", *command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.assertEqual(done.returncode, 0, done.stdout)


class Texts(unittest.TestCase):
    """What is told to a person: the README, the descriptions of the panels, the alerts."""

    def test_every_alert_has_its_row(self):
        rows = re.findall(r"^\| `(Sparkplug\w+)` \| (\w+) \| \S", read(README), re.M)
        self.assertEqual(sorted(rows), sorted((rule["alert"], rule["labels"]["severity"]) for rule in rules))

    def test_the_flags_and_series_exist(self):
        for file in (README, BOARD, RULES):
            text = re.sub(r"`cargo [^`]*`", "", read(file))
            for flag in set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", text)):
                self.assertTrue(flag in flags(), f"{file.name}: sparkplug has no {flag}")
            for name in set(re.findall(r"\bsparkplug_(\w+)", text)):
                self.assertTrue(name in series() or is_of_a_histogram(name), f"{file.name}: no series sparkplug_{name}")

    def test_the_panels_are_what_the_readme_says(self):
        # A line may end within a title.
        text = " ".join(read(README).split())
        names = {"Tokens per second": "decode_tokens_total", "Steps by shape": "decode_step_by_shape_seconds", "One prefill pass": "prefill_chunk_seconds"}
        for title, name in names.items():
            self.assertIn(f'"{title}"', text)
            (panel,) = [panel for panel in panels if panel["title"] == title]
            self.assertIn(f"sparkplug_{name}", " ".join(target["expr"] for target in panel["targets"]), title)

    def test_the_links_lead_somewhere(self):
        links = re.findall(r"\]\(([^)#]+)\)", read(README))
        self.assertGreater(len(links), 4)
        for link in links:
            self.assertTrue((README.parent / link).exists(), link)

    def test_the_audit_looks_as_often_as_it_says(self):
        every = re.search(r"audit_every: (\d+)", rust()["crates/sparkplug-core/src/engine/mod.rs"])
        self.assertIn(f"every {every[1]}th", read(README))

    def test_a_self_check_is_overdue_after_two_intervals(self):
        interval = flags()["--self-check-interval"][0]
        overdue = next(rule for rule in rules if rule["alert"] == "SparkplugSelfCheckOverdue")
        self.assertIn(f"> {2 * int(interval.default)}\n", overdue["expr"])


if __name__ == "__main__":
    unittest.main()
