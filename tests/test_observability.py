#!/usr/bin/env python3
"""The dashboard, the alert rules and their README: whether they can be read, and whether the server has what they name.

crates/sparkplug-server/tests/metrics.rs holds the two files to a real page of /metrics. These tests need no build: they
take the names from the Rust source. They look at the scenarios for the alerts in the same way, which only promtool can play.

    python3 -B -m unittest discover -s tests -p 'test_observability.py'

The promtool is the one on the path, or the one that PROMTOOL names; without either the scenarios are not played.
"""
import collections
import functools
import json
import re
import subprocess
import unittest

import promql
from support import OBSERVABILITY, PATIENCE, SYSTEMD, TESTS, constant, flags, promtool, read, rust, series

BOARD = OBSERVABILITY / "grafana/sparkplug.json"
RULES = OBSERVABILITY / "prometheus/sparkplug.rules.yml"
README = OBSERVABILITY / "README.md"
SCENARIOS = TESTS / "sparkplug.rules.test.yml"


def once(pairs):
    """A JSON object in which no key stands twice."""
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError(f"a key stands twice in {[key for key, _ in pairs]}")
    return found


board = json.loads(read(BOARD), object_pairs_hook=once)
rules = promql.yaml(read(RULES))["groups"][0]["rules"]
panels = [panel for panel in board["panels"] if panel["type"] != "row"]

# A label in the source, and where what is said about one series ends there: at the next one, or with the function.
LABEL = re.compile(r'(\w+)=\\"')
NEXT = re.compile(r'\b(?:series|counter|gauge|histogram|histogram_header|set_gauge|drafts)\(\s*(?:out,\s*)?(?:"|name)|^(?:    )?\}$', re.M)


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


@functools.lru_cache(maxsize=None)
def written(name):
    """The files of the source that write a series, as one text, and only what they say about this one. In a table of names
    that get a prefix the rest of the name stands alone."""
    rest, files, quoted = is_of_a_histogram(name) or name, [], ""
    while rest and not files:
        quoted, rest = f'"{rest}"', rest.partition("_")[2]
        files = [text for text in rust().values() if quoted in text]
    return "\n".join(files), "\n".join(NEXT.split(text, 1)[0] for file in files for text in file.split(quoted)[1:])


def labels_of(selector):
    """The labels that the series of a selector may have: those beside its name in the source, or, if a function adds them,
    all of its files, and those of Prometheus."""
    of_prometheus = promql.SCRAPED | ({"le"} if selector.name.endswith("_bucket") else set())
    if selector.name == "up":
        return of_prometheus
    files, beside = written(bare(selector.name))
    return of_prometheus | set(LABEL.findall(beside) or LABEL.findall(files))


def left(query):
    """The labels that the series of an answer may have."""
    return set.intersection(*map(set, map(labels_of, query.selectors))) if query.value.labels is None else query.value.labels


def takes(selector, labels):
    """Whether a selector takes the series with these labels."""
    for label, operator, value in selector.matchers:
        there = labels.get(label, "")
        same = re.fullmatch(value, there) is not None if "~" in operator else value == there
        if same != operator.startswith("="):
            return False
    return True


class Named(unittest.TestCase):
    """For what names series: whether a server has them."""

    def has_the_series(self, place, selector):
        name = bare(selector.name)
        if selector.name != "up":
            self.assertTrue(name in series() or name and is_of_a_histogram(name), f"{place}: crates/ has no {selector.name}")
            self.assertNotEqual(series().get(name), "histogram", f"{place}: {name} is there as _bucket, _sum and _count")

    def has_the_labels(self, place, selector):
        name = bare(selector.name)
        for label, operator, value in selector.matchers:
            self.assertIn(label, labels_of(selector), f"{place}: {selector.name}")
            for one in value.split("|") if "~" in operator else [value]:
                there = label in promql.SCRAPED or label == "le" or one.isdigit() or re.search(rf'"{re.escape(one)}\\?"', written(name)[0])
                self.assertTrue(there, f"{place}: {selector.name} has no {label}={one}")


class Queries(Named):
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
            self.has_the_series(place, selector)

    def test_each_gives_series(self):
        for place, query in self.queries:
            self.assertEqual(query.value.kind, "vector", place)

    def test_only_counters_have_a_rate(self):
        for place, selector in self.selectors:
            if selector.function in ("rate", "increase", "resets"):
                name = bare(selector.name)
                self.assertTrue(is_of_a_histogram(name) or series()[name] == "counter", f"{place}: {selector.function}() of {name}")

    def test_a_counter_is_looked_at_only_as_it_grows(self):
        # It begins at 0 with every start of the server.
        for place, selector in self.selectors:
            if selector.function not in ("rate", "increase", "resets"):
                name = bare(selector.name)
                self.assertFalse(is_of_a_histogram(name or "") or series().get(name) == "counter", f"{place}: {name}")

    def test_labels_and_their_values_are_in_the_source(self):
        for place, selector in self.selectors:
            self.has_the_labels(place, selector)
        # What a sum keeps has to be there as well.
        for place, query in self.queries:
            for kept, inside in query.kept:
                for selector in query.selectors[inside]:
                    self.assertLessEqual(set(kept), labels_of(selector), f"{place}: {selector.name}")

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
        for panel in panels:
            for target in panel["targets"]:
                named = set(re.findall(r"\{\{\s*(\w+)\s*\}\}", target.get("legendFormat", "")))
                self.assertLessEqual(named, left(promql.Query(target["expr"])), f"{panel['title']}: {target['expr']}")

    def test_no_two_lines_of_a_panel_have_one_name(self):
        for panel in panels:
            legends = [target.get("legendFormat", "") for target in panel["targets"]]
            if panel["type"] == "table":
                self.assertEqual(set(legends), {""}, "a table has columns for the labels")
                continue
            self.assertEqual(len(set(legends)), len(legends), panel["title"])
            for target, legend in zip(panel["targets"], legends):
                # A sum has a line for each value of the labels that it keeps.
                for label in promql.Query(target["expr"]).value.labels or ():
                    self.assertIn("{{%s}}" % label, legend, panel["title"])

    def test_what_is_counted_over_the_whole_time_is_asked_for_once(self):
        # A line of it would have another stretch of time behind each point.
        for panel in panels:
            for target in panel["targets"]:
                instant = target.get("instant", False) and not target.get("range", True)
                self.assertTrue(instant or "$__range]" not in target["expr"], f"{panel['title']}: {target['expr']}")
                self.assertFalse(instant and "$__rate_interval]" in target["expr"], f"{panel['title']}: {target['expr']}")

    def test_a_unit_is_that_of_the_series(self):
        shown = set()
        for panel in panels:
            if panel["type"] == "table":
                continue  # each of its columns has one, by its name
            unit = panel["fieldConfig"]["defaults"].get("unit") or panel["options"]["yAxis"]["unit"]
            shown.add(unit)
            for target in panel["targets"]:
                first, *more = promql.Query(target["expr"]).selectors
                measured = re.fullmatch(r"\w+_(seconds|bytes)(?:_total|_bucket|_sum)?", first.name)
                # What is counted has none, and neither has a quotient, which may be a share.
                wanted = {"short", "percentunit"}
                if measured and not more:
                    wanted = {"s"} if measured[1] == "seconds" else {"Bps"} if first.function == "rate" else {"bytes"}
                self.assertIn(unit, wanted, f"{panel['title']}: {target['expr']}")
        self.assertEqual(shown, {"s", "bytes", "Bps", "short", "percentunit"})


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
        # One that always gives something fires for as long as the series exists, and marks every moment of the dashboard.
        for each in (*rules, *board["annotations"]["list"]):
            self.assertTrue(promql.Query(each["expr"]).value.condition, each["expr"])

    def test_a_text_names_only_what_the_alert_has(self):
        for rule in rules:
            query, text = promql.Query(rule["expr"]), " ".join(rule["annotations"].values())
            with self.subTest(rule["alert"]):
                self.assertIn("{{ $labels.instance }}", rule["annotations"]["summary"])
                for inside in re.findall(r"\{\{(.*?)\}\}", text):
                    self.assertRegex(inside, r"^ \$(labels\.\w+|value( \| humanize(1024|Percentage|Duration)?)?) $")
                self.assertLessEqual({"instance", *re.findall(r"\$labels\.(\w+)", text)}, left(query))
                for kept, _ in query.kept:
                    self.assertIn("instance", kept, "the sum mixes servers")
                self.assertEqual(text.count("{{"), text.count("}}"))

    def test_prometheus_takes_them_and_they_fire_when_they_should(self):
        tool = promtool()
        if not tool:
            self.skipTest("no promtool on the path, and PROMTOOL names none")
        for command, said in ((["check", "rules", str(RULES)], f"SUCCESS: {len(rules)} rules found"), (["test", "rules", str(SCENARIOS)], "SUCCESS")):
            done = subprocess.run([tool, *command], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=PATIENCE)
            self.assertEqual(done.returncode, 0, done.stdout)
            self.assertIn(said, done.stdout)


class Scenarios(Named):
    """What the alerts are tried with. Only promtool can play it, but a series that no server has would try nothing."""

    @classmethod
    def setUpClass(cls):
        cls.text = read(SCENARIOS)
        # promql.yaml does not read the braces of YAML.
        cls.given = [(text, promql.Query(text).selectors[0]) for text in re.findall(r"^ +- \{series: '([^']+)', values: '[^']+'\}$", cls.text, re.M)]

    def test_all_of_them_are_seen(self):
        self.assertGreater(len(self.given), 30)
        self.assertEqual(len(self.given), len(re.findall(r"\bseries:", self.text)))
        (file,) = re.findall(r"^rule_files:\n  - (.*)$", self.text, re.M)
        self.assertEqual((TESTS / file).resolve(), RULES)

    def test_pyyaml_reads_the_same(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("no PyYAML")
        cases = yaml.safe_load(self.text)["tests"]
        self.assertEqual([given["series"] for case in cases for given in case["input_series"]], [text for text, _ in self.given])
        self.assertEqual(len({case["name"] for case in cases}), len(cases))
        for case in cases:
            # start_timestamp: on the clock of a real Prometheus, where a gauge that is still 0 is 56 years old.
            self.assertEqual(set(case) - {"start_timestamp"}, {"name", "interval", "input_series", "promql_expr_test"}, case["name"])
            self.assertTrue(all(set(look) == {"eval_time", "expr", "exp_samples"} for look in case["promql_expr_test"]), case["name"])

    def test_a_server_has_what_they_give(self):
        for text, selector in self.given:
            self.has_the_series(text, selector)
            self.has_the_labels(text, selector)
            self.assertEqual({operator for _, operator, _ in selector.matchers}, {"="}, text)

    def test_they_name_alerts_that_exist(self):
        named = set(re.findall(r'alertname="(\w+)"', self.text))
        self.assertTrue(named)
        self.assertLessEqual(named, {rule["alert"] for rule in rules})

    def test_every_alert_fires_in_one_of_them(self):
        # A rule that is only ever seen silent may be one that cannot fire, and one that is only seen firing may always fire.
        # So each scenario looks once at a time when nothing fires, and what is expected to fire stands in exp_samples.
        firing, fire = 'ALERTS{alertstate="firing"}', set()
        for case in re.split(r"^  - name: ", self.text, flags=re.M)[1:]:
            name = case.splitlines()[0]
            looks = re.findall(r"expr: '([^\n]*)'\n +exp_samples: \[(.*)\]", case) + re.findall(r"expr: '([^\n]*)', exp_samples: \[(.*)\]", case)
            self.assertEqual(len(looks), len(re.findall(r"\bexp_samples:", case)), f"{name}: a look that this test cannot read")
            expected = [found for expr, found in looks if firing in expr]
            self.assertIn("", expected, f"{name}: nothing is ever silent")
            fire.update(alert for found in expected for alert in re.findall(r'alertname="(\w+)"', found))
        self.assertEqual({rule["alert"] for rule in rules} - fire, set())

    def test_every_rule_finds_what_it_looks_at(self):
        there = [(selector.name, {label: value for label, _, value in selector.matchers}) for _, selector in self.given]
        without = set()
        for rule in rules:
            for selector in promql.Query(rule["expr"]).selectors:
                if not any(name == selector.name and takes(selector, labels) for name, labels in there):
                    without.add(rule["alert"])
        # A rule that no scenario has the series for is never tried.
        self.assertEqual(without, set())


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

    def test_a_server_with_known_answers_has_passed_a_check_before_anybody_can_ask_it(self):
        # SparkplugSelfCheckOverdue takes the 0 of a server that has passed no check for one that passed in 1970, and fires
        # five minutes later (a scenario shows it). That is no false alert as long as no server shows this 0 with known
        # answers: it checks itself before it listens, and without known answers the rule does not look.
        source = rust()["crates/sparkplug-cli/src/serve.rs"]
        check, listen = (source.index(call) for call in ("check_at_start(&m, &guard, &a, stall).await?", "socket.listen(BACKLOG)"))
        self.assertLess(check, listen)
        self.assertIn("if guard.known_answers() == 0 {\n        return Ok(0.0);", source)
        self.assertIn('"When a self-check last passed, in seconds since 1970; 0 if none has.", checks.last_pass', rust()["crates/sparkplug-server/src/metrics.rs"])
        overdue = next(rule for rule in rules if rule["alert"] == "SparkplugSelfCheckOverdue")
        self.assertIn("and sparkplug_self_check_prompts > 0", overdue["expr"])
        self.assertIn("    start_timestamp: 17", read(SCENARIOS))

    def test_one_rejection_is_forgotten_before_the_alert_fires(self):
        # A server that turns one request away is a server under load. The alert is for one that goes on with it.
        rejecting = next(rule for rule in rules if rule["alert"] == "SparkplugRejecting")
        (minutes,) = re.findall(r"^increase\(sparkplug_requests_total\{outcome=\"rejected\"\}\[(\d+)m\]\) > 0$", rejecting["expr"])
        self.assertLess(int(minutes), int(re.fullmatch(r"(\d+)m", rejecting["for"])[1]))
        self.assertIn(f"for {rejecting['for'][:-1]} minutes and more", rejecting["annotations"]["description"])

    def test_the_numbers_are_those_of_the_source(self):
        named = {rule["alert"]: rule for rule in rules}
        told = {alert: rule["annotations"]["description"] for alert, rule in named.items()}
        code, within = constant("crates/sparkplug-cli/src/fail.rs", "DEVICE_FAULT"), constant("crates/sparkplug-cli/src/serve.rs", "FAULT_EXIT")
        self.assertIn(f"exit code {code} within {within} seconds", told["SparkplugEngineFailed"])
        self.assertIn(f"exit code {code}", told["SparkplugRequestsFailed"])
        stall = constant("crates/sparkplug-cli/src/cli/serve/guard.rs", "STALL_TIMEOUT")
        self.assertIn(f"--stall-timeout ({stall} seconds)", told["SparkplugEngineStuck"])
        self.assertIn(f"`--stall-timeout` ({stall} s on a GPU)", read(README))
        free = re.search(r"\bmin_free_bytes: (\d+) << 30,", rust()["crates/sparkplug-ssd-cache/src/store/mod.rs"])[1]
        self.assertIn(f"less than {free} GiB free", told["SparkplugSsdCacheNotSaving"])
        self.assertIn(f"{free} GiB have to stay free", read(README))
        # A quantile beyond the last bucket is reported as its bound.
        buckets = re.search(r"const STEP_BUCKETS_US: .*?(\d[\d_]*),?\s*\];", rust()["crates/sparkplug-core/src/telemetry/hist.rs"], re.S)[1]
        self.assertTrue(named["SparkplugStreamsStall"]["expr"].endswith(f" >= {int(buckets.replace('_', '')) // 10**6}"), buckets)
        # A server that takes all the time that its unit has for the start is not down.
        start = int(re.search(r"^TimeoutStartSec=(\d+)$", read(SYSTEMD / "sparkplug.service"), re.M)[1])
        self.assertGreaterEqual(60 * int(re.fullmatch(r"(\d+)m", named["SparkplugDown"]["for"])[1]), start)


if __name__ == "__main__":
    unittest.main()
