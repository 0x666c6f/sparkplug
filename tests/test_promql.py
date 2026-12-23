#!/usr/bin/env python3
"""promql.py, the two readers that test_observability.py holds the dashboard and the alerts to: what they take, what they
refuse, and what they know of the result. A reader that takes everything finds no mistake.

What is valid here is valid for Prometheus. What it refuses is wrong there as well, gives nothing there, or is a part of
the language that no query uses yet.

    python3 -B -m unittest discover -s tests -p 'test_promql.py'
"""
import json
import random
import re
import unittest

from promql import FUNCTIONS, OPERATORS, Query, Value, yaml
from support import OBSERVABILITY, read

BOARD = OBSERVABILITY / "grafana/sparkplug.json"
RULES = OBSERVABILITY / "prometheus/sparkplug.rules.yml"


def gives(text):
    """Kind, labels and whether it is a condition."""
    kind, labels, condition = Query(text).value
    return kind, labels if labels is None else set(labels), condition


def real():
    """The expressions of the dashboard and of the alerts."""
    found = {target["expr"] for panel in json.loads(read(BOARD))["panels"] for target in panel.get("targets", ())}
    return sorted(found | {rule["expr"] for rule in yaml(read(RULES))["groups"][0]["rules"]})


class Case(unittest.TestCase):
    def refused(self, text, why=""):
        """An error that names the query, or somebody would have to look for it."""
        with self.assertRaises(ValueError, msg=text) as caught:
            Query(text)
        self.assertIn(why, str(caught.exception))
        self.assertTrue(str(caught.exception).endswith(f", in {text}"), caught.exception)


class Tokens(Case):
    def test_blanks_and_comments_say_nothing(self):
        plain = Query('sum by (a) (rate(x{b="c"}[5m])) > 1')
        spread = """
            # What is asked for: "all of it
            sum by (a) (  # by a, and { nothing else
                rate(x{b = "c",}[5m])
            )
            \t> 1#0
            # the end"""
        for text in (spread, spread.replace("\n", "\r\n"), 'sum by(a)(rate(x{b="c"}[5m]))>1'):
            query = Query(text)
            self.assertEqual((query.selectors, query.kept, query.value), (plain.selectors, plain.kept, plain.value))

    def test_a_sharp_in_a_string_is_a_letter(self):
        self.assertEqual(Query('x{a="# no comment", b="c"}  # one').selectors[0].matchers, [("a", "=", "# no comment"), ("b", "=", "c")])

    def test_what_a_string_says(self):
        for quoted, said in (
            (r'""', ""),
            (r'"a\"b"', 'a"b'),
            (r'"a\\b"', "a\\b"),
            (r'"\\"', "\\"),
            (r'"\t\n"', "\t\n"),
            (r'"\u00fc"', "ü"),
            ('"ü}),{"', "ü}),{"),
            (r'"a/b"', "a/b"),
            (r'"\\/"', "\\/"),
        ):
            for operator in ("=", "!="):
                self.assertEqual(Query(f"x{{a{operator}{quoted}}}").selectors[0].matchers, [("a", operator, said)])
        # The last one is what JSON has and Go has not. The first is the mistake that everybody makes in a regular expression.
        for quoted in (r'"\d+"', r'"\."', r'"\u12"', '"a\nb"', r'"a\/b"'):
            self.refused(f"x{{a={quoted}}}", "has an escape that is none")
        for quoted in ('"a', r'"a\"', "'a'", "`a`", "a", "7"):
            self.refused(f"x{{a={quoted}}}")

    def test_regular_expressions(self):
        for value in ("", "a|b", ".+", "1|2|4|8", "[a-c]{2,}", r"\\d+\\.\\d", "(?:a|b)c?", "(?i)a", "$instance", r"\\\\1", r"\\=", "a=!"):
            Query(f'x{{a=~"{value}"}}'), Query(f'x{{a!~"{value}"}}')
        for value in ("a(", "a)", "[a", "*", "a{2,1}"):
            self.refused(f'x{{a=~"{value}"}}', "is no regular expression: ")
        for value in ("a(?=b)", "(?!b)", "(?<=a)b", "(?<!a)b", r"(a)\\1"):
            self.refused(f'x{{a!~"{value}"}}', "is no regular expression for RE2")
        # For the other two operators it is text like any other.
        self.assertEqual(Query('x{a="a("}').selectors[0].matchers, [("a", "=", "a(")])

    def test_numbers_and_times(self):
        for number in ("0", "10", "0.5", "1e3", "2.5e-3", "1e+06"):
            self.assertEqual(gives(f"x > {number}"), ("vector", None, True))
        for number in ("1.", ".5", "1e", "0x10", "1_000", "5m", "1.2.3", "\u0665"):
            self.refused(f"x > {number}")
        for span in ("1s", "5m", "36h", "7d", "2w", "1y", "05m"):
            for text in (f"rate(x[{span}])", f"rate(x[{span}] offset {span})", f"x offset {span}"):
                self.assertEqual(gives(text), ("vector", None, False))
        for span in ("0m", "00s", "5", "m", "5M", "-5m", "5m:1m", "$__interval", ""):
            self.refused(f"rate(x[{span}])", "is nothing known")
        for span in ("5", "-5m", "m", ""):
            self.refused(f"x offset {span}")

    def test_names_have_ascii_letters(self):
        self.assertEqual([Query(name).selectors[0].name for name in ("x", "_x1", "rate_x", "sum_of", "one")], ["x", "_x1", "rate_x", "sum_of", "one"])
        for name in ("größe", "x-", "1x", "x.y", "x:y", "x$", ""):
            self.refused(name)


class Grammar(Case):
    def test_which_operator_binds_tighter(self):
        # It shows in whether the whole is a condition: `or` is one if both sides are, and `and` if one of them is.
        for loose, tight in (("a > 1 and b or c", "a > 1 and (b or c)"), ("a or b unless c", "(a or b) unless c"), ("a unless b or c", "a unless (b or c)")):
            self.assertEqual((Query(loose).value.condition, Query(tight).value.condition), (False, True), loose)
        self.assertTrue(Query("a + b * 2 > 1 and c or d unless e").value.condition)
        # And in what is refused: a comparison of two numbers, and a set of them.
        for text in ("1 + 2 > 3", "a * (2 > 1)", "a and 1 + 2", "time() > 5"):
            self.refused(text)
        for text in ("a > 1 + 2", "(a > 1) + 2", "a and b + 2", "a - -1", "-(a + 1) * -b"):
            self.assertEqual(Query(text).value.kind, "vector", text)
        self.assertEqual(gives("2 * (3 + 4) / 5 % 6 - time()"), ("scalar", None, False))

    def test_every_operator_wants_two_sides(self):
        for operator in set().union(*OPERATORS):
            self.assertEqual(Query(f"a {operator} b").value.kind, "vector")
            for text in (f"a {operator}", f"a {operator} * b", f"(a {operator}) b", f"a {operator} b c"):
                self.refused(text, " expected before ")
        self.refused("== b")
        self.refused("a = b", "the end expected before '='")
        for text in ("a == bool 1", "a ^ 2", "a atan2 b"):
            self.refused(text)

    def test_a_range_stands_in_a_function_and_nowhere_else(self):
        for name, takes in FUNCTIONS.items():
            if takes == ("range",):
                self.assertEqual(Query(f"{name}(x[5m])").selectors[0].function, name)
                for inside in ("x", "1", "", "(x[5m])", "x[5m], 1", "x[5m] + 1", "sum(x)", "rate(x[5m])", "x[5m][5m]", "x offset 5m [5m]"):
                    self.refused(f"{name}({inside})")
        for text in ("x[5m]", "-x[5m]", "x[5m] > 1", "sum(x[5m])", "histogram_quantile(0.5, x[5m])", "vector(x[5m])", "rate(x)[5m]"):
            self.refused(text)

    def test_what_functions_take(self):
        self.assertEqual(gives("histogram_quantile(1 - 0.05, x)"), ("vector", None, False))
        self.assertEqual(gives("vector(time() / 60)"), ("vector", set(), False))
        for given in ("x, x", "0.5", "0.5, x, x", "0.5 x", "0.5, 1", ""):
            self.refused(f"histogram_quantile({given})")
        for text in ("vector(x)", "vector()", "time(x)", "time(1)"):
            self.refused(text)
        for name in ("irate", "absent", "topk", "SUM", "label_replace"):
            self.refused(f"{name}(x)", f"{name} is no function that promql.py knows")

    def test_aggregations_in_aggregations(self):
        text = "max by (a) (sum by (a, b) (rate(x[5m])) / sum by (a, b) (rate(y[5m]))) + avg by (a) (count by (a, c) (z))"
        query = Query(text)
        self.assertEqual([selector.name for selector in query.selectors], ["x", "y", "z"])
        # From the inside to the outside, each with the series that it adds up.
        inside = [(kept, [selector.name for selector in query.selectors[around]]) for kept, around in query.kept]
        self.assertEqual(inside, [(["a", "b"], ["x"]), (["a", "b"], ["y"]), (["a"], ["x", "y"]), (["a", "c"], ["z"]), (["a"], ["z"])])
        self.assertEqual(gives(text), ("vector", {"a"}, False))
        # What is lost inside cannot come back.
        self.refused("sum by (a, d) (sum by (a, b) (x))", "what is inside has no d any more")
        self.refused("sum by (a) (sum(x))", "what is inside has no a any more")
        self.assertEqual(gives("sum(max by (a) (x))"), ("vector", set(), False))
        for text in ("sum", "sum x", "sum()", "sum(1)", "sum(x, y)", "sum(x) by (a)", "sum without (a) (x)"):
            self.refused(text)
        for by in ("", "a", "(a b)", "(,)", '("a")', "(a"):
            self.refused(f"sum by {by} (x)")

    def test_quantiles_know_what_is_in_them(self):
        query = Query("histogram_quantile(0.9, sum by (le, a) (rate(x_bucket[5m]))) / on (a) sum by (a) (y)")
        self.assertEqual([[selector.name for selector in query.selectors[inside]] for inside in query.quantiles], [["x_bucket"]])
        self.assertEqual(gives("histogram_quantile(0.9, sum by (le, a) (rate(x_bucket[5m])))"), ("vector", {"a"}, False))

    def test_matchers(self):
        self.assertEqual(Query("x{}").selectors, [("x", [], None)])
        found = [("a", "=", "1"), ("b", "!=", "2"), ("c", "=~", "3"), ("d", "!~", "4")]
        self.assertEqual(Query('x{a="1",b!="2",c=~"3",d!~"4",}').selectors, [("x", found, None)])
        for inside in ("a", 'a==""', 'a>""', ",", 'a="",,', 'a="" b=""', 'a:""', '"a"=""', "a=b"):
            self.refused(f"x{{{inside}}}")
        for text in ("x{", "x}", '{a="b"}', 'x{a=""}{b=""}', 'x[5m]{a=""}'):
            self.refused(text)


class Matching(Case):
    def test_what_comes_of_two_vectors(self):
        a, ab, both = "sum by (a) (x)", "sum by (a, b) (y)", "sum by (a, b) (z)"
        for text, labels in (
            ("x / y", None),
            (f"{ab} / {both}", {"a", "b"}),
            (f"{ab} / on (a, b) {both}", {"a", "b"}),
            (f"{ab} / on (a) {both}", {"a"}),
            (f"{ab} / ignoring (b) {both}", {"a"}),
            (f"{ab} / ignoring (b) {a}", {"a"}),
            (f"{ab} / on (a) group_left {a}", {"a", "b"}),
            (f"{ab} / on (a) group_left () {a}", {"a", "b"}),
            (f"{a} / on (a) group_right {ab}", {"a", "b"}),
            (f"{ab} * ignoring (b) group_left {a}", {"a", "b"}),
            (f"{a} * on (a) group_left (c, d) info", {"a", "c", "d"}),
            (f"info * on (a) group_right (c) {ab}", {"a", "b", "c"}),
            (f"x * on (a) group_left (c) {a}", None),
            ("x / on (a) y", {"a"}),
            (f"{ab} / on () group_left () sum(x)", {"a", "b"}),
            ("x / sum by (instance, job) (y)", {"instance", "job"}),
            ("x / ignoring (instance, job) sum(y)", set()),
            (f"2 * {ab}", {"a", "b"}),
        ):
            self.assertEqual(gives(text), ("vector", labels, False), text)

    def test_sides_that_never_find_each_other(self):
        # Prometheus takes these, and shows an empty panel for ever.
        for text in (
            "sum by (a) (x) / sum by (b) (y)",
            "sum by (a, b) (x) / sum by (a) (y)",
            "sum by (a, b) (x) and sum by (a) (y)",
            "sum by (a) (x) / on (b) sum by (a) (y)",
            "sum by (a) (x) / on (b) y",
            "sum by (a, b) (x) / ignoring (a) sum by (a) (y)",
            "x / sum(y)",
            "sum(x) > y",
            "x / vector(2)",
        ):
            self.refused(text, "never have the same labels")
        self.assertEqual(gives("sum by (a) (x) or sum by (b) (y)"), ("vector", set(), False), "but here each stands for itself")

    def test_what_prometheus_refuses(self):
        for text in (
            "x / on (a) 2",
            "2 * ignoring (a) x",
            "x and 1",
            "1 or x",
            "x and on (a) group_left y",
            "x or ignoring (a) group_right (b) y",
            "x / on (a) group_left (a) y",
            "x / group_left y",
            "x / on y",
            "x / on (a) on (b) y",
            "x on (a) / y",
        ):
            self.refused(text)
        # The label that `ignoring` leaves out may come from the other side.
        self.assertEqual(gives("sum by (a) (x) / ignoring (b) group_left (b) sum by (a, b) (y)"), ("vector", {"a", "b"}, False))

    def test_the_sets(self):
        a, ab = "sum by (a) (x)", "sum by (a, b) (y)"
        self.assertEqual(gives(f"{ab} and on (a) {a}"), ("vector", {"a", "b"}, False))
        self.assertEqual(gives(f"{ab} unless on (a) {a}"), ("vector", {"a", "b"}, True))
        # Whatever has come from one of the two has for sure what both have.
        self.assertEqual(gives(f"{ab} or {a}"), ("vector", {"a"}, False))
        self.assertEqual(gives(f"x or {a}"), ("vector", {"a"}, False))
        self.assertEqual(gives("x or vector(0)"), ("vector", set(), False))


class Conditions(Case):
    def test_what_can_be_empty(self):
        for text in ("x > 0", "0 < x", "x == y", "x > 0 and y", "x and y > 0", "x unless y", "x > 0 or y > 0"):
            self.assertTrue(Query(text).value.condition, text)
        for around in ("sum({})", "-({})", "time() - ({})", "({}) * 2", "histogram_quantile(0.5, {})", "y + ({})"):
            self.assertTrue(Query(around.format("x > 0")).value.condition, around)

    def test_what_is_there_with_its_series(self):
        for text in ("x", "x + 1", "x and y", "x > 0 or y", "rate(x[5m])", "sum(x)", "vector(1)", "x or vector(0)", "time()"):
            self.assertFalse(Query(text).value.condition, text)


class Damage(Case):
    """Of the expressions that are in use, and of the rules: a typing mistake is a ValueError or another query, and never
    another exception or a reader that does not come to an end."""

    def test_wherever_a_query_is_cut_off(self):
        texts = real()
        self.assertGreater(len(texts), 60)
        for text in texts:
            whole = Query(text)
            for end in range(len(text)):
                try:
                    part = Query(text[:end])
                except ValueError:
                    continue
                # All that it has read before the last series is as it was.
                self.assertEqual(part.selectors[:-1], whole.selectors[: max(0, len(part.selectors) - 1)])

    def test_a_bracket_too_few_or_too_many(self):
        for text in real():
            for at in (found.start() for found in re.finditer(r'[][(){}"]', text)):
                self.refused(text[:at] + text[at + 1 :])
                self.refused(text[:at] + text[at] + text[at:])

    def test_letters_that_fell_out(self):
        draw = random.Random(1)
        for text in real():
            for _ in range(20):
                at = draw.randrange(len(text))
                try:
                    self.assertIsInstance(Query(text[:at] + draw.choice(["", "(", '"', "#", "\\", ",", " "]) + text[at + 1 :]).value, Value)
                except ValueError as e:
                    self.assertIn(", in ", str(e))

    def test_rules_that_are_cut_off(self):
        text, draw = read(RULES), random.Random(1)
        for _ in range(400):
            at = draw.randrange(len(text))
            for damaged in (text[:at], text[:at] + text[at + 1 :], text[:at] + draw.choice(" \n:|-\"\t") + text[at:]):
                try:
                    self.assertIsInstance(yaml(damaged), (dict, list))
                except ValueError:
                    pass


class Yaml(unittest.TestCase):
    GOOD = {
        "a: b\n": {"a": "b"},
        "a: b": {"a": "b"},
        "# one\n\na: b c  \n\n  # two\nd: e\n": {"a": "b c", "d": "e"},
        "a:\n  b:\n    c: d\n  e: f\ng: h\n": {"a": {"b": {"c": "d"}, "e": "f"}, "g": "h"},
        "a:\n  - b: c\n    d: e\n  # a comment\n  - b: f\n": {"a": [{"b": "c", "d": "e"}, {"b": "f"}]},
        "a:\n  - b: c\n": {"a": [{"b": "c"}]},
        "- a: b\n- c:\n    d: e\n": [{"a": "b"}, {"c": {"d": "e"}}],
        'a: "b: c # d"\n': {"a": "b: c # d"},
        'a: "\\u00fc \\"b\\""\n': {"a": 'ü "b"'},
        "a: |\n  b\n    c\n\n  d # no comment\n\n\ne: f\n": {"a": "b\n  c\n\nd # no comment\n", "e": "f"},
        "a: |\n\n    b\n": {"a": "\nb\n"},
        "a: b#c:d\n": {"a": "b#c:d"},
        "a: 5m\nb: v1.2\nc: -x\nd: up == 0\n": {"a": "5m", "b": "v1.2", "c": "-x", "d": "up == 0"},
    }
    # The first ones are good YAML as well, of a kind that the rules do without.
    BAD = (
        "a:\n- b: c\n",
        "a: [b]\n",
        "a: {b: c}\n",
        "a: &b c\n",
        "a: 'b'\n",
        "a: >\n  b\n",
        "a: |-\n  b\n",
        "a: b # c\n",
        "a:\n",
        "- a\n",
        "---\na: b\n",
        "a: b\n...\n",
        "a: b: c\n",
        "a: b\na: c\n",
        "a: b\n  c: d\n",
        "a:\n    b: c\n  d: e\n",
        "  a: b\nc: d\n",
        "a:\nb: c\n",
        "a: |\n",
        "a: |\nb: c\n",
        "a: |\n    b\n  c\n",
        "a: |\n\tb\n",
        "a:\n\tb: c\n",
        "a: *b\n",
        'a: "b\n',
        'a: "b" c\n',
        "a: - b\n",
        "a b\n",
        "a:b\n",
    )
    # Those that YAML would make something else of than what stands there.
    NO_TEXT = ("7", "-1", "1.5", "1.5e+3", "0x1f", "010", "1:30", "2026-12-23", ".inf", "yes", "No", "on", "off", "true", "FALSE", "null", "~")

    def test_what_it_takes(self):
        for text, said in self.GOOD.items():
            self.assertEqual(yaml(text), said, text)

    def test_what_it_refuses(self):
        for text in self.BAD:
            with self.assertRaises(ValueError, msg=text):
                yaml(text)
        for value in self.NO_TEXT:
            with self.assertRaisesRegex(ValueError, "^line 2: a value that others do not read as text: b: "):
                yaml(f"a: b\nb: {value}\n")
            self.assertEqual(yaml(f'a: "{value}"\n'), {"a": value})

    def test_an_error_says_where(self):
        for text, where in (("a: b\n\n# c\nd e\n", "line 4: no key"), ("a: b\n    c: d\n", "line 2: too far to the right"), ("a: |\n  b\n c\n", "line 2: ")):
            with self.assertRaisesRegex(ValueError, where):
                yaml(text)

    def test_pyyaml_agrees(self):
        try:
            import yaml as theirs
        except ImportError:
            self.skipTest("no PyYAML")
        for text, said in self.GOOD.items():
            self.assertEqual(theirs.safe_load(text), said, text)
        for value in self.NO_TEXT:
            self.assertNotIsInstance(theirs.safe_load(f"a: {value}")["a"], str, value)


if __name__ == "__main__":
    unittest.main()
