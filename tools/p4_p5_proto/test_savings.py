#!/usr/bin/env python3
"""Tests of savings.py: its numbers, and what --check sees."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import savings  # noqa: E402

SPECS = Path(savings.__file__).resolve().parents[2] / "docs/P4_P5_SPECS.md"
PRINTED = {name: make() for name, make in savings.TABLES.items()}
FORMATS = PRINTED["Bytes of an expert"]


def run(*args):
    """(exit status, standard output, standard error)"""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            status = savings.main([str(a) for a in args])
        except SystemExit as e:  # argparse
            status = e.code
    return status, out.getvalue(), err.getvalue()


class Numbers(unittest.TestCase):
    def test_an_expert_in_every_format(self):
        """By hand: 2 · 4096 · 768 weights; a scale per 64, 32 or 16 of them; ADR-013's words, bases and deltas."""
        whole = {name: sum(b) for name, b in savings.FORMATS.items()}
        self.assertEqual(whole, {"W25": 1_572_864 + 196_608, "MXFP4": 3_145_728 + 196_608, "MXFP4-S2": 3_145_728 + 32_768 + 768 + 24_576, "NVFP4": 3_145_728 + 393_216})
        self.assertEqual(savings.SAVED, 138_496)
        self.assertIn("−138,496 (−4.14%)", FORMATS)

    def test_the_fit_is_near_what_was_counted(self):
        for (texts, rows), counted in savings.COUNTED.items():
            with self.subTest(texts=texts, rows=rows):
                self.assertAlmostEqual(savings.experts_read(texts, rows) / counted, 1, delta=0.06)

    def test_the_fit_stays_within_its_limits(self):
        self.assertEqual(savings.experts_read(1, 0), 0)
        self.assertEqual(savings.experts_read(0, 3), 0)
        self.assertAlmostEqual(savings.experts_read(1, 10_000), savings.LIKELY)
        self.assertAlmostEqual(savings.experts_read(10_000, 3), savings.POOL)
        reads = [savings.experts_read(8, rows) for rows in range(1, 40)]
        self.assertEqual(reads, sorted(set(reads)))

    def test_tables_are_markdown(self):
        self.assertEqual(savings.table(["a", "b", "c"], [["x", "1", "2"]], left=2), "| a | b | c |\n|---|---|---:|\n| x | 1 | 2 |")
        for name, text in PRINTED.items():
            with self.subTest(name):
                self.assertEqual({line.count("|") for line in text.splitlines()}, {text.splitlines()[0].count("|")})
                self.assertNotRegex(text, r"nan|inf")

    def test_every_table_is_printed(self):
        status, out, _ = run()
        self.assertEqual(status, 0)
        for name, text in PRINTED.items():
            self.assertIn(f"{name}\n\n{text}\n", out)


class Check(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "doc.md"

    def check(self, *tables):
        self.file.write_text("# A title\n\n" + "\n\nSome words.\n\n".join(tables) + "\n", encoding="utf-8")
        return run("--check", self.file)

    def test_the_document_has_the_tables(self):
        self.assertEqual(run("--check", SPECS), (0, "4 of 4 tables agree\n", ""))

    def test_tables_in_any_order_among_others(self):
        self.assertEqual(self.check("| Test | Result |\n|---|---|\n| a | b |", *reversed(PRINTED.values())), (0, "4 of 4 tables agree\n", ""))

    def test_what_differs_is_named(self):
        others = [t for t in PRINTED.values() if t != FORMATS]
        rows = FORMATS.splitlines()
        for what, table, says in [
            ("a number", FORMATS.replace("3,342,336", "3,342,337"), "line 4 is | MXFP4 | 3,145,728 | 196,608 | 3,342,337"),
            ("no last row", "\n".join(rows[:-1]), "line 6 is missing, | NVFP4 |"),
            ("a row too many", FORMATS + "\n| W25 | 1 | 2 | 3 | 4 | 5 |", "it has a line too many, | W25 | 1 | 2"),
            ("rows in another order", "\n".join(rows[:2] + rows[:1:-1]), "line 3 is | NVFP4 |"),
            ("a blank at a line's end", FORMATS.replace(rows[2], rows[2] + " "), f"line 3 is {rows[2]} \n"),
            ("another header", FORMATS.replace("Codes, B", "Codes"), "no table begins with | Format | Codes, B |"),
            ("a stale copy beside it", FORMATS + "\n\n" + FORMATS.replace("0.0%", "0.1%").replace("3,342,336", "3"), "line 4 is"),
        ]:
            with self.subTest(what):
                status, out, _ = self.check(table, *others)
                self.assertEqual(status, 1, out)
                self.assertIn(f"{self.file}: the table 'Bytes of an expert' is not the one savings.py prints: ", out)
                self.assertIn(says, out)
                self.assertTrue(out.endswith("3 of 4 tables agree\n"), out)

    def test_an_empty_file_has_none(self):
        status, out, _ = self.check()
        self.assertEqual((status, out.count("no table begins with"), out.splitlines()[-1]), (1, 4, "0 of 4 tables agree"))

    def test_a_file_that_cannot_be_read_is_an_error_of_its_own(self):
        self.file.write_bytes(b"| \xff |\n")
        for file in self.file, self.file.with_name("none"), self.file.parent:
            with self.subTest(file):
                status, out, err = run("--check", file)
                self.assertEqual((status, out), (2, ""))
                self.assertIn(f"error: cannot read {file}: ", err)

    def test_unknown_arguments(self):
        self.assertEqual(run("--chekc", SPECS)[0], 2)


if __name__ == "__main__":
    unittest.main()
