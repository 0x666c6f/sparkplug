#!/usr/bin/env python3
"""Tests of lab.py, what the tools share."""
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402


class Names(unittest.TestCase):
    def test_kernel_name(self):
        for text, name in [
            ("void <unnamed>::k_expert_line<(int)0, (int)1, (unsigned int)3, (unsigned int)2>(<unnamed>::ExpP)", "k_expert_line<0,1,3,2>"),
            ("void (anonymous namespace)::k_gdp_step<(unsigned int)16, (unsigned int)3>((anonymous namespace)::GdpStepP)", "k_gdp_step<16,3>"),
            ("<unnamed>::k_pick_parts(const float *, unsigned int, unsigned int, Pick *)", "k_pick_parts"),
            ("k_plain", "k_plain"),
            ("void k_flag<(bool)1, (int)-2>(void (*)(int))\n", "k_flag<1,-2>"),
        ]:
            self.assertEqual(lab.kernel_name(text), name)


class Tables(unittest.TestCase):
    def test_columns(self):
        """The first ones flush left, the others flush right, and nothing at the end of a line."""
        text = lab.table(["kernel", "lane", "us"], [["k_a", "main", 1200], ["k_longer", "", 3]], left=2)
        self.assertEqual(text.splitlines(), ["kernel    lane    us", "--------  ----  ----", "k_a       main  1200", "k_longer           3"])
        self.assertEqual(lab.table(["a", ""], [["x", None]]).splitlines(), ["a", "-  ----", "x  None"])

    def test_no_rows(self):
        self.assertEqual(lab.table(["a", "bc"], []).splitlines(), ["a  bc", "-  --"])

    def test_a_row_has_a_cell_for_every_column(self):
        """A longer one used to lose its last cells without a word."""
        for row in (["x"], ["x", 1, 2]):
            with self.subTest(row), self.assertRaises(ValueError):
                lab.table(["a", "b"], [["y", 0], row])


class Recordings(unittest.TestCase):
    def test_the_first_folder_that_has_it(self):
        with tempfile.TemporaryDirectory() as d:
            first, second, none = (Path(d) / name for name in ("first", "second", "none"))
            for folder, names in ((first, ["both"]), (second, ["both", "one"])):
                folder.mkdir()
                for name in names:
                    (folder / f"{name}.sqlite").touch()
            (first / "one.sqlite").mkdir()  # a folder is no export
            with mock.patch.object(lab, "EXPORTS", [none, first, second]):
                self.assertEqual([lab.export(name) for name in ("both", "one", "other")], [first / "both.sqlite", second / "one.sqlite", None])
            with mock.patch.object(lab, "EXPORTS", []):
                self.assertIsNone(lab.export("both"))


class Quiet(unittest.TestCase):
    def test_flag(self):
        with tempfile.TemporaryDirectory() as d:
            flag = Path(d) / "quiet"
            self.assertFalse(lab.quiet_flag_set(flag))
            flag.touch()
            self.assertTrue(lab.quiet_flag_set(flag))
            old = flag.stat().st_mtime - 31 * 60
            os.utime(flag, (old, old))
            self.assertFalse(lab.quiet_flag_set(flag))

    def test_a_folder_counts_by_its_newest_entry(self):
        with tempfile.TemporaryDirectory() as d:
            old = Path(d).stat().st_mtime - 31 * 60
            (Path(d) / "gpu").touch()
            os.utime(d, (old, old))
            self.assertTrue(lab.quiet_flag_set(d))
            os.utime(Path(d) / "gpu", (old, old))
            self.assertFalse(lab.quiet_flag_set(d))

    def test_an_entry_that_is_gone(self):
        """Between the listing and the look at its age; a link that leads nowhere is the same."""
        with tempfile.TemporaryDirectory() as d:
            old = Path(d).stat().st_mtime - 31 * 60
            (Path(d) / "gone").symlink_to(Path(d) / "nowhere")
            os.utime(d, (old, old))
            self.assertFalse(lab.quiet_flag_set(d))
            (Path(d) / "gpu").touch()
            self.assertTrue(lab.quiet_flag_set(d))

    def test_waiting(self):
        with tempfile.TemporaryDirectory() as d:
            flag, slept, log = Path(d) / "quiet", [], io.StringIO()
            flag.touch()

            def sleep(seconds):
                slept.append(seconds)
                if len(slept) == 2:
                    flag.unlink()

            lab.wait_until_quiet_flag_clears(flag, sleep=sleep, log=log)
            self.assertEqual(slept, [20, 20])
            self.assertEqual(log.getvalue().count("waiting"), 1)
            lab.wait_until_quiet_flag_clears(flag, sleep=sleep, log=log)
            self.assertEqual((slept, log.getvalue().count("waiting")), ([20, 20], 1))  # no flag, no wait


if __name__ == "__main__":
    unittest.main()
