"""The short display of a check cannot choose its status or change the full log."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("check_log.py")


class CheckLog(unittest.TestCase):
    def check(self, *args):
        with tempfile.TemporaryDirectory() as tmp:
            p = subprocess.run([sys.executable, "-IB", SCRIPT, *args], env={**os.environ, "TMPDIR": tmp}, capture_output=True, text=True)
            files = list(Path(tmp).glob("*.log"))
            if not files:
                return p, None
            self.assertEqual(len(files), 1)
            self.assertIn(str(files[0]), p.stdout)
            self.assertEqual(files[0].stat().st_mode & 0o077, 0)
            return p, files[0].read_bytes()

    def test_first_diagnostic_and_end_survive_a_long_failure(self):
        p, log = self.check(sys.executable, "-c", """
import sys
print("start", flush=True)
print("\\033[31merror[E0001]: bad input\\033[0m", file=sys.stderr)
print("  --> example.rs")
print("more output\\n" * 1000, end="")
print("== ci: FAILED: clippy")
sys.exit(7)
""")
        self.assertEqual(p.returncode, 7, p.stderr)
        self.assertIn("2  error[E0001]: bad input\n3    --> example.rs", p.stdout)
        self.assertIn("1004  == ci: FAILED: clippy", p.stdout)
        self.assertLess(len(p.stdout), 1000)
        self.assertEqual(log, b"start\n\x1b[31merror[E0001]: bad input\x1b[0m\n  --> example.rs\n" + 1000 * b"more output\n" + b"== ci: FAILED: clippy\n")

    def test_totals_include_ignored_and_filtered_tests_and_never_set_the_exit_status(self):
        result = "test result: ok. 1 passed; 0 failed; 2 ignored; 0 measured; 3 filtered out; finished in 0.01s"
        p, _ = self.check(sys.executable, "-c", "import sys; print(sys.argv[1]); sys.exit(9)", f"{result}\n{result}")
        self.assertEqual(p.returncode, 9)
        self.assertIn("2 passed, 0 failed, 4 ignored, 0 measured, 6 filtered out", p.stdout)

    def test_no_shell_and_no_duplicate_lines_where_the_two_parts_meet(self):
        p, log = self.check(sys.executable, "-c", "import sys; print(sys.argv[1])", "error: $PATH && exit 1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(log, b"error: $PATH && exit 1\n")
        self.assertEqual(p.stdout.count("error:"), 1)

    def test_unittest_skips_before_the_tail(self):
        lines = ["OK (skipped=2)", "OK (skipped=3, expected failures=1)"] + ["more"] * 8
        p, _ = self.check(sys.executable, "-c", "import sys; print(sys.argv[1])", "\n".join(lines))
        self.assertEqual(p.returncode, 0)
        self.assertIn("unittest skips  5", p.stdout)

    def test_long_lines_and_non_text(self):
        p, log = self.check(sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'\\xff' * 10000)")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(log, b"\xff" * 10000)
        self.assertLess(len(p.stdout), 500)

    def test_a_signal_is_reported_as_in_the_shell(self):
        p, log = self.check(sys.executable, "-c", "import signal; signal.raise_signal(signal.SIGTERM)")
        self.assertEqual(p.returncode, 143)
        self.assertIn("Killed by signal 15", p.stdout)
        self.assertEqual(log, b"")

    def test_missing_command(self):
        p, log = self.check("./no-such-check")
        self.assertEqual(p.returncode, 127)
        self.assertIn("Cannot run", p.stderr)
        self.assertIsNone(log)


if __name__ == "__main__":
    unittest.main()
