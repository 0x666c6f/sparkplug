#!/usr/bin/env python3
"""The CPU test suite, with skipping turned into failure (stdlib only, no GPU).

Usage:
    python3 -I tools/ci/cpu_suite.py [--no-model-files]

libtest knows no "skipped": a test that does not find its input prints a line, returns, and counts as
passed. This runs the tests of the workspace with the output of the passing ones shown, and fails when
  * cargo fails;
  * a test printed that it was `skipped`, or that it had "nothing to check";
  * a test is ignored;
  * a file under `tests/` runs no test at all. Files for the `cuda` feature are exempt: they need the
    device, and the `cuda` stage of ci.sh type-checks them.

`--no-model-files` is for machines without the model, such as a hosted runner: the tests named in
NEED_MODEL_FILES may then skip, and are listed. No other test may.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CARGO_TEST = ["cargo", "test", "--workspace", "--locked"]
DEVICE_TESTS = '#![cfg(feature = "cuda")]'

# They read the model's tekken.json, the headers of its checkpoint, or the 2.25-bit expert file.
NEED_MODEL_FILES = {
    "cv1_real_checkpoint_dry_run_if_present",
    "formats::w25::tests::real_w25_file_validates_if_present",
    "long_texts_equal_mistral_common_with_the_model_tokenizer",
    "t_tok_corpus_without_tools",
    "tekken::tests::real_tokenizer_round_trips_if_present",
    "token_ids_equal_mistral_common_with_the_model_tokenizer",
    "toktab::tests::real_tekken_json_if_present",
}

BINARY = re.compile(r"^ +(?:Running .*\((.+)\)|Doc-tests .*)$")
VERDICT = re.compile(r"^test (.+?) \.\.\. (ok|FAILED|ignored)\b")
OUTPUT_OF = re.compile(r"^---- (.+) stdout ----$")
LIST = re.compile(r"^(?:successes|failures):$")
NAME_IN_LIST = re.compile(r"^    \S+(?: - .*\(line \d+\))?$")  # the second form is a doc test's
TOTALS = re.compile(r"^test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored;")
SKIPPED = re.compile(r"\bskipped\b|\bnothing to check\b", re.IGNORECASE)


def judge(log, test_files, may_skip=frozenset()):
    """Reads the output of `cargo test -- --show-output`.

    `test_files` maps the executables of the files under `tests/` that must run tests to those files.
    Returns the reasons to fail, the skips that `may_skip` covers, and the number of tests that passed.
    """
    problems, excused = [], []
    counted = dict.fromkeys(test_files, 0)
    passed, ran, ignored = 0, False, []
    binary = test = None
    for line in log:
        line = line.rstrip("\n")
        if m := BINARY.match(line):
            binary, test, ignored = m[1] and os.path.join(ROOT, m[1]), None, []
        elif m := TOTALS.match(line):
            ran, test = True, None
            passed += int(m[1])
            if binary in counted:
                counted[binary] += sum(map(int, m.groups()))
            if m[3] != "0":
                problems.append(f"ignored: {', '.join(ignored) or m[3] + ' tests'}")
        elif m := VERDICT.match(line):
            if m[2] == "ignored":
                ignored.append(m[1])
        elif m := OUTPUT_OF.match(line):
            test = m[1]
        elif LIST.match(line):
            test = None
        elif SKIPPED.search(line) and (test or not NAME_IN_LIST.match(line)):
            if test in may_skip:
                excused.append(f"{test}: {line.strip()}")
            else:
                problems.append(f"{test or 'a test whose output is not captured'} did not run: {line.strip()}")
    if not ran:
        problems.append("no test ran")
    problems += [f"{test_files[exe]} runs no test" for exe, n in counted.items() if n == 0]
    return problems, excused, passed


def build():
    """Builds the tests; returns the executables of the files under `tests/`, with those files."""
    out = subprocess.run(CARGO_TEST + ["--no-run", "--message-format=json-render-diagnostics"], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    if out.returncode:
        sys.exit("cpu suite: FAILED: the tests do not build")
    messages = map(json.loads, out.stdout.splitlines())
    return {m["executable"]: Path(m["target"]["src_path"]) for m in messages if m["reason"] == "compiler-artifact" and m["executable"] and m["target"]["kind"] == ["test"]}


def main():
    p = argparse.ArgumentParser(description="The CPU test suite, with skipping turned into failure.")
    p.add_argument("--no-model-files", action="store_true", help="the tests that read the model's files may skip")
    args = p.parse_args()
    os.environ["CARGO_TERM_COLOR"] = "never"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    files = build()
    device = {exe for exe, src in files.items() if DEVICE_TESTS in src.read_text().splitlines()}
    must_run = {exe: src.relative_to(ROOT) for exe, src in files.items() if exe not in device}

    log = []
    run = subprocess.Popen(CARGO_TEST + ["--no-fail-fast", "--", "--show-output"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    for line in run.stdout:
        sys.stdout.write(line)
        log.append(line)
    status = run.wait()

    problems, excused, passed = judge(log, must_run, NEED_MODEL_FILES if args.no_model_files else frozenset())
    if status:
        problems.insert(0, f"cargo test ended with status {status}")
    print(f"\ncpu suite: {passed} tests passed; {len(device)} files of device tests need the `cuda` feature and were not run")
    for e in excused:
        print(f"  skipped, needs the model's files: {e}")
    for e in problems:
        print(f"  FAILED: {e}")
    if any(e.split(" did not run: ")[0] in NEED_MODEL_FILES for e in problems):
        print("  (on a machine without the model's files, pass --no-model-files)")
    print("cpu suite: " + ("FAILED" if problems else "ok"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
