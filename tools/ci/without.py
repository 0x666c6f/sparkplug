#!/usr/bin/env python3
"""Runs a file of Python tests without one of them, which is reported as skipped, with the reason. A test that is not
there any more is an error: nothing has to do without it then.

Usage:
    python3 -EsB tools/ci/without.py TEST REASON FILE [ARGUMENT ...]
"""
import runpy
import sys
import unittest
from pathlib import Path


def main(test, reason, file, *arguments):
    names, found = unittest.TestLoader.getTestCaseNames, []

    def skipping(loader, case):
        if test in names(loader, case):
            found.append(case)
            setattr(case, test, unittest.skip(reason)(getattr(case, test)))
        return names(loader, case)

    unittest.TestLoader.getTestCaseNames = skipping
    # What a script finds there.
    sys.argv, sys.path[0] = [file, *arguments], str(Path(file).resolve().parent)
    try:
        runpy.run_path(file, run_name="__main__")
    except SystemExit:  # that of unittest.main()
        if not found:
            sys.exit(f"{file} has no {test}: ci.sh need not leave it out")
        raise


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
