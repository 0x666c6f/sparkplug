"""What the tests share: the path to the tools, a scratch directory, and two ways to run a tool."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path[:0] = [str(TOOLS), str(HERE)]

import evalkit as kit  # noqa: E402
from mock_openai import MockServer  # noqa: E402


class HarnessTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="sparkplug-eval-test-")
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)

    def run_tool(self, tool, *args) -> int:
        """The exit code. What the tool printed is in ``self.out`` and ``self.err``."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = tool.main([str(arg) for arg in args])
            except SystemExit as e:
                code = e.code
        self.out, self.err = out.getvalue(), err.getvalue()
        return code

    def report(self, name: str, folder: str = "out") -> dict:
        return json.loads((self.scratch / folder / f"{name}.json").read_text(encoding="utf-8"))

    def start(self, script: str, *args) -> subprocess.Popen:
        """A script as a user starts it: isolated from the environment, and with warnings as errors. ``-B``: a test run
        leaves no ``__pycache__`` beside the tools."""
        command = [sys.executable, "-I", "-B", "-W", "error", str(TOOLS / script), *map(str, args)]
        env = {k: v for k, v in os.environ.items() if k != "SPARKPLUG_API_KEY"}
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=self.scratch,
        )
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process


def target_of(server: MockServer, **extra) -> kit.Target:
    return kit.connect(kit.Client(server.url, server.api_key, timeout=30), extra=extra)
