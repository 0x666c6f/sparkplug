#!/usr/bin/env python3
"""deploy/systemd: the unit, the two examples of its configuration and the scripts beside it, against each other and
against the Rust source.

crates/sparkplug-cli/tests/deploy.rs and config.rs start a server with these files. These tests need no build, and look
at what those do not: the sandbox, the exit codes, the defaults that the examples show.

    python3 -B -m unittest discover -s tests -p 'test_systemd.py'
"""
import ast
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path

from support import DEPLOY, SYSTEMD, constant, heed_signals, load, read, rust, serve_flags

SERVE_RS = "crates/sparkplug-cli/src/serve.rs"
FAIL_RS = "crates/sparkplug-cli/src/fail.rs"

UNIT = read(SYSTEMD / "sparkplug.service")
ENV = read(SYSTEMD / "sparkplug.env.example")
TOML = read(SYSTEMD / "sparkplug.toml.example")


def sections(text):
    """A unit: section to key to its values."""
    found = {}
    for line in text.splitlines():
        if line.startswith("["):
            here = found.setdefault(line.strip("[]"), {})
        elif line and line[0] not in "#;":
            key, equals, value = line.partition("=")
            assert equals and re.fullmatch(r"\w+", key), f"no KEY=VALUE: {line}"
            here.setdefault(key, []).append(value)
    return found


unit = sections(UNIT)
service = unit["Service"]


def one(key, section="Service"):
    (value,) = unit[section][key]
    return value


def variables(text, commented=False):
    """The `KEY=VALUE` lines of an environment file, with `commented` also those that only wait for their # to go."""
    pattern = r"^(#?)(\w+)=(.*)$"
    return {key: value for off, key, value in re.findall(pattern, text, re.M) if commented or not off}


def size(text):
    """Bytes for `4GiB`, as `parse_size` has it."""
    number, suffix = re.fullmatch(r"(\d+)([KMGT]iB)?", text).groups()
    return int(number) << {None: 0, "KiB": 10, "MiB": 20, "GiB": 30, "TiB": 40}[suffix]


class Unit(unittest.TestCase):
    def test_every_key_is_in_its_section(self):
        self.assertEqual(list(unit), ["Unit", "Service", "Install"])
        # In [Service] systemd ignores these two with a line in the journal, and restarts are bounded by its defaults.
        self.assertEqual((one("StartLimitIntervalSec", "Unit"), one("StartLimitBurst", "Unit")), ("300", "3"))
        self.assertEqual(one("WantedBy", "Install"), "multi-user.target")
        self.assertNotIn("\\\n", UNIT, "a line that goes on: the readers of this file do not know that")

    def test_it_runs_as_a_user_of_its_own(self):
        self.assertEqual((one("User"), one("Group"), one("UMask")), ("sparkplug", "sparkplug", "0027"))

    def test_the_sandbox(self):
        for key, value in {
            "NoNewPrivileges": "yes",
            "CapabilityBoundingSet": "",
            "ProtectSystem": "strict",
            "ProtectHome": "yes",
            "PrivateTmp": "yes",
            "ProtectProc": "invisible",
            "ProtectHostname": "yes",
            "ProtectKernelTunables": "yes",
            "ProtectKernelModules": "yes",
            "ProtectKernelLogs": "yes",
            "ProtectControlGroups": "yes",
            "RestrictAddressFamilies": "AF_UNIX AF_INET AF_INET6",
            "RestrictNamespaces": "yes",
            "RestrictSUIDSGID": "yes",
            "RestrictRealtime": "yes",
            "LockPersonality": "yes",
            "SystemCallArchitectures": "native",
            "LimitCORE": "0",
        }.items():
            self.assertEqual(one(key), value, key)

    def test_the_gpu_stays_within_reach(self):
        # Each of these is good advice elsewhere and ends CUDA here. The unit says so, or somebody will add them.
        said = UNIT[UNIT.index("# Not here, on purpose:") :]
        for key in ("PrivateDevices", "DevicePolicy", "ProtectClock", "MemoryDenyWriteExecute", "ProcSubset", "SystemCallFilter"):
            self.assertNotIn(key, service)
            self.assertIn(f"{key}=", said)
        self.assertNotIn("DeviceAllow", service)
        # The nodes that the sandboxed server cannot create itself; "-" for a machine without the program, "+" for root.
        self.assertRegex(one("ExecStartPre"), r"^-\+/usr/bin/nvidia-modprobe ")

    def test_the_directories_are_its_own_and_all_it_can_write_to(self):
        own = []
        for kind, parent in (("State", "/var/lib"), ("Cache", "/var/cache"), ("Logs", "/var/log")):
            self.assertEqual(one(f"{kind}DirectoryMode"), "0750")
            own.append(f"{parent}/{one(f'{kind}Directory')}/")
        self.assertNotIn("ReadWritePaths", service)
        paths = dict(value.split("=", 1) for value in service["Environment"])
        paths = {k: v for k, v in {**paths, **variables(ENV, commented=True)}.items() if v.startswith("/")}
        self.assertEqual(set(paths), {"CUDA_CACHE_PATH", "SPARKPLUG_MODEL", "SPARKPLUG_SSD_CACHE", "SPARKPLUG_TRACE_OUT"})
        for name, path in paths.items():
            self.assertTrue(path.startswith(tuple(own)), f"{name}={path}, and the server can use only {own}")

    def test_what_it_starts(self):
        program, *arguments = one("ExecStart").split()
        self.assertEqual((program, arguments), ("/opt/sparkplug/bin/sparkplug", ["serve", "$SPARKPLUG_EXTRA_ARGS"]))
        probe, limit = one("ExecStartPost").split()
        self.assertEqual(Path(probe).parent, Path(program).parent)
        self.assertTrue(os.access(SYSTEMD / Path(probe).name, os.X_OK))
        self.assertLess(int(limit), int(one("TimeoutStartSec")), "systemd would kill the probe before it can say why")
        self.assertIn(f"(default {limit};", read(SYSTEMD / Path(probe).name))

    def test_its_variables_are_flags_of_serve(self):
        given = dict(value.split("=", 1) for value in service["Environment"])
        self.assertEqual(given.pop("SPARKPLUG_EXTRA_ARGS"), "", "systemd would complain about a variable that is not set")
        named = {name for name in given if name.startswith("SPARKPLUG_")}
        self.assertLessEqual(named, set(serve_flags()))
        for name in ("SPARKPLUG_HOST", "SPARKPLUG_PORT", "SPARKPLUG_SHUTDOWN_GRACE"):
            self.assertEqual(given[name], serve_flags()[name].default, f"{name}: the unit shows the default")
        self.assertEqual(one("EnvironmentFile"), ENV.split()[1].rstrip(":"), "the path at the head of the example")

    def test_a_stop_has_the_time_that_the_server_takes(self):
        grace = int(dict(value.split("=", 1) for value in service["Environment"])["SPARKPLUG_SHUTDOWN_GRACE"])
        # The grace, then saving and the last self-check, then what an engine that hangs gets, and the end.
        longest = grace + sum(constant(SERVE_RS, name) for name in ("SAVE_GRACE", "CHECK_GRACE", "DRAIN_OVERRUN", "CLOSE_GRACE"))
        self.assertGreaterEqual(int(one("TimeoutStopSec")), longest)
        self.assertEqual(one("KillSignal"), "SIGTERM")
        self.assertNotIn("KillMode", service)

    def test_restarts(self):
        code = {name: constant(FAIL_RS, name) for name in re.findall(r"pub const (\w+): u8", rust()[FAIL_RS])}
        final = {int(value) for value in one("RestartPreventExitStatus").split()}
        # Whatever a later one means, it has to be decided whether a restart helps.
        self.assertEqual(set(code.values()), set(range(10)))
        restarted = {name for name, value in code.items() if value not in final}
        self.assertEqual(restarted, {"OK", "UNCLASSIFIED", "GATE_FAILED", "DEVICE_FAULT"}, "`serve` has no gates")
        self.assertEqual(one("Restart"), "on-failure")
        # The engine forgives numeric faults for as long as systemd counts restarts.
        self.assertEqual(int(one("StartLimitIntervalSec", "Unit")), constant("crates/sparkplug-core/src/engine/fault.rs", "WINDOW"))
        # Or it would never see the third failure within its time.
        self.assertLess(int(one("RestartSec")) * int(one("StartLimitBurst", "Unit")), int(one("StartLimitIntervalSec", "Unit")))

    @unittest.skipUnless(shutil.which("systemd-analyze"), "no systemd-analyze")
    def test_systemd_knows_every_word(self):
        with tempfile.TemporaryDirectory() as directory:
            for program in ("sparkplug", "sparkplug-wait-ready"):
                shutil.copy("/bin/true", directory)
                os.rename(f"{directory}/true", f"{directory}/{program}")

            def verify(name, text):
                file = Path(directory, name)
                file.write_text(text.replace("/opt/sparkplug/bin/", f"{directory}/"), encoding="utf-8")
                done = subprocess.run(["systemd-analyze", "verify", file], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                # It reads the units of the machine as well, and may have something to say about them.
                return [line for line in done.stdout.splitlines() if name in line]

            if not verify("typing-mistake.service", UNIT.replace("LockPersonality=", "LockPersonalty=")):
                self.skipTest("systemd-analyze says nothing here, not even about a mistake")
            self.assertEqual(verify("sparkplug-under-test.service", UNIT), [])


class Examples(unittest.TestCase):
    """What the examples set to something else than the server does without them, and why they do is their business."""

    CHOSEN = {
        "SPARKPLUG_CPU_AFFINITY",
        "SPARKPLUG_LOG_FORMAT",
        "SPARKPLUG_OTLP_ENDPOINT",
        "SPARKPLUG_QUEUE_TIMEOUT",
        "SPARKPLUG_RAM_TIER",
        "SPARKPLUG_SSD_CACHE",
        "SPARKPLUG_STRICT_REQUESTS",
        "SPARKPLUG_TRACE_OUT",
        "SPARKPLUG_WARMUP",
    }

    def same(self, value, default):
        if value == default:
            return True
        try:
            return size(value) == size(default.replace("_", "")) if default else False
        except AttributeError:  # not a size
            return False

    def test_the_variables_exist_and_show_the_defaults(self):
        shown = variables(ENV, commented=True)
        self.assertEqual(len(re.findall(r"^#?SPARKPLUG_\w+=", ENV, re.M)), len(shown), "a variable stands there twice")
        for other in ("SPARKPLUG_MODEL", "SPARKPLUG_EXTRA_ARGS", "SPARKPLUG_API_KEY"):
            del shown[other]
        # The server works these two out for the machine, and says to how much in its help.
        self.assertEqual((shown.pop("SPARKPLUG_STALL_TIMEOUT"), shown.pop("SPARKPLUG_MEMORY_RESERVE")), ("120", "2GiB"))
        self.assertIn("[default: 120, and 0 on the reference backend]", rust()["crates/sparkplug-cli/src/cli/serve/guard.rs"])
        self.assertLessEqual(set(shown), set(serve_flags()))
        other = {name for name, value in shown.items() if not self.same(value, serve_flags()[name].default)}
        self.assertEqual(other, self.CHOSEN)

    def test_a_value_is_all_that_follows_the_sign(self):
        # systemd takes the line as it is: a comment behind the value would be part of it, and `export` part of the name.
        for name, value in variables(ENV, commented=True).items():
            self.assertRegex(name, r"^SPARKPLUG_[A-Z_]+$")
            self.assertNotIn("#", value, name)
            self.assertEqual(value.strip(), value, name)
            if " " in value:
                self.assertRegex(value, r'^"[^"]*"$', name)

    def test_the_ranges_in_the_comments(self):
        ranges = {name: serve_flags()[f"SPARKPLUG_{name}"].range for name in ("MAX_CONCURRENCY", "MTP_K")}
        self.assertIn("requests decoded at once ({}–{}), drafted tokens per step ({}–{};".format(*ranges["MAX_CONCURRENCY"], *ranges["MTP_K"]), ENV)
        self.assertRegex(TOML, r"(?m)^max_concurrency = \d+ +# .*, {} to {}$".format(*ranges["MAX_CONCURRENCY"]))
        self.assertRegex(TOML, r"(?m)^mtp_k = \d+ +# .*, {} to {};".format(*ranges["MTP_K"]))

    def config(self, commented):
        """The keys of [serve] in the TOML example. What TOML and JSON have in common is all it uses."""
        found, table = {}, None
        for line in TOML.splitlines():
            if header := re.fullmatch(r"\[(\w+)\]", line):
                table = header[1]
            elif setting := re.match(r"(#?)(\w+) = ", line):
                value, end = json.JSONDecoder().raw_decode(line, setting.end())
                self.assertRegex(line[end:], r"^( +# .+)?$")
                self.assertEqual(table, "serve", line)
                self.assertNotIn(setting[2], found)
                if commented or not setting[1]:
                    found[setting[2]] = value
        return found

    def test_the_config_file(self):
        try:
            import tomllib
        except ImportError:  # before Python 3.11
            pass
        else:
            self.assertEqual(tomllib.loads(TOML), {"serve": self.config(commented=False)})
        shown = self.config(commented=True)
        self.assertEqual(shown.pop("artifact"), variables(ENV)["SPARKPLUG_MODEL"])
        by_key = {flag.name[2:].replace("-", "_"): flag for flag in serve_flags().values()}
        self.assertLessEqual(set(shown), set(by_key))
        for key, value in shown.items():
            flag = by_key[key]
            wanted = bool if flag.kind == "bool" else int if re.fullmatch(r"u\d+|usize", flag.kind) and "iB" not in flag.default else str
            for each in value if isinstance(value, list) else [value]:
                self.assertIs(type(each), wanted, key)
            if key not in ("served_model_name", "ssd_cache"):
                self.assertTrue(self.same(str(value), flag.default), f"{key} = {value}, and the default is {flag.default}")
        # What the two examples say about the same flag is the same.
        env = variables(ENV, commented=True)
        for key, value in shown.items():
            if key != "served_model_name" and f"SPARKPLUG_{key.upper()}" in env:
                self.assertEqual(env[f"SPARKPLUG_{key.upper()}"], str(value), key)

    def test_the_examples_name_each_other(self):
        path = "SPARKPLUG_CONFIG=" + TOML.split()[1].rstrip(":")
        self.assertIn(path, ENV)
        self.assertIn(path, TOML)
        for name in re.findall(r"^#   (SPARKPLUG_\w+)", TOML, re.M):
            self.assertIn(name, serve_flags())


class Scripts(unittest.TestCase):
    scripts = {path: read(path).splitlines()[0] for path in sorted(DEPLOY.rglob("*")) if path.is_file() and read(path).startswith("#!")}

    def test_there_are_these(self):
        names = [path.relative_to(DEPLOY).as_posix() for path in self.scripts]
        self.assertEqual(names, ["soak/soak.py", "systemd/sparkplug-wait-ready", "systemd/try-as-user-unit"])

    def test_a_script_can_be_started_and_nothing_else_can(self):
        for path in DEPLOY.rglob("*"):
            if path.is_file():
                self.assertEqual(os.access(path, os.X_OK), path in self.scripts, path)
        for path, first in self.scripts.items():
            self.assertRegex(first, r"^#!/usr/bin/env (bash|python3)$", path)

    @unittest.skipUnless(shutil.which("bash"), "no bash")
    def test_bash_can_read_them(self):
        for path, first in self.scripts.items():
            if first.endswith("bash"):
                done = subprocess.run(["bash", "-n", path], stderr=subprocess.PIPE, text=True)
                self.assertEqual((done.returncode, done.stderr), (0, ""), path)
                self.assertIn("\nset -euo pipefail\n", read(path), path)

    def test_python_can_read_them(self):
        for path, first in self.scripts.items():
            if first.endswith("python3"):
                # docs/OPS_DEPLOY.md §11: Python 3.9 and nothing else.
                tree = ast.parse(read(path), str(path), feature_version=(3, 9))
                if hasattr(sys, "stdlib_module_names"):
                    names = [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
                    names += [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
                    self.assertLessEqual({name.split(".")[0] for name in names}, sys.stdlib_module_names, path)


class Trial(unittest.TestCase):
    """try-as-user-unit, without a systemd to try it on."""

    SCRIPT = SYSTEMD / "try-as-user-unit"

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="sparkplug trial ")  # the spaces are the point
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.artifact = self.directory / "tiny.splug"
        self.artifact.write_bytes(b"not a model")

    def run_it(self, *arguments, python=(), **more):
        command = [sys.executable, "-B", *python, str(self.SCRIPT), *map(str, arguments)]
        return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, timeout=30, **more)

    def test_it_tries_all_of_the_unit_that_a_user_may_ask_for(self):
        trial = load(self.SCRIPT, "try_as_user_unit")
        keys = set(service) | set(unit["Unit"])
        self.assertLessEqual(set(trial.TAKEN), keys)
        # The script gives these in words of its own, or cannot: they take root, or act on files and processes.
        other = {"Description", "Documentation", "After", "Wants", "User", "Group", "Environment", "EnvironmentFile"}
        other |= {"ExecStartPre", "ExecStart", "ExecStartPost", "CapabilityBoundingSet", "PrivateTmp"}
        other |= {key for key in keys if re.match(r"(State|Cache|Logs)Directory|Protect", key)}
        self.assertEqual(keys - set(trial.TAKEN), other)

    def test_a_path_with_a_space_stays_one_word(self):
        here = self.directory / "a checkout"
        shutil.copytree(SYSTEMD, here)
        trial = load(here / "try-as-user-unit", "try_with_a_space")
        o = types.SimpleNamespace(dir=self.directory, artifact=self.artifact, sparkplug="/opt/a program/sparkplug")
        tried = trial.Unit(o, "case", SPARKPLUG_SHUTDOWN_GRACE=5)
        properties = [word[len("--property=") :] for word in tried.command if word.startswith("--property=")]
        self.assertIn(f'ExecStartPost="{here}/sparkplug-wait-ready" 290', properties)
        self.assertIn(f'ExecStopPost="{self.directory}/case/ended"', properties)
        self.assertIn(f"EnvironmentFile={self.directory}/case/sparkplug.env", properties)
        self.assertEqual(tried.command[-3:], ["/opt/a program/sparkplug", "serve", "$SPARKPLUG_EXTRA_ARGS"])
        env = read(self.directory / "case/sparkplug.env")
        # systemd takes the last one: what the case needs stands behind what the example has.
        self.assertEqual([m[1] for m in re.finditer(r"^SPARKPLUG_SHUTDOWN_GRACE=(\d+)$", env, re.M)], ["30", "5"])
        self.assertEqual(variables(env)["CUDA_VISIBLE_DEVICES"], "", "the trial leaves the GPU alone")
        self.assertEqual(variables(env)["SPARKPLUG_PORT"], str(tried.port))

    def test_wrong_arguments_try_nothing(self):
        good = ("--sparkplug", "/bin/true", "--artifact", self.artifact)
        for arguments, python, said in (
            ((), (), "required"),
            (("--sparkplug", self.directory / "none", "--artifact", self.artifact), (), "there is no such program"),
            (("--sparkplug", "/bin/true", "--artifact", self.directory / "none"), (), "there is no such file"),
            ((*good, "--only", "nothing"), (), "the cases are a start, a wrong answer"),
            (good, ("-O",), "leaves out the assertions"),
        ):
            done = self.run_it(*arguments, python=python)
            self.assertEqual((done.returncode, done.stdout), (2, ""), done.stderr)
            self.assertIn(said, done.stderr)

    def programs(self, **scripts):
        """The programs of systemd, each a script that does what the test says, and the environment that finds them."""
        there = self.directory / "bin"
        there.mkdir()
        for name in ("systemd-run", "systemctl", "journalctl"):
            script = f'#!/bin/sh\necho "{name} $*" >> "{self.directory}/calls"\n{scripts.get(name.replace("-", "_"), "exit 0")}\n'
            (there / name).write_text(script, encoding="utf-8")
            (there / name).chmod(0o755)
        return {**os.environ, "PATH": f"{there}:{os.environ['PATH']}", "TMPDIR": str(self.directory)}

    def test_without_a_user_manager_it_says_so(self):
        done = self.run_it("--sparkplug", "/bin/true", "--artifact", self.artifact, env=self.programs(systemctl="exit 1"))
        self.assertEqual(done.returncode, 2)
        self.assertIn("no systemd user manager answers", done.stderr)

    def test_a_case_that_fails_is_a_case_that_failed(self):
        env = self.programs(systemd_run="echo 'no such unit' >&2; exit 1", systemctl="echo ActiveState=failed")
        done = self.run_it("--sparkplug", "/bin/true", "--artifact", self.artifact, "--only", "start", env=env)
        self.assertEqual((done.returncode, done.stderr), (1, ""))
        self.assertRegex(done.stdout, r"^FAIL  a start: started: False, ready: False: no such unit\n")

    def test_a_signal_takes_the_unit_away(self):
        self.addCleanup(heed_signals())
        env = self.programs(systemd_run="exec sleep 60", systemctl="echo ActiveState=activating")
        command = [sys.executable, "-B", str(self.SCRIPT), "--sparkplug", "/bin/true", "--artifact", str(self.artifact), "--only", "start"]
        for through, *signals in ([[], signal.SIGTERM], [[], signal.SIGINT], [[], signal.SIGHUP], [["nohup"], signal.SIGHUP, signal.SIGTERM]):
            calls = self.directory / "calls"
            calls.unlink(missing_ok=True)
            trial = subprocess.Popen([*through, *command], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.addCleanup(trial.kill)
            until = time.monotonic() + 20
            while not (calls.exists() and "systemd-run" in read(calls)) and time.monotonic() < until:
                time.sleep(0.02)
            for signum in signals:
                trial.send_signal(signum)
            said = trial.communicate(timeout=20)
            self.assertEqual((trial.returncode, said), (128 + signals[-1], ("", "")))
            name = f"sparkplug-try-{trial.pid}-1"
            for what in ("kill --signal=SIGKILL", "stop", "reset-failed"):
                self.assertIn(f"systemctl --user {what} {name}\n", read(calls))
            self.assertEqual(list(self.directory.glob("sparkplug-unit-*")), [])

    def test_only_the_main_thread_takes_signals(self):
        # The kernel chooses which thread gets a signal, so the test above sees a wrong choice only now and then. Here the other
        # thread says what it leaves to the main one.
        blocked, asked = set(), threading.Event()

        def state():
            blocked.update(signal.pthread_sigmask(signal.SIG_BLOCK, ()))
            asked.set()
            return "activating"

        # It has started once the other thread has asked for its state, and is never ready.
        stand_in = types.SimpleNamespace(state=state, start=lambda: asked.wait(20), ready=lambda: False, said="")
        with self.assertRaisesRegex(AssertionError, "^started: True, ready: False"):
            load(self.SCRIPT, "try_signals").starts(None, stand_in)
        self.assertLessEqual({signal.SIGINT, signal.SIGTERM, signal.SIGHUP}, blocked)


if __name__ == "__main__":
    unittest.main()
