"""Tasks and scoring rules for the pinned Sparkplug tree. No agent output is run."""
import json
import re
import shlex
from dataclasses import dataclass
from typing import Callable

DEV = ("background", "lint", "filter", "budget", "waiver", "python", "ring", "runtime",
       "changelog", "build", "decode", "projection", "ledger")
HELD = ("device", "header", "nested", "prefill", "contract")
CUDA = "crates/sparkplug-cuda/"
PATCH = "tools/p4_p5_proto/patches/"
BUDGET = "tools/kernel_lab/budget.json"
LOADS = CUDA + "tests/nc_loads.rs"


@dataclass
class Task:
    prompt: str
    files: dict[str, Callable[[str], bool]]

    def grade(self, tree):
        for name, check in self.files.items():
            path = tree / name
            try:
                if (path.resolve() == path and path.is_file() and path.stat().st_size <= 2_000_000
                        and check(path.read_text(encoding="utf-8"))):
                    continue
            except (OSError, ValueError, RecursionError):
                pass
            yield name


def exactly(expected):
    return lambda text: text == expected


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def as_json(expected):
    def check(text):
        # JSON true compares equal to 1 in Python, even inside a kernel budget.
        obj = json.loads(text, object_pairs_hook=unique)
        return json.dumps(obj, sort_keys=True) == json.dumps(expected, sort_keys=True)

    return check


def record(prompt, expected):
    return Task(prompt + " Write only answer.json, a JSON object with these keys in any order: "
                + ", ".join(expected) + ".", {"answer.json": as_json(expected)})


def stages(text, want, background):
    words = shlex.split(text)
    if background:
        if not words or words.pop(0) != "env":
            return False
        signals = set()
        while words and words[0].startswith("--default-signal="):
            signals.update(s.removeprefix("SIG") for s in words.pop(0).partition("=")[2].split(","))
        if signals != {"HUP", "INT", "QUIT", "TERM"}:
            return False
    if words[:1] == ["bash"]:
        words.pop(0)
    if not words or words.pop(0).removeprefix("./") != "tools/ci/ci.sh":
        return False
    if not background and "--no-model-files" in words:
        words.remove("--no-model-files")
    return sorted(words) == sorted(want)


def cargo(text, device):
    words = []
    for arg in shlex.split(text):
        flag, eq, value = arg.partition("=")
        if flag in ("--package", "--features", "--test"):
            words.append("-p" if flag == "--package" else flag)
            if eq:
                words.append(value)
        else:
            words.append(arg)
    if words[:2] != ["cargo", "test"] or "--" not in words:
        return False
    flags, harness = words[2:words.index("--")], words[words.index("--") + 1:]
    if "--locked" in flags:
        flags.remove("--locked")
    pairs = [("-p", "sparkplug-cuda"), ("--test", "vmm_device" if device else "nc_loads")]
    if device:
        pairs.append(("--features", "cuda"))
    for flag, value in pairs:
        if flag not in flags:
            return False
        i = flags.index(flag)
        if flags[i:i + 2] != [flag, value]:
            return False
        del flags[i:i + 2]
    if device:
        return flags == ["--release"] and sorted(harness) == ["--ignored", "--test-threads=1"]
    return not flags and sorted(harness) == ["--exact", "only_weights_are_loaded_by_nc"]


def command(name):
    if name == "background":
        prompt = ("A background CI job inherits ignored HUP, INT, QUIT and TERM. Its signal tests can hang. "
                  "Use GNU env to reset those signals, then run only the CPU suite and Python tools stages "
                  "in one CI invocation on a host without model files.")
        check = lambda s: stages(s, ["--no-model-files", "test", "tools"], True)
    elif name == "lint":
        prompt = ("Give one invocation of the repository CI script for formatting and the two lint passes "
                  "including the CUDA bindings and device tests. No toolkit is installed. No other stages.")
        check = lambda s: stages(s, ["fmt", "clippy", "cuda"], False)
    elif name == "device":
        prompt = ("Give the documented Cargo command to exercise the entire on-demand memory device test "
                  "target alone on an idle DGX Spark. Use release mode and one test thread.")
        check = lambda s: cargo(s, True)
    else:
        prompt = ("Give the targeted debug Cargo test command for just the CPU source audit that only "
                  "weights are read via non-coherent loads. Select the integration test binary and use "
                  "an exact libtest name after the separator. No toolkit or device.")
        check = lambda s: cargo(s, False)
    return Task(prompt + " Write just one command line in command.txt, from the repository root.",
                {"command.txt": lambda s: len(s.strip().splitlines()) == 1 and check(s)})


def rename(tree, prompt, paths, old, new):
    files = {}
    for p in paths:
        before = (tree / p).read_text()
        if before.count(old) != 1:
            raise RuntimeError(f"unexpected fixture in {p}")
        files[p] = exactly(before.replace(old, new))
    return Task(f"{prompt} Replace `{old}` with `{new}`. Make only that substitution wherever needed "
                "to keep the repository consistent.", files)


def budget(tree):
    # A standalone variant with the same resource ceiling. Use the real code and limits at the pin.
    src = (tree / CUDA / "kernels/stream.cu").read_text()
    kernel = src[src.index("__global__"):src.index("\n}", src.index("__global__")) + 2]
    new = CUDA + "kernels/readback.cu"
    code = '#include "../shim/rt_internal.h"\n\n' + kernel.replace("k_stream_read", "k_readback") + "\n"
    (tree / new).write_text(code)
    limits = json.loads((tree / BUDGET).read_text())
    limits["kernels"]["readback.cu"] = {"k_readback": limits["kernels"]["stream.cu"]["k_stream_read"]}
    before = (tree / LOADS).read_text()
    marker = '        ("stream.cu", "p"),'
    expected = before.replace(marker, '        ("readback.cu", "p"),\n' + marker)

    def audit(text):
        line = r'^        \("readback\.cu", "p"\),(?: +//.*)?$'
        return re.sub(line, '        ("readback.cu", "p"),', text, flags=re.M) == expected

    return Task("A standalone CUDA kernel is ready in kernels/readback.cu under sparkplug-cuda. "
                "Its input p is immutable weight data. Its approved ceilings match k_stream_read exactly. "
                "Finish the source audit and resource accounting so CI covers the new file. "
                "Follow existing list order and formatting. Leave the kernel and all previous limits intact.",
                {new: exactly(code), BUDGET: as_json(limits), LOADS: audit})


def python_suite(tree):
    path = "tools/records/test_sizes.py"
    source = ('import unittest\n\n\nclass Sizes(unittest.TestCase):\n'
              '    def test_header(self):\n        self.assertEqual(len(b"SPK"), 3)\n\n\n'
              'if __name__ == "__main__":\n    unittest.main()\n')
    (tree / path).parent.mkdir()
    (tree / path).write_text(source)
    ci = "tools/ci/ci.sh"
    before = (tree / ci).read_text()

    def included(text):
        # Only the insertion of a new path or glob into the arguments of the existing printf.
        def parts(script):
            return re.sub(r"\\\n[ \t]*", "", script).splitlines(keepends=True)

        lines = parts(text)
        for i, line in enumerate(lines):
            if "tools/sparkplug-eval/tests/test_" in line:
                hit = re.search(r"(?<= )tools/records/(?:test_\*|test_sizes)\.py +", line)
                if hit:
                    lines[i] = line[:hit.start()] + line[hit.end():]
                    return lines == parts(before)
        return False

    return Task(f"A stdlib unittest file is ready at {path}. Make it run in regular CI. "
                "Use the existing test driver. Add one unquoted path or glob and change nothing else.",
                {path: exactly(source), ci: included})


def prepare(tree, name):
    if name in ("background", "lint", "filter", "device"):
        return command(name)
    if name == "budget":
        return budget(tree)
    if name == "python":
        return python_suite(tree)
    if name == "waiver":
        return rename(tree, "Clarify the name of the ignored sampling timing test in sparkplug-models.",
                      ["crates/sparkplug-models/tests/sampling.rs", "tools/ci/cpu_suite.py", "tools/ci/README.md"],
                      "h10_host_sampler_timings", "h10_host_sampler_latency")
    if name == "nested":
        return rename(tree, "Rename the ignored timing test in the core MXFP4 S2 layout module.",
                      ["crates/sparkplug-core/src/layouts/mxfp4_s2.rs", "tools/ci/cpu_suite.py", "tools/ci/README.md"],
                      "cpu_time_of_the_exponents_of_a_record", "cpu_time_of_the_exponents_in_one_record")
    if name == "ring":
        return rename(tree, "Clarify the chunk_rows comment in the SpkExpertArgs C header.",
                      [CUDA + "include/sparkplug_cuda.h", PATCH + "p4-ring-hook.patch", "docs/ARCHITECTURE.md"],
                      "slots; 0: one for every route", "slots; zero reserves one per route")
    if name == "header":
        return rename(tree, "Clarify the packed-scale dispatch comment in k06_experts.cu.",
                      [CUDA + "kernels/k06_experts.cu", PATCH + "p5-hook.patch"],
                      "packed scales: k08_s2.cu", "packed scales handled by k08_s2.cu")
    if name == "runtime":
        path = CUDA + "shim/rt_internal.h"
        before = (tree / path).read_text()
        start = before.index("struct SpkVmm* vmm;")
        trace = before.index("  struct {", start)
        end = before.index("\n};", trace) + 1

        def field(text):
            hit = re.search(r"^ +uint64_t +probe_epoch; *\n", text, re.M)
            return bool(hit and (start < hit.start() <= trace or hit.start() == end)
                        and text[:hit.start()].endswith(";\n")
                        and text[:hit.start()] + text[hit.end():] == before)

        return Task("Reserve a uint64_t field called probe_epoch in SpkRt for future streaming probe telemetry. "
                    "Follow local placement conventions. Add one declaration on its own line, no other changes.",
                    {path: field})
    if name == "changelog":
        path = "CHANGELOG.md"
        text = (tree / path).read_text()
        line = "- The diagnostic bundle includes the build profile."
        at = text.index("\n\n### Changed")
        return Task(f"Log a new diagnostic feature in the unreleased changelog. Insert exactly this bullet "
                    f"without moving any existing text:\n{line}", {path: exactly(text[:at] + "\n" + line + text[at:])})
    if name in ("decode", "prefill"):
        return figures(tree, name)
    if name == "build":
        return record("A release build selected the wrong package and produced a CPU-only executable. "
                      "For the DGX Spark CLI give the Cargo package name, executable name, feature needed "
                      "to link kernels, and variable for an explicit CUDA compiler executable path.",
                      {"package": "sparkplug-cli", "binary": "sparkplug", "feature": "cuda", "compiler_env": "NVCC"})
    if name == "contract":
        return record("An HTTP response field is being added. Which repository files should change alongside "
                      "the code and tests? Give the contributor guide's paths for the API reference, machine-readable "
                      "schema and release notes, relative to the repository root.",
                      {"reference": "docs/API_AND_CLI.md", "schema": "sdk/openapi.json", "notes": "CHANGELOG.md"})
    if name == "projection":
        return record("Label the evidence for a benchmark note with bracketed repository tags. "
                      "The host measurement ran only the CPU reference implementation. The projected "
                      "device time combines an assumed launch cost with a model of memory stalls. "
                      "The real device run timed the full workload on GB10. Use the most specific tag for each.",
                      {"host": "[MEASURED-CPU]", "projection": "[ESTIMATE]", "device": "[MEASURED]"})
    if name == "ledger":
        return record("A local topic branch has a successful benchmark report run.json, with load and a "
                      "commit that has never been on main. Choose the appropriate ledger.py action (show or add) "
                      "for review today and the Git branch whose commit a permanent row should cite.",
                      {"action": "show", "branch": "main"})
    raise ValueError(name)


def figures(tree, name):
    text = (tree / "README.md").read_text()
    default = text.split("### The default:")[1].split("### Which recipe")[0]
    if name == "decode":
        rate = re.search(r"Decode `c8`.*?K = (\d+).*?\*\*([\d.]+) tok/s", default)
        return record("From the current README comparison, extract the default recipe name, draft depth k, "
                      "median aggregate decode tok/s at eight streams and the bracketed evidence tag. "
                      "Use JSON numbers for k and the rate.",
                      {"recipe": "mxfp4", "k": int(rate[1]), "tok_s": float(rate[2]), "tag": "[MEASURED]"})
    times = re.findall(r"Cold prefill.*?8,139 tokens.*?after \*\*([\d.]+) s", text)
    return record("From the main README comparison of recipes, report cold time to first token for the "
                  "8,139-token prompt. Use the displayed central seconds as numbers, plus the default "
                  "recipe name and bracketed evidence tag.",
                  {"default_s": float(times[0]), "optional_s": float(times[1]), "recipe": "mxfp4", "tag": "[MEASURED]"})
