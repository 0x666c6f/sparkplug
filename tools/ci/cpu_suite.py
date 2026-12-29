#!/usr/bin/env python3
"""The CPU test suite, with skipping turned into failure (stdlib only, no GPU).

Usage:
    python3 -I tools/ci/cpu_suite.py [--no-model-files] [--shard NAME]

libtest knows no "skipped": a test that does not find its input prints a line, returns, and counts as
passed. This runs the tests of the workspace with the output of the passing ones shown, and fails when
  * cargo fails;
  * a test printed that it was `skipped`, or that it had "nothing to check";
  * a test is ignored;
  * a test binary ends without the result of its tests. `std::process::exit(0)` does that, and so does clap's
    `parse_from` on `--help`: cargo counts the binary as passed, whatever its other tests would have said;
  * a file under `tests/` runs no test at all. Files for the `cuda` feature are exempt: they need the
    device, and the `cuda` stage of ci.sh type-checks them.

A crate with other opt-in features, such as `rdma` of sparkplug-tp, is then tested once more with them,
by the same rules. What it leaves out without them is judged there.

The tests named in WAIVED need what no CI machine is given. They may skip or be ignored, and are listed.
`--no-model-files` is for machines without the released files of the models, such as a hosted runner:
the tests named in NEED_MODEL_FILES may then skip as well. No other test may.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ["--workspace"]
DEVICE_TESTS = '#![cfg(feature = "cuda")]'
# What a crate may have besides opt-in features this machine can test.
NOT_OPT_IN = {"default", "cuda"}

# They read files that were released with a model: tekken.json or tokenizer.json, params.json, the headers
# of a checkpoint, or the 2.25-bit expert file.
NEED_MODEL_FILES = {
    "cv1_real_checkpoint_dry_run_if_present",
    "formats::w25::tests::real_w25_file_validates_if_present",
    "long_texts_equal_mistral_common_with_the_model_tokenizer",
    "nemochonks_parameters_are_the_checkpoints_if_present",
    "real_mistral_metadata_canonicalizes_if_present",
    "t_tok_corpus_without_tools",
    "tekken::tests::real_tokenizer_round_trips_if_present",
    "the_reference_model_s_plan_has_what_the_program_needs_if_present",
    "the_released_models_ids_are_their_own_renderers_if_present",
    "the_released_tokenizers_encode_as_the_reference_does_if_present",
    "the_released_vocabulary_goes_through_an_artifact_if_present",
    "token_ids_equal_mistral_common_with_the_model_tokenizer",
    "toktab::tests::real_tekken_json_if_present",
}

# README.md says what each needs and how to run it by hand.
WAIVED = {
    # `#[ignore]`: they read the published EAGLE-3 drafter, 220 MB, and some build a base as large.
    "the_drafter_is_a_fine_tune_of_the_checkpoint_s_mtp_block",
    "the_published_drafter_grafts_through_the_cli_with_the_v7_defaults",
    "the_published_file_is_what_the_inventory_says",
    "the_real_drafter_grafts_and_loads_exactly",
    "the_real_scales_are_the_reference_exporter_s",
    # `#[ignore]`: they sort whole vocabularies, thousands of them or against the clock: for a release build.
    "h10_host_sampler_timings",
    "h9_whole_vocabularies_are_sampled_as_with_a_sort",
    # `#[ignore]`: one reads a shard of each quantized release of Qwen4, one writes a table of up to 20 GB.
    "the_released_codes",
    "time_the_pages_of_the_table",
    # `#[ignore]`: it asserts nothing, and its times mean something in a release build only.
    "layouts::mxfp4_s2::tests::cpu_time_of_the_exponents_of_a_record",
    # Ignored in the test profile, where they take minutes: 150 tokens of Qwen4 at the released widths.
    "speculation_changes_no_token_at_the_released_widths",
    "speculation_changes_no_token_of_an_nvfp4_release_at_its_widths",
    # They skip unless a variable names the directory they need: the CUDA toolkit's, or that drafter's headers.
    "inventory::tests::the_real_headers_match_when_given",
    "l2hint::tests::nvcc_compiles_the_blueprint_header",
    "l2hint::tests::ptxas_accepts_every_generated_form",
    # `#[ignore]`, and built with `--features cuda` only: memory on demand on the device itself, which they need alone.
    "a_commit_without_memory_is_refused_whole_and_the_other_ranges_live",
    "a_graph_captured_before_the_memory_came_runs_when_it_is_there_and_when_it_is_there_again",
    "a_range_is_reserved_without_memory_and_holds_what_is_written_once_it_has_some",
    "memory_that_was_given_back_comes_back_zeroed_and_the_chunk_before_it_is_whole",
    "without_the_option_state_is_allocated_whole",
    # `#[ignore]`, and built with `--features cuda` only: it asserts little, and times K11 and K12 on the device.
    "time_k11_and_k12_through_a_table",
}

BINARY = re.compile(r"^ +(?:Running (.*\((.+)\))|(Doc-tests .*))$")
BEGINS = re.compile(r"^running (\d+) tests?$")
VERDICT = re.compile(r"^test (.+?) \.\.\. ((ok|FAILED|ignored)\b.*)$")
OUTPUT_OF = re.compile(r"^---- (.+) stdout ----$")
LIST = re.compile(r"^(?:successes|failures):$")
NAME_IN_LIST = re.compile(r"^    \S+(?: - .*\(line \d+\))?$")  # the second form is a doc test's
TOTALS = re.compile(r"^test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored;")
SKIPPED = re.compile(r"\bskipped\b|\bnothing to check\b", re.IGNORECASE)


def judge(log, test_files, may_skip=frozenset(), again={}):
    """Reads the output of `cargo test -- --show-output`.

    `test_files` maps the executables of the files under `tests/` that must run tests to those files.
    `may_skip` names the tests that may skip or be ignored. `again` maps the executables that are built and run
    once more with features to those features: what one leaves out for want of them is not judged here.
    Returns the reasons to fail, what `may_skip` covers, and the number of tests that passed.
    """
    problems, excused = [], []
    counted = dict.fromkeys(test_files, 0)
    passed, ran, ignored = 0, False, []
    unfinished = {}  # what cargo calls a binary: the number of tests it began and has given no result of
    name, binary, test = "a test binary", None, None
    children = []
    for line in log:
        line = line.rstrip("\n")
        if m := BINARY.match(line):
            children.clear()
            name, binary, test, ignored = m[1] or m[3], m[2] and os.path.join(ROOT, m[2]), None, []
        elif m := TOTALS.match(line):
            total = sum(map(int, m.groups()))
            # A test can run libtest again, even with the same count. A killed child may have no totals.
            while children and children[-1][0] != total:
                _, abandoned = children.pop()
                if abandoned:
                    problems.append("ignored without a child result: " + ", ".join(t for t, _ in abandoned))
            verdicts = ignored
            if children:
                _, verdicts = children.pop()
            elif total == unfinished.get(name):
                del unfinished[name]
                ran, test = True, None
                passed += int(m[1])
            excused += [f"{t}: {why}" for t, why in verdicts if t in may_skip]
            if len(verdicts) != int(m[3]):
                problems.append(f"ignored: {m[3]} tests")
            elif names := [t for t, _ in verdicts if t not in may_skip]:
                problems.append(f"ignored: {', '.join(names)}")
        elif m := VERDICT.match(line):
            if m[3] == "ignored":
                (children[-1][1] if children else ignored).append((m[1], m[2]))
        elif m := BEGINS.match(line):
            if name in unfinished:
                children.append((int(m[1]), []))
            elif not test:
                unfinished[name] = int(m[1])
                if binary in counted:
                    counted[binary] += int(m[1])
        elif m := OUTPUT_OF.match(line):
            test = m[1]
        elif LIST.match(line):
            test = None
        elif SKIPPED.search(line) and (test or not NAME_IN_LIST.match(line)):
            if any(f"--features {feature}" in line for feature in again.get(binary, ())):
                continue
            if test in may_skip:
                excused.append(f"{test}: {line.strip()}")
            else:
                problems.append(f"{test or 'a test whose output is not captured'} did not run: {line.strip()}")
    problems += [f"{name} ended without the result of its {n} tests" for name, n in unfinished.items()]
    if not ran:
        problems.append("no test ran")
    problems += [f"{test_files[exe]} runs no test" for exe, n in counted.items() if n == 0 and exe not in again]
    return problems, excused, passed


def opt_in(metadata):
    """The crates of a workspace that have opt-in features: the name of each, and the features."""
    crates = {p["id"]: (p["name"], sorted(set(p["features"]) - NOT_OPT_IN)) for p in metadata["packages"]}
    return {crate: (name, features) for crate, (name, features) in crates.items() if features}


def shards(metadata):
    """Split by target, keeping --workspace so Cargo unifies the same dependency features.

    --test NAME selects every target of that name, even in different packages. Give each name to
    one job. Keep the CLI and server builds together within their jobs and spread the slower model
    tests across three. New targets and packages need no entry here.
    """
    names = {}
    units = [*WORKSPACE, "--lib", "--bins"]
    for package in metadata["packages"]:
        tests = names[package["name"]] = set()
        for target in package["targets"]:
            if not target["test"]:
                continue
            if target["kind"] == ["test"]:
                tests.add(target["name"])
            elif target["kind"] in (["example"], ["bench"]):
                # Cargo also runs examples and benchmarks marked test = true.
                units.extend(["--" + target["kind"][0], target["name"]])

    cli = names["sparkplug-cli"] | names["sparkplug-cuda"] | names["sparkplug-diag"]
    server = (names["sparkplug-server"] | names["sparkplug-dashboard"] | names["sparkplug-tp"]) - cli
    models = sorted(names["sparkplug-models"] - cli - server)
    other = set.union(*names.values()) - cli - server - set(models)
    groups = {"cli": cli, "server": server, "models-a": models[::3], "models-b": models[1::3], "models-c": models[2::3], "other": other}
    parts = {
        "units": [units, [*WORKSPACE, "--doc"]],
        "features": [["-p", name, "--features", ",".join(features)] for name, features in opt_in(metadata).values()],
    }
    for key, group in groups.items():
        args = WORKSPACE.copy()
        for name in sorted(group):
            args.extend(["--test", name])
        parts[key] = [args]
    return parts


def cargo_test(what, *rest):
    return ["cargo", "test", "--locked", *what, *rest]


def build(what):
    """Builds the tests of `what`; returns each executable, with its crate and its file if that is one under `tests/`."""
    out = subprocess.run(cargo_test(what, "--no-run", "--message-format=json-render-diagnostics"), cwd=ROOT, stdout=subprocess.PIPE, text=True)
    if out.returncode:
        sys.exit("cpu suite: FAILED: the tests do not build")
    built = [m for m in map(json.loads, out.stdout.splitlines()) if m["reason"] == "compiler-artifact" and m["executable"]]
    return {m["executable"]: (m["package_id"], Path(m["target"]["src_path"]) if m["target"]["kind"] == ["test"] else None) for m in built}


def run(what, may_skip, once_more={}):
    """Builds and runs the tests of `what` and judges them; `once_more` are the crates of [`opt_in`]."""
    # --doc has no integration test executables and Cargo rejects --doc --no-run.
    built = {} if "--doc" in what else build(what)
    files = {exe: src for exe, (_, src) in built.items() if src}
    device = {exe for exe, src in files.items() if DEVICE_TESTS in src.read_text().splitlines()}
    must_run = {exe: src.relative_to(ROOT) for exe, src in files.items() if exe not in device}
    log = []
    test = subprocess.Popen(cargo_test(what, "--no-fail-fast", "--", "--show-output"), cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    for line in test.stdout:
        sys.stdout.write(line)
        log.append(line)
    status = test.wait()
    again = {exe: once_more[crate][1] for exe, (crate, _) in built.items() if crate in once_more}
    problems, excused, passed = judge(log, must_run, may_skip, again)
    if status:
        problems.insert(0, f"cargo test ended with status {status}")
    return problems, excused, passed, len(device)


def main():
    p = argparse.ArgumentParser(description="The CPU test suite, with skipping turned into failure.")
    p.add_argument("--no-model-files", action="store_true", help="the tests that read released model files may skip")
    p.add_argument("--shard", help="run just this part of the suite, as in ci.yml")
    args = p.parse_args()
    os.environ["CARGO_TERM_COLOR"] = "never"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.shard is not None:
        # Keep file and line numbers for backtraces in the sharded builds.
        os.environ.setdefault("CARGO_PROFILE_TEST_DEBUG", "line-tables-only")
    may_skip = WAIVED | NEED_MODEL_FILES if args.no_model_files else WAIVED

    metadata = subprocess.run(["cargo", "metadata", "--no-deps", "--format-version=1", "--locked"], cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True)
    workspace = json.loads(metadata.stdout)
    once_more = opt_in(workspace)
    parts = shards(workspace)
    if args.shard is None:
        commands = [WORKSPACE, *parts["features"]]
    else:
        if args.shard not in parts:
            p.error(f"choose a shard from {', '.join(parts)}")
        commands = parts[args.shard]
        if args.shard == "units":
            # With explicit target selection Cargo no longer checks that the examples build.
            subprocess.run(["cargo", "build", "--locked", "--workspace", "--examples", "--profile", "test"], cwd=ROOT, check=True)

    problems, excused, counts, device = [], [], [], 0
    for what in commands:
        default = "--workspace" in what
        more, also_excused, passed, files = run(what, may_skip, once_more if default else {})
        if default:
            device += files
            counts.append(f"{passed} doc tests passed" if "--doc" in what else f"{passed} tests passed")
            problems += more
        else:
            counts.append(f"{passed} with {' '.join(what)}")
            problems += [f"{e} ({' '.join(what)})" for e in more]
        excused += [e for e in also_excused if e not in excused]

    print(f"\ncpu suite: {'; '.join(counts)}; {device} files of device tests need the `cuda` feature and were not run")
    for e in excused:
        print(f"  not run, {'waived' if e.split(': ')[0] in WAIVED else 'needs released model files'}: {e}")
    for e in problems:
        print(f"  FAILED: {e}")
    if any(e.split(" did not run: ")[0] in NEED_MODEL_FILES for e in problems):
        print("  (on a machine without the released model files, pass --no-model-files)")
    print("cpu suite: " + ("FAILED" if problems else "ok"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
