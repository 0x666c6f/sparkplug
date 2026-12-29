# CI

```bash
tools/ci/ci.sh                    # every stage; exit status 1 if one failed
tools/ci/ci.sh fmt clippy         # some of them
```

No stage uses the GPU. `kernels` uses the CUDA toolkit where there is one; no other stage needs it.

| Stage | What has to pass |
|---|---|
| `fmt` | `cargo fmt --all -- --check` |
| `clippy` | clippy over the workspace and its tests, with warnings as errors |
| `cuda` | the same clippy with every feature on: the FFI layer and the device tests type-check, and so does the code behind `rdma` and other opt-in features. `SPARKPLUG_CUDA_CHECK_ONLY=1` keeps `build.rs` from calling nvcc, so the kernels are not compiled |
| `msrv` | `cargo check` of the workspace and its tests on [the oldest Rust that is promised](#the-oldest-rust), with the default features and with all of them |
| `test` | the CPU suite, run by [cpu_suite.py](cpu_suite.py), where a skipped test is a failure |
| `kernels` | the tests of the [Kernel Lab](../../docs/KERNEL_LAB.md), and the registers and spills of the CUDA kernels against its budget. This one compiles the kernels with nvcc, which it looks for where `build.rs` does: `NVCC`, then `CUDA_HOME` or `CUDA_PATH`, then `/usr/local/cuda`. Without nvcc it says what it leaves out. Then [kernels on the CPU](#kernels-on-the-cpu), for which it needs g++ and Rust, and nothing of CUDA |
| `soak` | [deploy/soak/soak.py](../../deploy/soak/soak.py) for five minutes on the reference backend and a tiny model: gate G-S1 but for its last clause, the speed, which means something on a device only. `test` has the same for half a minute |
| `sdk` | the Python client and `sdk/openapi.json` against the real `sparkplug serve`, on tiny models |
| `tools` | [what Python alone can test in seconds](#the-tools-stage): the files in `deploy/` and the fixtures of the tokenizer, the Kernel Lab, the prototypes of P4 and P5, `step_sim`, the SPEED-Bench runner, the offline sprint prototypes, the eval harness, the drafter trainer's suites without NumPy or PyTorch, the scripts in `tools/`, `ci.sh` itself; and every row of the [ledger](../prod_bench/ledger.py) |
| `hygiene` | [hygiene.py](hygiene.py) over every tracked file, after [its tests](test_hygiene.py): the documents of an open-source project are there, the files derived from spark.cu carry its MIT notice and are listed in [NOTICE](../../NOTICE), and no file names somebody's home directory, or a machine in a Tailscale network by its address or name. It takes a second and needs neither Rust nor the toolkit |

A stage goes on after a failure, so that one run shows all there is to mend: every file of Python tests runs, then what
follows them. Only where the tests are those of the judge, in `test` and `hygiene`, there is no verdict without them.

## The oldest Rust

The other stages use the Rust that `ci.yml` pins, so `msrv` alone notices what only a newer compiler takes. clippy knows
`rust-version` too, but it looks at calls of the standard library, not at what the compiler infers.

The version is `rust-version` in [Cargo.toml](../../Cargo.toml), which neither `ci.yml` nor `ci.sh` repeats: the one installs
the toolchain of that name, and the other looks for it, or for a patch release of it, among those of rustup. The default
toolchain stays as it is.

Without that toolchain `tools/ci/ci.sh msrv` prints the command that installs it and is listed as skipped, not as passed.
With `CI` set, as on GitHub, that is a failure. The stage checks twice, since each time there is code that the other
leaves out. From nothing the first check took 212 s and the second another 19 s, with one job on a DGX Spark where other
builds ran `[MEASURED-CPU]`. It runs no tests: one that compiles on the oldest Rust and fails there is not noticed.

## The `tools` stage

It needs Python, git and `patch`, no Rust, no model and no network but the loopback, and takes about a minute: the longest suite, `test_paired.py` of the eval harness, takes most of it.

| Suites | Of |
|---|---|
| [`tests/test_*.py`](../../tests) | [deploy/observability](../../deploy/observability), [deploy/soak](../../deploy/soak) and [deploy/systemd](../../deploy/systemd) against the Rust source, and the [golden files of the tokenizer](../../tests/golden/ttok) |
| [`tools/kernel_lab/test_*.py`](../kernel_lab) | the [Kernel Lab](../../docs/KERNEL_LAB.md), here without nvcc and without recordings, on every machine alike. `test_k06_order.py`, `test_certified_select.py` and `test_scan_order.py`, which take half a minute each, and `test_l2_hints.py`, which needs a compiler for each of its tests, are in `kernels` only; that stage has them all |
| [`tools/p4_p5_proto/test_*.py`](../p4_p5_proto) | the [prototypes](../../docs/P4_P5_SPECS.md) of P4 and P5: what runs them, the translation of their kernels for the CPU, the tables of what they save |
| [`tools/sparkplug-eval/tests/test_*.py`](../sparkplug-eval) | the eval harness: its suites, model settings, harness and paired runs |
| [`tools/agent_eval/test_*.py`](../agent_eval) | offline checks of the coding task runner and graders, with a stand-in for the agent |
| [`tools/eagle3_hass_train/`](../eagle3_hass_train) `test_taps_input.py`, `test_build_prompts.py`, `test_files.py`, `test_generate_onpolicy.py`, `test_resume.py` | the parts of the drafter trainer that need the standard library only: the tap inputs, prompts, files and on-policy generation; and, with stand-ins for NumPy and PyTorch, what the trainer says of a run that cannot go on, and how it counts `E[L]` |
| [`tools/step_sim/test_*.py`](../step_sim), [`tools/prod_bench/test_*.py`](../prod_bench) | the simulator of a step, and the ledger |
| [`tools/speed_bench/test_*.py`](../speed_bench) | the SPEED-Bench runner, against a server and a dataset hub that the tests run on 127.0.0.1; no row of the dataset is in them |
| [`tools/sprint/test_*.py`](../sprint), [`tools/test_gpu_dispatch.py`](../test_gpu_dispatch.py) | offline planner and registry/claim contracts on temporary files, synthetic inputs, fake callbacks and subprocess fixtures; no device work |
| [`test_ci.py`](test_ci.py), [`test_analysis.py`](test_analysis.py) | `ci.sh` on toy trees, and the scripts in `tools/` on toy checkpoints and a toy compiler |
| [`tools/test_*.py`](..) | those scripts too. There may be no suite directly under `tools/`; one that is added there runs without a change to `ci.sh` |

Some tests need more: `g++`, `rustc`, `curl`, `systemd-analyze` or `promtool`. Where it is missing they skip, and the log
lists them. `CARGO_BUILD_JOBS` files run at a time, four if it is not a positive number.

**A new `test_*.py` under `tests/` or `tools/` goes into a stage**, or with its reason into `NOT_IN_TOOLS` of `test_ci.py`:
those tests fail until it does. There now are the nine suites of [eagle3_hass_train](../eagle3_hass_train) that import
NumPy (`test_taps.py`, `test_convert_taps.py`, `test_dataset.py`, `test_trunk.py`) or PyTorch (`test_pipeline.py`,
`test_model.py`, `test_rollout.py`, `test_train.py`, `test_eagle3_hass.py`): CI installs neither. Run them where both are
installed with `python3 -m unittest discover -s tools/eagle3_hass_train`.

## Kernels on the CPU

Two parts of `kernels` do that. `tools/p4_p5_proto/proto.py test --quick` transpiles the expert kernels of the crate and
the prototypes of P4 and P5, compiles several builds of them with g++, and runs them in an emulator, bit for bit against
each other ([P4_P5_SPECS.md](../../docs/P4_P5_SPECS.md)). `CARGO_BUILD_JOBS` processes run at a time. Without `--quick` the
same tests are larger: run that by hand after a change to a kernel that the prototypes translate, and `proto.py mutants`
after a change to the tests. `test_proto.py`, in `tools`, tests the script itself.

The other part is [prototypes/hosttest](../../crates/sparkplug-cuda/prototypes/hosttest), a cargo workspace of its own that
compiles kernel files with g++ as they are, under a second emulator. From nothing it took 64 s with one job on a DGX Spark
where other builds ran, 7 s of it the tests `[MEASURED-CPU]`. It covers:

- **`k_linear_decode`** of the crate's `k03_linear.cu` over an MXFP8 matrix: its sums against the reference backend's, what
  each epilogue makes of them, and the bits of the prototype `k03_small_m`. INT4 matrices, the prefill of the same file and
  the other kernels of K03 and K04 are not covered.
- **The prototype `p1_mxf4`**, MXFP4 experts on the FP4 tensor core: every operand against the reference's decode, whole
  windows within the bound of the device tests, and each row with the bits it has alone. `p1_mxf8` has no test there.
- **The index of a step and of a prefill window** (`k11_dsa.cu`): the selection against its definition over made-up scores with ties, NaN and
  crowded buckets, and calls through the launcher, `k_dsa_scan_step` and `k_dsa_select_step`, against the reference
  backend's selection. For prefill, the launcher selects positions over windows of 3, 33, 40 and 64 rows.
  The test compares the full selection with the reference, with and without forced ties. It checks neither
  the bits of every prefill score nor which scan ran. The append and K12 remain outside this comparison.
- **The emulated FP32 and FP16 instructions**, bit for bit: one rounding of a fused multiply-add on ties, subnormals and
  overflow, also on a machine that has no such instruction.
- **Loads**: `__ldg` of anything but the call's weights stops the process, since another kernel may have written it
  ([common.cuh](../../crates/sparkplug-cuda/kernels/common.cuh), "launch plumbing"). So does PTX that the emulator lacks.

A kernel header that begins to use an intrinsic the emulator lacks fails to build here. The emulator then gets it, in
`emu/arith.h` with a test if it computes something. That workspace has a `Cargo.lock` of its own, which a new dependency of
`sparkplug-core` makes out of date: `cargo update --workspace --manifest-path
crates/sparkplug-cuda/prototypes/hosttest/Cargo.toml` mends it.

### The published emulator

The emulator of `prototypes/hosttest` is also published, as
[cuda-emulator](https://github.com/0x666c6f/cuda-emulator), which knows nothing of Sparkplug.
[prototypes/hosttest_standalone](../../crates/sparkplug-cuda/prototypes/hosttest_standalone) runs the tests of `hosttest`
under that one. No stage does this, and `hosttest` reads no variable that could switch it:

```bash
SPARKPLUG_CUDA_SIM_ROOT=/path/to/cuda-emulator cargo test --locked --no-fail-fast \
  --manifest-path crates/sparkplug-cuda/prototypes/hosttest_standalone/Cargo.toml
```

`adapter` in that folder is what Sparkplug's kernels need between them and the emulator: `common.cuh` with its PTX replaced,
and a runtime. `build.rs` has the commit of the emulator it expects and a hash of its `emu`. It stops on other content, on a
kernel compiled with a header of another emulator, and on a file of `hosttest` that it does not know.

The tests do not include four opt-in parts of `adapter`: `k06_fused_square.h`, `prefetch_l2.h`, `s2_shared.h`, and
`sync_stream.h`, which `SPARKPLUG_EMU_SYNC_STREAM` turns on.

Both workspaces share 53 tests across nine suites, including four K11 tests. The stages of `ci.sh` still use the emulator in this tree.

## Selecting a backend for DSA verification

From a clean Linux checkout with offline Cargo dependencies, an external Cargo target directory and the
reviewed runner, invoke one or more exact test IDs. Save stdout outside the checkout as the hardware queue
and test report. Ignored files and index entries marked assume-unchanged or skip-worktree invalidate
the source check. This example only considers the simulator.

```bash
python3 -IB tools/ci/verify_cuda.py --backend simulator --capabilities /path/to/capabilities.json \
  dsa::the_scores_of_the_scan_are_the_references_sums
```

- `auto` (default) tries an exclusive nonblocking lock on the existing `/tmp/sp-gpu.lock` for each DSA
  test. Only a busy lock selects the simulator. A missing lock, launch error or failed CUDA test fails the
  check. Run this mode only on a host authorized for GPU work.
- `gpu` requires the same lease and queues busy cases. CUDA runs the exact release test under that lease.
- `simulator` never opens the lock or probes CUDA. Only the K11 scan fixture has a hosttest adapter here.
  The host and device tests share their input generator and scalar assertions. The runner compares all
  907,200 raw score bytes by SHA-256, including signed zeros and untouched sentinel bits. A normal hosttest
  pass alone establishes no device coverage.

SIM-DIFF-CI schema 1 supplies `source_sha` (HEAD), `simulator_version` (hosttest Git tree) and `tests`.
Each row has `test_id`, `coverage`, `bytes`, `ledger_sha256`, `device_sha256` and `reference_sha256`.
The ledger hash covers the sibling `proofs/<suite>/<name>.json` with matching row and source fields, backend
`simulator` and status `PASS` for an exact mapping. Independently review the complete input roster, adapter,
reference, and actual device capture before adding a proof digest to `REVIEWED` in a separately pinned
runner. Run that runner by absolute path from the tested revision. There are currently **no** approved
digests. A capabilities file cannot authorize itself. `SPARKPLUG_CUDA_SIM_ROOT` in the environment changes
nothing here. In simulator mode, `linear::` IDs can also be audited against their own capabilities
file. They stay queued because there is no corresponding exact adapter.

`--published-emulator CHECKOUT` runs the simulator cases through `prototypes/hosttest_standalone`, under
[the published emulator](#the-published-emulator) at that absolute path. It is off by default, no stage of
`ci.sh` passes it, and it changes only what `auto` runs when the lock is busy and what `simulator` runs. `gpu`
and the private rehearsal refuse it. `simulator_version` then is
`published:<hosttest_standalone Git tree>:<hosttest Git tree>`. The first tree has the pin of the emulator, so
a proof for the emulator in this tree does not count for the published one, nor the reverse. With no approved
digest every case stays queued. A checkout with other content fails the case.

`cuda_route_binding.json` stages two cases for independent review. The K11 step case
binds the ordered IDs from 90 calls and 522 rows at stride 26,000. The W2 case binds
record bytes and stats for the eight storage cases. The binding uses the saved CPU
execution package and device capture from the reviewed private hosttest overlay.
`review_candidate` checks the qualified base, per-ID evidence, CPU package and raw
streams. When given saved CPU traces, it compares their pinned bytes as well.
Normal simulator selection keeps both candidates deferred. For a separately released
private rehearsal, the operator runs
`python3 -ISB tools/ci/verify_cuda.py --backend simulator --private-rehearsal TREE DIRECTORY LOCK_FD TEST_ID`.
Use the reviewed staged tree at the qualified base commit, and pass an inherited
descriptor for `DIRECTORY/private.lock` already held by the operator. Each case
requires a fresh owner-only directory outside the checkout with `packet/proof.json`,
`packet/01R.json`, `packet/raw`, the pinned CPU manifest at `cpu/manifest.json`, and
the other CPU package files at `cpu/<role>`. The pinned `cpu/elf` must be executable
and read-only. The runner creates `run/streams`, verifies the exact libtest
result and all expected trace bytes, and never starts CUDA or Cargo in this mode.
The operator supplies the independently reviewed tree and checks the separate release
and fresh job guards before invocation. Private success is reported as
`private_verified` and adds zero to production coverage.

The JSON report lists the backend, reason, hashes and pending queue. `covered` counts only simulator
traces matched against reviewed bytes. `total` counts all requested tests. A successful device test
increments `gpu_passed` and leaves `bitwise_parity` false, even when it records a trace. Exit 75 means
`DEFERRED_GPU`, exit 1 means failure (including mixed failure and deferral), and only exit 0 passes.
Unsupported IDs, partial coverage and stale or missing device proof stay queued. Timing, memory usage,
device ordering, and release gates still require hardware. CI uses private lock fixtures in `tools` and
the real CPU oracle in `kernels`. Neither stage requests a GPU.

## Skipping is a failure

libtest counts a test that finds its input missing and returns as passed. `cpu_suite.py` reads the output
of the passing tests, and fails when one says that it was skipped, when a test is ignored, when a file
under `tests/` runs no test at all, and when a test binary ends without the result of its tests. The files
for the `cuda` feature are exempt from the third rule: they need the device.

- **A test that cannot run prints a line with the word `skipped`, and why, before it returns.** One that
  returns without a word counts as passed here too.
- **No test ends the process.** `std::process::exit(0)` takes the rest of the binary's tests with it, and cargo is
  content. clap's `parse_from` does that on `--help` and `--version`; `try_parse_from` returns.
- **A Python test file has a test in it and ends in `unittest.main()`.** Without that call Python defines the tests,
  runs none and exits with 0, so `ci.sh` fails a file that does not print `Ran N tests` and `OK`. The `sdk` stage runs
  its directory as one, and only the total is checked.
- **A crate with opt-in features is tested twice**: with the workspace, then by itself with all its features
  but `cuda`. A file or a test that needs one of them may be left out of the first run, and is judged in the
  second. `rdma` of `sparkplug-tp` needs a C compiler and the header `<infiniband/verbs.h>`
  (`apt install libibverbs-dev`), and no adapter.
- Some tests read files that were released with a model: `NEED_MODEL_FILES` in `cpu_suite.py`. For NemoChonk-Nano
  `SPARKPLUG_NEMOCHONK_DIR` names the checkpoint's directory, `SPARKPLUG_TEKKEN_JSON` its `tekken.json` and
  `SPARKPLUG_W25_BIN` the 2.25-bit expert file; the others look in the Hugging Face cache. A machine without them
  passes `--no-model-files`; those tests may then skip, and are listed.
- The tests that need what no CI machine is given are in `WAIVED` in `cpu_suite.py`. A run lists those it meets, and
  they are run by hand ([below](#waived-tests)).
- No other test may skip. A test that is waived or needs a file is named, never a whole file or crate.
- The judge has its own tests, [test_cpu_suite.py](test_cpu_suite.py). The `test` stage runs them first.
- The Python tests may skip, and `ci.sh` lists what they do. In `kernels` some need nvcc, and some a recording of a step
  ([KERNEL_LAB.md](../../docs/KERNEL_LAB.md)).

### Waived tests

All but the two of `sampling.rs`, the four of Qwen4, the one of `mxfp4_s2.rs`, the five of `vmm_device.rs` and the one of `paged.rs` came with the EAGLE-3 and dual-stream crates; a tree without
those has none of them.

| Tests | Need | Run by hand |
|---|---|---|
| Four in `sparkplug-eagle3/tests/real_checkpoint.rs` | the published 220 MB drafter; one also `SPARKPLUG_NEMOCHONK_DIR`, the checkpoint | `cargo test --release -p sparkplug-eagle3 --test real_checkpoint -- --ignored` |
| One in `sparkplug-cli/tests/eagle3_graft.rs` | the same drafter | `cargo test --release -p sparkplug-cli --test eagle3_graft -- --ignored` |
| `the_real_headers_match_when_given` | a directory with the JSON header of each published drafter file, as `<name>.header.json` | `SPARKPLUG_EAGLE3_HF_HEADERS=<dir> cargo test -p sparkplug-eagle3 the_real_headers` |
| `h9_whole_vocabularies_…` in `sparkplug-models/tests/sampling.rs` | a release build: it sorts 2,000 whole vocabularies | `cargo test --release -p sparkplug-models --test sampling h9 -- --ignored` |
| `h10_host_sampler_timings`, there as well: a timing aid | a release build and a quiet core | `taskset -c 7 cargo test --release -p sparkplug-models --test sampling h10 -- --ignored --nocapture` |
| `the_released_codes` in `sparkplug-format/tests/nvfp4.rs`: which half of a byte is the even column of an NVFP4 matrix (gate G-QW8 of [ADR-016](../../docs/ADRs/ADR-016-qwen4-release.md)) | a shard of each quantized release of Qwen4 with a block in common | `QWEN4_NVFP4=<dir> QWEN4_FP8=<dir> cargo test --release -p sparkplug-format --test nvfp4 the_released_codes -- --ignored --nocapture` |
| `time_the_pages_of_the_table` in `sparkplug-format/tests/qwen4.rs`: gate G-QW5 of [ADR-014](../../docs/ADRs/ADR-014-muse-qwen4.md), a timing aid | a release build, a quiet machine, up to 20 GB of its disk | `cargo test --release -p sparkplug-format --test qwen4 time_the_pages -- --ignored --nocapture` |
| `cpu_time_of_the_exponents_of_a_record` in `sparkplug-core/src/layouts/mxfp4_s2.rs`: a timing aid | a release build and a quiet core | `cargo test --release -p sparkplug-core --lib cpu_time_of_the_exponents -- --ignored --nocapture` |
| `speculation_changes_no_token_…_widths`, two in `sparkplug-models/tests/qwen4_program.rs` | a release build, in which they are not ignored | `cargo test --release -p sparkplug-models --test qwen4_program widths` |
| `ptxas_accepts_every_generated_form`, `nvcc_compiles_the_blueprint_header` | the CUDA toolkit, no device | `SPARKPLUG_CUDA_BIN=/usr/local/cuda/bin cargo test -p sparkplug-dualstream l2hint` |
| Five in `sparkplug-cuda/tests/vmm_device.rs`: memory on demand for KV rows (`--on-demand-kv`) on the device. A range is reserved without memory and holds what is written once it has some; a CUDA graph captured before the memory came runs when it is there and when it is there again; memory that was given back comes back zeroed; a commit without memory is refused whole; without the option nothing changes | a build with `--features cuda`, and the device to itself: 60 GiB of the machine's memory available, and nobody timing on it | `cargo test --release -p sparkplug-cuda --features cuda --test vmm_device -- --ignored --test-threads=1` |
| `time_k11_and_k12_through_a_table` in `sparkplug-cuda/tests/paged.rs`: K11's append and scan and K12 without a page table, with one in order and with a shuffled one, by turns ([ADR-017](../../docs/ADRs/ADR-017-shared-paged-kv-pool.md), stage 1), a timing aid | a build with `--features cuda`, the device, and nobody else timing on it; `SPARKPLUG_PAGED_LENGTHS` and `SPARKPLUG_PAGED_TURNS` choose the lengths and the turns | `cargo test --release -p sparkplug-cuda --features cuda --test paged time_k11 -- --ignored --nocapture` |

## Where it runs

- `.github/workflows/ci.yml` runs the stages on hosted aarch64 runners with `--no-model-files` for every
  pull request and every push to `main`. A new push to a pull request ends its previous run.
- The `test` check requires all the CPU jobs to pass. `units` builds the examples and runs the unit and doc
  tests. `features` repeats each opt-in crate on its own. The rest split the integration tests by target
  name from `cargo metadata`. Each uses `--workspace` so dependency features stay the same. A name shared
  by several crates runs in all of them on the same runner. The group names describe the main work in each.
- Shards default to `CARGO_PROFILE_TEST_DEBUG=line-tables-only` for faster builds with source locations
  in backtraces. Set it to `full` for variable and type information. The unsharded suite keeps Cargo’s defaults.
- To repeat one job, run e.g. `tools/ci/ci.sh --no-model-files test --shard=server`. Without `--shard`,
  `test` still runs the whole workspace together and then the opt-in crates.
- On a Spark, where the model's files are, set the three variables above and run it without that option.
  While somebody measures on the same machine, keep it small: `CARGO_BUILD_JOBS=2 nice tools/ci/ci.sh`.

What CI does not cover: the kernels as they are linked into the program (`cargo build --release -p
sparkplug-cli --features cuda` does that) and the device tests (`cargo test --release -p sparkplug-cuda
--features cuda`, on a free GPU).

## Check a local CUDA inventory before publication

Run the checker from a reviewed checkout against the **full commit ID** prepared for a new branch or a follow-up.
Use only trusted, same-repository candidates. This CPU check needs Python, Git and local objects. It never pushes.

```bash
python3 -IB tools/ci/inventory_preflight.py "$repo" "$commit"
```

Continue only on exit zero and a JSON `PASS` for that exact ID. Use the same ID for publication. Check again if
the base, patch or commit changes. A full Git tree ID from `git write-tree` works for rehearsal before committing.
The caller's working files and index are left alone. All hosted checks still apply.

The checker builds a private index and checkout, verifies the files before and after the inventory tests, and
requires every named test to pass. For a stale inventory, review changed paths and update the inventory and
its digest together. The checker pins the reviewed test source except for that digest. When the test code
itself changes, review it first, then update the normalized source hash and expected test count in the checker.
