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
| `test` | the CPU suite, run by [cpu_suite.py](cpu_suite.py), where a skipped test is a failure |
| `kernels` | the tests of the [Kernel Lab](../../docs/KERNEL_LAB.md), and the registers and spills of the CUDA kernels against its budget. This one compiles the kernels with nvcc; without nvcc it says what it leaves out |
| `soak` | [deploy/soak/soak.py](../../deploy/soak/soak.py) for five minutes on the reference backend and a tiny model: gate G-S1 but for its last clause, the speed, which means something on a device only. `test` has the same for half a minute |
| `sdk` | the Python client and `sdk/openapi.json` against the real `sparkplug serve`, on tiny models |
| `tools` | the tests of [ci.sh](test_ci.py), of the [scripts in `tools/`](test_analysis.py), of [step_sim](../step_sim) and of the [ledger](../prod_bench/ledger.py), whose rows are checked too. All of it is Python alone: the scripts get toy checkpoints and a toy compiler |
| `hygiene` | [hygiene.py](hygiene.py) over every tracked file, after [its tests](test_hygiene.py): the documents of an open-source project are there, the files derived from spark.cu carry its MIT notice and are listed in [NOTICE](../../NOTICE), and no file names somebody's home directory or an address in a Tailscale network. It takes a second and needs neither Rust nor the toolkit |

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
  runs none and exits with 0, so `ci.sh` fails a file that does not print `Ran N tests`.
- **A crate with opt-in features is tested twice**: with the workspace, then by itself with all its features
  but `cuda`. A file or a test that needs one of them may be left out of the first run, and is judged in the
  second. `rdma` of `sparkplug-tp` needs a C compiler and the header `<infiniband/verbs.h>`
  (`apt install libibverbs-dev`), and no adapter.
- Some tests read files that were released with a model: `NEED_MODEL_FILES` in `cpu_suite.py`. For NemoChonk-Nano
  `SPARKPLUG_NEMOCHONK_DIR` names the checkpoint's directory, `SPARKPLUG_TEKKEN_JSON` its `tekken.json` and
  `SPARKPLUG_W25_BIN` the 2.25-bit expert file; the others look in the Hugging Face cache. A machine without them
  passes `--no-model-files`; those tests may then skip, and are listed.
- Fourteen tests need what no CI machine is given: `WAIVED` in `cpu_suite.py`. They are listed in every run, and
  run by hand ([below](#waived-tests)).
- No other test may skip. A test that is waived or needs a file is named, never a whole file or crate.
- The judge has its own tests, [test_cpu_suite.py](test_cpu_suite.py). The `test` stage runs them first.
- The `kernels` stage passes where its tests skip: some need nvcc, and some a recording of a step
  ([KERNEL_LAB.md](../../docs/KERNEL_LAB.md)).

### Waived tests

All but the two of `sampling.rs`, the four of Qwen4 and the one of `mxfp4_s2.rs` came with the EAGLE-3 and dual-stream crates; a tree without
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

## Where it runs

- `.github/workflows/ci.yml` runs each stage as a job on a hosted aarch64 runner, with `--no-model-files`: for
  every pull request, and for every push to `main`.
- On a Spark, where the model's files are, set the three variables above and run it without that option.
  While somebody measures on the same machine, keep it small: `CARGO_BUILD_JOBS=2 nice tools/ci/ci.sh`.

What CI does not cover: the kernels as they are linked into the program (`cargo build --release -p
sparkplug-cli --features cuda` does that) and the device tests (`cargo test --release -p sparkplug-cuda
--features cuda`, on a free GPU).
