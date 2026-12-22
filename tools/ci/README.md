# CI

```bash
tools/ci/ci.sh                    # every stage; exit status 1 if one failed
tools/ci/ci.sh fmt clippy         # some of them
```

No stage uses the GPU or needs the CUDA toolkit.

| Stage | What has to pass |
|---|---|
| `fmt` | `cargo fmt --all -- --check` |
| `clippy` | clippy over the workspace and its tests, with warnings as errors |
| `cuda` | clippy over `sparkplug-cuda` and `sparkplug-cli` with the `cuda` feature: the FFI layer and the device tests type-check. `SPARKPLUG_CUDA_CHECK_ONLY=1` keeps `build.rs` from calling nvcc, so the kernels are not compiled |
| `test` | the CPU suite, run by [cpu_suite.py](cpu_suite.py), where a skipped test is a failure |

## Skipping is a failure

libtest counts a test that finds its input missing and returns as passed. `cpu_suite.py` reads the output
of the passing tests, and fails when one says that it was skipped, when a test is ignored, and when a file
under `tests/` runs no test at all. The files for the `cuda` feature are exempt from the last rule: they
need the device.

- **A test that cannot run prints a line with the word `skipped`, and why, before it returns.** One that
  returns without a word counts as passed here too.
- Seven tests read the model's files. A machine that does not have them passes `--no-model-files`: those
  seven may then skip, and are listed. No other test may. The list is `NEED_MODEL_FILES` in
  `cpu_suite.py`.
- The judge has its own tests, [test_cpu_suite.py](test_cpu_suite.py). The `test` stage runs them first.

## Where it runs

- `.github/workflows/ci.yml` runs each stage as a job on a hosted aarch64 runner, with `--no-model-files`.
- On a Spark, where the model's files are, run it without that option. While somebody measures on the same
  machine, keep it small: `CARGO_BUILD_JOBS=2 nice tools/ci/ci.sh`.

What CI does not cover: the kernels (`cargo build --release -p sparkplug-cli --features cuda` compiles
them with nvcc) and the device tests (`cargo test --release -p sparkplug-cuda --features cuda`, on a free
GPU).
