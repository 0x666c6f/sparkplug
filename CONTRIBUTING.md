# Contributing to sparkplug

Bug reports, measurements on a DGX Spark and pull requests are welcome. By taking part you agree to follow the
[Code of Conduct](CODE_OF_CONDUCT.md). Please report vulnerabilities privately, as [SECURITY.md](SECURITY.md)
describes, and not in an issue.

## Reporting a bug

Open an [issue](https://github.com/0x666c6f/sparkplug/issues) with:

- the output of `sparkplug --version`, which names the commit and the build features;
- the full command line, and the report of `sparkplug doctor` if the problem is about start-up or memory;
- what you expected, what happened, and the smallest request or command that shows it.

Remove prompts, API keys and other private data first.

## Reading Rust code

Git uses its Rust diff driver for `*.rs`. To see a method in each implementation, or the method around a
match, try these from the root of the checkout.

```bash
git grep -n -h -W -F 'fn beyond_slots(' -- crates/sparkplug-core/src/state.rs
git grep -n -h -p -F 'self.policy == CachePolicy::UseAndStore' -- crates/sparkplug-core/src/state.rs
```

`-W` shows function context and `-p` adds just the enclosing declaration to the matching lines. Git guesses
the boundaries from declarations. The context can include a neighbour or stop early at a nested function.
Use the line numbers to read further in that case. The same declarations appear in `git diff` hunk headers.

## Building

Rust 1.85 or newer is required: `tools/ci/ci.sh msrv` checks that the workspace and its tests compile on that version.
Formatting and lints depend on the toolchain, so use the version that [ci.yml](.github/workflows/ci.yml) pins for those
two.

```bash
cargo build --release -p sparkplug-cli                  # CPU only: no GPU, no CUDA toolkit
cargo build --release -p sparkplug-cli --features cuda  # DGX Spark with the CUDA toolkit
```

The [README](README.md#requirements) lists the CUDA toolkits.

## Testing

For a focused CPU check in a fresh checkout, select a test target before filtering by name.
A name filter alone still builds the other test binaries of the crate.

```bash
cargo test --profile quick -p sparkplug-core --lib engine::fifo::
cargo test --profile quick -p sparkplug-core --test image_sizes
```

`quick` keeps test assertions and overflow checks and skips optimization and debug symbols.
Execution can take longer. Use the usual test profile for timing checks and the full suite.
If the usual profile is already built, omit `--profile quick` to reuse it. Cargo stores the two
profiles separately.

For a short local Python SDK check after a quick-profile Rust test, use the same Cargo target directory
and opt into the quick profile for the test server and fixture tools:

```bash
(cd sdk/python/tests && SPARKPLUG_TEST_QUICK=1 python3 -m unittest -v test_openapi.Requests.test_messages)
```

Leave this variable unset for the usual SDK suite and hosted CI. This is a local iteration option, not a
performance or full-suite validation profile.

Run these before you open a pull request. None of them needs a GPU or the CUDA toolkit.

```bash
cargo fmt --check
cargo clippy --workspace --all-targets
cargo test --workspace
```

CI runs more: warnings are errors there, and a test that skips counts as a failure.
`tools/ci/ci.sh --no-model-files` runs every stage locally; [tools/ci/README.md](tools/ci/README.md) describes them.

For a short result from a long check, run it through [check_log.py](tools/check_log.py).
It prints the path of a private temporary log at startup, then the first diagnostic it recognises,
the last lines and the exit status. It returns the command's status, even if a later stage passed.
For example,

```bash
python3 -IB tools/check_log.py cargo test -p sparkplug-cuda --test nc_loads
python3 -IB tools/check_log.py tools/ci/ci.sh --no-model-files fmt clippy cuda
```

The display adds up libtest summaries and unittest skip counts, including retries. Check the full log
for warnings and the reasons for any skips, then remove it. It keeps both streams even on success.

Some tests read files that were released with a model, and skip themselves where those are missing. For
NemoChonk-Nano, these variables name the files:

| Variable | Value |
|---|---|
| `SPARKPLUG_NEMOCHONK_DIR` | the directory of the checkpoint |
| `SPARKPLUG_TEKKEN_JSON` | its `tekken.json` |
| `SPARKPLUG_W25_BIN` | the 2.25-bit expert file |

A change to a CUDA kernel or to the device code also needs these, on a DGX Spark with nothing else on the GPU:

```bash
cargo test --release -p sparkplug-cuda --features cuda
sparkplug bench model.splug --suite exactness --gate
```

If you have no DGX Spark, say so in the pull request, so that they can be run before the change is merged.

## Branches and pull requests

1. For more than a small fix, open an issue first, so that the approach is settled before the work is done.
2. Fork the repository and branch off `main`: one topic per branch, with a short name such as `fix/sse-usage` or
   `feat/ram-tier`.
3. Keep commits small enough to review. The subject says what changes, the body says why.
4. Add a test that fails without the change, wherever one is possible.
5. Update the documents with the code. A change to the HTTP interface also changes
   [docs/API_AND_CLI.md](docs/API_AND_CLI.md) and [sdk/openapi.json](sdk/openapi.json). A decision that is hard to
   reverse gets an ADR in [docs/ADRs](docs/ADRs). What a user would notice goes under `[Unreleased]` in
   [CHANGELOG.md](CHANGELOG.md).
6. Open the pull request against `main`. Say what you ran, on which hardware, and what you could not run.

I maintain sparkplug by myself and review on a best-effort basis, so an answer can take a while.

## Engine policy: stock models, zero KL

- **Stock models.** sparkplug runs released checkpoints. Weights are not fine-tuned, merged or edited to improve a
  benchmark. Quantization happens only in `sparkplug convert`, under a named `--recipe`. "Stock" is said of the
  checkpoint, never of quantized weights: name those by their recipe, such as `w25-int4-mxfp8`.
- **Zero KL.** With the same artifact and the same settings, an optimization must leave the model's output
  distribution as it was: the KL divergence between the two is zero. Batching, caching and speculation change the
  speed, never the text at temperature 0.
- **Exactness, not tolerance.** At temperature 0, every K has to emit the same tokens as K = 0 (gate G-X1). A new
  kernel is first held against the scalar reference backend ([SPEC.md](docs/SPEC.md) §9.4).
- **Lossy settings are labelled.** Quantization and the pruning of expert routes do change the output, so they
  belong to the artifact and the settings that a comparison keeps equal. A setting more aggressive than the defaults
  stays off by default, is tagged `lossy` in `sparkplug bench`, and needs a quality measurement
  ([EVAL_HARNESS.md](docs/EVAL_HARNESS.md)) before it is proposed as a default.

## Reporting benchmarks

Every number in this repository has a tag that says where it comes from: `[MEASURED]` for a measurement, `[ESTIMATE]`
for a projection whose derivation is given in place, `[GATE]` for a threshold. [SPEC.md](docs/SPEC.md) lists them all.
A `[MEASURED]` figure comes with:

- **Hardware:** the machine, the GPU architecture, and what else was running on it.
- **Commit:** of sparkplug, with the version of the CUDA toolkit.
- **Model:** the checkpoint, and the recipe of the artifact.
- **Methodology:** the exact command; K, temperature, number of streams, prompt and output lengths; whether the
  streams share one prompt or have distinct ones; how many passes there were, and whether the figure is their mean or
  their median; whether it includes the time to first token.

For example:

> Decode at c1, K = 2: 118.02 tok/s, ITL p50 17.96 ms `[MEASURED: DGX Spark (GB10, sm_121a), commit 6562d82, CUDA
> 13.0.88, NemoChonk-Nano-95B-A7B in recipe w25-int4-mxfp8, single stream]`

Compare two builds with the same protocol, on the same machine, in turn. Check that they wrote the same texts before
you compare their times. Streams that share one prompt choose the same experts and run faster than streams with
distinct prompts, so never compare the one with the other. Report regressions and missed gates as plainly as
improvements.

## License

Contributions are licensed under [Apache-2.0](LICENSE), as section 5 of the license sets out; there is no separate
agreement to sign. Code derived from another project keeps its copyright and license notice, and is listed in
[NOTICE](NOTICE). Do not commit model weights, `.splug` artifacts, credentials or private data.
