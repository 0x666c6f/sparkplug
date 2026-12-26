# Working on Sparkplug

## Agent work

Follow **Contract → Reconcile → Bounded Loop → Independent Verify → Evidence** in
[the agent harness](harness/README.md). Freeze acceptance before work. Reconcile
the clean branch and exact SHA before a check or explicit checkpoint. Stop on
exhaustion, changed verification inputs or unresolved execution. A fixture result
never approves a real task.

Read [CONTRIBUTING.md](CONTRIBUTING.md) for the build, exactness policy and device gates. Keep changes
focused. At fixed settings an optimization must preserve the output distribution and greedy tokens.

## Checks

- From the root, run `tools/ci/ci.sh --no-model-files fmt clippy cuda hygiene tools`.
  Add `test` for the CPU suite and `kernels` for host emulation and, with nvcc, the kernel budget.
  `cuda` lints Rust with all features without compiling kernels. See [CI stages and manual tests](tools/ci/README.md).
- If a background shell ignores signals, prefix CI with `env --default-signal=HUP,INT,QUIT,TERM`.
  Check the intended tests actually ran. Report skipped checks and any unavailable hardware.
- The `sparkplug` binary belongs to `sparkplug-cli`. Link the GPU backend with `--features cuda`.
  Run device tests on an idle GB10.

## Related edits

- Put each new `test_*.py` in a CI stage. For an ignored Rust test, keep its full name in `WAIVED`
  in `tools/ci/cpu_suite.py` and its reason and manual command in the table in `tools/ci/README.md`.
- Record new kernels in `tools/kernel_lab/budget.json`. Review measurements before raising limits.
  Audit non-coherent loads with `cargo test -p sparkplug-cuda --test nc_loads` and update its
  list for immutable weights only.
- Add `SpkRt` fields below `struct SpkVmm* vmm;`. Even comment edits can break the reverse patches
  in `tools/p4_p5_proto/patches/`. Check with `python3 -IB tools/p4_p5_proto/test_proto.py`.
- Append user-visible changes to the end of the relevant Unreleased list in `CHANGELOG.md`.
  HTTP changes also need `docs/API_AND_CLI.md` and `sdk/openapi.json`.

## Figures

Name the recipe, workload and commit. Check the current README before quoting a default. Tag device
measurements `[MEASURED]`, CPU results `[MEASURED-CPU]` and derived projections `[ESTIMATE]` with the
calculation. Reserve `docs/PERF_LEDGER.md` rows for commits on `main`.
