# W3 integration notes

Branch `feat/w3-full-integration`, started from `feat/v2-cpu-integration` at `035ab23`. Written on
Spark A on 2026-12-21. Six branches were merged one at a time with `git merge --no-ff`. Each merge was
checked on the CPU before the next one began. Conflict resolutions and semantic fixes went into the merge
commit itself; each merge commit's message has the full account. Every test count below was measured
with `cargo test --workspace` (default features, `CARGO_BUILD_JOBS=4`, `CUDA_VISIBLE_DEVICES` empty).
Nothing was benchmarked and no timing was re-measured. The figures in the merged documents are their
own branches'.

This is the state of 2026-12-21. The branch has since met main's step loop, which decodes several slots in one
program ([M2_STEPGRAPH_NOTES.md](M2_STEPGRAPH_NOTES.md)). `mtp_k_for_batch`, `host_k_for_batch` and
`BatchPlan::new` below are `drafts_for_batch`, `k_for_batch` and `plan_steps` there.

## 1. Merged state

| # | Merge commit | Brought in | Tests passed / failed |
|---|---|---|---|
| | `035ab23` | the base, `feat/v2-cpu-integration` | 1017 / 0 |
| 1 | `4dccf6b` | `main` at `cdc87c3`: M2 on the device, K13's Q2 screen on the device, [M2_NOTES.md](M2_NOTES.md) | 1019 / 0 |
| 2 | `e058d54` | `feat/v2-dense-profile-impl` `08694bd`: ADR-011's dense profile, `DenseArch`, K15/K16 on the reference backend, `--profile` | 1054 / 0 |
| 3 | `17d6792` | `feat/v2-lookup-engine-seam` `47ef1dc`: host drafts in the engine (`HostDrafter`, `WindowLimits`), `LookupDrafter`, [V2_LOOKUP_ACCEPTANCE.md](V2_LOOKUP_ACCEPTANCE.md) | 1079 / 0 |
| 4 | `154d73c` | `feat/m3-prod-bench-parity` `3f4b90f`: `tools/prod_bench`, the systemd unit, [OPS_DEPLOY.md](OPS_DEPLOY.md) | 1125 / 0 |
| 5 | `df5791c` | `feat/v2-rdma-transport-prep` `db30297`: `TcpTransport`, verbs discovery behind `rdma`, `sparkplug-tp-bench`, [V2_RDMA_TRANSPORT.md](V2_RDMA_TRANSPORT.md) | 1169 / 0 |
| 6 | `1b40a42` | `feat/v2-eagle3-dualstream-mxfp4s2` `b86a4e3`: [ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md), `sparkplug-eagle3`, `sparkplug-mxfp4s2`, `sparkplug-dualstream` | 1215 / 0 |

**Total: 1215 tests pass, 0 fail, 0 are ignored**, across 92 test binaries and doc-test runs of 16
packages:

| Package | Tests |
|---|---:|
| sparkplug-core | 144 |
| sparkplug-tp | 136 |
| sparkplug-server | 131 |
| sparkplug-prune | 127 |
| sparkplug-models | 105 |
| sparkplug-cli | 94 |
| sparkplug-spec | 91 |
| sparkplug-ssd-cache | 73 |
| sparkplug-format | 72 |
| sparkplug-cuda (host side) | 71 |
| prod-bench | 46 |
| sparkplug-exl3 | 45 (2026-12-23: 127) |
| sparkplug-shortlist | 36 |
| sparkplug-eagle3 | 19 |
| sparkplug-dualstream | 13 |
| sparkplug-mxfp4s2 | 12 |

`cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings` are clean on
the same tree. All three commands were run again after this file was written and gave the same results.

**Nothing was dropped.** Every `#[test]` function on the seven source tips still exists at HEAD under
the same name, with three exceptions. They are M0 tests in `sparkplug-server/tests/http.rs` that
`c698217` (M3's HTTP contract) had already replaced in the base's history. The RDMA branch forked
before that commit and never changed the server, so git kept the base's file. Every flag, environment
variable and field in `sparkplug-cli/src/cli.rs` on the seven tips is also in HEAD's `cli.rs` (now `src/cli/`).

## 2. Overlaps resolved

- **sparkplug-spec, the overlap flagged beforehand (merge 3).** `44b8db9` on this branch and `d01f89f` on the
  seam each ported the crate to K14's M2 draw. Git merged both copies without a conflict, so `verify.rs`
  would have imported `rng::weight` and also defined its own `weight`. Now there is one `exp64` and one
  `weight`, both in `rng.rs`. `verify.rs` keeps `44b8db9`'s `distribution()`, the code
  [V2_SPEC_TREE.md](V2_SPEC_TREE.md) §9 was measured on. `tests/seam.rs` keeps both sides' tests, and
  `tests/exactness.rs` keeps one copy of the oracle `kept`. V2_SPEC_TREE.md now has the measured count:
  62 unit tests and 29 integration tests.
- **The engine (merge 3).** `EngineConfig` and `ModelInfo` carry both `runtime_profile` (ADR-011) and the
  seam's `host_drafts` / `max_host_k`. `engine_thread` and `Runner::start` take both the resolved profile
  and the drafter factory. `step.rs` uses the dense branch's `k_for_batch` with the seam's
  `host_k_for_batch`.
- **Dense × host windows (merge 3, semantic).** Neither branch knew about the other:
  - `Runner::start` refused a state ring shorter than `max_window_k + 2` entries. `DenseArch` keeps one
    entry of 0 bytes, so every dense engine would have failed to open. The check now applies only when
    there is recurrent state (`StateGeometry::recurrent_bytes > 0`).
  - `DenseArch` sets `max_window_k: 0`.
  - Host windows on a dense artifact are listed as open in V2_SPEC_TREE.md §7.1.
- **The CLI (merge 2).** `model.rs` keeps the dense branch's wider architecture check and drops the
  pre-M2 "this build runs K = 0" log that main had removed. A dense artifact still decodes at K = 0
  through `DenseArch`'s `max_k`.
- **Test rig (merges 2, 3).** `sparkplug-models/tests/common` sets `precapture`, `runtime_profile` and
  `host_drafts`. It builds windows through `arch_with_window` and everything else through
  `model_from_store`.
- **Registries (merges 2, 6).** In `TensorRole`, the dense roles (0x0042, 0x0080–0x0082) and the EAGLE-3
  roles (0x0075, 0x0076) are kept in id order, and `TensorRole::ALL` has 43 entries (2026-12-23: 72). Format 22,
  `MXFP4_S2`, is new. [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §4.1 and §6 now list the three EAGLE-3
  additions, which the branch had left out of its tables. Arch ids, recipe ids, role and format values,
  and the names K15/K16 do not collide anywhere.
- **`Cargo.toml` / `Cargo.lock` (merges 3, 4, 6).** The workspace members are the union, with
  `tools/prod_bench` last. `Cargo.lock` is the union, in cargo's own order, and
  `cargo metadata --locked` accepts it.
- **Docs.**
  - [M2_CPU_NOTES.md](M2_CPU_NOTES.md) links M2_NOTES.md again. Its claim that K13 returns
    `SPK_E_UNSUPPORTED` stopped being true with `0c38706`.
  - V2_SPEC_TREE.md has the module table and §5/§7 updated for `rng::exp64`.
  - The README lists ADR-013.

## 3. Not verified here

- **The `cuda` feature was not built and no test of it ran.** This includes the device tests of
  `sparkplug-cuda` (such as `tests/head_screen.rs`) and the CUDA backend in `sparkplug-cli`. I checked
  the feature-gated code against the merged interfaces by reading it:
  - `crates/sparkplug-cuda` is byte for byte main's `cdc87c3`.
  - The `Backend` trait it implements gained only `has_dense_kernels` and `launch_dense`, and both have
    default bodies. `KernelCall`, `DeviceCaps` and `Engine::open` are unchanged since `cdc87c3`.
  - The only structs it builds without `..Default::default()` are `DeviceCaps` and `EngineParts`, and
    neither has new fields.
  - `BatchPlan::new`, the one public signature that changed, is not called from the gated code.
  - `mtp_k_for_batch` is still exported for `step_graph/key.rs`.

  A `--features cuda` build on the GB10 was still owed (§4).
- **The `rdma` feature is off.** `sparkplug-tp/tests/verbs_layout.rs` builds 0 tests.
- **Three tests return early here and check nothing**, though cargo counts them as passed:
  - `sparkplug-dualstream`'s `ptxas_accepts_every_generated_form` and
    `nvcc_compiles_the_blueprint_header`, because `SPARKPLUG_CUDA_BIN` is unset and no CUDA tool was
    run;
  - `sparkplug-eagle3`'s `the_real_headers_match_when_given`, because `SPARKPLUG_EAGLE3_HF_HEADERS` is
    unset.

  The tests that look for local reference files found them and ran.
- **ADR-013's crates are CPU halves.** The engine does not use them yet, and `sparkplug convert` does not
  write roles 0x0075 and 0x0076 or format 22. Since then `convert --base … --eagle3 …` writes the two roles (61e0982)
  and the engine drafts with such a drafter (6a232c7). No command writes format 22 so far.

## 4. Merge 7: `main` at `537703c`

Made on `feat/w4-serve-p0-p1-fixes`, which starts from this branch's `b4a27b1`; the rest of that branch is
in [W4_SERVE_NOTES.md](W4_SERVE_NOTES.md). It brings `main`'s ten commits since `cdc87c3`: the draft head's
Q2 screen, the L2 load hints, K05 over decode windows, dual stream in the step and in the drafter, K08 as
lines, prod-bench and the systemd unit (already here through merge 4), and M2 measured at `2762403`.

- **Three textual conflicts, six hunks.** Both sides had added lines at the same place, so both are
  kept: the workspace members in `Cargo.toml`, `EngineConfig` in `engine/mod.rs` (`runtime_profile`,
  `host_drafts`, `dual_stream`), and `RigOptions` in `sparkplug-models/tests/common`.
- **One break git did not see.** `main` added `HeadConfig::draft_screen`, and `tests/dense.rs` built
  that struct field by field, so the binaries compiled and the tests did not. The literal now ends in
  `..Default::default()`.
- **Tests: 1219 passed, 0 failed, 0 ignored**, across 93 test binaries and doc-test runs: the 1215 above
  and four CPU tests from `main` (the Q2 copy, one in `sparkplug-core` and one in `sparkplug-cuda`; X-17
  and X-18). `cargo fmt` and clippy are clean.
- **The `cuda` feature type-checks.** §3 checked it by reading; now
  `SPARKPLUG_CUDA_CHECK_ONLY=1 cargo clippy -p sparkplug-cuda -p sparkplug-cli --features
  sparkplug-cuda/cuda,sparkplug-cli/cuda --all-targets -- -D warnings` is clean on the merged tree.
  That runs no `nvcc`, links nothing and touches no GPU: the CUDA build and its suite were still owed.
  Device tests of a later tree with these merges have run on a GB10. Two failed, because an error had lost its
  reason; 4ce34a3 gives it back, and has not run on a device itself.
  `crates/sparkplug-cuda` is byte for byte `main`'s `537703c`.
