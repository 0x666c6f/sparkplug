# Patches for the GPU lane

Changes to production files, kept here so that this branch touches none of them. Each has been compiled for sm_121a and, where it
changes what the engine does, tested on the reference backend; `cargo fmt` and `cargo clippy -D warnings` are clean after each step.
**None has run on a GPU.** Why and how much:
[docs/P1_P2_P3_PREP.md](../../../../docs/P1_P2_P3_PREP.md) and [docs/PTXAS_SPILL_AUDIT_SM121A.md](../../../../docs/PTXAS_SPILL_AUDIT_SM121A.md).

| File | What it does | Changes a bit? | Expected | Judge it by |
|---|---|---|---|---|
| `k06-w2-no-spill.patch` | one pragma; W2 of the W25 experts loses the 36 spill accesses in its loop | no | about 4 ms of a 5,961-token prefill, up to 14 | G-P1, G-P2 |
| `p3-one-store.patch` | a prefill stores the wide residual once a block | no | 10.5 ms of G-P1, 14.4 ms of G-P2 `[ROOFLINE]` | G-P1, G-P2 |
| `p2-1-verify-first.patch` | the drafter's attention runs for the commit row only | no, drafts included | about 0.4% of a K = 2 step | G-D1 |
| `p2-2-reuse-selection.patch` | draft passes after the first run no indexer; behind `--mtp-reuse-selection`, off | drafts beyond 2,048 tokens of context | about 0.2% of a K = 2 step, more with K | tokens a step, then G-D1 |
| `p2-3-skip-unread-query.patch` | contexts under 2,048 tokens do not read the indexer's query matrix | no | 0.7 to 0.9% of a step, for those contexts only | a short prompt; not G-D1 |
| `k08-prefill-grid.patch` | MXFP4 experts in prefill: no more blocks than an SM holds | no | recipe `mxfp4` only; the baseline of P1 | `proto_bench experts` |

**`p2-2-reuse-selection.patch` is in the production code now**, brought up to date by hand: page tables, the lanes of the dual
stream and entries of a batch came after it. The file stays here for the record and no longer applies.

## Applying them

They are made against `main` 6562d82 and apply there with plain `git apply`, in the order below. The two for K06 and K08 fit anywhere.

```
P=crates/sparkplug-cuda/prototypes/patches
git apply $P/k06-w2-no-spill.patch
git apply $P/p2-1-verify-first.patch $P/p2-2-reuse-selection.patch $P/p2-3-skip-unread-query.patch     # 1 alone, or 1 and 2, work too
git apply $P/p3-one-store-after-p2.patch                                                             # without P2: p3-one-store.patch
```

- On another commit use `git apply -3`; 816f28d takes all of them that way. **After a 3-way merge count the entries of `constants` in
  `sparkplug-cuda/build.rs`**: P2 and P3 each add two, and git merges both changes of the array's length to 59 where it has to be 61.
  The build stops on it, so it cannot go unnoticed.
- `feat/w6-1-integration` (9b342fb), which waits to go into `main`: with `-3` the kernels, the core and the models merge. Conflicts remain in
  the models' test files, where both sides add tests (that branch has an X-18 and an X-19 of its own), and in one line of
  `sparkplug-cli/src/bench/mod.rs`. Nothing has been built there.
- One patch, one measurement: each is a change of its own, and together they hide which one helped.
- Before and after: `tools/ptxas_spill_audit.py --fail-on-spill` on a kernel that was clean, and the device tests of the family.
