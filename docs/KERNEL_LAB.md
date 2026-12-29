# sparkplug — the Kernel Lab

Status: as built. Date: 2026-12-23. The kernels, their budget and the plan of a step are those of `main` at `359a852`;
the times were measured on earlier builds, most of them on `6562d82`, and name them.
Vocabulary: [GLOSSARY.md](GLOSSARY.md). Kernels: [CUDA_KERNELS.md](CUDA_KERNELS.md). Dual stream, that is a
step's main lane and side lane: [M2_NOTES.md](M2_NOTES.md) §9. Drafts per stream:
[ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md).

Seven tools in `tools/kernel_lab` answer questions about the CUDA kernels without a GPU, so that kernel work
can be planned, and partly checked, while the device is busy. They need Python 3 and its standard library.

| Question | Tool | Also needs |
|---|---|---|
| What did the compiler make of each kernel, and has one grown? | `report.py` | nvcc |
| How many rows fit? Which grid, threads and shared memory does a launcher ask for? | `limits.py` | |
| Which kernels does a step launch, and how many bytes do they load? | `plan.py` | an nsys export for `--check` |
| Where did a step's time go, by lane and by kernel? | `anatomy.py` | an nsys export |
| In which order may a kernel add up an expert's output? | `k06_order.py` | g++ for its test |
| Can K11 select from a few thousand kept scores and still be exact? | `certified_select.py` | g++ for three of its tests |
| In which order may K11 score the keys, and how short can it write a position or a threshold? | `scan_order.py` | g++ for seven of its tests |

Nothing here ran on the GPU. `[MEASURED]` marks what the tools measured offline: the compiler's numbers, the
launchers run on the CPU, times in nsys exports that existed already, and the CPU models of K06 and K11. Device
measurements made by others name their source. `[ESTIMATE]` marks projections. A step is written streams × rows
of a stream's window: 8 × 2 is eight streams, each with a sampled token and one draft.

**The findings in short.** R2, R4 and R6 are levers of the W6 ideation backlog, which is not in the repository:
windows of eight rows, one read per expert for all rows, and a faster head screen at 24 rows. All three are in
`main` now.

- **R2:** K09 takes a window of eight rows, because parts of its block share memory (§3.1).
- **R4:** the kernel that reads each expert once keeps five things, and so gives every row the bits it had (§3.2).
  It saved 37 to 50 % of what its bytes promise at 8 rows, 43 to 46 % at 16 and 36 % at 24 (§3.3).
- **R6** brought the head screen of 24 rows from 3.6 to 3.3 ms. At the default concurrency of eight, K = 1 gives 16 rows.
- **Bytes explain a step's time:** what `plan.py` counts, at 225 GB/s, is 82 to 99 % of the measured step from 3
  rows to 24 (§3.4). `tools/step_sim` makes a time of them, within 5 % of 48 of the 49 steps timed so far.
- **A step of eight streams needs 75 different experts a layer** for its 135 routes. That was counted. This document
  used to say about 85, read off the time of the forks (§3.4).
- **At eight streams the experts end last:** for 2.8 of 36.1 ms only they run. It was 5.7 of 37.2 before they started
  earlier in a block, 5fcf539 (§3.5).
- **16 streams in one step:** the launchers accept 16 × 1 and 16 × 2 on the CPU recorder (§3.7).

## 1. The tools

Every tool has `--help`. Exit status 2 always means that it could not do its work.

### 1.1 `report.py`: the compiler's numbers, and a budget for them

```sh
python3 -IB tools/kernel_lab/report.py            # every kernel, about 10 s
python3 -IB tools/kernel_lab/report.py k06 k09    # the sources whose name starts so
python3 -IB tools/kernel_lab/report.py --check    # exit 1 if a kernel is over the budget
python3 -IB tools/kernel_lab/report.py --write    # record today's numbers as the budget
```

It compiles every `crates/sparkplug-cuda/kernels/*.cu` with the flags of `build.rs`, to device code only. The
budget, `tools/kernel_lab/budget.json`, holds six numbers for each kernel, 150 today: registers, stack, spill
stores, spill loads, static shared memory, and the most dynamic shared memory a launcher gives it (from
`limits.py`). `--check` fails if a number grew, if a kernel is not in the budget, or if a kernel in the budget is
gone. A number that shrank is reported and passes. Another nvcc than the budget's 13.0.88 is reported too.

At most two compilers run at a time. The tool first waits while `/tmp/sparkplug-quiet`, the GPU lane's sign that
it is timing, is younger than 30 minutes (`--no-wait` ignores it).

### 1.2 `limits.py`: rows and geometry to shared memory

```sh
python3 -IB tools/kernel_lab/limits.py                          # bytes per block, every launcher, by rows
python3 -IB tools/kernel_lab/limits.py k09                      # every launch of K09, and what fills its block
python3 -IB tools/kernel_lab/limits.py k13 --set d_model=4096   # another geometry
python3 -IB tools/kernel_lab/limits.py --steps 16x1,16x2        # who refuses steps of streams x rows, and why
```

One function per launcher repeats its launch plan: kernel, grid, threads and shared memory, and whether it
refuses the rows. A `?` marks a kernel that is newer than `budget.json`: the file is where the tool has a kernel's
static shared memory from.

### 1.3 `plan.py`: launches and bytes of a step

```sh
python3 -IB tools/kernel_lab/plan.py                            # 1, 2, 4, 8 streams with K = 0, 1, 2
python3 -IB tools/kernel_lab/plan.py --streams 1 --k 3,5,7      # wider windows
python3 -IB tools/kernel_lab/plan.py --streams 8 --k 1          # one step by kernel family
python3 -IB tools/kernel_lab/plan.py --streams 8 --k 1 --list   # every launch of it, in program order
python3 -IB tools/kernel_lab/plan.py --check run.sqlite …       # exit 1 if a step is not as planned
```

`--check` compares every kernel of every step with the plan: name, order, grid, threads and shared memory. It
finds out itself which build an export is of: `HISTORY` lists what each launcher did before, with the commit that
ended it, and the tool sets one option after the other until the steps fit. So older exports stay of use, and those
of trials too. It then says how well they fit:

- `as planned`: to the byte;
- `but for blocks`: the kernels and their order are the plan's, their grids or shared memory are not;
- `NO: other template arguments`: a trial's kernels, of other shapes. That and everything else ends with exit
  status 1.

What `--check` takes for a step, and what it leaves out:

- **The head's mode is part of a step's shape**, read from the kernels up to the sampler: the screen, the whole head,
  or both. By default every 128th screened step computes the whole head as well (`--head-audit`), and such a step is
  planned as an audited one.
- **A run without the screen** (`--no-head-screen`) has no `k_head_order`: give `--boundary k_head_post`, to `anatomy.py`
  as well. It also means `k_head_check`, the one check of a batch that shares the whole head, since such a run can have
  steps with either. A build before `k_head_check` is found as `full head by entry`, by its batches; a screened run,
  audits included, looks the same in both.
- **The last step is left out if the trace ended in it**: it lacks `k_head_order`, or it is the start of a plan and
  nothing more, as when the trace ended in the drafter. If a fork ran then, either lane has only its first kernels. A
  trace can also end between the samplers of two entries, and what is left looks like a whole step of fewer streams
  but for template arguments: the last step is left out too if it fits a plan less closely than the others do and
  is the start of one as closely as they fit. The same start in a step that is not the last is not as planned.
- **Prefill passes** are found among the kernels that no graph launched, whatever their number of rows and wherever
  they start: a pass shows its start only in how many of its first groups of 256 rows need no scan of the indexer,
  and each such number is tried. They are listed and counted. The exit status rests on the steps alone.
- **Several exports** are each compared. One that cannot be read is named on stderr and keeps no other back; the
  exit status is 2 then.

An export that cannot be read is refused, with exit status 2. That includes one with a `-wal` or a `-journal` beside
it, which says that its writer has not finished (a journal whose first byte is 0 is over), and one in which a
kernel's graph node id is no whole number. The tools open an export read-only and leave nothing beside it.

### 1.4 `anatomy.py`: the time of a step by lane and kernel

```sh
python3 -IB tools/kernel_lab/anatomy.py run.sqlite              # every kind of step, the commonest by kernel
python3 -IB tools/kernel_lab/anatomy.py run.sqlite --step 2     # another kind
python3 -IB tools/kernel_lab/anatomy.py run.sqlite --by call    # by call, with bytes and GB/s
```

An export comes from a run on the device, traced graph node by graph node:

```sh
nsys profile --trace=cuda --cuda-graph-trace=node -o run …
nsys export --type=sqlite -o run.sqlite run.nsys-rep
```

One without the step boundary kernel, `k_head_order`, is refused: it has no steps. So is one that `plan.py --check`
cannot read (§1.3); the exit status is 2. Lanes and calls come from the plan, so a step that audits the head has
them as any other planned step does. Kernels of a lane overlap, because the next one starts early, reads weights and
then waits. So the tool gives each moment to the lane's oldest running kernel. Its `ms` add up to the time the lane was busy; the durations nsys reports add up to more.

### 1.5 `k06_order.py`: the order of an expert's sums

```sh
python3 -IB tools/kernel_lab/k06_order.py                  # every number of rows, then what changes bits
python3 -IB tools/kernel_lab/k06_order.py --samples 256    # §3.2's table
```

It models `k_expert_line`, which runs up to four rows and the drafter's experts, and the kernel of more rows, R4's,
as expressions: which column sits where in which MMA, and what is added to what. Equal expressions give equal
bits. To try another design, change `batch_kernel`: exit status 1 means that its sums are not the line kernel's.

### 1.6 `certified_select.py` and `scan_order.py`: K11's selection and scan order for long prefill

```sh
python3 -IB tools/kernel_lab/certified_select.py    # eligible rows by prompt length, and pilot miss bounds
python3 -IB tools/kernel_lab/scan_order.py          # key bytes from an ideal 24 MiB L2 cache, by scan order
```

`certified_select.py` models a two-stage long-prefill top-2,048 selector: pilot sampling, survivor compaction into an
8,192-entry arena, fail-closed certification (exact visible coverage, survivor count in `[2048, 8192]`, and distinct
in-range stored positions), compact multi-pass bucket + Merge-Path ranked selection (and tiled ranked Merge-Path
reduction), and exact full-row repair for uncertified rows. `scan_order.py` models key-major (`by_keys`)
vs row-group (`by_groups`) item traversal of `k_dsa_scan_rows`, 16-bit local/lane position offsets, and single-float
prefiltering with flush-coupled coverage accounting.

### 1.7 Tests

```sh
for t in tools/kernel_lab/test_*.py; do python3 -IB "$t" || exit 1; done    # about 80 s; side by side, 30
```

- `test_limits.py` links the real launchers with a stand-in for the CUDA runtime that writes launches down and
  starts none. It compares each launch with `limits.py` on this model's geometry, the test fixture's and random
  ones, for up to 16 streams and 32 rows. The comparison needs nvcc. To check just the constants the tools
  repeat against the source, run `python3 -IB tools/kernel_lab/test_limits.py Constants`. This reads the
  source files without compiling. For the register and memory budget of a single source, for example K11,
  run `python3 -IB tools/kernel_lab/report.py --check k11_dsa`. Run the full suite before submitting a change.
- `test_k06_order.py` compiles the text of `k_expert_line`, `k_expert_batch_w1`, `_w2` and `_mxfp4` with g++ against stand-ins
  for the CUDA built-ins and runs it on the CPU. It compares every sum of the line kernel with the model, and
  every value of the batch kernels with the line kernel's. It also looks for fused operations in the machine code,
  with nvcc and cuobjdump.
- `test_certified_select.py` and `test_scan_order.py` hold the K11 models to an independent float full sort, mutate
  each invariant (`Broken`, `ThresholdBoundaries`, `TieOrdering`, `MergePath`, `Offset`, `Filter`, `Selection`), check
  all $2^{32}$ FP32 patterns against `filter_for`,
  and compile `k11_dsa.cu` with g++ through `prototypes/hosttest` to check `k_dsa_scan_rows` (both traversal orders),
  `k_dsa_select`, `k_dsa_select_step` and `spk_k_dsa_index` (including `start_position = 65,536` with shuffled and
  unmapped pages) bit for bit.
- `test_l2_hints.py` looks at the machine code of K03, K05, K06, K08, K12 and K13: which L2 hint each kernel's loads
  have, how many eviction policies it makes, and which loads are in front of the launch's wait. With g++ it also
  compares K12's two ways to copy KV rows.
- `test_report.py` reads ptxas output that was kept, and holds the budget to having every source and number. With nvcc it
  also compiles two toy kernels.
- `test_plan.py` and `test_anatomy.py` make small exports with invented times (`fake_export.py`). They also read
  real ones, fifteen in `test_plan.py`, in the folders that `KLAB_EXPORTS` lists, separated by colons. Without it
  those tests are skipped.
- `test_exports.py` damages such exports. Each has to be refused with its reason: a number, a name or a column that is
  not there, an end before its start, the graphs of two processes, a file that is no export. `plan.py --check` and
  `anatomy.py` then end with exit status 2. A step that lost its boundary kernel stays in, unless it is the last one.
- `test_fake_export.py` holds `fake_export.py` to the plan it is given, since the tests of `plan.py` and `anatomy.py`
  rest on it. `test_lab.py` tests what the tools share: kernel names, tables, the folders of `KLAB_EXPORTS` and the
  wait for a quiet machine.

The stand-ins, `RECORDER` and `RUNNER`, are C++ inside the tests, since they must link with the launchers and
the kernels. What a machine lacks is skipped, and the last line then says `OK (skipped=N)`. A `budget.json` that is
behind the kernels skips a test as well, and the reason names them.

## 2. After a change

| Changed | Do |
|---|---|
| a kernel | `report.py --check`. If it was meant to grow, `report.py --write`, and commit `budget.json` with it |
| what a launcher launches | `test_limits.py` fails and names the call. Repeat the change in `limits.py` |
| the step program, or which calls `device.rs` splits by entry | Repeat it in `plan.py` (`Step`). Keep the old way as an entry of `HISTORY` while exports of it are of use |
| the sums of `k_expert_line` or of the batch kernels | `test_k06_order.py` fails. Change `line_kernel` or `batch_kernel` |
| the CUDA built-ins these kernels use | g++ names the missing one in `test_k06_order.py`. Add it to `RUNNER` |
| which loads have an L2 hint, or come before the wait | `test_l2_hints.py` fails and names the kernel. If it was meant, change `HINTED` |
| any of these, once the GPU is free | Record an export and run `plan.py --check` on it |

Such changes came while the lab was being built, and since:

- cc72df5 made K05, K11 and K12 serve a batch in one call. `--check` named three new kernels and three that had
  grown.
- 2c9914d lets the blocks of `k_expert_line` take their items from a queue. `test_limits.py` named the call and
  its four bytes more a block, `test_k06_order.py` named `atomicAdd`. No grid, register or sum changed.
- 63a3761 gives a window that is too wide for K03's window kernel to its batch kernels. `--check` named the new
  kernel, `test_limits.py` the call: the drafter's `eagle` at three rows.
- 919bb23 and 3a718e6 came before the lab was merged with them. K05's gate for up to eight rows is another kernel
  since, and K09, K12 and K13 take windows of eight rows. `plan.py --check` on an export of that build then
  matched at the first try.
- bbb05c4, 5b6fe71 and 7a314ff: the batch kernel of K06, and other blocks in K03 and K13. `test_limits.py` named
  each call, and `plan.py --check` each kernel of a new export.
- 6687771: `test_limits.py` named the grid and the 480 threads of `k_head_screen`. 816f28d changed when K03 asks
  for its weights, which no launch shows.
- 6562d82: `test_limits.py` named the scan's copy for two rows and its 16 bytes more a block, `--check` its registers.
  5fcf539 gives K03 36 blocks for the stream's first matrix behind a fork, and nothing named that, because no call
  of `test_limits.py` was behind one. It has such calls now (`first`). `plan.py --check` tells older exports from
  today's by both, and says so (`K03 48 blocks`, `DSA scan with one, three or four rows a copy`).

## 3. Findings

### 3.1 K09: eight rows a window, in three layouts (R2)

`limits.py k09` `[MEASURED: the launcher, on the CPU]`. A block may have 101,376 B:

| Rows of a window | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Its parts, B | 65,424 | 80,048 | 94,672 | 109,296 | 123,920 | 138,544 | 153,168 | 167,792 |
| A block takes, B | 65,424 | 80,048 | 94,672 | 81,520 | 89,200 | 96,880 | 88,320 | 96,000 |
| Layout | 1 | 1 | 1 | 2 | 2 | 2 | 3 | 3 |

1. Every part has a place of its own.
2. The gates' sums and the records take the place of the gates' inputs, their weights and `x`. For that a block
   needs a warp for every segment of a gate, so that all segments are in registers when the first is stored. A
   head with 32 values instead of 64 has half the warps, and stays at layout 1.
3. The factor records are staged there too, as many at a time as fit where `x` was.

This document had proposed to stage the gates' inputs in quarters. The GPU lane built that and dropped it: at eight
rows it took 36.0 µs a launch, against 29.6 for layout 3 `[MEASURED: 3a718e6]`.

### 3.2 K06 and K08: what an expert batch kernel has to keep (R4)

`k_expert_line` reads an expert's W2 once per route and its W1 once per three routes. R4, `k06_batch.cu`, reads each
once for up to eight, and `k08_batch.cu` does the same for W1 of K08. A stream's tokens must not depend on its company,
so every row must keep its bits.

The model finds R4's sums equal to the line kernel's for 1 to 32 rows in K06 and in K08, whoever shares
an expert `[MEASURED: CPU model]`. The kernel keeps:

1. the columns that share an MMA, and their K slots (`k06_order.py` prints them);
2. eight sums per row and route, by group index mod 8, each from +0 in increasing group order;
3. the tree that closes them, `((s0 + s1) + (s4 + s5)) + ((s2 + s3) + (s6 + s7))`;
4. the rounding between a group's scale and its sum: `__fmul_rn`, then an addition. nvcc fuses `s += scale * c`;
5. W1's rotation as 64 additions in order.

It is free in the rest: which column of B a route takes, how activations are staged, which warp holds a sum,
which block runs an item.

What a departure costs, as the share of sums whose bits change `[MEASURED: CPU model, 256 sums a cell, random
weights]`. A range covers four models of how an MMA rounds inside, which NVIDIA does not document:

| Departure | W25 W1 | W25 W2 | MXFP4 W1 | MXFP4 W2 |
|---|---:|---:|---:|---:|
| Sums by eighths of the columns, not by group mod 8 | 55–61 % | 69–70 % | 40 % | 68–71 % |
| The tree in plain order, `((s0 + s1) + (s2 + s3)) + …` | 32–39 % | 32–40 % | 29–30 % | 37–40 % |
| One running sum a row | 59–70 % | 79–83 % | 50–51 % | 86–88 % |
| Scale and sum fused | 25–29 % | 57–66 % | 0 % | 0 % |
| 16 consecutive columns to an MMA | 60–79 % | 66–88 % | 0–2 % | 2–5 % |
| The last three together, as prefill's `k_expert_gemm` | 73–83 % | 84–88 % | 49–51 % | 86–88 % |

A rotation by butterflies, which prefill uses, changes three quarters of the FP32 values, but only 6 of 8,192
once they are rounded to FP16.

**The kernel that landed does.** Its source, run on the CPU over whole experts that one, eight and nine routes
pick, gives every route the line kernel's values bit for bit `[MEASURED-CPU: test_k06_order.py]`. The model takes
an element of an MMA to be the same wherever its row and its column sit, which NVIDIA does not document. On the
GB10 it holds: `tests/experts.rs` compared the two kernels there for 1 to 24 rows `[MEASURED: M2_NOTES.md §13]`. Since
c533a09 the test goes to 32.

### 3.3 What R4 and R6 saved

Since d97241c a batch of four streams or more makes one draft a stream, so eight streams run 16 rows a step, not
24. That is the rule of `--k-policy fixed`; `auto`, the default of `serve`, prices the drafts, and comes to the same for
text of average acceptance ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md)).

`plan.py` gives the bytes of the experts, trunk and drafter `[ESTIMATE: §3.4]`; `step_sim` the time between
3a718e6 and bbb05c4; the last column is what the step lost in time, in nsys, one run each `[MEASURED: MEASURED.md, R4]`:

| Step | Rows | Needed, MB | Line kernel read, MB | Batch kernel reads, MB | `step_sim` | Measured |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 8, K = 7 | 8 | 2,163 | 2,925 | 2,163 | −2.1 ms | −1.2 ms, no nsys |
| 4 × 2, default | 8 | 2,487 | 3,007 | 2,496 | −1.4 ms | −1.1 ms |
| **8 × 2, default** | 16 | 3,926 | 5,580 | 3,962 | **−2.1 ms** | **−3.0 to −3.2 ms** |
| 8 × 3 | 24 | 4,826 | 8,096 | 4,901 | −7.2 ms | −4.9 ms |

- **A second read had cost half as much as a first one, or less.** What the kernel saved is 0.37 to 0.50 of its bytes'
  time at 233 GB/s for 8 rows, 0.43 to 0.46 for 16 and 0.36 for 24. The rest had come from the L2 cache. In the server,
  in turn with 3a718e6, c4 gained 3 %, c8 6 %, and c8 with 24 rows 13 % decode tok/s `[MEASURED: M2_NOTES.md §13]`.
- **How its blocks are placed counts as much as its bytes.** 8 × 2 steps of trials that load the same bytes took
  37.5 to 44.8 ms `[MEASURED: the exports x-w1-4 and x-fit]`. Four blocks of W1 and one of W2 an SM landed, where
  five and two would fit.
- **R4 was to stop "if the expert lane does not fall below 25 ms at c8 (31 ms today)".** That was the 24-row step.
  At the default's 16 rows the lane's kernels went from 21.8 to 20.4 ms `[MEASURED: c8line, M2_NOTES.md §13]`.
- **R6** was to save 1.5 ms of the head screen at 24 rows. A call alone went from 3,615 to 3,264 µs there, and the
  shape for 16 rows was already the best of those tried `[MEASURED: M2_NOTES.md §13]`.

### 3.4 Launches and bytes of a step

`plan.py`, for the steps the engine runs by default, one with a window of eight rows, and the largest one that was
timed. Launches are what the source does; bytes and times are `[ESTIMATE]`s:

| Streams × rows | Launches | Weights, MB | As loaded, MB | State, MB | At 225 GB/s | Measured step |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 3 | 569 | 3,743 | 3,885 | 105 | 17.7 ms | 18.0 ms |
| 1 × 8 | 842 | 5,364 | 5,415 | 187 | 24.9 ms | 27.1 ms |
| 2 × 3 | 699 | 4,628 | 4,663 | 209 | 21.7 ms | 25.1 ms, older kernels, `x-24-w2b1` |
| 4 × 2 | 674 | 5,050 | 5,135 | 352 | 24.4 ms | 26.0 ms |
| 8 × 2 | 795 | 6,488 | 6,797 | 704 | 33.3 ms | 37.2 ms |
| 8 × 3 | 827 | 7,495 | 7,946 | 837 | 39.0 ms | 47.7 ms |

Measured without nsys on 6562d82, [PERF_LEDGER.md](PERF_LEDGER.md), where nothing else is said.

- **The plan matches what ran.** Every kernel of the 1,874 steps in the fifteen exports of `test_plan.py` is where
  `plan.py` has it `[MEASURED]`. Twelve are of earlier builds. `f1a`, `x-f4-b` and `x-f8-b`, which the GPU lane
  recorded on 2026-12-22, are of today's: grids, threads and shared memory of their 349 steps are as planned too, for 1
  to 8 streams.
- **Bytes predict time.** Over ADR-003's twelve cases (2 to 8 streams, K = 1 and 2, measured before 2c9914d),
  the bytes loaded, at 225 GB/s, are 87 to 94 % of the measured step. The steps in the table are at 82 to 99 %, and
  the more rows, the less.
- **How many different experts a layer reads** was counted on real text `[MEASURED: kern2.out for one stream,
  MEASURED.md, R8, for several; raw logs, which are not part of this repository]`. R8 names the rows of a step; the
  streams follow from the engine's default K. 1 × 3 and 8 × 2 come from many steps, the others from the few at the end
  of a run:

  | Streams × rows | 1 × 3 | 3 × 3 | 5 × 2 | 6 × 2 | 7 × 2 | 8 × 2 |
  |---|---:|---:|---:|---:|---:|---:|
  | Counted | 19.3 | 44.4 | 52.1 | 58.2 | 70.9 | 75.2 |
  | `plan.py` | 20.3 | 50.6 | 56.2 | 63.4 | 69.8 | 75.3 |
  | The study's fit, for any texts | 22.2 | 51.8 | 55.3 | 61.5 | 66.6 | 70.9 |

  `plan.py` lets one text's rows pick from 55 equally likely experts, and has those of all texts among 112 of the
  layer's 512 `[ESTIMATE: fits to these counts, and for five to eight rows of one text, which nobody has counted, to the
  time of the steps]`. The study's fit, which `byte_budget.py` and CUDA_KERNELS.md §4.2 use, has 92 for all.
- **A fork takes longer than its bytes:** 3 to 6 µs at 3 rows, 25 to 37 at 8 and 50 to 70 at 16, beside 430, 680 and
  1,000 `[MEASURED: f1a, f1b, x-f4-*, x-end4*, x-f8-*, x-end8*, at 233 GB/s with the experts of plan.py]`. This document
  had taken that time for more experts, 87 a layer at eight streams, before anybody counted them.
- **What a second read cost** is in §3.3. `step_sim` takes 0.65 of a first one for all, which fits the whole steps
  best. Outside the experts one call shows the full price by itself: since 63a3761 a window of three rows reads
  `eagle` once, not twice. That is 10.9 MB less, 48 µs at 225 GB/s `[ESTIMATE]`, and nsys saw 49 µs less (102 to 52.7,
  its commit message).
- **Batching K05, K11 and K12** (cc72df5) took an 8 × 3 step from 1,303 launches to 827.

### 3.5 Where a step's time goes

`anatomy.py`, means over the steady steps `[MEASURED: exports of 2026-12-22]`. `f1a` and `x-end8a` are of 6562d82,
`c8line` is of 3a718e6, before experts were read once.

| | 1 × 3 rows, `f1a` | 8 × 2 rows, `c8line` | 8 × 2 rows, `x-end8a` |
|---|---:|---:|---:|
| Step | 18.06 ms | 42.77 ms | 36.05 ms |
| Trunk, head, drafter | 15.32, 1.17, 1.56 ms | 38.36, 2.30, 2.11 ms | 32.23, 1.85, 1.97 ms |
| Both lanes busy | 9.21 ms | 18.63 ms | 24.97 ms |
| Main lane alone | 8.28 ms | 16.50 ms | 8.30 ms |
| Side lane alone | 0.55 ms | 7.59 ms | 2.78 ms |

The largest calls, with the time on their lane and their share of the step. Time with both lanes busy counts
half to each:

| Call | 1 × 3 rows | 8 × 2 rows, before | 8 × 2 rows |
|---|---:|---:|---:|
| Experts (K06, K08) | 6.52 ms, 20 % | 22.15 ms, 35 % | 23.57 ms, 36 % |
| `wqkv_gate` (K03) | 5.16 ms, 24 % | 6.29 ms, 14 % | 6.79 ms, 12 % |
| `shared_w1`, `shared_w2` (K03) | 3.77 ms, 13 % | 7.03 ms, 11 % | 5.65 ms, 9 % |
| GDP (K09) | 0.40 ms, 2 % | 4.22 ms, 7 % | 7.42 ms, 12 % |
| DSA (K11, K12) | 1.52 ms, 5 % | 6.66 ms, 10 % | 5.34 ms, 8 % |
| Router (K05) | 1.90 ms, 5 % | 2.22 ms, 3 % | 2.38 ms, 3 % |
| Head screen (K13) | 1.17 ms, 6 % | 2.26 ms, 5 % | 1.81 ms, 5 % |

The step is 6.7 ms shorter, though the experts' lane is busy 1.4 ms longer. What went away is time in which one lane
ran alone: it was 24.1 ms and is 11.1. K09 takes longer than before because it now shares the memory with the experts.

**Since R4 the experts end last.** At 8 × 2 rows it used to be the mixer. The side lane has the higher priority, its
grid filled every SM, and the mixer's next kernel found no room: over a step's forks it ended 3.6 ms after the
experts. The batch kernels leave it room, and then the experts ended 5.6 ms after the mixer (`x-q8-r7`). Since 5fcf539
they start earlier in a block, and it is 2.7 ms. M2_NOTES §9 tried to favour the main lane and lost, but at one stream,
where the experts are far shorter.

### 3.6 Kernels with little room left

Shared memory `[MEASURED: the launchers on the CPU, and the compiler]`:

| Launch | Takes, B | May have, B |
|---|---:|---:|
| K09, window of 6, 8 and 3 rows | 96,880, 96,000 and 94,672 | 101,376 |
| K13 screen, 5 to 8 and 13 to 32 rows | 98,688 to 99,328 | 101,376 |
| Draft head screen, 5 to 8 streams per launch | 99,328 | 101,376 |
| K03 `mlp_w2`, 3 or 4 rows | 97,280 | 98,304, K03's own limit |
| `k_router_gate_rows`, `k_w2_sparse` | 49,152 | 49,152 without asking for more |

Spills, bytes per thread, stores and loads `[MEASURED: nvcc 13.0.88]`. They say nothing about time by themselves:

| Kernel | Stores | Loads | Runs in |
|---|---:|---:|---|
| `k_expert_gemm`, W1 and W2 | 72, 52 | 40, 36 | prefill |
| `k_expert_ring` | 112 | 80 | prefill with `--expert-ring`, which is off by default |
| `k_router_gate_rows`, `k_router_gate<1,12>` | 12 | 16 | steps of more than 8 rows, and of 1 |

K03's `k_linear_u4_batch<4,24>`, for 7 and 8 rows, spills 4 and 8 bytes. The index scan no longer spills (6562d82),
nor does the head screen at 2 to 4 rows (0423966), and the shapes of K13 and K03 that spilled the most are gone
(7a314ff, 5b6fe71), as are the spills of `k_linear_gemm` and most of W2's in prefill (#121). The head screen's
few bytes were the price of 6687771, which keeps a line of parameters in registers and was faster all the same: three
rows 1,194 → 1,098 µs. K13 uses 240 registers a thread for 17–24 rows and 255 for 25–32, K10's `k_gdp_prep_scan` 225.

### 3.7 Steps of 16 streams and of 32 rows

One program takes up to 16 entries and 32 rows total. A window still has up to eight rows.
The CPU recorder in `test_limits.py` accepts all 30 launchers for both 16 × 1 and 16 × 2.
The table combines the Nano launch shapes with `ptxas` output for `sm_121a` in `budget.json`.

| Kernel | Shared bytes per block | Threads per block | Registers per thread |
|---|---:|---:|---:|
| K03 U4, 25–32 rows | up to 75,776 | 256 | 204 |
| K03 FP16, 25–32 rows, INT4 / MXFP8 | up to 70,656 / 66,560 | 512 | 128 / 109 |
| K11 index scan of a step, two rows a copy | 37,920 | 256 | 96 |
| K13 screen, 25–32 rows | (768 + 8) × 32 × 4 = 99,328 | 256 | 255 |
| L1 screen, 8 entries, 44,800 tokens | (3,072 + 32) × 8 × 4 = 99,328 | 960 | 64 |
| Step graph begin / end, 16 entries | 16 × 512 = 8,192 | 512 | 19 / 38 |

GB10 permits 101,376 shared bytes per block with opt-in. K13 uses eight warps so that even
with register allocation rounded to 256 registers per lane the block fits in 65,536 registers.
The dense layers and the main head each stream their weights once across 32 rows. L1 tiles the
draft Q2 copy in groups of eight entries, with a second launch for entries 9 to 16. The draft
experts keep their line kernel through 16 entries. K11 visits the live entries in a loop.

At 32 rows the linear partial sums need 32 × 16 × 2,304 × 4 = 4,718,592 bytes per lane.
The head screen uses 32 × (4 × (1,093 + 2) + 8 × 4,096) = 1,188,736 bytes.
K12 at 64 chunks needs 32 × (2,048 + 64 × 16 × 256) × 4 = 33,816,576 bytes.
These are capacity checks. Throughput at 16 streams remains unmeasured here.

## 4. What is still open

- **Experts per step.** They were counted for three rows of one text and for 9 to 16 rows of several (§3.4). Still a
  fit are the five to eight rows of one text that a window of K = 4 to 7 has, and steps of more than 16 rows.
- **A budget is not a time.** Registers and spills show that a kernel changed, not what the change costs.
