# sparkplug — the Kernel Lab

Status: as built. Date: 2026-12-22. It describes the kernels and the step of `main` at `83323cb`.
Vocabulary: [GLOSSARY.md](GLOSSARY.md). Kernels: [CUDA_KERNELS.md](CUDA_KERNELS.md). Dual stream, that is a
step's main lane and side lane: [M2_NOTES.md](M2_NOTES.md) §9. Drafts per stream:
[ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md).

Five tools in `tools/kernel_lab` answer questions about the CUDA kernels without a GPU, so that kernel work
can be planned, and partly checked, while the device is busy. They need Python 3 and its standard library.

| Question | Tool | Also needs |
|---|---|---|
| What did the compiler make of each kernel, and has one grown? | `report.py` | nvcc |
| How many rows fit? Which grid, threads and shared memory does a launcher ask for? | `limits.py` | |
| Which kernels does a step launch, and how many bytes do they load? | `plan.py` | an nsys export for `--check` |
| Where did a step's time go, by lane and by kernel? | `anatomy.py` | an nsys export |
| In which order may a kernel add up an expert's output? | `k06_order.py` | g++ for its test |

Nothing here ran on the GPU. `[MEASURED]` marks what the tools measured offline: the compiler's numbers, the
launchers run on the CPU, times in nsys exports that existed already, and the CPU model of K06. Device
measurements made by others name their source. `[ESTIMATE]` marks projections. A step is written streams × rows
of a stream's window: 8 × 2 is eight streams, each with a sampled token and one draft.

**The findings in short.** R2, R4 and R6 are levers of the W6 ideation backlog, which is not in the repository:
windows of eight rows, one read per expert for all rows, and a faster head screen at 24 rows. All three are in
`main` now.

- **R2:** K09 takes a window of eight rows, because parts of its block share memory (§3.1).
- **R4:** the kernel that reads each expert once keeps five things, and so gives every row the bits it had (§3.2).
  It saved 57 to 69 % of what its bytes promise at 8 rows, 57 % at 16 and 45 % at 24 (§3.3).
- **R6** brought the head screen of 24 rows from 3.6 to 3.3 ms. The steps the engine runs by default have at most 16.
- **Bytes explain a step's time:** what `plan.py` counts, at 225 GB/s, is 89 to 98 % of the measured step from 3
  rows to 24 (§3.4). `tools/step_sim` makes a time of them, within 5 % of the steps timed so far.
- **Different texts share fewer experts than the rows of one text.** A step of eight streams needs about 85 a
  layer, not 71 (§3.4).
- **At eight streams the experts end last:** for 5.7 of 37.2 ms only they run (§3.5).
- **16 streams in one step:** three launchers the engine uses refuse 16 × 1 rows, two more refuse 16 × 2, and K03
  and K08 change to other kernels without a word (§3.7).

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
budget, `tools/kernel_lab/budget.json`, holds six numbers for each kernel, 110 today: registers, stack, spill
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
static shared memory from. The file is behind today (§4).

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

One without the step boundary kernel, `k_head_order`, is refused: it has no steps. Kernels of a lane overlap,
because the next one starts early, reads weights and then waits. So the tool gives each moment to the lane's
oldest running kernel. Its `ms` add up to the time the lane was busy; the durations nsys reports add up to more.

### 1.5 `k06_order.py`: the order of an expert's sums

```sh
python3 -IB tools/kernel_lab/k06_order.py                  # every number of rows, then what changes bits
python3 -IB tools/kernel_lab/k06_order.py --samples 256    # §3.2's table
```

It models `k_expert_line`, which runs up to four rows and the drafter's experts, and the kernel of more rows, R4's,
as expressions: which column sits where in which MMA, and what is added to what. Equal expressions give equal
bits. To try another design, change `batch_kernel`: exit status 1 means that its sums are not the line kernel's.

### 1.6 Tests

```sh
for t in tools/kernel_lab/test_*.py; do python3 -IB "$t" || exit 1; done    # about 80 s; side by side, 30
```

- `test_limits.py` links the real launchers with a stand-in for the CUDA runtime that writes launches down and
  starts none. It compares each launch with `limits.py` on this model's geometry, the test fixture's and random
  ones, for up to 16 streams and 32 rows, and holds the constants the tools repeat against the source. It needs
  nvcc.
- `test_k06_order.py` compiles the text of `k_expert_line`, `k_expert_batch_w1` and `_w2` with g++ against stand-ins
  for the CUDA built-ins and runs it on the CPU. It compares every sum of the line kernel with the model, and
  every value of the batch kernels with the line kernel's. It also looks for fused operations in the machine code,
  with nvcc and cuobjdump.
- `test_plan.py` and `test_anatomy.py` make small exports with invented times (`fake_export.py`). They also read
  real ones, eleven in `test_plan.py`, in `/tmp/w6-ideation/prof` and `/tmp/sp-gpu/w5/prof` or in the folders
  `KLAB_EXPORTS` lists, separated by colons.

The two stand-ins, `RECORDER` and `RUNNER`, are C++ inside the tests, since they must link with the launchers and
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
| any of these, once the GPU is free | Record an export and run `plan.py --check` on it |

Such changes came while the lab was being built, and since:

- 20abb17 made K05, K11 and K12 serve a batch in one call. `--check` named three new kernels and three that had
  grown.
- a738908 lets the blocks of `k_expert_line` take their items from a queue. `test_limits.py` named the call and
  its four bytes more a block, `test_k06_order.py` named `atomicAdd`. No grid, register or sum changed.
- b6f4d18 gives a window that is too wide for K03's window kernel to its batch kernels. `--check` named the new
  kernel, `test_limits.py` the call: the drafter's `eagle` at three rows.
- 110b3c2 and f24d4d4 came before the lab was merged with them. K05's gate for up to eight rows is another kernel
  since, and K09, K12 and K13 take windows of eight rows. `plan.py --check` on an export of that build then
  matched at the first try.
- 5368f1c, 571e5f4 and 6d795e7: the batch kernel of K06, and other blocks in K03 and K13. `test_limits.py` named
  each call, and `plan.py --check` each kernel of a new export.
- 40d532e: `test_limits.py` named the grid and the 480 threads of `k_head_screen`. 9237063 changed when K03 asks
  for its weights, which no launch shows.
- 83323cb: `test_limits.py` named the scan's copy for two rows and its 16 bytes more a block, `--check` its registers.
  4b12075 gives K03 36 blocks for the stream's first matrix behind a fork, and nothing named that, because no call
  of `test_limits.py` was behind one. It has such calls now (`first`).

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
rows it took 36.0 µs a launch, against 29.6 for layout 3 `[MEASURED: f24d4d4]`.

### 3.2 K06 and K08: what an expert batch kernel has to keep (R4)

`k_expert_line` reads an expert's W2 once per route and its W1 once per three routes. R4, `k06_batch.cu`, reads each
once for up to eight. A stream's tokens must not depend on its company, so every row must keep its bits.

The model finds R4's sums equal to the line kernel's for 1 to 24 rows in K06 and 1 to 8 in K08, whoever shares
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
GB10 it holds: `tests/experts.rs` compares the two kernels there for 1 to 24 rows `[MEASURED: M2_NOTES.md §13]`.

### 3.3 What R4 and R6 saved

Since 4546809 a batch of four streams or more makes one draft a stream, so eight streams run 16 rows a step, not
24. `plan.py` gives the bytes of the experts, trunk and drafter `[ESTIMATE: §3.4]`; `step_sim` the time they should
save; the last column is what the step lost in time, in nsys, one run each `[MEASURED: MEASURED.md, R4]`:

| Step | Rows | Needed, MB | Line kernel read, MB | Batch kernel reads, MB | `step_sim` | Measured |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 8, K = 7 | 8 | 2,608 | 3,113 | 2,608 | −1.6 ms | −1.2 ms, no nsys |
| 4 × 2, default | 8 | 2,742 | 3,122 | 2,749 | −1.2 ms | −1.1 ms |
| **8 × 2, default** | 16 | 4,531 | 5,817 | 4,558 | **−4.1 ms** | **−3.0 to −3.2 ms** |
| 8 × 3 | 24 | 5,791 | 8,411 | 5,847 | −8.3 ms | −4.9 ms |

- **The more rows, the less of its bytes' time a second read had cost.** So the kernel saved three quarters or more
  of the estimate up to 16 rows, and 60 % of it at 24. In the server, in turn with f24d4d4, c4 gained 3 %, c8 6 %, and
  c8 with 24 rows 13 % decode tok/s `[MEASURED: M2_NOTES.md §13]`.
- **How its blocks are placed counts as much as its bytes.** 8 × 2 steps of trials that load the same bytes took
  37.5 to 44.8 ms `[MEASURED: the exports x-w1-4 and x-fit]`. Four blocks of W1 and one of W2 an SM landed, where
  five and two would fit.
- **R4 was to stop "if the expert lane does not fall below 25 ms at c8 (31 ms today)".** That was the 24-row step.
  At the default's 16 rows the lane's kernels went from 21.8 to 20.4 ms `[MEASURED: c8line, M2_NOTES.md §13]`.
- **R6** was to save 1.5 ms of the head screen at 24 rows. A call alone went from 3,615 to 3,264 µs there, and the
  shape for 16 rows was already the best of those tried `[MEASURED: M2_NOTES.md §13]`.

### 3.4 Launches and bytes of a step

`plan.py`, for the steps the engine runs by default, one with a window of eight rows, and the largest one.
Launches are what the source does; bytes and times are `[ESTIMATE]`s:

| Streams × rows | Launches | Weights, MB | As loaded, MB | State, MB | At 225 GB/s | Measured step |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 3 | 569 | 3,835 | 3,929 | 105 | 17.9 ms | 18.0 ms, server, 6d795e7 |
| 1 × 8 | 842 | 5,809 | 5,860 | 188 | 26.9 ms | 28.5 ms, no nsys, 6d795e7 |
| 2 × 3 | 699 | 4,834 | 4,867 | 209 | 22.6 ms | 25.1 ms, `x-24-w2b1` |
| 4 × 2 | 674 | 5,305 | 5,388 | 352 | 25.5 ms | 26.1 ms, server, 9237063 |
| 8 × 2 | 795 | 7,093 | 7,393 | 704 | 36.0 ms | 37.1 ms, `x-z8-z2a` |
| 8 × 3 | 827 | 8,460 | 8,892 | 837 | 43.2 ms | 48.8 ms, nsys, 5368f1c |

- **The plan matches what ran.** Every kernel of the 1,528 steps in the twelve exports of `test_plan.py` is where
  `plan.py` has it `[MEASURED]`. Eleven are of earlier builds. `x-f8-b`, which the GPU lane recorded on 2026-12-22,
  is of today's: grids, threads and shared memory of its 55 steps are as planned too, for 1 to 8 streams. So are
  those of the 642 steps in five more of its recordings (`x-f8-a`, `x-f4-a`, `x-f4-b`, `f1a`, `f1b`).
- **Bytes predict time.** Over ADR-003's twelve cases (2 to 8 streams, K = 1 and 2, measured before a738908),
  the bytes loaded, at 225 GB/s, are 89 to 96 % of the measured step. The steps in the table are at 89 to 99 %.
- **Different texts share fewer experts.** One text's rows pick from about 92 equally likely experts of a layer's
  512 (the study's fit, `byte_budget.py`). If eight texts picked from the same 92, a step of 8 × 2 rows would need
  71 a layer. But with every expert read once, the forks of such steps last longer than those bytes take at 233
  GB/s. Were all of that more experts, they would be so many `[MEASURED: x-q8-r7, x-z8-z2a, x-z8-z2b, x-c4-b1; 103
  steps of eight streams, 42 of four, 4 to 14 of the others]`:

  | Streams of two rows | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | Experts of one text's rows | 28 | 39 | 48 | 55 | 61 | 67 | 71 |
  | By the time of the forks | 31 | 44 | 55 | 56 | 68 | 75 | 84 |
  | Each text's 92 from a pool of 150 | 29 | 42 | 53 | 63 | 72 | 80 | 87 |

  So `plan.py` takes each text's 92 from a pool of 150 `[ESTIMATE]`. Nobody has counted them (§4).
- **What a second read cost** follows from the kernel that did away with it: 0.57 to 0.69 of a first one at 8 rows,
  0.57 at 16 and 0.45 at 24 `[ESTIMATE: §3.3's bytes at 233 GB/s, and its times]`. `step_sim` takes 0.75 for all,
  which fits the whole steps best. Outside the experts one call shows the full price by itself: since b6f4d18 a
  window of three rows reads `eagle` once, not twice. That is 10.9 MB less, 48 µs at 225 GB/s `[ESTIMATE]`, and
  nsys saw 49 µs less (102 to 52.7, its commit message).
- **Batching K05, K11 and K12** (20abb17) took an 8 × 3 step from 1,303 launches to 827.

### 3.5 Where a step's time goes

`anatomy.py`, means over the steady steps `[MEASURED: exports of 2026-12-22]`. `c1-r7` and `x-q8-r7` are of 6d795e7,
`c8line` is of f24d4d4, before experts were read once.

| | 1 × 3 rows, `c1-r7` | 8 × 2 rows, `c8line` | 8 × 2 rows, `x-q8-r7` |
|---|---:|---:|---:|
| Step | 19.33 ms | 42.77 ms | 37.15 ms |
| Trunk, head, drafter | 16.32, 1.36, 1.65 ms | 38.36, 2.30, 2.11 ms | 33.23, 1.91, 2.01 ms |
| Both lanes busy | 9.69 ms | 18.63 ms | 19.34 ms |
| Main lane alone | 8.99 ms | 16.50 ms | 12.12 ms |
| Side lane alone | 0.64 ms | 7.59 ms | 5.65 ms |

The largest calls, with the time on their lane and their share of the step. Time with both lanes busy counts
half to each:

| Call | 1 × 3 rows | 8 × 2 rows, before | 8 × 2 rows |
|---|---:|---:|---:|
| Experts (K06, K08) | 6.84 ms, 19 % | 22.15 ms, 35 % | 21.17 ms, 36 % |
| `wqkv_gate` (K03) | 5.52 ms, 24 % | 6.29 ms, 14 % | 5.75 ms, 14 % |
| `shared_w1`, `shared_w2` (K03) | 4.01 ms, 13 % | 7.03 ms, 11 % | 8.00 ms, 12 % |
| GDP (K09) | 0.41 ms, 1 % | 4.22 ms, 7 % | 3.53 ms, 7 % |
| DSA (K11, K12) | 1.82 ms, 5 % | 6.66 ms, 10 % | 5.46 ms, 8 % |
| Router (K05) | 2.05 ms, 5 % | 2.22 ms, 3 % | 2.21 ms, 3 % |
| Head screen (K13) | 1.35 ms, 7 % | 2.26 ms, 5 % | 1.87 ms, 5 % |

The step is 5.6 ms shorter, though the experts' lane is busy only 1 ms less. The rest is the mixer's, which ran
alone for 16.5 ms and now does for 12.1.

**Since R4 the experts end last.** At 8 × 2 rows it used to be the mixer. The side lane has the higher priority, its
grid filled every SM, and the mixer's next kernel found no room: over a step's forks it ended 3.6 ms after the
experts. The batch kernels leave it room. Now the mixer is done first, and the experts end 5.6 ms after it.
M2_NOTES §9 tried to favour the main lane and lost, but at one stream, where the experts are far shorter.

### 3.6 Kernels with little room left

Shared memory `[MEASURED: the launchers on the CPU, and the compiler]`:

| Launch | Takes, B | May have, B |
|---|---:|---:|
| K09, window of 6, 8 and 3 rows | 96,880, 96,000 and 94,672 | 101,376 |
| K13 screen, 5 to 8 and 13 to 24 rows | 98,688 to 99,072 | 101,376 |
| Draft head screen, 5 to 8 streams | 99,328 | 101,376 |
| K03 `mlp_w2`, 3 or 4 rows | 97,280 | 98,304, K03's own limit |
| `k_router_gate_rows`, `k_w2_sparse` | 49,152 | 49,152 without asking for more |

Spills, bytes per thread, stores and loads `[MEASURED: nvcc 13.0.88]`. They say nothing about time by themselves:

| Kernel | Stores | Loads | Runs in |
|---|---:|---:|---|
| `k_expert_gemm`, W2 and W1 | 188, 76 | 172, 44 | prefill |
| `k_linear_gemm`, the worst of three | 32 | 24 | prefill |
| `k_router_gate_rows`, `k_router_gate<1,12>` | 12 | 16 | steps of more than 8 rows, and of 1 |
| `k_head_screen<3>`, `<4>`, and `<2>` | 16, 8 | 16, 8 | steps of 2 to 4 rows |

K03's `k_linear_u4_batch<4,24>`, for 7 and 8 rows, spills 12 bytes or less. `k_dsa_scan<3>` spills none since 83323cb,
and the shapes of K13 and K03 that spilled the most are gone (6d795e7, 571e5f4). The head screen's few bytes are the
price of 40d532e, which keeps a line of parameters in registers and is faster all the same: three rows 1,194 → 1,098
µs. For more than 16 rows K13 has 240 registers a thread; 255 is the most.

### 3.7 Steps of 16 streams and of 32 rows

`limits.py --steps 16x1,16x2` `[MEASURED: the launchers, on the CPU]`. Today 16 streams take turns in two programs
of eight. What one program would need:

| Launcher | 16 × 1 row | 16 × 2 rows | Why, and what would change it |
|---|---|---|---|
| K11, DSA | refuses | refuses | Its scan loops over `SPK_MAX_ENTRIES` = 8 entries |
| L1, draft screen | refuses | refuses | `kDraftRows` = 8. A block of eight rows takes 99,328 of 101,376 B, so 16 rows need a second launch or another layout |
| K13, head screen | takes it | refuses | `SPK_STEP_ROWS` = 24. A block for 24 rows takes 99,456 B |
| K12, attention | takes it | refuses | `hybrid.rs` plans the scratch for partial sums for 24 rows. K12 itself has no limit |
| K03 | takes it | takes it, slower | Its batch kernels end at 24 rows. A step of 32 then reads each matrix 4 to 16 times, not once |
| K08, the drafter's experts | takes it, other bits | the same | More than `kDraftRows` = 8 rows go to `k_expert`, which adds up in another order |
| K01, K02, K05, K06, K09, K14 | take it | take it | K06 has room for 32 rows, K09 no limit on streams, and K14 runs once a stream |

- **The engine stops before the launchers do.** `step_batch` is at most 8, and a program's scratch has 24 rows.
- **`SPK_MAX_ENTRIES` = 16 alone does not make 16 × 1 work.** Compiled with it, no launcher the engine uses refuses
  the step, and K08 keeps its line kernel `[MEASURED: the launchers, on the CPU]`. But L1 then starts
  `k_q2_screen<8>` once for 16 rows. That kernel scores eight, so the other eight streams would pick their drafts
  from scores nobody computed. L1 has to stay at eight rows a launch. And `core/src/backend.rs` asserts that the
  limit is below `SPK_MAX_BATCH`, which is 16.
- **K08's change is easy to miss.** Nothing refuses, and no text changes, since the target checks every draft. But
  a stream's drafts would then depend on how many others share the step.
- Four streams with windows of eight are 32 rows as well: K12 and K13 refuse them for the same reasons.
- The step graph's glue (`k_sg_begin`, `SPK_SG_MAX_ENTRIES` = 8) refuses 16 streams too. The engine does not use it.

## 4. What is still open

- **Experts per step.** Bytes rest on two fits: 8.46 routes a row over 92 equally likely experts for one text, and
  a pool of 150 for several (§3.4). Counting the different experts of a layer in one run with eight prompts
  would replace the second, and settle what a second read cost.
- **A budget is not a time.** Registers and spills show that a kernel changed, not what the change costs.
