# sparkplug — the Kernel Lab

Status: as built. Date: 2026-12-22. It describes the kernels and the step of `main` at `b6f4d18`.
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
| In which order may a kernel add up an expert's output? | `k06_order.py` | |

Nothing here ran on the GPU. `[MEASURED]` marks what the tools measured offline: the compiler's numbers, the
launchers run on the CPU, times in nsys exports that existed already, and the CPU model of K06. Device
measurements made by others name their source. `[ESTIMATE]` marks projections. A step is written streams × rows
of a stream's window: 8 × 2 is eight streams, each with a sampled token and one draft.

**The findings in short.** R2, R4 and R6 are levers of the W6 ideation backlog, which is not in the repository:
windows of eight rows, one read per expert for all rows, and a faster head screen at 24 rows.

- **R2:** K09 takes a window of four rows. Eight need its operands staged in quarters; halves, as R2 has them,
  take six (§3.1).
- **R4:** a kernel that reads each expert once can give every row the bits it has today, if it keeps five
  things (§3.2).
- **R4 and R6 were sized for 24 rows.** Eight streams now run 16 by default. That halves what R4 can save, and
  its stop rule needs a new number (§3.3).
- **Bytes explain a step's time:** what `plan.py` counts, at 225 GB/s, is 86 to 94 % of the measured step from 4
  rows to 24 (§3.4).
- **At eight streams the experts crowd out the mixer:** for 17.7 of 61.4 ms only they run (§3.5).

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
budget, `tools/kernel_lab/budget.json`, holds six numbers for each of the 104 kernels: registers, stack, spill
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
python3 -IB tools/kernel_lab/limits.py k09 --max-chain 7 --pieces 4    # what if (§3.1)
```

One function per launcher repeats its launch plan: kernel, grid, threads and shared memory, and whether it
refuses the rows.

### 1.3 `plan.py`: launches and bytes of a step

```sh
python3 -IB tools/kernel_lab/plan.py                            # 1, 2, 4, 8 streams with K = 0, 1, 2
python3 -IB tools/kernel_lab/plan.py --streams 8 --k 1          # one step by kernel family
python3 -IB tools/kernel_lab/plan.py --streams 8 --k 1 --list   # every launch of it, in program order
python3 -IB tools/kernel_lab/plan.py --check run.sqlite …       # exit 1 if a step is not as planned
```

`--check` compares every kernel of every step with the plan: name, order, grid, threads and shared memory. The
class `Build` knows how earlier builds launched, so older exports stay of use.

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

It models `k_expert_line`, the kernel of today's decode steps, and R4's, as expressions: which column sits
where in which MMA, and what is added to what. Equal expressions give equal bits. To try another design of R4,
change `batch_kernel`: exit status 1 means that its sums are not the line kernel's.

### 1.6 Tests

```sh
for t in tools/kernel_lab/test_*.py; do python3 -IB "$t" || exit 1; done    # about a minute
```

- `test_limits.py` links the real launchers with a stand-in for the CUDA runtime that writes launches down and
  starts none. It compares each launch with `limits.py` on this model's geometry, the test fixture's and random
  ones, and holds the constants the tools repeat against the source. It needs nvcc.
- `test_k06_order.py` compiles the text of `k_expert_line` with g++ against stand-ins for the CUDA built-ins,
  runs it on the CPU and compares every sum with the model. It also looks for fused operations in the machine
  code, with nvcc and cuobjdump.
- `test_plan.py` and `test_anatomy.py` make small exports with invented times (`fake_export.py`). They also read
  the eight real ones, in `/tmp/w6-ideation/prof` or where `KLAB_EXPORTS` points.

The two stand-ins, `RECORDER` and `RUNNER`, are C++ inside the tests, since they must link with the launchers and
the kernel. What a machine lacks is skipped, and the last line then says `OK (skipped=N)`.

## 2. After a change

| Changed | Do |
|---|---|
| a kernel | `report.py --check`. If it was meant to grow, `report.py --write`, and commit `budget.json` with it |
| what a launcher launches | `test_limits.py` fails and names the call. Repeat the change in `limits.py` |
| the step program, or which calls `device.rs` splits by entry | Repeat it in `plan.py` (`Step`). Keep the old way as a field of `Build` while exports of it are of use |
| the sums of `k_expert_line` | `test_k06_order.py` fails. Change `line_kernel` |
| the CUDA built-ins `k_expert_line` uses | g++ names the missing one in `test_k06_order.py`. Add it to `RUNNER` |
| any of these, once the GPU is free | Record an export and run `plan.py --check` on it |

Three such changes came while the lab was being built:

- 20abb17 made K05, K11 and K12 serve a batch in one call. `--check` named three new kernels and three that had
  grown.
- a738908 lets the blocks of `k_expert_line` take their items from a queue. `test_limits.py` named the call and
  its four bytes more a block, `test_k06_order.py` named `atomicAdd`. No grid, register or sum changed.
- b6f4d18 gives a window that is too wide for K03's window kernel to its batch kernels. `--check` named the new
  kernel, `test_limits.py` the call: the drafter's `eagle` at three rows.

## 3. Findings

### 3.1 K09: four rows a window today, eight in quarters (R2)

`limits.py k09` `[MEASURED: the launcher, on the CPU]`:

| Rows of a window | 1 | 2 | 3 | 4 | 5 | 8 |
|---|---:|---:|---:|---:|---:|---:|
| Shared memory of a block, B | 56,144 | 70,768 | 85,392 | 100,016 | 114,640 | 158,512 |

A block may have 101,376 B, so four rows fit and five do not.

R2 stages the gates' operands (their weights and `x`) in two halves, and seven factor records where there are
three. `limits.py k09 --max-chain 7 --pieces N` `[ESTIMATE: the block's layout, summed]`:

| Operands staged in | Rows that fit | B at 8 rows |
|---|---:|---:|
| 1 piece, as today | 3 | 167,792 |
| 2 | 6 | 118,640 |
| **4** | **8** | **92,016** |
| 8 | 8 | 78,704 |

Quarters need not change a bit. K09 adds up a gate in eight segments of `d`, each a contiguous range of columns,
and then adds the segments in order, as K10 does. A quarter is two whole segments. They can join a running sum
before the next quarter takes their place, and the table counts 512 B a row for that sum.

### 3.2 K06 and K08: what an expert batch kernel must keep (R4)

`k_expert_line` reads an expert's W2 once per route and its W1 once per three routes. R4 reads each once for all
rows. A stream's tokens must not depend on its company, so every row must keep its bits.

The model finds R4's sums equal to the line kernel's for 1 to 24 rows in K06 and 1 to 8 in K08, whoever shares
an expert `[MEASURED: CPU model]`. R4 must keep:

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

**One assumption is open.** The model takes an element of an MMA to be the same wherever its row and its column
sit. K03's batch kernel relies on that for columns. For rows nothing in the repository has tried it. The first
device test of R4 must therefore compare it with `k_expert_line` bit for bit.

### 3.3 What R4 and R6 can save

Since 4546809 a batch of four streams or more makes one draft a stream, so eight streams run 16 rows a step, not
24. `plan.py` gives the experts' bytes `[ESTIMATE: occupancy fit of byte_budget.py]`; the times of
`k_expert_line` are from the export `g4b-c8` `[MEASURED]`, of a build before its queue (a738908):

| Step | Rows | Needed, MB | Loaded, MB | Saved at most, 225 GB/s | `k_expert_line` |
|---|---:|---:|---:|---:|---:|
| 4 × 2, default | 8 | 2,482 | 3,000 | 2.3 ms | no trace |
| 4 × 3 | 12 | 3,263 | 4,340 | 4.8 ms | 17.57 ms |
| 5 × 3 | 15 | 3,669 | 5,264 | 7.1 ms | 21.47 ms |
| **8 × 2, default** | 16 | 3,690 | 5,477 | **7.9 ms** | no trace |
| 6 × 3 | 18 | 3,982 | 6,166 | 9.7 ms | 24.68 ms |
| 8 × 3 | 24 | 4,414 | 7,940 | 15.7 ms | 31.87 ms |

- **R4** is to stop "if the expert lane does not fall below 25 ms at c8 (31 ms today)". That is the 24-row step.
  At 16 rows the kernel of that trace should take about 22 ms `[ESTIMATE: between 15 and 18 rows]`, so it
  would pass without a change. Either compare at 8 × 3 rows (`--mtp-full-batch 8`), or set a limit for 8 × 2.
- **R6** is to save 1.5 ms of the head screen. At 24 rows that is there: 3.09 ms, where 3 rows take 1.24 ms on
  the same 251.7 MB. Up to 16 rows another variant runs, which takes 1.71 ms at 15 rows `[MEASURED: g4b-c8,
  h2a-c1]`. Under the default about half a millisecond is left.

### 3.4 Launches and bytes of a step

`plan.py`, for the steps the engine runs by default and the largest one. Launches are what the source does;
bytes and times are `[ESTIMATE]`s:

| Streams × rows | Launches | Weights, MB | As loaded, MB | State, MB | At 225 GB/s | Measured step |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 3 | 569 | 3,835 | 3,929 | 105 | 17.9 ms | 18.7 ms, `h2a-c1` |
| 2 × 3 | 699 | 4,722 | 5,057 | 209 | 23.4 ms | 25.5 ms, ADR-003 |
| 4 × 2 | 674 | 5,045 | 5,640 | 352 | 26.6 ms | 28.9 ms, ADR-003 |
| 8 × 2 | 795 | 6,253 | 8,312 | 704 | 40.1 ms | 44.2 ms, ADR-003 |
| 8 × 3 | 827 | 7,083 | 10,985 | 837 | 52.5 ms | 59.1 ms, ADR-003 |

- **The plan matches what ran.** Every kernel of the 1,121 steps in eight exports is where `plan.py` has it
  `[MEASURED]`. All are of earlier builds; no export of today's exists.
- **Bytes predict time.** Over ADR-003's twelve cases (2 to 8 streams, K = 1 and 2, measured before a738908),
  the bytes loaded, at 225 GB/s, are 86 to 94 % of the measured step. A straight line through them gives 5.1 ms
  per GB, off by 1.5 ms at most.
- **Re-reads seem to cost full price.** Counting each expert once, the line is off by up to 4.3 ms. This is no
  proof: 1.9 ms a row fits as well, and in these steps bytes and rows grow together. One call shows it by
  itself: since b6f4d18 a window of three rows reads `eagle` once, not twice. That is 10.9 MB less, 48 µs at
  225 GB/s `[ESTIMATE]`, and nsys saw 49 µs less (102 to 52.7, its commit message). The second draft of three or
  four streams saves as many bytes.
- **Batching K05, K11 and K12** (20abb17) took an 8 × 3 step from 1,303 launches to 827.

### 3.5 Where a step's time goes

`anatomy.py`, means over the steady steps `[MEASURED: exports of 2026-12-21 and -22]`. `g4b-c8` is of an older
build that ran K09, K11 and K12 stream by stream, so those parts are smaller today. Neither has the queue of
a738908.

| | 1 × 3 rows, `h2a-c1` | 8 × 3 rows, `g4b-c8` |
|---|---:|---:|
| Step | 18.67 ms | 61.37 ms |
| Trunk, head, drafter | 15.77, 1.29, 1.62 ms | 53.56, 3.43, 4.38 ms |
| Both lanes busy | 10.60 ms | 20.30 ms |
| Main lane alone | 7.44 ms | 23.37 ms |
| Side lane alone | 0.63 ms | 17.66 ms |
| Forks where the main lane ends last | 17 of 30 | 29 of 30 |

The largest calls, with the time on their lane and their share of the step. Time with both lanes busy counts
half to each:

| Call | 1 × 3 rows | 8 × 3 rows |
|---|---:|---:|
| Experts (K06, K08) | 7.31 ms, 21 % | 32.15 ms, 41 % |
| `wqkv_gate` (K03) | 5.23 ms, 22 % | 6.29 ms, 10 % |
| GDP (K09) | 0.44 ms, 2 % | 11.48 ms, 12 % |
| DSA (K11, K12) | 1.40 ms, 4 % | 10.02 ms, 11 % |
| Router (K05) | 2.79 ms, 7 % | 3.83 ms, 3 % |
| Head screen (K13) | 1.28 ms, 7 % | 3.38 ms, 6 % |

**"Side lane alone" is not a wait for the experts.** At eight streams `k_expert_line` accounts for 17.58 of those
17.66 ms. Its launcher sizes the grid to fill every SM, and the side lane has the higher priority, so the
mixer's next kernel finds no room. The mixer then ends last, 7.5 ms later over a step's forks. M2_NOTES §9 tried
to favour the main lane and lost, but at one stream, where the experts are far shorter. R4 would shorten this
stretch by itself.

a738908 mends the reverse, expert blocks that get their place late beside the mixer: the others now take over
their items. By its commit message that took a step of one stream from 18.85 to 18.50 ms. It gives no figure
for eight.

### 3.6 Kernels with little room left

Shared memory `[MEASURED: the launchers on the CPU, and the compiler]`:

| Launch | Takes, B | May have, B |
|---|---:|---:|
| K09, window of 4 rows | 100,016 | 101,376 |
| K13 screen, 5 to 8 and 13 to 24 rows | 99,072 to 99,456 | 101,376 |
| Draft head screen, 5 to 8 streams | 99,328 | 101,376 |
| K03 `mlp_w2`, 3 or 4 rows | 97,280 | 98,304, K03's own limit |
| `k_router_gate_rows`, `k_w2_sparse` | 49,152 | 49,152 without asking for more |

Spills, bytes per thread, stores and loads `[MEASURED: nvcc 13.0.88]`. They say nothing about time by themselves:

| Kernel | Stores | Loads | Runs in |
|---|---:|---:|---|
| `k_head_screen_rows<24,2,12>` | 432 | 312 | steps of 17 to 24 rows |
| `k_head_screen_rows<8,1,32>` | 260 | 132 | steps of 5 to 8 rows |
| `k_head_screen_rows<12,2,16>` | 248 | 164 | steps of 9 to 12 rows |
| `k_expert_gemm`, W2 and W1 | 188, 76 | 172, 44 | prefill |
| `k_linear_u4_batch<8,24>` | 40 | 64 | steps of 13 to 16 rows, the default at 8 streams |
| `k_linear_gemm`, the worst of three | 32 | 24 | prefill |
| `k_router_gate_rows`, new in 20abb17 | 12 | 16 | steps of more than 8 rows |

`k_dsa_scan<3>` and two more `k_linear_u4_batch` spill 12 bytes or less. `k_dsa_select` spills nothing, but
20abb17 took it from 40 registers to 62 and gave it a stack of 32 B.

## 4. What is still open

- **An export of today's build at eight streams.** It would confirm the plan of the batched K05, K11 and K12, of
  K09 with factor records and of K06 with its queue, and give R4 its baseline at 16 rows.
- **MMA rows.** §3.2's assumption needs the device.
- **Experts per step.** Bytes rest on a fit: 8.46 routes a row over 92 equally likely experts a layer. The real
  routing of a prompt may share more or less.
- **A budget is not a time.** Registers and spills show that a kernel changed, not what the change costs.
