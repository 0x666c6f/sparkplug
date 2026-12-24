# P4 and P5: the experts' scratch, and packed MXFP4 scales

Status: built, compiled for `sm_121a` and tested on the CPU; when this was written, **nothing here had run on a GPU.**
Since then the device tests of both have passed on a GB10, and the ring has been timed in the engine, without a gain
(§1.3). Date: 2026-12-22. Both leads are in the engine behind switches that are off by default, `--expert-ring` (P4) and
`--packed-scales` (P5). `main` stands below for the engine without them, as it was at 816f28d and 6562d82. P4 and P5 are
two leads of a performance backlog that is not in the repository. Vocabulary: [GLOSSARY.md](GLOSSARY.md). Kernels:
[CUDA_KERNELS.md](CUDA_KERNELS.md).

Tags: `[MEASURED-CPU]` a test of `tools/p4_p5_proto` or of the patched crates; `[MEASURED-COMPILE]` nvcc 13.0.88 and
ptxas; `[MEASURED: source]` somebody else's measurement; `[ROOFLINE]` bytes at 225 GB/s; `[ESTIMATE: how]`.

## In short

| Lead | Finding | What to do |
|---|---|---|
| **P4** as the backlog has it: `COMPACT_SLOT`, a 4 times smaller `W2_tmp` | `main` has this layout: `y` has one place a routing slot, not one per expert and row. There is nothing to port and nothing to save (§1.1) | nothing |
| P4, what is left in a step | 15.4% of `y` belongs to slots the router pruned, which `main` fills with zeros. Leaving them out frees no memory and saves at most 0.014 ms a step (§1.2) | keep `p4-compact.patch` (§5) out unless the GPU shows a gain |
| P4 where the scratch does *not* fit L2: prefill | The hidden activations of a pass take 640 MiB and go to DRAM and back. Through a ring they take 18 MiB: −622 MiB, and up to 140 ms of traffic less for 8,139 tokens `[ROOFLINE]` (§1.3) | measure `--expert-ring` |
| **P5** MXFP4-S2 | Exact: every exponent reads back, `h`, `y` and `out` keep their bits, KL 0. An MXFP4 expert is read with 4.14% fewer bytes (§2) | measure `--packed-scales` on recipe `mxfp4`; not worth it for W25 |
| P5's "−0.78 GiB" in the backlog | That is the size of the tables which spark.cu *adds*. Here the planes take the place of the W1 scales: 0 B more memory, 0 B of files (§2.2) | |

Both switches are off by default. Which of them stays is for the device to say (§6).

## 1. P4: the experts' scratch

A routed expert is W1 [4096, 768], an activation, and W2 [768, 4096]. Between W1 and W2 lies `h`, FP16
[slots, 4096]; between W2 and the sum over a row's experts lies `y`, FP32 [slots, 768]. A *slot* is one of the
`top_k` = 10 places a row has for its experts; the router fills 8.46 of them on average and prunes the rest.

### 1.1 The layouts

For a call of M rows whose routes name U different experts, route i = (row t, expert u, slot s):

| Layout | Place of a route in `y` | Bytes of `y` | Who |
|---|---|---|---|
| by expert and row | u · M<sub>max</sub> + t | U<sub>max</sub> · M<sub>max</sub> · 768 · 4 | spark.cu v7, `COMPACT_SLOT = false` |
| by slot | t · top_k + s | M · top_k · 768 · 4 | spark.cu v7, `COMPACT_SLOT = true`; **sparkplug's `main`** |
| by entry | i, in the order of the router's record | (number of routes) · 768 · 4 | variant A, §1.2 |

The first is M<sub>max</sub> times the second, because U<sub>max</sub> = M · top_k. That is the "4×" of the
backlog: spark.cu's largest step has four rows, 480 KiB against 120 KiB. `main` never had the first layout.

| Step | Rows | Slots | `y` by expert and row, B | `y` by slot, B (`main`) | Saved, B | Smaller | … by entry (variant A), B | `h`, B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| the reference's largest step | 4 | 40 | 491,520 | 122,880 | 368,640 | 4 × | 103,956 | 327,680 |
| c4 | 8 | 80 | 1,966,080 | 245,760 | 1,720,320 | 8 × | 207,913 | 655,360 |
| c8, and each of c16's two programs | 16 | 160 | 7,864,320 | 491,520 | 7,372,800 | 16 × | 415,826 | 1,310,720 |
| c8, `--mtp-full-batch 8` | 24 | 240 | 17,694,720 | 737,280 | 16,957,440 | 24 × | 623,739 | 1,966,080 |

"Saved" is what `main` saves today against the reference's older layout, not a new gain. The step's scratch is shared by
all layers and by c16's two programs, which take turns. (Since c533a09 c16 is one program of up to 32 rows; the tables
here count the two of before.) At 24 rows `h` and `y` are 2.7 MB of a 24 MiB L2.

**The layout can be shared with spark.cu, its loop cannot.** spark.cu adds a row's experts in the order of the
experts' numbers, sparkplug in the order of the slots, that is by falling router score. FP32 sums depend on the
order: taking over the reference's loop would change 1,704 of 2,240 rows `[MEASURED-CPU: p4_layouts]`.

### 1.2 Variant A: by entry (`p4-compact.patch`, not recommended)

W1 and W2 write route i to place i. Before the first write, W1's block 0 fills a map `entry_of[t · top_k + s]`
with the route of each slot, or −1. The reduction (`k_expert_gather`) reads a row's places through that map, *in the
order of the slots*, so its sums are `main`'s.

It writes 15.4% less of `y`: `main`'s reduction fills the slots without a route with zeros, 37,847 B a layer at 8
rows. In `h` those slots are not touched today either. It allocates as much as before, since a step may use every slot.
If all of those zeros went to DRAM, a step of 24 rows would gain 0.014 ms `[ROOFLINE]`, so expect no difference. The
price is a second reduction kernel, an indirection, and two registers more in `k_expert_batch_w1`, which fills the
map: 74 instead of `main`'s 72 `[MEASURED-COMPILE]` (§3). The routes of an expert that is not there get no entry,
since no kernel writes their `y`; `main` leaves such a slot out too.
The patch is complete and tested, behind `SPK_K06_COMPACT`: with 0 the machine code of both files is `main`'s
`[MEASURED-COMPILE]`. With 1, `tests/experts.rs` may no longer compare `y` slot by slot.

### 1.3 Variant C: prefill through a ring (`kernels/k07_ring.cu`, `--expert-ring`)

`k_expert_gemm` runs W1 for all routes of a pass and then W2. `h` is 8 KB a route in between:

| Rows of the pass | `h` with a slot a route, B | `h` through the ring, B | `h` written a layer, MB | Written and read a pass, GB | ms at 225 GB/s |
|---:|---:|---:|---:|---:|---:|
| 5,960 | 488,243,200 | 18,874,368 | 413 | 23.1 | 103 |
| 8,139 | 666,746,880 | 18,874,368 | 564 | 31.6 | 140 |
| 8,192 | 671,088,640 | 18,874,368 | 568 | 31.8 | 141 |

That is about as much as the expert weights such a pass reads, 25.4 GB. Today G-P1 (5,960 tokens) takes 1,624 ms and
G-P2 (8,139 tokens) 2,235 ms `[MEASURED: M2_NOTES.md §1 at 9563432, on 6562d82]`.

**On the device.** The ring has made no pass faster so far `[MEASURED: bench prefill, two runs of three passes each, in
turn with the engine without it]`. Beside the kernels of 48252ffb38, at a load of 20 to 60, a pass took 1 to 2 % fewer SM
cycles with it, which is less than its runs differed. Since #121 a pass takes a fifth less time without the ring:
`k_expert_gemm` now asks for a window of `h` in L2 before it computes over it, among other things. Beside that the ring
takes 3 to 4 % more cycles.

**The ring.** One grid runs both stages. A *chunk* is up to 96 routes of one expert, and `h` has room for 24 chunks:
24 × 96 × 8,192 = 18,874,368 B, which fits L2 (25,165,824 B). The engine allocates whole rows, 231 of them:
18,923,520 B instead of 671,088,640 B, that is −652,165,120 B or 622 MiB.

- *Items.* 24 tiles of 16 output rows, one a warp, for all routes of a chunk; the block stages 256 columns at a
  time. W1 of a chunk is 11 items, W2 is 2. Blocks (one an SM, 768 threads) take items in order from a counter:
  first 16 items that mark every slot of `y` as empty, then in step j the W1 items of chunk j and the W2
  items of chunk j − 4.
- *Rule 1.* W2 of chunk c starts when all 11 W1 items of c have written: `full[c mod 24] ≥ 11 · (⌊c / 24⌋ + 1)`.
- *Rule 2.* W1 of chunk c writes when both W2 items of chunk c − 24 have read: `free[c mod 24] ≥ 2 · ⌊c / 24⌋`.
- *Rule 3.* W2 of the first lap also waits for the 16 marks.
- *No deadlock.* An item waits only for items before it in the queue. Take the first unfinished item: a block has it in
  hand, since a block takes its items in order and finishes one before it begins the next, and all it waits for is
  done. This holds for any number of resident blocks, and although a block takes its next item early.
- *Order in memory.* A block writes `h`, every thread executes `__threadfence()`, then a barrier, then one thread adds
  to the count. A waiting block reads the count, then a barrier, then every thread executes `__threadfence()`. Were
  the reader's fence before the writer's in the order of all fences, the count would have been read before it was
  written. So it comes after, and the data with it. (PTX ISA 9.5: §8.9.3 orders every pair of such fences, §8.9.4 lets
  barriers synchronise, §8.10.6 forbids a read to see a write it precedes, and by §8.9.1.1 the loads of a `cp.async`
  come after the thread's earlier instructions.) The fence also empties the SM's L1 (`MEMBAR.SC.GPU`, `CCTL.IVALL`
  `[MEASURED-COMPILE]`), where a line of the place's last tenant could be left. The machine code has loads, stores,
  fences, barriers and counts in this order at all three waits and all three counts `[MEASURED-COMPILE: the SASS]`.
- *State.* 208 bytes behind the line kernels' counters. They are zero before a launch, and the last block out sets
  them back to zero. A block fences before it signs out: its last count is an add whose result nobody takes, and if
  that came after the zeros, the next launch would begin with a false count. At start-up the runtime zeroes them on
  the launches' stream and waits for that. The line kernels' counters used to be zeroed on the default stream, which
  nothing orders before the first launch; loading the weights lay in between, so no harm is known. They now go the
  same way.
- *Same bits.* The MMAs, their columns and the order of the sums are `k_expert_gemm`'s; so are `y` and `out`, provided
  that an element of an MMA does not depend on the place of its row or column. `k06_batch.cu` relies on the same, and
  `tests/experts.rs` checks it on the device. `h` cannot be compared: it holds the last 24 chunks.

**What to expect.** At most the 103 and 140 ms of the table. `[ESTIMATE: 60–120 ms of G-P2]`: the traffic does not
vanish wholly, because the weights stream through the same L2 (their loads carry the evict-first hint), and blocks may
wait for one another. If the ring is not faster, the 622 MiB alone may still be worth it where memory is short.

**Limits.** W25 records of [4096, 768] only. A pass of up to 231 rows keeps a slot for every route and runs as today.

**Not built: waves (variant B).** `h` by entry in four waves, 640 → 160 MiB, with the kernels as they are and about
0.3% more prefill time `[ESTIMATE: three more pairs of launches a layer]`. It saves memory and no traffic. It would
serve recipe `mxfp4`, which the ring does not take.

## 2. P5: packed scales (MXFP4-S2)

An MXFP4 expert is 3,342,336 B: E2M1 codes, 3,145,728 B, and an E8M0 exponent byte per 32 columns, 196,608 B. The
exponents of a row are close to one another. Where they lie within 3 of the row's least, that minimum and two bits a
group say the same.

### 2.1 The packing

ADR-013 §4, unchanged. All numbers are little-endian. e<sub>g</sub> is the exponent byte of group g, lo the least of the row.

| | W1 row, 24 groups → 8 B | W2 row, 128 groups → 33 B |
|---|---|---|
| Packed if | max − lo ≤ 3 | max − lo ≤ 3 and lo ≠ 255 |
| Base | bits 0–7: lo | a byte: lo |
| Deltas e<sub>g</sub> − lo | bits 8 + 2g and 9 + 2g | byte l = d<sub>l</sub> + 4 d<sub>l+32</sub> + 16 d<sub>l+64</sub> + 64 d<sub>l+96</sub>, l = 0 … 31 |
| "Far" (the exact fallback) | bit 56 alone | base = 255, deltas 0 |
| Bits left | 57–63: zero | |

Reading back is lo + delta, an integer addition: the byte is the checkpoint's byte, and the scale 2<sup>e−127</sup>
with it. (255 is NaN and 0 is 2<sup>−127</sup>, as in `main`. spark.cu makes +∞ of 255.)

### 2.2 Where the planes live

ADR-013 put the table into a new weight format, 22, and rejected deriving it at load, because that would allocate
0.86 GB and break the zero-copy load. Here no file was to change. Both objections go away if the planes
**take the place of the W1 scales**, which nobody reads any more. An S2 plane is as large as a W1 scale plane,
98,304 B:

| Offset | Bytes | What |
|---:|---:|---|
| 0 | 32,768 | W1: a word a row |
| 32,768 | 768 | W2: a base a row |
| 33,536 | 24,576 | W2: 32 delta bytes a row |
| 58,112 | 40,176 | the original exponents of W1's far rows, 24 B each, room for 1,674 rows |
| 98,288 | 16 | unused |

- A far W1 row's word has the row's place in that list in its low half (ADR-013 and spark.cu have zero there). A
  far W2 row's exponents are where they were: W2's scale plane stays.
- An expert with more than 1,674 far W1 rows of 4,096 has no room. Then the whole tensor stays as it is.
- **Memory:** 0 B more. Packing needs an image of 512 × 98,304 B = 50.3 MB, once, and frees it.
  spark.cu keeps its tables beside the experts: 28 × 512 × 58,112 B = 0.776 GiB *more* (its "0.78 GiB").
- **Files:** none, and the artifact does not change. Packing runs when the engine starts and reads the scales of
  29 × 512 experts twice (once to check): 2 × 2.92 GB, about 26 ms `[ROOFLINE]`.
- **Needs private copies**, i.e. residency `device`, the default. A mapped artifact is never written to; the switch
  then does nothing, and its log line has `packed=0`. The copies no longer have the CRC32C of the artifact's sections,
  which the loader has checked before.
- **Beside format 22.** The crate `sparkplug-mxfp4s2` is the ADR's CPU half: it writes and checks records of format 22,
  and the reader of EAGLE-3 drafters uses it. `--packed-scales` needs nothing of it. Only tensors of format `MXFP4`
  are packed. A record of format 22 is an MXFP4 record with the same table behind it, 61,440 B more in the file and in
  memory, and K08 reads it with the same kernels (§2.3): `aux` is then the table's place in a record. It still has W1's
  scale plane, so its far W1 rows are read from there, and their words have zero in the low half. If P5 passes, the
  ADR's decision 3, format 22 for every MXFP4 tensor, is no longer needed for K08.
- **Dropping W1's and W2's scale planes from the records** would free 138,496 B an expert, 1.85 GiB over 28 layers.
  That needs another record layout in memory and therefore a loader that copies parts of records. Not built; worth it
  only if §6 shows that nearly all rows are packed.

`SpkWeight.aux`, which is 0 for every MXFP4 tensor today, says where the planes are: 0 nowhere; the address of
the first record's W1 scales, in place; anything else, side by side in a buffer. Packing goes
`spk_rt_s2_pack` → every exponent is read back through the packed form and compared → only then are the planes
installed.

### 2.3 The kernels (`kernels/k08_s2.cu`)

- `k_s2_line<FMT, STAGE, EP>`, a step's rows (up to 16): `k_expert_line` with other scale loads. A warp held three (W1)
  or four (W2) lines of scales; now it holds one.
- `k_s2_wide<FMT, STAGE>`, more rows and prefill: `k_expert<MXFP4, STAGE, 4>` with other scale loads.
- `FMT` says where W1's far rows are: 1, in the plane's own list (§2.2); 2, in the scale plane of a record of format 22.
  W2's far rows are in its scale plane either way, so W2 has one kernel of each, with `FMT` 1.
- `k_s2_pack` and `k_s2_check`, one block an expert.

The MMAs, the sums and their order are those of the kernels they stand for. That matters: the line kernel and
`k_expert` add up in different orders, so S2 keeps, for each number of rows, the bits that this number of rows had.

### 2.4 What it saves

| Format | Codes, B | Scales read, B | Expert, B | Bits a weight | Against MXFP4 |
|---|---:|---:|---:|---:|---:|
| W25 | 1,572,864 | 196,608 | 1,769,472 | 2.250 | −1,572,864 (−47.06%) |
| MXFP4 | 3,145,728 | 196,608 | 3,342,336 | 4.250 |  |
| MXFP4-S2 | 3,145,728 | 58,112 | 3,203,840 | 4.074 | −138,496 (−4.14%) |
| NVFP4 | 3,145,728 | 393,216 | 3,538,944 | 4.500 | +196,608 (+5.88%) |

| Step: streams × rows | Experts a layer | W25, MB | MXFP4, MB | MXFP4-S2, MB | NVFP4, MB | S2 saves, MB | ms at 225 GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| c1, K = 2: 1 × 3 | 19.3 counted | 956 | 1,806 | 1,731 | 1,912 | 74.8 | 0.33 |
| c4, K = 1: 4 × 2 | 47.8 fit | 2,371 | 4,478 | 4,292 | 4,741 | 185.6 | 0.82 |
| c8, K = 1: 8 × 2, and each of c16's two programs | 75.2 counted | 3,726 | 7,038 | 6,746 | 7,452 | 291.6 | 1.30 |
| c8, `--mtp-full-batch 8`: 8 × 3 | 89.4 fit | 4,431 | 8,370 | 8,024 | 8,863 | 346.8 | 1.54 |
| a prefill pass that needs every expert | 512 | 25,367 | 47,916 | 45,930 | 50,734 | 1,985.5 | 8.82 |

The bytes of an expert are exact. How many different experts a layer reads was counted on real text for two of the
steps `[MEASURED: KERNEL_LAB.md §3.4]`; the other two are that section's fit
`[ESTIMATE: a row picks 8.46 experts, the rows of one text from 55 likely ones, those of all texts from 112]`. Every
stream has a text of its own. The columns compare the trunk in each format. `tools/p4_p5_proto/savings.py` prints all
tables of this document and checks them against it.

- **Recipe `mxfp4`:** the whole trunk gains, 0.33 ms a step at c1, about 1.6% of the bytes of such a step
  `[ESTIMATE: 3.8 GB a step with W25, M2_NOTES.md §14, and 850 MB more for MXFP4]`. The drafter adds 10 routes ×
  138,496 B = 1.4 MB a draft. Even so a step reads 775 MB more from its experts than one of recipe W25. Far rows are
  read twice, as a word and as bytes: with 15% of them the saving is 3.24% instead of 4.14%, and 1.88% in format 22,
  where a far row of W1 brings a line of 128 B for its 24 B `[MEASURED-CPU: the lines the kernels read]`.
  **2026-12-24:** these figures are for kernels that read whole experts. A step now skips the nine in ten columns of W2
  whose activation is zero, which made the recipe 15 % faster at c1 and 30 % at c8 `[MEASURED: CUDA_KERNELS.md K08]`. A tensor
  that `--packed-scales` packs stays by row and does without that, for a saving of 1.6% of the bytes.
- **Recipe W25** (`w25-int4-mxfp8`): S2 does not apply to the trunk. Its scales are FP16 with mantissas, not powers of
  two. Only the drafter's experts are MXFP4: 2.77 MB or 0.012 ms of a K = 2 step. Not worth switching on.
- **NVFP4:** its scales are E4M3 per 16 columns, and one FP32 a matrix, which the table leaves out. A base and two
  bits cannot hold their mantissas, so S2 as it is would not be exact. An exact cousin (a base exponent, two bits of
  exponent and the three of the mantissa a group) would save the same 138,496 B, 3.91% `[ESTIMATE: arithmetic]`.
  That was not built. sparkplug had no NVFP4 reader then; since 3559d50 recipe `nvfp4` keeps the experts of Qwen4 in
  that format ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §6.11), on the reference backend only.

### 2.5 What nobody knows yet

**How many rows are far in the real model** (gate G-MX2 of ADR-013: ≥ 99.9% packed). Nobody has counted them in the
checkpoint or in an artifact. spark.cu reports 99.9918% of 564,224 rows, which is 116
experts of 14,848 `[MEASURED: spark.cu's README, b4737c7]`. The engine now measures it: with `--packed-scales` it logs
the far rows of W1 and W2, over all experts and in the worst one, at start-up.

## 3. The compiler's report

`nvcc -c -arch=sm_121a -O3 -std=c++17 -Xptxas -v`, CUDA 13.0.88, `[MEASURED-COMPILE]`. The whole report, with all of
`main`'s expert kernels, is `tools/p4_p5_proto/compile.txt`; `proto.py compile` makes it.

| New kernel | Registers | Stack, B | Spill stores / loads, B | In place of | Registers | Stack, B | Spill stores / loads, B |
|---|---:|---:|---:|---|---:|---:|---:|
| `k_s2_line<1,1,1>` (W1, one row) | 40 | 0 | 0 / 0 | `k_expert_line<1,1,1,1>` | 40 | 0 | 0 / 0 |
| `k_s2_line<1,1,3>` (W1, 2 to 16 rows) | 47 | 0 | 0 / 0 | `k_expert_line<1,1,3,1>` | 48 | 0 | 0 / 0 |
| `k_s2_line<1,2,1>` (W2) | 40 | 0 | 0 / 0 | `k_expert_line<1,2,1,1>` | 40 | 0 | 0 / 0 |
| `k_s2_wide<1,1>` | 70 | 0 | 0 / 0 | `k_expert<1,1,4>` | 68 | 0 | 0 / 0 |
| `k_s2_wide<1,2>` | 70 | 0 | 0 / 0 | `k_expert<1,2,4>` | 80 | 0 | 0 / 0 |
| `k_s2_line<2,1,1>` (format 22) | 40 | 0 | 0 / 0 | `k_expert_line<1,1,1,1>` | 40 | 0 | 0 / 0 |
| `k_s2_line<2,1,3>` (format 22) | 47 | 0 | 0 / 0 | `k_expert_line<1,1,3,1>` | 48 | 0 | 0 / 0 |
| `k_s2_wide<2,1>` (format 22) | 70 | 0 | 0 / 0 | `k_expert<1,1,4>` | 68 | 0 | 0 / 0 |
| `k_s2_pack` | 64 | 0 | 0 / 0 | | | | |
| `k_s2_check` | 39 | 0 | 0 / 0 | | | | |
| `k_expert_ring` | 80 | 56 | 112 / 80 | `k_expert_gemm<1,1,256,1>` and | 80 | 40 | 76 / 44 |
| | | | | `k_expert_gemm<2,2,256,1>` | 80 | 48 | 188 / 172 |
| `k_expert_gather` (variant A) | 40 | 0 | 0 / 0 | `k_expert_reduce` | 64 | 0 | 0 / 0 |
| `k_expert_batch_w1` (variant A) | 74 | 0 | 0 / 0 | `k_expert_batch_w1` | 72 | 0 | 0 / 0 |
| `k_expert_line<1,2,1,1>` (variant A) | 42 | 0 | 0 / 0 | `k_expert_line<1,2,1,1>` | 40 | 0 | 0 / 0 |

- (Since #121 `k_expert_gemm` spills 72 / 40 in W1 and 52 / 36 in W2, with 40 and 24 B of stack.)
- No new kernel of a step spills. The ring does, less than the two kernels it stands for together did: 768 threads a block
  leave a thread 80 registers. What it spills are the offsets of its routes, read back once a window of 256 columns. The
  loops around the MMAs have no spill instruction `[MEASURED-COMPILE: the SASS]`.
- The lint of `build.rs` (a 32-bit uniform LEA used as an address) finds nothing in any object.
- The hooks change no figure of `main`'s 25 expert kernels.
- W1 of one row takes 40 registers in format 22 as well, so an SM holds twelve of its blocks, as with planes made at
  load `[ESTIMATE: 65,536 registers, 128 threads a block]`. It took 48, room for ten, while every load made an eviction
  policy of its own. Eight other ways to write the far rows' address did not change that; one policy for the whole
  kernel did (ADR-013 §8.6).
- Shared memory of a block: `k_expert_ring` 80,912 B with 512 experts; the S2 kernels as much as those they stand for
  (2,144 to 9,616 B in a step of 1 to 16 rows).

## 4. The checks

`tools/p4_p5_proto/README.md` says how to run them. The kernels run on the CPU: `emu/transpile.py` turns a `.cu` into
C++, and `emu/` runs its threads as fibers, with warps, shuffles, barriers, `cp.async` and MMAs. The scripts have tests
of their own: `test_proto.py`, `test_savings.py` and `test_transpile.py`.

| Test | What it went through `[MEASURED-CPU]` | Result |
|---|---|---|
| `s2_exhaustive` | the decision "packed or far" for all 32,896 pairs of a least and a greatest exponent wherever they stand (18,164,736 rows of W1; for W2 the spans 3 and 4 wherever they stand, 8,466,461 rows); every delta of every group at every base between neighbours of 0 and of 3 (308,560 rows); 200,000 random rows of each matrix | every exponent reads back or its row is marked; byte for byte the table of ADR-013's own code (`scales.rs` in `sparkplug-mxfp4s2`) |
| | the scale of all 256 exponents, and 331,776 products with a sum of MMAs | the number `main` has, fused into the sum or not |
| `s2_kernels` | 1, 2, 3, 4, 8, 16, 17 and 24 rows × experts with 0, 19 and 37% far rows × 3 rounding rules; planes in place, beside, and in records of format 22; the original bytes of packed rows overwritten; routes outside the window | `h`, `y` and `out` bit for bit `main`'s. **KL(main ‖ S2) = 0.00000, exactly 0**, between next-token distributions made from both outputs; without the far rows' own bytes it would be 1.25 |
| | 1,862 far rows of W1 in one expert | not usable, and nothing is installed |
| | bytes read, by line | 3,203,840 an expert instead of 3,342,336 (−4.14%); with 15% far rows −3.24%, and −1.88% in format 22 |
| | 3 and 17 rows with slots in `h` for one row less | an error, and nothing is written |
| | format 22 off a line boundary, and experts [2048, 256], with garbage where the packed scales are | `h`, `y` and `out` bit for bit `main`'s |
| | format 22 with another offset, stride or size, or handed to K07 | an error, and nothing is written |
| `s2_grid` | 17, 24 and 70 rows, with `s2-prefill-grid.patch` (§5) | `main`'s bits again, and W1 and W2 in no more blocks than the SMs hold at once |
| `p4_layouts` | 240 random routings, 2,240 rows, 13,907 routes, four layouts of `y` | one sum for all of them, bit for bit; another order of adding changes 1,704 rows |
| `p4_compact` | 42 step calls of 1 to 24 rows, W25 and MXFP4, 915 routes in 1,548 slots | `out` bit for bit, `h` and `y` of each route too, KL exactly 0 |
| `p4_ring`, `p4_ring3`, `p4_ring1` | rings of 24, 3 and 1 places: chunks at their limits, empty groups, more than one lap; 1 to 7 blocks, also with only 2 of 6 resident; blocks that fall behind at random; 3 rounding rules; every call twice | `y` and `out` bit for bit `main`'s, the state back at zero |
| | K06, K07 and K08, 3 to 240 rows, with too few slots in `h` for a kernel that keeps every route, and for the ring | an error, and nothing is written |
| `p4_order` | the ring's waits, counts and fences, read from the kernel's text, in *every* order in which ten small rings (1 to 3 blocks, 1 or 2 places) can run where a thread's writes come out late and in any order, a read may give any value since the thread's last fence, and not every block is resident: 6.5 million states | W2 reads its chunk and nothing else, no sum in `y` is lost, the counters end at zero, and some block can always go on |
| `emulator` | a diverged warp, a write past shared memory or a buffer, a load off its boundary, data used before `cp.async` is done, a missing barrier, a stack that overflows; a launch with more threads or shared memory than the device takes or the kernel may have | each is seen, for its own reason |
| | `main`'s kernels against the plain definition of an expert | within 1.7e-3 (BF16) |
| `proto.py mutants` | 32 kernels with one bug each: 16 of S2, 3 of variant A, 13 of the ring | all 32 are caught |

**The crates** `[MEASURED-CPU]`. With both leads the stages fmt, clippy, cuda, kernels and sdk of `tools/ci/ci.sh
--no-model-files` pass. In its stage `test` 3,162 tests passed and one failed on a busy machine, which has no part in
this: `a_row_is_sampled_in_less_time_from_its_candidates` of the grammar crate took 2.0004 ms and may take 2. nvcc
builds the crates `[MEASURED-COMPILE]`. The device tests are type-checked and linked; they have not run.

`KL` is taken between two softmax distributions over a random read-out of both outputs. Since the outputs are the same
bits, any function of them is the same; the figure is there because the lead asked for one.

**What the emulator cannot show.** Time and caches; how the tensor core rounds (it has three rounding rules, and
equality holds under each of them); and the order in which one block's writes reach another, since its memory is
sequentially consistent. For the ring, `p4_order` stands in for the last.

## 5. In the engine

The kernels are `kernels/k07_ring.cu` and `kernels/k08_s2.cu` of `crates/sparkplug-cuda`, the same files as in
`tools/p4_p5_proto/kernels`. Two patches in `tools/p4_p5_proto/patches` are not applied: `p4-compact.patch` (§1.2), and
`s2-prefill-grid.patch`, which goes with `k08-prefill-grid.patch` (below).

- **P5.** `Backend::s2_pack(experts, image, install)` (default: "not me"), `BoundArch::pack_scales`, called once at
  start-up and only for residency `device`; `EngineConfig::packed_scales`; `EngineStats::packed_scales`;
  `--packed-scales` / `SPARKPLUG_PACKED_SCALES`. The reference backend refuses an `MXFP4` tensor with `aux ≠ 0`.
  `sparkplug_s2.h` was new; no struct of `sparkplug_cuda.h` changed and its ABI version stayed 1.
- **Format 22** needs no switch: the format of a tensor says it. K08 of both backends takes it, and L4 with it. No
  program asks for it yet: `HybridArch::required_tensors` accepts `W25Q2` and `MXFP4` experts only (ADR-013 §8.5).
- **P4.** `Backend::expert_ring()` says how many slots a ring needs and for which experts; `ModelArch::plan_for_ring`
  shrinks `moe_h` to that, but never below a step's rows; `EngineConfig::expert_ring`; `--expert-ring` /
  `SPARKPLUG_EXPERT_RING`. A pass with more rows than `moe_h` has slots for says so through
  `SpkExpertArgs::chunk_rows`, a field that exists and until now always was `rows`. That is what makes K07 take the
  ring.
- With both switches off no launch changes; `k06_batch.cu` and the kernels of `k06_experts.cu` were not touched.
  P5's hook is two lines of `k06_experts.cu`, and format 22 took some more there and in `expert_stages`
  (`k06_experts.cuh`); P4's is four at the top of `launch_experts`, with seven lines of declarations in
  `k06_experts.cuh`.
- K06 and K08 write a slot of `h` for every route, and used not to look at `chunk_rows`. Now that it can be
  less than `rows`, they refuse such a call instead of writing behind `h`, and so does the reference backend, so that a
  CPU test would see one. The engine makes none: a step's rows always have their slots, and only recipes whose trunk is
  W25 shrink `h`. This and the start-up zeroing of §1.3 are the only changes that hold with the switches off.
- The memory plan knows the ring: the check `serve` makes before it loads the weights and
  `sparkplug_memory_plan_bytes` count the scratch that the engine then takes. `sparkplug doctor` makes no device and
  goes by `sparkplug_cuda::EXPERT_RING`, which is what the CUDA backend answers `expert_ring()` with. (Until
  2026-12-23 the plan left the ring out and had 622 MiB too much.)

**Beside the patches of [P1_P2_P3_PREP.md](P1_P2_P3_PREP.md)**, in `crates/sparkplug-cuda/prototypes/patches`. All of
them and both leads went onto 6562d82 together, in either order, and gave one tree. It passed clippy, the type check of
the `cuda` code and the tests of core and models `[MEASURED-CPU]`, and nvcc built it `[MEASURED-COMPILE]`. Three things
to know when measuring:

- `k06-w2-no-spill.patch` makes `k_expert_gemm` faster, which the ring replaces in long passes. If it goes in, it is the
  baseline for the ring.
- `k08-prefill-grid.patch` launches fewer blocks for K08 above 16 rows. If it goes in, take
  `s2-prefill-grid.patch` too: otherwise packed and unpacked scales are compared on two different grids.
- P1 would compute K08's prefill with other MMAs and so with other bits. The kernels here have the bits of today's
  K08 and would have to follow.

## 6. What to measure on the GPU

Parity first, then time, one switch after the other. For times, run with and without the switch in turn, at least four
rounds, and compare medians; on a calm host, with nobody else on the GPU. Several streams need distinct prompts.
`$W` is the artifact of recipe `w25-int4-mxfp8`, `$M` one of recipe `mxfp4`, `prompt0.txt` the baseline's c1 prompt
([M2_NOTES.md](M2_NOTES.md)). `--gate` reports "not judged" when a switch is on: compare the figures by hand.

### 6.1 The kernels on the device

```sh
export CUDA_HOME=/usr/local/cuda-13.0
cargo build --release -p sparkplug-cli --features cuda && cargo build --release -p prod-bench     # for 6.2 and 6.3
cargo test --release -p sparkplug-cuda --features cuda      # everything, with the files of the two leads
for i in $(seq 25); do                                      # 2,500 passes: the ring's blocks meet differently each time
  cargo test --release -p sparkplug-cuda --features cuda --test expert_ring || break
done
SPARKPLUG_NO_PDL=1 cargo test --release -p sparkplug-cuda --features cuda --test expert_ring --test packed_scales
```

| Gate | Passes if | If not |
|---|---|---|
| K-1 | `tests/experts.rs` and all others give what they gave before | a hook is wrong: stop |
| K-2 | `packed_scales`: `h`, `y`, `out` bit for bit, planes beside, in place and in format 22, 1 to 24 rows and 120 | P5 stops here |
| K-3 | `expert_ring`: `y` and `out` bit for bit in every one of the 25 runs, nothing written behind the ring | P4 stops here. One failure in 25 runs is a failure: it means §1.3's order in memory does not hold |
| K-4 | without a switch: G-X1 with 32 of 32, and the rates of the last commit without the two leads, measured in turn with the commands of §6.2 on `$W` | something is not behind its switch: stop |

**What K-4 should find.** In G-D1's protocol 6562d82 made 118.0 tok/s including TTFT
`[MEASURED: M2_NOTES.md §14 at 9563432]`. With prod-bench's suite prompts and a server of eight slots, the default, it
made 250.1 and 251.8 at c4 and 345.7 and 347.5 at c8 in two series
`[MEASURED: PERF_LEDGER.md]`. The 258.6 and 362.3 of M2_NOTES.md §14 come from another
client and another protocol: beside them, prod-bench would seem to have lost 3 to 5%.

**K-3 can refute the ring's order in memory, but not prove it.** On this machine a stress test of K03 also passed with
every fence taken out (M2_NOTES.md §14). The ring rests on the argument in §1.3 and on `p4_order`, whose machine is
weaker than the GB10 but is a model: its writes reach all blocks at once. The test has earned its place. The first
version of the kernel had no fence before a block signs out; it passed every test in the emulator, and only `p4_order`
shows the false count that could follow. One formal point stays: `await` reads a count with a volatile load, which PTX
defines and CUDA's C++ memory model does not.

**The switch stays off until a person has reviewed the order in memory:** `await`, `announce` and the end of
`k_expert_ring`. So far two AI agents have read it, the one that wrote it and one that was given the code without the
argument of §1.3. The second found the order sound, and the gap at start-up that §1.3 describes.

### 6.2 P5: `--packed-scales`

```sh
SPK_TIME_FAR=0 cargo test --release -p sparkplug-cuda --features cuda --test packed_scales -- --ignored --nocapture
RUN="target/release/sparkplug run $M --temperature 0 --max-tokens 256 --prompt-file prompt0.txt --json"
$RUN > plain.json;  $RUN --packed-scales > packed.json     # logs "expert scales packed", w1_far_rows, w2_far_rows
diff <(jq -c .token_ids plain.json) <(jq -c .token_ids packed.json) && echo same tokens
target/release/sparkplug bench $M --suite exactness --packed-scales
target/release/sparkplug bench $M --suite decode --mtp-k 2 --warm-passes 5 --prompt-file prompt0.txt [--packed-scales]
target/release/sparkplug serve $M --max-concurrency 16 [--packed-scales]           # one server at a time; against it:
target/release/prod-bench decode --url http://127.0.0.1:8000 --prompts suite --concurrency 4,8,16
```

| Gate | Passes if |
|---|---|
| T-1 (a call alone) | packed is not slower at any number of rows, and at 3 rows at least 2.1% faster (half of the bytes' 4.14%). The last column is format 22 |
| G-MX2 | the log's `packed` equals its `tensors`, so no expert has more than 1,674 far rows in W1; and the far rows are at most 0.1% of 72,220,672 (29 × 512 × 4,864). If they are more, repeat T-1 with `SPK_TIME_FAR` at their share in whole percent |
| G-X1 | 32 of 32 prompts identical; and `same tokens` above |
| G-MX3 | the K = 2 step at c1 is at least 0.17 ms shorter (ITL p50), half of what its bytes promise. The ADR says 0.19, with 22.2 experts a layer instead of the 19.3 counted since |
| c4, c8, c16 | not slower; at most 0.8 ms at c4 and 1.3 ms at c8 `[ROOFLINE]` |

Without an artifact of recipe `mxfp4`, stop after T-1: on `$W` only the drafter gains, 0.012 ms a step, which no run
can show.

### 6.3 P4: `--expert-ring`

```sh
cargo test --release -p sparkplug-cuda --features cuda --test expert_ring -- --ignored --nocapture      # ms a block
RUN="target/release/sparkplug run $W --temperature 0 --max-tokens 64 --prompt-file prompt0.txt --json"
$RUN > kept.json;  $RUN --expert-ring > ring.json
diff <(jq -c .token_ids kept.json) <(jq -c .token_ids ring.json) && echo same tokens
target/release/sparkplug bench $W --suite exactness --expert-ring
target/release/sparkplug bench $W --suite prefill --warm-passes 4 [--expert-ring]
```

| Gate | Passes if |
|---|---|
| T-2 (a block alone) | through the ring is faster at 5,960 and 8,139 rows. At 512 and 2,048 it may be even |
| G-X1 | 32 of 32; and `same tokens` above |
| G-P1, G-P2 | ≤ 1.703 s and ≤ 2.325 s with the switch (today 1.624 and 2.235 s `[MEASURED: M2_NOTES.md §1 at 9563432]`) |
| To be the default | G-P2's median falls by more than its runs differ: 14 ms on a calm host (2.226 to 2.240 s), 61 ms on a busier one (e9a437f) |
| Memory | the process takes 622 MiB less on the device |

If T-2 shows no gain, try other shapes before giving up. Up to 24 places they need no change of a file:
`SPARKPLUG_NVCC_FLAGS="-DSPK_K07_RING=16 -DSPK_K07_LAG=3"` uses 12.6 MB of the 18.9 MB the engine allocates, and
`-DSPK_K07_LAG=6` lets W2 follow later. Both compile to the registers and spills of §3 `[MEASURED-COMPILE]`. More places
also need `slots` in `expert_ring()` of `crates/sparkplug-cuda/src/lib.rs` raised; until then a call fails and says so.
Then repeat K-3. `SPARKPLUG_KERNEL_TRACE=1` gives the time by kernel.

### 6.4 What follows from it

| Result | Then |
|---|---|
| P5 passes on `$M`, against the kernels that read W2 by column (the default since 2026-12-24, §2.4) | make `--packed-scales` the default for recipe `mxfp4`, leave W25 as it is, and amend decision 3 of ADR-013; then think about dropping the planes (§2.2) |
| P5: many far rows | the saving shrinks in proportion (4.14% → 3.24% at 15%); above 1,674 rows in one expert nothing is packed |
| Ring faster | make it the default for recipe `w25-int4-mxfp8`, once a person has reviewed it (§6.1) |
| Ring even | keep the switch for small memory |
| Ring slower | take the ring out again; nothing else depends on it. Keep the start-up fix in `rt.cpp` (§1.3) |
