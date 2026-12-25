# ADR-018: 4-bit routed experts by default, 2.25-bit ones as the option

**Status:** accepted (2026-12-25). It changes the default of
[ADR-004](ADR-004-w25-int4-mxfp8-quantization-recipe.md) and nothing else of it.

The default recipe for NemoChonk-Nano is `mxfp4`. It keeps the routed experts as the released checkpoint has them, at
4.25 bits per weight. `w25-int4-mxfp8`, with the routed experts at 2.25 bits, stays fully supported: it is the option
for many streams at once, and for a machine whose memory other programs need too. Every other tensor is the same in
both, so only the routed experts are at stake here. Tags as in [SPEC.md](../SPEC.md).

## Context

ADR-004 chose the 2.25-bit experts when a step with 4-bit ones was much slower: 90.6 tok/s against 111.0 at one stream
`[ESTIMATE: ADR-004]`. It expected the 4-bit recipe to miss the decode gate and kept it for comparison. Two things have
changed since.

**The distance in speed is smaller.** The kernels of the 4-bit experts now read the second matrix by column and skip its
zeros, and read the first one once for all rows of a step ([CUDA_KERNELS.md](../CUDA_KERNELS.md), K08). Both recipes,
measured for this decision in turns on the same build:

| Median of five runs a side (lowest–highest) | 2.25 bits | 4 bits | Difference |
|---|---:|---:|---:|
| One stream, `K = 2` | 117.9 tok/s (117.6–118.3) | 112.9 tok/s (112.8–113.7) | −4.2 % |
| 4 streams, `K = 1` | 255.9 tok/s (254.9–256.8) | 235.1 tok/s (223.6–236.2) | −8.0 % |
| 8 streams, `K = 1` | 355.7 tok/s (354.3–357.3) | 315.9 tok/s (313.2–316.7) | −11.6 % |
| 16 streams, `K = 1` | 438.1 tok/s (435.7–441.0) | 397.2 tok/s (378.3–398.8) | −9.6 % |
| Cold prompt of 5,960 tokens | 1.325 s (1.319–1.340) | 1.381 s (1.376–1.385) | +4.3 % |
| Cold prompt of 8,139 tokens | 1.808 s (1.801–1.826) | 1.871 s (1.867–1.879) | +3.7 % |

`[MEASURED: 2026-12-25, kernels of commit 51221117, prod-bench decode --prompts suite at T = 0 against serve
--max-concurrency 16, 256 tokens an answer with one stream and 128 with more, decode alone; cold prompts with bench
--suite prefill]`. The difference is the median of those of the five pairs. With the engine choosing K and 256 tokens an
answer the loss was 4.2 % at one stream, 9.5 % at 4 and 10.3 % at 8, and 5.7 % at one stream with K = 2 and another
prompt `[MEASURED: PERF_LEDGER.md, 9896308; one run of the 2.25-bit side]`. Accepted drafts are not the reason: the two
recipes accept the same share of them within 1.5 % of it.

**The distance in quality has been measured.** Both artifacts got the same questions at temperature 0 `[MEASURED]`:

| Questions | Result | Only 4 bits right | Only 2.25 bits right |
|---|---|---:|---:|
| 240 tool calls | 239 right with either | 1 | 1 |
| 240 quotes from a long text | all right with either | 0 | 0 |
| 240 answers in strict JSON | 225 right with 4 bits, 197 with 2.25 | 28 | 0 |
| 198 questions of GPQA, one pass | 158 right with 4 bits, 149 with 2.25 | 19 | 10 |

The strict JSON suite is the clear result, with a limit: 17 of the 28 are variants of one question, so they are not 28
independent findings. The difference on GPQA can be chance (McNemar, p = 0.14). Larger sets of questions were
still running when this was decided.

## Considered options

| Option | For | Against | Verdict |
|---|---|---|---|
| **4-bit experts by default, 2.25-bit ones as the option** | the released weights without another quantization on top; in no set of questions behind in total; no file from elsewhere to convert | 21.0 GiB more memory; slower, most of all with many streams; longer to load | **chosen** |
| 2.25-bit experts by default, as in ADR-004 | faster, smaller, starts sooner | loses answers in strict JSON; needs a W25 file that this project neither makes nor publishes | the option |
| No default: `convert` asks for a recipe | nobody gets a recipe by surprise | the first command of every new user would fail | rejected |
| `convert` without `--w25` goes on failing, 4 bits only by name | an old command never makes another artifact | the same, and the default would be the one recipe that needs an extra download | rejected |

## Decision details

- **`sparkplug convert --recipe auto`** picks `mxfp4` for the hybrid. With `--w25 FILE` it picks `w25-int4-mxfp8`, so
  every command that names that file makes what it made before. An explicit `--recipe` wins over both, and a file that
  does not fit the recipe is refused as before. `convert` says on stderr which recipe it took and why.
- **The library** follows: `convert::default_recipe(checkpoint, w25)` is the same rule, and `ConvertOptions::new` starts
  from `mxfp4`.
- **`serve`, `run`, `doctor` and the rest** read the recipe from the artifact, and need no flag for either. An artifact
  that exists is not touched.
- **The gates of speed, time and size stay on `w25-int4-mxfp8`**, the recipe that they were set on: G-F1, G-C0, G-C3,
  G-D0 to G-D2, G-P1, G-P2, and `prod-bench`'s G-B4, G-B8 and G-B16. So do G-Q1 and G-Q2, whose pairs come from a
  baseline with those weights. On `mxfp4` the suites measure the same and say that the gate is for the other recipe.
- **The gates that promise neither** are judged on both: G-X1 (the same tokens at every K), G-S1 (the soak), G-A2 and
  the long contexts G-L128 and G-L512 (retrieval), G-I1 (streams do not change each other).
- **The step times behind `--k-policy auto`** are still those of the 2.25-bit experts. A table of its own for 4 bits was
  timed and gained nothing ([V2_MTP_DRAFTER.md](../V2_MTP_DRAFTER.md)).

## Consequences

- **More memory.** The weights take 50.576 GiB of device memory, not 29.576 `[MEASURED: PERF_LEDGER.md, 9896308]`, and
  the artifact has 54,343,503,872 B, not 31,794,925,568 `[TOOL]`. With the state of 8 slots, about 13.6 GiB, a server at
  its defaults needs some 64 GiB `[ESTIMATE]`: a DGX Spark has room for one, not for two.
- **Slower.** The table above has the price: 4 % less speed with one stream, 8 to 12 % less with 4 to 16.
- **A start takes longer**, and none with 4 bits has met the 3 s of G-C3. It took 18.9 to 38.3 s in the five runs above,
  with 20 to 52 % of the file in the page cache `[MEASURED]`, and 6.8 to 31.5 s in four earlier ones, whose page cache was
  not looked at `[MEASURED: PERF_LEDGER.md, 9896308]`. Most of that was not the drive: the GPU faulted on the small pages of
  the file, and the driver waited for memory that the file's pages held. Without both a start takes 5.6 to 7.0 s when
  there was one before it, and 11.7 to 14.9 s with nothing of the file in memory `[MEASURED: 2026-12-25]`. 3 s stay out of
  reach: 4.1 s of a start are not reading ([WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §7.6).
- **Converting needs no quantized experts from elsewhere.** The W25 file, 25 GB, is for the option only.
- **The default gives the artifact that was measured.** `convert` on the released checkpoint, with no recipe and no W25 file,
  makes the payload of the artifact of the tables above, byte for byte, in 85 s and with 9.8 GiB of memory
  `[MEASURED-CPU: WEIGHT_FORMAT.md §8.2]`.
- **Long contexts hold.** Both gates pass with either recipe, 3 of 3 identifiers `[MEASURED: 2026-12-25, prod-bench long, one
  run each]`:

  | | 4 bits | 2.25 bits |
  |---|---:|---:|
  | G-L128: cold prefill of 130,015 tokens | 42.4 s | 39.1 s |
  | decode with 130,000 tokens in the context | 94.3 tok/s | 93.3 tok/s |
  | G-L512: cold prefill of 523,208 tokens | 355 s | 322 s |
  | decode with 523,000 tokens in the context | 65.4 tok/s | 58.0 tok/s |

  Decoding is not slower there than with the smaller weights, because more drafts were accepted: 54 against 51 % and 66 against
  54 %. That is one text, not a rule. Other programs were compiling during both runs of G-L512.
- **A soak of 30 minutes** found no error, no broken invariant, no repeated answer that differed, and no leak. It still does
  not pass G-S1: the tok/s of its last five minutes were 9.9 % above those of the first, and 2 % either way are allowed. The engine
  made as many steps a second in both `[MEASURED: OPS_DEPLOY.md §11]`.
- **To get the artifact of before:** `sparkplug convert --w25 FILE …`, with or without `--recipe w25-int4-mxfp8`. Both
  give the same bytes as before this change.
- A script that called `convert` without `--w25` and relied on its error now gets an artifact of 54 GB.
