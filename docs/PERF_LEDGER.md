# Performance ledger

What sparkplug measured, one row a measurement, each with the commit that ran and how busy the machine was. All of it
is from Spark A (DGX Spark, GB10, 20 CPU cores, CUDA 13.0) with `nemochonk-nano.splug` in the default recipe,
`w25-int4-mxfp8`, unless a row names recipe `mxfp4`: that is `nemochonk-nano-mxfp4.splug`, with the checkpoint's own experts
at 4.25 bits.

## Adding a row

Right after a run, from the report it wrote:

```sh
prod-bench decode --url http://127.0.0.1:8011 --out run.json    # or: sparkplug bench … --report run.json
python3 -IB tools/prod_bench/ledger.py show run.json            # prints the rows and writes nothing
python3 -IB tools/prod_bench/ledger.py add run.json             # writes them below the last row
python3 -IB tools/prod_bench/ledger.py check                    # holds every row to the rules; CI runs it
```

The script refuses a report that names no commit of this repository or not the machine's load, and one whose server
ran on another machine. `--note` adds what the report does not know, such as a flag of its server.

**Measure a committed tree.** A build with changes that are not committed carries the commit before them, and no
report shows it.

## Reading it

- **Load** is how many threads wanted a CPU, averaged over a minute. `4.1 → 5.9` is before and after a run,
  `1.6–2.8` the lowest and the highest over several.
- **A busy host makes every number worse**, because the CPU and the GPU share one memory. On G-D1's protocol the same
  kernels made 117.1 tok/s at a load of 2 to 3 (eb5799b), 112.8 at 4 to 6 (e9a437f) and 105.6 at 20 to 22 (1582b84).
- **So compare two rows only if their runs took turns** ("in turn with"), or if method, prompts and load are alike.
- **A rate needs its prompt.** The baseline's c1 prompt keeps 2.12 tokens a step at K = 2, `bench`'s own about 1.75.
  Streams that share a prompt share their experts, and are faster than streams that do not.
- **Several runs** stand as their median, with the lowest and the highest in parentheses.
- **`serve`** is the GPU lane's own client against `sparkplug serve`; the other methods name the tool.
- **Gates** (G-D1 and so on) are defined in [SPEC.md](SPEC.md) §10.
- **The rows of 2026-12-23** are tagged [MEASURED] in their source. They hold 6562d82 against baffcc4, a later merge
  commit of main, with prod-bench as the client. At c8 the two do not differ: 352.87 and 353.03 tok/s decode. At c16
  baffcc4 decodes 17.2 % more, 430.33 against 367.09. The machine was busier than for the rows of 22 December (the c8
  `serve` row of 6562d82 from `fin48.s` had a load of 1.5–3.2), and the scripts that drove the `serve` rows of that day
  are gone, so hold these four rows against each other and not against those. Which step program the c16 runs took was
  not verified.
- **The rows of 2026-12-24** are tagged [MEASURED] in their source, and I entered them by hand. Each build was made on its
  branch shortly before the merge; its row names the commit of main with the same kernels. For the first two rows of 1533f63
  that branch was on main as of #139. A percentage is the median of the change from pair to pair, with the lowest and the highest
  pair, and so not always the quotient of the two medians.
- **`cold prompts`** in those rows is a script that asks `/v1/completions` for one token and takes the time of the whole
  request, on texts of its own. Hold it against other rows of its kind, not against `bench prefill`.

**Where the rows come from.** A row the script wrote names its report. The first ones, up to 6562d82, were entered from
[M2_NOTES.md](M2_NOTES.md) and from the raw logs of the runs, which are not part of this repository: `MEASURED.md` and
the `.txt`, `.s` and `.md` files that the rows name. Some of their builds were made shortly before the commit they stand
for; the logs count them as that commit. M2_NOTES.md keeps only the newest gates: what a row of an older commit cites from
its §1, §9 and §10 is in `git show 6562d82:docs/M2_NOTES.md`.

**Commits with an earlier name.** This history was written once more before it was published. Reports and notes from
before have the names on the left for the same commits, and `ledger.py check` takes a row with either:

| Earlier | Here |
|---|---|
| b3b8fd6 | dbc4368 |
| aa39acc | 1a637e5 |
| 7a06dff | 5150fc1 |
| a011a9b | 2762403 |
| 534ef7c | 537703c |
| dc1e75a | a76879b |
| de9ca23 | 7b47199 |
| b809f2a | 411c82a |
| 3abf9e1 | 12cb969 |
| a738908 | 2c9914d |
| b6f4d18 | 63a3761 |
| 110b3c2 | 919bb23 |
| 617613d | e9a437f |
| 314c9ad | 1582b84 |
| 419038a | eb5799b |
| f24d4d4 | 3a718e6 |
| 5368f1c | bbb05c4 |
| 571e5f4 | 5b6fe71 |
| 6d795e7 | 7a314ff |
| 40d532e | 6687771 |
| 9237063 | 816f28d |
| 4b12075 | 5fcf539 |
| 83323cb | 6562d82 |

## Left out

- **Measured without a load:** GSM8K-300 and the Needle at 32K (M2_NOTES §10), the gains of L1, the load hints, K05 and
  K08 and of the commits a76879b to 411c82a one by one (§9), how c4 and c8 grew (§10), the profile of a c8 step on
  919bb23 (42.5 ms, §10), and nsys steps with and without the batch kernel for experts (MEASURED.md, R4).
- **Trials that were never committed,** such as favouring one lane of a fork (§9), 32 parts a row in K12, and the index
  scan of 6562d82 alone, which was timed on top of those (MEASURED.md, R8).

## Measurements

| Date | Commit | Load | Method | Numbers | Source |
|---|---|---|---|---|---|
| 2026-12-21 | dbc4368 | 1.5–1.8 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, --no-dual-stream, 5 runs in turn with the next row | 97.26 tok/s incl. TTFT (96.96–97.44), 99.65 decode, ITL p50 21.68 ms, TTFT 73.4 ms, 2.16 tokens a step | MEASURED.md, dual stream |
| 2026-12-21 | dbc4368 | 1.5–1.8 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 5 runs in turn with the row above | 104.58 tok/s incl. TTFT (104.32–104.90), 107.43 decode, ITL p50 20.11 ms, TTFT 74.2 ms, 2.16 tokens a step | MEASURED.md, dual stream |
| 2026-12-21 | dbc4368 | 1.3–4.75 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 4 runs, four builds in turn (dbc4368, 1a637e5, 5150fc1, 2762403) | 104.06 tok/s incl. TTFT (103.08–104.50), ITL p50 20.22 ms, 2.16 tokens a step | M2_NOTES.md §9 |
| 2026-12-21 | 1a637e5 | 1.3–4.75 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 4 runs, four builds in turn (dbc4368, 1a637e5, 5150fc1, 2762403) | 106.34 tok/s incl. TTFT (106.02–106.70), ITL p50 19.74 ms, 2.16 tokens a step | M2_NOTES.md §9 |
| 2026-12-21 | 5150fc1 | 1.3–4.75 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 4 runs, four builds in turn (dbc4368, 1a637e5, 5150fc1, 2762403) | 106.64 tok/s incl. TTFT (106.46–106.84), ITL p50 19.67 ms, 2.16 tokens a step | M2_NOTES.md §9 |
| 2026-12-21 | 2762403 | 1.3–4.75 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 4 runs, four builds in turn (dbc4368, 1a637e5, 5150fc1, 2762403) | 107.27 tok/s incl. TTFT (106.54–107.92), ITL p50 19.57 ms, 2.16 tokens a step | M2_NOTES.md §9 |
| 2026-12-21 | 2762403 | 6.8 → 2.5 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 5 warm passes | 107.5 tok/s incl. TTFT (107.3–107.7), 110.5 decode, ITL p50 19.49–19.54 ms, TTFT 73.8 ms, 2.16 tokens a step, G-D1 fail | MEASURED.md, final gates |
| 2026-12-21 | 2762403 | 6.8 → 2.5 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0.6, K = 2, 5 warm passes | 100.8 tok/s incl. TTFT (92.4–109.3), 103.4 decode, TTFT 74.3 ms, 1.85–2.22 tokens a step, G-D2 pass | MEASURED.md, final gates |
| 2026-12-21 | 2762403 | 6.8 → 2.5 | bench exactness, K = 2, T = 0, LM head in full, draft head screened, 256 tokens a prompt | 32 of 32 prompts identical to K = 0, 8,192 tokens, 1.959 tokens a step, G-X1 pass | MEASURED.md, final gates |
| 2026-12-21 | 2762403 | 4.3–6.8 | bench prefill, median of 4 | 5,960 tokens in 1.678 s, 8,139 tokens in 2.343 s, G-P1 pass, G-P2 fail | MEASURED.md, final gates |
| 2026-12-21 | 2762403 | 6.8 → 2.5 | bench decode, `bench`'s own prompt, 256 tokens, T = 0, K = 0, 5 warm passes | 69.0 tok/s incl. TTFT, 70.0 decode, TTFT 68.5 ms, G-D0 pass on tok/s | MEASURED.md, final gates |
| 2026-12-21 | 2762403 | 6.8 → 2.5 | bench kernels, `bench`'s own prompt, T = 0, K = 0, a sync after every launch | K03 187.2 GB/s, K06 161.7 GB/s, K13 209.4 GB/s, 17.50 ms a token | MEASURED.md, final gates |
| 2026-12-21 | 2762403 | 6.8 → 2.5 | bench kernels, the baseline's c1 prompt, T = 0, K = 2, a sync after every launch | K03 177.8 GB/s, K06 178.1 GB/s, K08 188.0 GB/s, K13 187.1 GB/s, 11.05 ms a token, 23.88 ms a step | MEASURED.md, final gates |
| 2026-12-21 | dbc4368 | 1.2–1.5 | bench prefill, 3 runs in turn with 2762403 | 5,960 tokens in 1.642 s (1.629–1.648), 8,139 tokens in 2.266 s (2.252–2.279) | MEASURED.md, final gates |
| 2026-12-21 | 2762403 | 1.2–1.5 | bench prefill, 3 runs in turn with dbc4368 | 5,960 tokens in 1.646 s (1.640–1.653), 8,139 tokens in 2.275 s (2.261–2.284) | MEASURED.md, final gates |
| 2026-12-21 | 2762403 | 2.4 → 1.1 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 5 warm passes | 108.1 tok/s incl. TTFT (108.0–108.1), 111.1 decode, ITL p50 19.39–19.44 ms, TTFT 73.6 ms, 2.16 tokens a step, G-D1 fail | MEASURED.md, gates on the 2762403 build |
| 2026-12-21 | 2762403 | 2.4 → 1.1 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0.6, K = 2, 5 warm passes | 101.8 tok/s incl. TTFT (93.1–110.3), 104.4 decode, TTFT 73.4 ms, 1.85–2.22 tokens a step, G-D2 pass | MEASURED.md, gates on the 2762403 build |
| 2026-12-21 | 2762403 | 2.4 → 1.1 | bench exactness, K = 2, T = 0, LM head in full, draft head screened, 256 tokens a prompt | 32 of 32 prompts identical to K = 0, 8,192 tokens, 1.959 tokens a step, G-X1 pass | MEASURED.md, gates on the 2762403 build |
| 2026-12-21 | 2762403 | 2.4 → 1.1 | bench prefill, median of 4 | 5,960 tokens in 1.648 s (1.646–1.650), 8,139 tokens in 2.276 s (2.274–2.279), G-P1 pass, G-P2 pass | MEASURED.md, gates on the 2762403 build |
| 2026-12-21 | 2762403 | 2.4 → 1.1 | bench decode, `bench`'s own prompt, 256 tokens, T = 0, K = 0, 5 warm passes | 69.0 tok/s incl. TTFT, 70.0 decode, TTFT 68.5 ms, G-D0 pass on tok/s | MEASURED.md, gates on the 2762403 build |
| 2026-12-21 | 2762403 | 2.4 → 1.1 | bench kernels, `bench`'s own prompt, T = 0, K = 0, a sync after every launch | K03 187.3 GB/s, K06 161.8 GB/s, K13 208.7 GB/s, 17.51 ms a token | M2_NOTES.md §9 |
| 2026-12-21 | 2762403 | 2.4 → 1.1 | bench kernels, the baseline's c1 prompt, T = 0, K = 2, a sync after every launch | K03 177.9 GB/s, K06 178.0 GB/s, K08 188.2 GB/s, K13 187.9 GB/s, 11.05 ms a token, 23.88 ms a step | M2_NOTES.md §9 |
| 2026-12-21 | 2762403 | 1–2 | prod-bench decode, prod-bench's bench prompt, 256 tokens, T = 0, K = 2 at c1 and 0 at c4 and c8, 5 warm passes | c1: 103.99 tok/s incl. TTFT, 105.32 decode, ITL p50 19.52 ms, TTFT p50 40.1 ms; c4: 67.31 tok/s incl. TTFT, 67.31 decode, ITL p50 59.40 ms, TTFT p50 116.2 ms; c8: 67.24 tok/s incl. TTFT, 67.18 decode, ITL p50 118.88 ms, TTFT p50 218.9 ms | M2_NOTES.md §10 |
| 2026-12-21 | 537703c | 1.6–2.0 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, in turn with 7b47199 | 107.93 tok/s incl. TTFT, ITL p50 19.42 and 19.43 ms | M2_NOTES.md §9 |
| 2026-12-21 | 7b47199 | 1.6–2.0 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, in turn with 537703c | 112.13 and 112.23 tok/s incl. TTFT, ITL p50 18.72 and 18.73 ms | M2_NOTES.md §9 |
| 2026-12-22 | 12cb969 | 6.5 → 7.8 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 5 warm passes | 110.6 tok/s incl. TTFT, G-D1 pass | M2_NOTES.md §1 |
| 2026-12-22 | 12cb969 | 4.9 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0.6, K = 2, 5 warm passes | 109.3 tok/s incl. TTFT, G-D2 pass | M2_NOTES.md §1 |
| 2026-12-22 | 12cb969 | 4.2 | bench decode, `bench`'s own prompt, 256 tokens, T = 0, K = 0, 5 warm passes | 70.9 tok/s decode, G-D0 pass on tok/s | M2_NOTES.md §1 |
| 2026-12-22 | 12cb969 | 3.6 → 6.2 | bench prefill, median of 4 | 5,960 tokens in 1.714 s, 8,139 tokens in 2.445 s, G-P1 fail, G-P2 fail | M2_NOTES.md §1 |
| 2026-12-22 | 2c9914d | 12–16 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, in turn with the build before it | 114.40 tok/s incl. TTFT, ITL p50 18.50 ms (before it 112.00 tok/s, 18.85 ms) | M2_NOTES.md §9 |
| 2026-12-22 | 63a3761 | 12–16 | nsys of a c1 step, K = 2, in turn with the build before it | the drafter's eagle 53 µs (before it 102) | M2_NOTES.md §9 |
| 2026-12-22 | 919bb23 | 11–16 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, in turn with the build before it | 114.00 tok/s incl. TTFT, ITL p50 18.56 ms (before it 112.70 tok/s, 18.80 ms) | M2_NOTES.md §9 |
| 2026-12-22 | 919bb23 | 11–16 | nsys of the baseline's c1 prompt, T = 0, K = 2, the last 121 steps | 18.72 ms a step, 569 kernels, 0.05 ms idle | M2_NOTES.md §9 |
| 2026-12-22 | e9a437f | 14.8 → 23.3 | bench exactness, K = 2, T = 0, LM head in full, draft head screened, 256 tokens a prompt | 32 of 32 prompts identical to K = 0, 8,192 tokens, 1.927 tokens a step, G-X1 pass | M2_NOTES.md §1 |
| 2026-12-22 | e9a437f | 4.1 → 5.9 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 5 warm passes | 112.8 tok/s incl. TTFT (112.4–113.5), 113.2 decode, TTFT 17.0 ms, 2.12 tokens a step, G-D1 pass | M2_NOTES.md §1 |
| 2026-12-22 | e9a437f | 8.6 → 8.6 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0.6, K = 2, 5 warm passes | 107.9 tok/s incl. TTFT (104.9–114.3), 108.3 decode, TTFT 17.2 ms, 1.96–2.14 tokens a step, G-D2 pass | M2_NOTES.md §1 |
| 2026-12-22 | e9a437f | 8.2 → 10.7 | bench decode, `bench`'s own prompt, 256 tokens, T = 0, K = 0, 5 warm passes | 68.0 tok/s incl. TTFT, 68.0 decode, G-D0 pass on tok/s | M2_NOTES.md §1 |
| 2026-12-22 | e9a437f | 10.7 → 11.0 | bench kernels, `bench`'s own prompt, T = 0, K = 0, a sync after every launch | K03 179.1 GB/s, K06 159.2 GB/s, K13 196.1 GB/s | M2_NOTES.md §1 |
| 2026-12-22 | e9a437f | 11–12 | bench kernels, the baseline's c1 prompt, T = 0, K = 2, a sync after every launch | K03 168.8 GB/s, K06 177.6 GB/s, K08 176.7 GB/s, K13 172.7 GB/s, 24.07 ms a step | M2_NOTES.md §9 |
| 2026-12-22 | e9a437f | 4.8 → 4.4 | bench prefill, median of 4 | 5,960 tokens in 1.644 s (1.642–1.662), 8,139 tokens in 2.270 s (2.263–2.324), G-P1 pass, G-P2 pass | M2_NOTES.md §1 |
| 2026-12-22 | e9a437f | 12.7 → 20.6 | prod-bench decode, prod-bench's bench prompt, 256 tokens, T = 0, K = 2 at c1 and 1 at c4 and c8, 5 warm passes | c1: 105.30 tok/s incl. TTFT, 106.55 decode, ITL p50 19.26 ms, TTFT p50 37.6 ms; c4: 256.43 tok/s incl. TTFT, 259.00 decode, ITL p50 25.48 ms, TTFT p50 57.5 ms; c8: 329.33 tok/s incl. TTFT, 332.11 decode, ITL p50 40.02 ms, TTFT p50 114.5 ms | M2_NOTES.md §10 |
| 2026-12-22 | e9a437f | 12.7 → 20.6 | prod-bench decode, prod-bench's bench prompt, 256 tokens, T = 0.6, K = 2 at c1 and 1 at c4 and c8, 5 warm passes | c1: 100.41 tok/s incl. TTFT, 101.59 decode, ITL p50 19.39 ms, TTFT p50 39.2 ms; c4: 253.67 tok/s incl. TTFT, 256.02 decode, ITL p50 25.72 ms, TTFT p50 56.8 ms; c8: 325.26 tok/s incl. TTFT, 327.89 decode, ITL p50 40.32 ms, TTFT p50 75.6 ms | M2_NOTES.md §10 |
| 2026-12-22 | e9a437f | 23.2 → 14.8 | prod-bench decode, suite prompts, 256 tokens, T = 0, K = 2 at c1 and 1 at c4 and c8, 5 warm passes | c1: 110.23 tok/s incl. TTFT, 111.60 decode, ITL p50 19.18 ms, TTFT p50 37.5 ms; c4: 224.06 tok/s incl. TTFT, 225.78 decode, ITL p50 29.25 ms, TTFT p50 65.6 ms; c8: 290.51 tok/s incl. TTFT, 292.64 decode, ITL p50 45.55 ms, TTFT p50 116.5 ms | M2_NOTES.md §10 |
| 2026-12-22 | 1582b84 | 20–22 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 5 warm passes | 105.6 tok/s incl. TTFT, G-D1 fail | M2_NOTES.md §1 |
| 2026-12-22 | 1582b84 | 20–22 | bench decode, `bench`'s own prompt, 256 tokens, T = 0, K = 0, 5 warm passes | 64.8 tok/s decode, G-D0 pass on tok/s | M2_NOTES.md §1 |
| 2026-12-22 | 1582b84 | 20–22 | bench prefill, median of 4 | 5,960 tokens in 1.792 s, 8,139 tokens in 2.440 s, G-P1 fail, G-P2 fail | M2_NOTES.md §1 |
| 2026-12-22 | 537703c | 17–24 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, median of 9 warm passes in turn with 1582b84 | 102.1 tok/s incl. TTFT | M2_NOTES.md §1 |
| 2026-12-22 | 537703c | 17–24 | bench prefill, 2 runs in turn with 1582b84 | 5,960 tokens in 1.908 and 1.923 s, 8,139 tokens in 2.553 and 2.624 s | M2_NOTES.md §1 |
| 2026-12-22 | 1582b84 | 17–24 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, median of 9 warm passes in turn with 537703c | 111.9 tok/s incl. TTFT | M2_NOTES.md §1 |
| 2026-12-22 | 1582b84 | 17–24 | bench prefill, 2 runs in turn with 537703c | 5,960 tokens in 1.841 and 1.875 s, 8,139 tokens in 2.524 and 2.649 s | M2_NOTES.md §1 |
| 2026-12-22 | 3a718e6 | 11 | bench exactness, K = 2, T = 0, LM head in full, draft head screened, 256 tokens a prompt | 32 of 32 prompts identical to K = 0, 8,192 tokens, 1.927 tokens a step, G-X1 pass | MEASURED.md, R2 |
| 2026-12-22 | 3a718e6 | 7 | bench exactness, K = 7, T = 0, LM head in full, draft head screened, 256 tokens a prompt | 32 of 32 prompts identical to K = 0, 8,192 tokens, 2.196 tokens a step | MEASURED.md, R2 |
| 2026-12-22 | 3a718e6 | 3.3–4.0 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 3 warm passes | 116.63 tok/s incl. TTFT, ITL p50 18.15 ms, 2.12 tokens a step | MEASURED.md, R2 |
| 2026-12-22 | 3a718e6 | 3.3–4.0 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 3, 3 warm passes | 114.77 tok/s incl. TTFT, ITL p50 20.89 ms, 2.41 tokens a step | MEASURED.md, R2 |
| 2026-12-22 | 3a718e6 | 3.3–4.0 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 4, 3 warm passes | 111.83 tok/s incl. TTFT, ITL p50 23.21 ms, 2.60 tokens a step | MEASURED.md, R2 |
| 2026-12-22 | 3a718e6 | 3.3–4.0 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 5, 3 warm passes | 98.73 tok/s incl. TTFT, ITL p50 26.66 ms, 2.63 tokens a step | MEASURED.md, R2 |
| 2026-12-22 | 3a718e6 | 3.3–4.0 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 7, 3 warm passes | 89.47 tok/s incl. TTFT, ITL p50 29.87 ms, 2.66 tokens a step | MEASURED.md, R2 |
| 2026-12-22 | eb5799b | 19.4–25.3 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 3 runs of 3 warm passes in turn with 3a718e6 | 109.67 tok/s incl. TTFT (106.47–110.00), 110.07 decode, ITL p50 19.36 ms (19.22–19.91), TTFT 17.2 ms, 2.12 tokens a step | `r2c1.txt` |
| 2026-12-22 | 3a718e6 | 20.8–27.1 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 3 runs of 3 warm passes in turn with eb5799b | 110.50 tok/s incl. TTFT (109.43–112.23), 110.90 decode, ITL p50 19.14 ms (18.87–19.38), TTFT 17.2 ms, 2.12 tokens a step | `r2c1.txt` |
| 2026-12-22 | eb5799b | 2.4–4.4 | serve, c4, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 3a718e6 | 244.99 tok/s decode (243.72–245.62), 241.02 incl. TTFT, ITL p50 27.33 ms (27.16–27.41) | `r2srv.s` |
| 2026-12-22 | 3a718e6 | 2.1–3.8 | serve, c4, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with eb5799b | 241.43 tok/s decode (233.33–245.92), 237.50 incl. TTFT, ITL p50 27.36 ms (27.18–28.60) | `r2srv.s` |
| 2026-12-22 | eb5799b | 2.2–4.5 | serve, c8, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 3a718e6 | 325.10 tok/s decode (324.92–326.25), 320.17 incl. TTFT, ITL p50 41.37 ms (41.31–41.40) | `r2srv.s` |
| 2026-12-22 | 3a718e6 | 2.0–3.8 | serve, c8, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with eb5799b | 327.15 tok/s decode (321.95–327.61), 321.14 incl. TTFT, ITL p50 41.27 ms (41.05–41.75) | `r2srv.s` |
| 2026-12-22 | eb5799b | 1.6–2.8 | serve, c4, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 3a718e6 | 245.53 tok/s decode (244.25–245.58), 241.18 incl. TTFT, ITL p50 27.21 ms (27.16–27.36) | `r2srv2.s` |
| 2026-12-22 | 3a718e6 | 2.5–3.9 | serve, c4, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with eb5799b | 244.80 tok/s decode (242.41–245.16), 240.39 incl. TTFT, ITL p50 27.31 ms (27.22–27.50) | `r2srv2.s` |
| 2026-12-22 | eb5799b | 1.7–3.0 | serve, c16, eight suite prompts sent twice, 128 tokens, T = 0, K = 1, 3 runs in turn with 3a718e6 | 338.02 tok/s decode (333.62–345.54), 336.63 incl. TTFT, ITL p50 80.05 ms (78.03–80.53) | `r2srv2.s` |
| 2026-12-22 | 3a718e6 | 2.2–4.0 | serve, c16, eight suite prompts sent twice, 128 tokens, T = 0, K = 1, 3 runs in turn with eb5799b | 338.34 tok/s decode (333.01–338.97), 336.84 incl. TTFT, ITL p50 79.77 ms (79.54–81.12) | `r2srv2.s` |
| 2026-12-22 | eb5799b | 4.0–9.9 | serve, c4, suite prompts, 128 tokens, T = 0, K = 1, 4 runs in turn with 3a718e6 | 240.63 tok/s decode (237.01–244.13), 236.63 incl. TTFT, ITL p50 27.74 ms (27.44–28.28) | `r2c4.s` |
| 2026-12-22 | 3a718e6 | 4.1–6.7 | serve, c4, suite prompts, 128 tokens, T = 0, K = 1, 4 runs in turn with eb5799b | 239.87 tok/s decode (227.21–241.72), 235.68 incl. TTFT, ITL p50 27.89 ms (27.70–29.54) | `r2c4.s` |
| 2026-12-22 | 3a718e6 | 3.9–31.1 | serve, c8, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with bbb05c4, 5b6fe71 and 7a314ff | 318.34 tok/s decode (304.66–322.83), 313.08 incl. TTFT, ITL p50 42.23 ms (41.50–44.20) | `fin8.s` |
| 2026-12-22 | bbb05c4 | 5.5–22.0 | serve, c8, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 3a718e6, 5b6fe71 and 7a314ff | 337.46 tok/s decode (332.01–343.50), 332.66 incl. TTFT, ITL p50 39.88 ms (39.27–40.56) | `fin8.s` |
| 2026-12-22 | 5b6fe71 | 5.3–15.8 | serve, c8, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 3a718e6, bbb05c4 and 7a314ff | 347.09 tok/s decode (336.15–348.53), 342.27 incl. TTFT, ITL p50 38.75 ms (38.75–39.88) | `fin8.s` |
| 2026-12-22 | 7a314ff | 4.9–11.2 | serve, c8, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 3a718e6, bbb05c4 and 5b6fe71 | 348.56 tok/s decode (333.24–349.20), 343.48 incl. TTFT, ITL p50 38.68 ms (38.50–40.53) | `fin8.s` |
| 2026-12-22 | 3a718e6 | 9.7–10.6 | serve, c4, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with bbb05c4 | 239.30 tok/s decode (237.53–244.51), 235.02 incl. TTFT, ITL p50 27.95 ms (27.30–28.16) | `fin4.s` |
| 2026-12-22 | bbb05c4 | 8.7–10.9 | serve, c4, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 3a718e6 | 247.11 tok/s decode (244.79–248.71), 243.05 incl. TTFT, ITL p50 27.07 ms (26.86–27.26) | `fin4.s` |
| 2026-12-22 | 3a718e6 | 9.0–18.9 | serve, c8, suite prompts, 128 tokens, --mtp-full-batch 8 (24 rows), T = 0, K = 2, 3 runs in turn with bbb05c4 and 7a314ff | 288.38 tok/s decode (273.83–290.48), 284.27 incl. TTFT, ITL p50 57.34 ms (56.79–60.88) | `fin24.s` |
| 2026-12-22 | bbb05c4 | 14.8–25.3 | serve, c8, suite prompts, 128 tokens, --mtp-full-batch 8 (24 rows), T = 0, K = 2, 3 runs in turn with 3a718e6 and 7a314ff | 326.47 tok/s decode (315.49–336.20), 321.97 incl. TTFT, ITL p50 50.92 ms (49.22–52.80) | `fin24.s` |
| 2026-12-22 | 7a314ff | 18.3–28.3 | serve, c8, suite prompts, 128 tokens, --mtp-full-batch 8 (24 rows), T = 0, K = 2, 3 runs in turn with 3a718e6 and bbb05c4 | 318.42 tok/s decode (311.11–331.53), 314.32 incl. TTFT, ITL p50 50.13 ms (49.57–52.15) | `fin24.s` |
| 2026-12-22 | 3a718e6 | 7.3–26.0 | serve, c16, 16 distinct prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with bbb05c4 and 7a314ff | 306.13 tok/s decode (300.31–315.67), 304.88 incl. TTFT, ITL p50 87.87 ms (85.35–89.65) | `dis16.s` |
| 2026-12-22 | bbb05c4 | 5.3–18.9 | serve, c16, 16 distinct prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 3a718e6 and 7a314ff | 345.66 tok/s decode (330.44–347.82), 344.60 incl. TTFT, ITL p50 78.47 ms (78.18–82.86) | `dis16.s` |
| 2026-12-22 | 7a314ff | 4.5–26.9 | serve, c16, 16 distinct prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 3a718e6 and bbb05c4 | 348.39 tok/s decode (339.62–350.65), 347.34 incl. TTFT, ITL p50 77.64 ms (77.60–79.53) | `dis16.s` |
| 2026-12-22 | bbb05c4 | 21.8–46.5 | serve, c4, suite prompts, 128 tokens, T = 0, K = 1, 4 runs in turn with 7a314ff | 243.45 tok/s decode (236.00–247.27), 239.38 incl. TTFT, ITL p50 27.37 ms (27.06–28.27) | `c4r7.s` |
| 2026-12-22 | 7a314ff | 19.6–42.0 | serve, c4, suite prompts, 128 tokens, T = 0, K = 1, 4 runs in turn with bbb05c4 | 243.53 tok/s decode (236.40–245.70), 239.12 incl. TTFT, ITL p50 27.50 ms (27.19–28.28) | `c4r7.s` |
| 2026-12-22 | 3a718e6 | 3.1–3.6 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 4 runs of 4 warm passes in turn with 7a314ff | 115.63 tok/s incl. TTFT (115.47–115.72), 116.07 decode, ITL p50 18.30 ms (18.28–18.33), TTFT 16.7 ms, 2.12 tokens a step | `c1fin.txt` |
| 2026-12-22 | 7a314ff | 3.1–3.6 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 4 runs of 4 warm passes in turn with 3a718e6 | 115.69 tok/s incl. TTFT (115.40–116.02), 116.12 decode, ITL p50 18.30 ms (18.23–18.35), TTFT 16.6 ms, 2.12 tokens a step | `c1fin.txt` |
| 2026-12-22 | 3a718e6 | 3.6–3.8 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 4, 2 runs of 4 warm passes in turn with 7a314ff | 112.10 tok/s incl. TTFT (111.80–112.40), 112.55 decode, ITL p50 23.18 ms (23.10–23.25), TTFT 18.5 ms, 2.60 tokens a step | `k4fin.txt` |
| 2026-12-22 | 7a314ff | 3.5–3.7 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 4, 2 runs of 4 warm passes in turn with 3a718e6 | 113.05 tok/s incl. TTFT (112.30–113.80), 113.55 decode, ITL p50 22.95 ms (22.81–23.09), TTFT 18.5 ms, 2.60 tokens a step | `k4fin.txt` |
| 2026-12-22 | 3a718e6 | 3.3–3.8 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 7, 3 runs of 4 warm passes in turn with 7a314ff | 90.00 tok/s incl. TTFT (89.80–90.20), 90.30 decode, ITL p50 29.68 ms (29.61–29.82), TTFT 20.8 ms, 2.66 tokens a step | `k7fin.txt` |
| 2026-12-22 | 7a314ff | 3.3–3.8 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 7, 3 runs of 4 warm passes in turn with 3a718e6 | 93.65 tok/s incl. TTFT (93.55–93.90), 94.00 decode, ITL p50 28.45 ms (28.42–28.55), TTFT 20.4 ms, 2.66 tokens a step | `k7fin.txt` |
| 2026-12-22 | bbb05c4 | 3.3 | `time_the_rows_of_a_step` in cuda/tests/experts.rs, a K06 call alone, medians of two rounds | 3 rows 197.9 and 197.3 µs, 5 rows 299.1 and 293.7 µs, 6 rows 336.2 and 332.6 µs, 8 rows 403.1 and 402.2 µs, 12 rows 499.8 and 501.9 µs, 16 rows 572.3 and 573.2 µs, 24 rows 648.2 and 650.9 µs | MEASURED.md, R4 |
| 2026-12-22 | bbb05c4 | 21.8 | nsys of c8, suite prompts, K = 1, median step | 40.85 ms | MEASURED.md, R6 |
| 2026-12-22 | 5b6fe71 | 19.3 | nsys of c8, suite prompts, K = 1, median step | 37.73 ms | MEASURED.md, R6 |
| 2026-12-22 | 7a314ff | 6–7 | a K13 call alone, median of three, in turn with 6687771 | 1 row 1,127 µs, 3 rows 1,194 µs, the screen of 8 rows 1,408 µs | M2_NOTES.md §14 |
| 2026-12-22 | 6687771 | 6–7 | a K13 call alone, median of three, in turn with 7a314ff | 1 row 1,064 µs, 3 rows 1,098 µs, the screen of 8 rows 1,281 µs | M2_NOTES.md §14 |
| 2026-12-22 | 7a314ff | 3–8 | nsys, from the end of the norm to the end of the in-projection of a GDP block, 2 runs in turn with 816f28d | c8 169–171 µs without experts and 173–174 with them, c4 158–160 µs | M2_NOTES.md §14 |
| 2026-12-22 | 816f28d | 3–8 | nsys, from the end of the norm to the end of the in-projection of a GDP block, 2 runs in turn with 7a314ff | c8 156–157 µs without experts and 166 with them, c4 148–150 µs | M2_NOTES.md §14 |
| 2026-12-22 | 7a314ff | 2.8–6.0 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 4 runs of 4 warm passes in turn with 816f28d | 117.38 tok/s incl. TTFT (117.30–117.65), 117.83 decode, ITL p50 18.02 ms (18.01–18.04), TTFT 16.5 ms, 2.12 tokens a step | `c1-z2.txt` |
| 2026-12-22 | 816f28d | 2.4–5.0 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 4 runs of 4 warm passes in turn with 7a314ff | 118.05 tok/s incl. TTFT (117.90–118.20), 118.50 decode, ITL p50 17.94 ms (17.91–17.96), TTFT 16.3 ms, 2.12 tokens a step | `c1-z2.txt` |
| 2026-12-22 | 7a314ff | 1.7–2.8 | serve, c4, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 816f28d | 252.96 tok/s decode (252.04–253.28), 248.54 incl. TTFT, ITL p50 26.46 ms (26.45–26.52) | `lead.s` |
| 2026-12-22 | 816f28d | 1.6–2.1 | serve, c4, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 7a314ff | 256.24 tok/s decode (253.68–256.57), 252.06 incl. TTFT, ITL p50 26.13 ms (26.09–26.30) | `lead.s` |
| 2026-12-22 | 7a314ff | 1.6–2.6 | serve, c8, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 816f28d | 350.84 tok/s decode (350.73–351.21), 345.78 incl. TTFT, ITL p50 38.49 ms (38.34–38.49) | `lead.s` |
| 2026-12-22 | 816f28d | 1.6–2.0 | serve, c8, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 7a314ff | 353.48 tok/s decode (353.02–353.89), 348.30 incl. TTFT, ITL p50 38.08 ms (38.05–38.09) | `lead.s` |
| 2026-12-22 | 816f28d | 1.2–7.7 | nsys of c8, suite prompts, K = 1, median step, 3 runs in turn with 5fcf539 | 36.62 ms (36.58–37.16) | MEASURED.md, R8 |
| 2026-12-22 | 5fcf539 | 1.2–7.7 | nsys of c8, suite prompts, K = 1, median step, 3 runs in turn with 816f28d | 35.85 ms (35.79–36.24) | MEASURED.md, R8 |
| 2026-12-22 | 816f28d | 1.2–7.7 | nsys of c4, suite prompts, K = 1, median step, 3 runs in turn with 5fcf539 | 25.78 ms (25.77–25.80) | MEASURED.md, R8 |
| 2026-12-22 | 5fcf539 | 1.2–7.7 | nsys of c4, suite prompts, K = 1, median step, 3 runs in turn with 816f28d | 25.28 ms (25.11–25.68) | MEASURED.md, R8 |
| 2026-12-22 | 816f28d | 2.0–4.8 | serve, c4, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 5fcf539 and 6562d82 | 255.85 tok/s decode (255.10–256.51), 251.76 incl. TTFT, ITL p50 26.18 ms (26.11–26.22) | `fin48.s` |
| 2026-12-22 | 5fcf539 | 1.8–3.9 | serve, c4, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 816f28d and 6562d82 | 257.85 tok/s decode (257.71–258.02), 253.40 incl. TTFT, ITL p50 26.03 ms (26.00–26.06) | `fin48.s` |
| 2026-12-22 | 6562d82 | 1.6–3.4 | serve, c4, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 816f28d and 5fcf539 | 258.56 tok/s decode (256.86–258.63), 254.32 incl. TTFT, ITL p50 25.97 ms (25.94–26.03) | `fin48.s` |
| 2026-12-22 | 816f28d | 1.9–4.2 | serve, c8, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 5fcf539 and 6562d82 | 355.04 tok/s decode (353.98–355.91), 350.11 incl. TTFT, ITL p50 37.86 ms (37.81–38.13) | `fin48.s` |
| 2026-12-22 | 5fcf539 | 1.7–3.7 | serve, c8, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 816f28d and 6562d82 | 361.02 tok/s decode (359.49–362.25), 355.83 incl. TTFT, ITL p50 37.24 ms (37.22–37.47) | `fin48.s` |
| 2026-12-22 | 6562d82 | 1.5–3.2 | serve, c8, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 816f28d and 5fcf539 | 362.51 tok/s decode (362.00–362.52), 357.16 incl. TTFT, ITL p50 37.18 ms (37.06–37.22) | `fin48.s` |
| 2026-12-22 | 816f28d | 1.2–1.5 | serve, c8, suite prompts, 128 tokens, --mtp-full-batch 8 (24 rows), T = 0, K = 2, 3 runs in turn with 6562d82 | 341.40 tok/s decode (341.39–342.05), 337.02 incl. TTFT, ITL p50 48.62 ms (48.43–48.65) | `fin24.s` |
| 2026-12-22 | 6562d82 | 1.4–1.5 | serve, c8, suite prompts, 128 tokens, --mtp-full-batch 8 (24 rows), T = 0, K = 2, 3 runs in turn with 816f28d | 347.77 tok/s decode (347.45–348.12), 342.64 incl. TTFT, ITL p50 47.69 ms (47.68–47.71) | `fin24.s` |
| 2026-12-22 | 816f28d | 1.3–1.4 | serve, c16, 16 distinct prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 6562d82 | 358.49 tok/s decode (357.94–360.88), 357.24 incl. TTFT, ITL p50 75.85 ms (75.66–76.07) | `fin16.s` |
| 2026-12-22 | 6562d82 | 1.2–1.4 | serve, c16, 16 distinct prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 816f28d | 366.14 tok/s decode (362.12–366.77), 364.89 incl. TTFT, ITL p50 74.37 ms (74.34–74.78) | `fin16.s` |
| 2026-12-22 | 816f28d | 1.3–1.5 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 4 runs of 2 warm passes in turn with 5fcf539 and 6562d82 | 117.80 tok/s incl. TTFT (117.40–118.00), 118.20 decode, ITL p50 17.99 ms (17.96–18.00), TTFT 16.2 ms, 2.12 tokens a step | `fin-k2.txt` |
| 2026-12-22 | 5fcf539 | 1.4–1.6 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 4 runs of 2 warm passes in turn with 816f28d and 6562d82 | 117.75 tok/s incl. TTFT (117.65–118.10), 118.22 decode, ITL p50 17.95 ms (17.92–18.00), TTFT 16.6 ms, 2.12 tokens a step | `fin-k2.txt` |
| 2026-12-22 | 6562d82 | 1.5–1.7 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 4 runs of 2 warm passes in turn with 816f28d and 5fcf539 | 117.72 tok/s incl. TTFT (117.70–118.10), 118.15 decode, ITL p50 17.96 ms (17.93–17.99), TTFT 16.5 ms, 2.12 tokens a step | `fin-k2.txt` |
| 2026-12-22 | 816f28d | 1.4–1.6 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 4, 3 runs of 2 warm passes in turn with 6562d82 | 116.50 tok/s incl. TTFT (116.10–116.60), 116.95 decode, ITL p50 22.32 ms (22.28–22.34), TTFT 17.8 ms, 2.60 tokens a step | `fin-k4.txt` |
| 2026-12-22 | 6562d82 | 1.5–1.6 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 4, 3 runs of 2 warm passes in turn with 816f28d | 118.45 tok/s incl. TTFT (118.30–118.80), 118.95 decode, ITL p50 21.91 ms (21.84–21.91), TTFT 17.9 ms, 2.60 tokens a step | `fin-k4.txt` |
| 2026-12-22 | 816f28d | 1.3–1.4 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 7, 3 runs of 2 warm passes in turn with 6562d82 | 96.45 tok/s incl. TTFT (96.05–96.45), 96.80 decode, ITL p50 27.65 ms (27.64–27.66), TTFT 20.1 ms, 2.66 tokens a step | `fin-k7.txt` |
| 2026-12-22 | 6562d82 | 1.2–1.4 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 7, 3 runs of 2 warm passes in turn with 816f28d | 98.10 tok/s incl. TTFT (97.95–98.20), 98.45 decode, ITL p50 27.11 ms (27.10–27.18), TTFT 19.9 ms, 2.66 tokens a step | `fin-k7.txt` |
| 2026-12-22 | 6562d82 | 2.2 → 1.4 | bench exactness, K = 2, T = 0, LM head in full, draft head screened, 256 tokens a prompt | 32 of 32 prompts identical to K = 0, 8,192 tokens, 1.927 tokens a step, G-X1 pass | M2_NOTES.md §1 |
| 2026-12-22 | 6562d82 | 2.9 → 2.9 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 5 warm passes | 118.2 tok/s incl. TTFT (118.0–118.3), 118.6 decode, TTFT 16.6 ms, 2.12 tokens a step, G-D1 pass | M2_NOTES.md §1 |
| 2026-12-22 | 6562d82 | 2.9 → 2.7 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0.6, K = 2, 5 warm passes | 112.9 tok/s incl. TTFT (109.5–119.5), 113.3 decode, TTFT 16.5 ms, 1.96–2.14 tokens a step, G-D2 pass | M2_NOTES.md §1 |
| 2026-12-22 | 6562d82 | 2.7 → 2.6 | bench decode, `bench`'s own prompt, 256 tokens, T = 0, K = 0, 5 warm passes | 72.4 tok/s incl. TTFT, 72.4 decode, G-D0 pass on tok/s | M2_NOTES.md §1 |
| 2026-12-22 | 6562d82 | 1.7 → 1.6 | bench kernels, `bench`'s own prompt, T = 0, K = 0, a sync after every launch | K03 187.7 GB/s, K06 165.8 GB/s, K13 221.6 GB/s, 17.12 ms a step | M2_NOTES.md §1, §9 |
| 2026-12-22 | 6562d82 | 1.6 | bench kernels, the baseline's c1 prompt, T = 0, K = 2, a sync after every launch | K03 182.1 GB/s, K06 191.7 GB/s, K08 191.6 GB/s, K13 201.5 GB/s, 22.27 ms a step | M2_NOTES.md §9 |
| 2026-12-22 | 6562d82 | 2.4 → 2.2 | bench prefill, median of 4 | 5,960 tokens in 1.624 s (1.618–1.630), 8,139 tokens in 2.235 s (2.226–2.240), G-P1 pass, G-P2 pass | M2_NOTES.md §1 |
| 2026-12-22 | 6562d82 | 2.0 → 2.0 | prod-bench decode, prod-bench's bench prompt, 256 tokens, T = 0, K = 2 at c1 and 1 at c4 and c8, 5 warm passes | c1: 113.06 tok/s incl. TTFT, 114.46 decode, ITL p50 17.99 ms, TTFT p50 36.4 ms; c4: 318.71 tok/s incl. TTFT, 321.93 decode, ITL p50 20.64 ms, TTFT p50 54.8 ms; c8: 505.06 tok/s incl. TTFT, 509.69 decode, ITL p50 25.98 ms, TTFT p50 55.4 ms | M2_NOTES.md §10 |
| 2026-12-22 | 6562d82 | 2.0 → 1.7 | prod-bench decode, prod-bench's bench prompt, 256 tokens, T = 0, K = 1, --max-concurrency 16, 5 warm passes | c16: 523.50 tok/s incl. TTFT, 525.58 decode, ITL p50 50.23 ms, TTFT p50 126.6 ms | M2_NOTES.md §10 |
| 2026-12-22 | 6562d82 | 1.6 → 1.7 | prod-bench decode, prod-bench's bench prompt, 256 tokens, T = 0.6, K = 2 at c1 and 1 at c4 and c8, 5 warm passes | c1: 107.90 tok/s incl. TTFT, 109.14 decode, ITL p50 18.06 ms, TTFT p50 36.1 ms; c4: 314.05 tok/s incl. TTFT, 317.26 decode, ITL p50 20.75 ms, TTFT p50 65.4 ms; c8: 499.66 tok/s incl. TTFT, 504.48 decode, ITL p50 26.04 ms, TTFT p50 80.0 ms | M2_NOTES.md §10 |
| 2026-12-22 | 6562d82 | 1.7 → 1.7 | prod-bench decode, suite prompts, 256 tokens, T = 0, K = 2 at c1 and 1 at c4 and c8, 5 warm passes | c1: 117.54 tok/s incl. TTFT, 119.02 decode, ITL p50 17.99 ms, TTFT p50 35.3 ms; c4: 250.07 tok/s incl. TTFT, 252.03 decode, ITL p50 26.30 ms, TTFT p50 59.6 ms; c8: 345.65 tok/s incl. TTFT, 347.92 decode, ITL p50 38.29 ms, TTFT p50 88.7 ms | M2_NOTES.md §10 |
| 2026-12-22 | 6562d82 | 1.9 → 1.5 | prod-bench decode, suite prompts, each twice, 256 tokens, T = 0, K = 1, --max-concurrency 16, 5 warm passes | c16: 380.36 tok/s incl. TTFT, 381.09 decode, ITL p50 70.31 ms, TTFT p50 127.6 ms | M2_NOTES.md §10 |
| 2026-12-22 | 6562d82 | 1.7 → 1.7 | prod-bench decode, suite prompts, 256 tokens, T = 0.6, K = 2 at c1 and 1 at c4 and c8, 5 warm passes | c1: 108.40 tok/s incl. TTFT, 109.66 decode, ITL p50 17.98 ms, TTFT p50 36.0 ms; c4: 248.02 tok/s incl. TTFT, 249.81 decode, ITL p50 26.26 ms, TTFT p50 57.6 ms; c8: 341.76 tok/s incl. TTFT, 343.92 decode, ITL p50 38.24 ms, TTFT p50 87.3 ms | M2_NOTES.md §10 |
| 2026-12-22 | eb5799b | 2.0 → 1.9 | prod-bench decode, prod-bench's bench prompt, 256 tokens, T = 0, K = 2 at c1 and 1 at c4 and c8, 5 warm passes, in turn with 6562d82 | c1: 112.11 tok/s incl. TTFT, 113.48 decode, ITL p50 18.15 ms, TTFT p50 36.4 ms; c4: 283.05 tok/s incl. TTFT, 285.80 decode, ITL p50 23.17 ms, TTFT p50 71.8 ms; c8: 376.49 tok/s incl. TTFT, 379.61 decode, ITL p50 34.96 ms, TTFT p50 95.0 ms | M2_NOTES.md §10, `end-base-bench.md` |
| 2026-12-22 | eb5799b | 2.0 → 1.8 | prod-bench decode, suite prompts, 256 tokens, T = 0, K = 2 at c1 and 1 at c4 and c8, 5 warm passes, in turn with 6562d82 | c1: 116.63 tok/s incl. TTFT, 118.13 decode, ITL p50 18.12 ms, TTFT p50 36.4 ms; c4: 240.99 tok/s incl. TTFT, 242.90 decode, ITL p50 27.18 ms, TTFT p50 73.2 ms; c8: 315.85 tok/s incl. TTFT, 318.14 decode, ITL p50 41.77 ms, TTFT p50 105.3 ms | M2_NOTES.md §10, `end-base-suite.md` |
| 2026-12-22 | eb5799b | 1.9–2.9 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 4 runs of 3 warm passes in turn with 6562d82 | 117.06 tok/s incl. TTFT (116.57–117.50), 117.50 decode, ITL p50 18.09 ms (18.04–18.17), TTFT 16.2 ms, 2.12 tokens a step | `endc1.txt` |
| 2026-12-22 | 6562d82 | 1.9–2.5 | bench decode, the baseline's c1 prompt, 256 tokens, T = 0, K = 2, 4 runs of 3 warm passes in turn with eb5799b | 118.02 tok/s incl. TTFT (117.83–118.17), 118.41 decode, ITL p50 17.96 ms (17.90–17.98), TTFT 16.1 ms, 2.12 tokens a step | `endc1.txt` |
| 2026-12-22 | eb5799b | 2.0–2.1 | serve, c4, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 6562d82 | 246.80 tok/s decode (246.49–247.26), 242.25 incl. TTFT, ITL p50 27.06 ms (26.94–27.13) | `end48.s` |
| 2026-12-22 | 6562d82 | 1.7–2.0 | serve, c4, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with eb5799b | 258.65 tok/s decode (257.07–258.67), 254.17 incl. TTFT, ITL p50 25.90 ms (25.87–26.05) | `end48.s` |
| 2026-12-22 | eb5799b | 1.8–2.0 | serve, c8, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 6562d82 | 325.81 tok/s decode (325.41–327.76), 320.86 incl. TTFT, ITL p50 41.33 ms (41.04–41.34) | `end48.s` |
| 2026-12-22 | 6562d82 | 1.8–2.5 | serve, c8, suite prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with eb5799b | 362.31 tok/s decode (361.67–363.49), 356.73 incl. TTFT, ITL p50 37.13 ms (37.05–37.30) | `end48.s` |
| 2026-12-22 | eb5799b | 2.6–3.0 | serve, c8, suite prompts, 128 tokens, --mtp-full-batch 8 (24 rows), T = 0, K = 2, 3 runs in turn with 6562d82 | 305.63 tok/s decode (305.08–307.86), 301.23 incl. TTFT, ITL p50 54.33 ms (53.87–54.36) | `end24.s` |
| 2026-12-22 | 6562d82 | 2.4–2.7 | serve, c8, suite prompts, 128 tokens, --mtp-full-batch 8 (24 rows), T = 0, K = 2, 3 runs in turn with eb5799b | 347.20 tok/s decode (346.85–347.42), 342.57 incl. TTFT, ITL p50 47.82 ms (47.79–47.88) | `end24.s` |
| 2026-12-22 | eb5799b | 1.7–2.0 | serve, c16, 16 distinct prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with 6562d82 | 329.31 tok/s decode (318.22–330.01), 328.19 incl. TTFT, ITL p50 82.05 ms (81.85–83.01) | `end16.s` |
| 2026-12-22 | 6562d82 | 1.8–2.5 | serve, c16, 16 distinct prompts, 128 tokens, T = 0, K = 1, 3 runs in turn with eb5799b | 366.04 tok/s decode (362.37–366.49), 364.75 incl. TTFT, ITL p50 74.36 ms (74.12–75.06) | `end16.s` |
| 2026-12-22 | 6562d82 | 1.4 → 2.4 | bench exactness, K = 7, T = 0, LM head in full, draft head screened, 256 tokens a prompt | 32 of 32 prompts identical to K = 0, 8,192 tokens, 2.196 tokens a step | MEASURED.md, final verification of 6562d82 |
| 2026-12-22 | 6562d82 | 2.8 → 2.3 | prod-bench decode, prod-bench's bench prompt, 256 tokens, T = 0, K = 2 at c1 and 1 at c4 and c8, 5 warm passes, a second time | c1: 113.21 tok/s incl. TTFT, 114.59 decode, ITL p50 17.96 ms, TTFT p50 36.2 ms; c4: 318.31 tok/s incl. TTFT, 321.65 decode, ITL p50 20.61 ms, TTFT p50 58.1 ms; c8: 506.43 tok/s incl. TTFT, 511.41 decode, ITL p50 25.90 ms, TTFT p50 80.2 ms | MEASURED.md, final verification of 6562d82, `fin1-bench.md` |
| 2026-12-22 | 6562d82 | 2.2 → 1.8 | prod-bench decode, suite prompts, 256 tokens, T = 0, K = 2 at c1 and 1 at c4 and c8, 5 warm passes, a second time | c1: 118.00 tok/s incl. TTFT, 119.50 decode, ITL p50 17.93 ms, TTFT p50 35.7 ms; c4: 251.84 tok/s incl. TTFT, 253.73 decode, ITL p50 26.11 ms, TTFT p50 57.0 ms; c8: 347.49 tok/s incl. TTFT, 349.76 decode, ITL p50 38.06 ms, TTFT p50 88.8 ms | MEASURED.md, final verification of 6562d82, `fin1-suite.md` |
| 2026-12-23 | 6562d82 | 5.4–11.3 | prod-bench decode --prompts suite, c8, 8 distinct prompts, 128 tokens, T = 0, K = 1, warm prefix, 5 runs in turn with baffcc4, each run by its median | 352.87 tok/s decode (343.91–355.57), 349.38 incl. TTFT, ITL p50 38.13 ms | [MEASURED] 08:30–09:07 CET, entered by hand |
| 2026-12-23 | baffcc4 | 5.8–12.0 | prod-bench decode --prompts suite, c8, 8 distinct prompts, 128 tokens, T = 0, K = 1, warm prefix, 5 runs in turn with 6562d82, each run by its median | 353.03 tok/s decode (335.57–356.85), 349.92 incl. TTFT, ITL p50 37.82 ms | [MEASURED] 08:30–09:07 CET, entered by hand |
| 2026-12-23 | 6562d82 | 2.8–8.7 | prod-bench decode --prompts suite, c16, 16 distinct prompts, 128 tokens, T = 0, K = 1, warm prefix, serve --queue-capacity 16, 5 runs in turn with baffcc4, each run by its median | 367.09 tok/s decode (361.26–367.93), 366.50 incl. TTFT, ITL p50 74.02 ms | [MEASURED] 08:30–09:07 CET, entered by hand |
| 2026-12-23 | baffcc4 | 2.8–12.2 | prod-bench decode --prompts suite, c16, 16 distinct prompts, 128 tokens, T = 0, K = 1, warm prefix, 7 runs in turn with 6562d82 (2 of them with serve --queue-capacity 16), each run by its median | 430.33 tok/s decode (418.33–432.82), 428.43 incl. TTFT, ITL p50 62.97 ms | [MEASURED] 08:30–09:07 CET, entered by hand |
| 2026-12-23 | 48252ff | 20.1 → 19.4 | bench prefill, median of 3, --head-audit 128, in turn with 6562d82 (1.937 and 2.659 s before them, 1.921 and 2.584 s after) | 5,960 tokens in 1.906 s (1.868–1.943), 8,139 tokens in 2.571 s (2.565–2.572), G-P1 fail, G-P2 fail | `s1-02-main.json` |
| 2026-12-23 | 48252ff | 19.4 → 17.1 | bench prefill, median of 3, --head-audit 128, in turn with 6562d82 (1.937 and 2.659 s before them, 1.921 and 2.584 s after) | 5,960 tokens in 1.791 s (1.781–1.803), 8,139 tokens in 2.414 s (2.413–2.441), G-P1 fail, G-P2 fail | `s1-03-main.json` |
| 2026-12-23 | 42eaa2d | 7.6 → 6.7 | bench prefill, median of 4, --head-audit 128, 6 runs of three builds in turn | 5,960 tokens in 1.671 s (1.660–1.682), 8,139 tokens in 2.291 s (2.279–2.312), G-P1 pass, G-P2 pass | `s6-02-pr82.json` |
| 2026-12-23 | 77b4f0e | 6.7 → 6.4 | bench prefill, median of 4, --head-audit 128, 6 runs of three builds in turn | 5,960 tokens in 1.698 s (1.684–1.706), 8,139 tokens in 2.308 s (2.289–2.313), G-P1 pass, G-P2 pass | `s6-03-main.json` |
| 2026-12-23 | 77b4f0e | 6.4 → 6.0 | bench prefill, median of 4, --head-audit 128, 6 runs of three builds in turn | 5,960 tokens in 1.661 s (1.657–1.678), 8,139 tokens in 2.271 s (2.262–2.280), G-P1 pass, G-P2 pass | `s6-04-main.json` |
| 2026-12-23 | 42eaa2d | 6.0 → 11.7 | bench prefill, median of 4, --head-audit 128, 6 runs of three builds in turn | 5,960 tokens in 1.692 s (1.685–1.696), 8,139 tokens in 2.664 s (2.485–2.667), G-P1 pass, G-P2 fail | `s6-05-pr82.json` |
| 2026-12-23 | 42eaa2d | 3.0 → 3.1 | bench decode, `bench`'s own prompt, 256 tokens, T = 0, K = 2, 4 warm passes, --head-audit 128, 4 runs of two builds in turn | 103.2 tok/s incl. TTFT, 103.4 decode, ITL p50 17.65 ms, TTFT 16.1 ms, 1.83 tokens a step, G-D1 not judged | `dec1-01-pr82.json` |
| 2026-12-23 | 42eaa2d | 6.1 → 5.5 | bench decode, `bench`'s own prompt, 256 tokens, T = 0, K = 2, 4 warm passes, --head-audit 128, 4 runs of two builds in turn | 103.1 tok/s incl. TTFT, 103.4 decode, ITL p50 17.66 ms, TTFT 16.3 ms, 1.83 tokens a step, G-D1 not judged | `dec1-04-pr82.json` |
| 2026-12-23 | 77b4f0e | 3.4 → 3.1 | bench prefill, median of 4, --head-audit 128, in turn, and with 6562d82 (1.727 and 2.307 s, 1.651 and 2.275 s) | 5,960 tokens in 1.662 s (1.653–1.673), 8,139 tokens in 2.271 s (2.263–2.277), G-P1 pass, G-P2 pass | `s10-03-main.json` |
| 2026-12-23 | 42eaa2d | 4.9 → 4.4 | bench prefill, median of 4, --head-audit 128, in turn, and with 6562d82 (1.727 and 2.307 s, 1.651 and 2.275 s) | 5,960 tokens in 1.673 s (1.671–1.679), 8,139 tokens in 2.269 s (2.261–2.278), G-P1 pass, G-P2 pass | `s10-05-pr82.json` |
| 2026-12-23 | cc5f8cb | 8.7 → 7.6 | bench prefill, median of 4, --head-audit 128, 6 runs of three builds in turn | 5,960 tokens in 1.348 s (1.339–1.357), 8,139 tokens in 1.833 s (1.827–1.840), G-P1 pass, G-P2 pass | `s6-01-fix.json` |
| 2026-12-23 | cc5f8cb | 11.7 → 11.2 | bench prefill, median of 4, --head-audit 128, 6 runs of three builds in turn | 5,960 tokens in 1.477 s (1.402–1.558), 8,139 tokens in 1.832 s (1.827–1.841), G-P1 pass, G-P2 pass | `s6-06-fix.json` |
| 2026-12-23 | cc5f8cb | 4.4 → 4.1 | bench decode, `bench`'s own prompt, 256 tokens, T = 0, K = 2, 4 warm passes, --head-audit 128, 4 runs of two builds in turn | 103.6 tok/s incl. TTFT, 103.9 decode, ITL p50 17.58 ms, TTFT 16.1 ms, 1.83 tokens a step, G-D1 not judged | `dec1-02-fix.json` |
| 2026-12-23 | cc5f8cb | 4.9 → 4.5 | bench decode, `bench`'s own prompt, 256 tokens, T = 0, K = 2, 4 warm passes, --head-audit 128, 4 runs of two builds in turn | 103.5 tok/s incl. TTFT, 103.8 decode, ITL p50 17.61 ms, TTFT 16.2 ms, 1.83 tokens a step, G-D1 not judged | `dec1-03-fix.json` |
| 2026-12-23 | cc5f8cb | 4.5 → 1.7 | bench exactness, K = 2, T = 0, LM head in full, draft head screened, 256 tokens a prompt, --head-audit 128 | 32 of 32 prompts identical to K = 0, 8,192 tokens, 1.927 tokens a step, G-X1 pass | `exact-fix.json` |
| 2026-12-23 | cc5f8cb | 3.0 → 2.8 | bench prefill, median of 4, --head-audit 128, in turn, and with 6562d82 (1.727 and 2.307 s, 1.651 and 2.275 s) | 5,960 tokens in 1.346 s (1.315–1.422), 8,139 tokens in 1.827 s (1.816–1.851), G-P1 pass, G-P2 pass | `s10-02-fix.json` |
| 2026-12-23 | cc5f8cb | 5.7 → 4.9 | bench prefill, median of 4, --head-audit 128, in turn, and with 6562d82 (1.727 and 2.307 s, 1.651 and 2.275 s) | 5,960 tokens in 1.346 s (1.337–1.359), 8,139 tokens in 1.845 s (1.829–1.897), G-P1 pass, G-P2 pass | `s10-06-fix.json` |
| 2026-12-24 | 1533f63 | 1.8–27.6 | bench prefill, recipe `mxfp4`, median of 3 after three prompts of 8,191 tokens, --head-audit 128, 5 runs in turn with the build before it | 4,096 tokens in 0.991 s, 6,144 in 1.458 s, 8,192 in 1.930 s, 32,768 in 8.148 s (before it 2.079, 3.115, 4.209 and 17.766 s); tok/s +110.2 % (+109.5 to +132.6), +113.8 % (+95.2 to +135.8), +118.8 % (+116.3 to +134.8) and +117.7 % (+112.1 to +135.5) | [MEASURED] #151, entered by hand |
| 2026-12-24 | 1533f63 | 2.1–11.4 | prod-bench decode, recipe `mxfp4`, suite prompts, 160 tokens, T = 0, K = auto, 2 warm passes, 5 runs in turn with the build before it | c1: 98.7 tok/s decode (before it 98.6), +0.10 % (−0.47 to +0.78); c8: 228.9 tok/s decode (before it 196.7), +16.23 % (+15.38 to +19.56) | [MEASURED] #151, entered by hand |
| 2026-12-24 | 1533f63 | 8.0 → 7.8 | bench prefill, recipe `mxfp4`, median of 3 after three prompts of 8,191 tokens, --head-audit 128, in turn with 29c6f78 | 4,096 tokens in 1.043 s, 6,144 in 1.528 s, 8,192 in 2.037 s, 32,768 in 8.577 s (29c6f78: 2.120, 3.177, 4.285 and 17.994 s) | [MEASURED] #151, entered by hand |
| 2026-12-24 | 1533f63 | 1.3–2.7 | prod-bench decode, recipe `mxfp4`, 256 tokens, T = 0, 3 warm passes, prod-bench's bench prompt at c1, suite prompts and K = auto at c4 and c8, 4 runs in turn with edea70f | c1: 91.9 tok/s decode at K = 2, 93.1 at K = auto; c4: 173.4 tok/s decode; c8: 222.7 tok/s decode | [MEASURED] #157, entered by hand |
| 2026-12-24 | edea70f | 1.4–2.2 | prod-bench decode, recipe `mxfp4`, 256 tokens, T = 0, 3 warm passes, prod-bench's bench prompt at c1, suite prompts and K = auto at c4 and c8, 4 runs in turn with 1533f63 | c1: 105.5 tok/s decode at K = 2, +14.9 % (+14.1 to +17.6), 106.4 at K = auto, +14.3 % (+13.8 to +14.9); c4: 220.5 tok/s decode, +27.4 % (+26.6 to +29.1); c8: 290.0 tok/s decode, +29.6 % (+26.1 to +31.8) | [MEASURED] #157, entered by hand |
| 2026-12-24 | 1533f63 | 1.5–3.1 | cold prompts, recipe `mxfp4`, median of 3 a length after three prompts of 8,191 tokens, 4 runs in turn with edea70f | 4,096 tokens in 1.073 s, 8,192 in 2.047 s, 32,768 in 8.579 s | [MEASURED] #157, entered by hand |
| 2026-12-24 | edea70f | 1.6–3.3 | cold prompts, recipe `mxfp4`, median of 3 a length after three prompts of 8,191 tokens, 4 runs in turn with 1533f63 | 4,096 tokens in 1.052 s, 8,192 in 2.005 s, 32,768 in 8.426 s; time −1.0 % (−3.2 to +0.5), −1.7 % (−3.2 to +0.7) and −1.4 % (−2.8 to +0.5) | [MEASURED] #157, entered by hand |
| 2026-12-24 | cb8c845 | 1.4–5.6 | prod-bench decode, recipe `mxfp4`, 256 tokens, T = 0, 3 warm passes, prod-bench's bench prompt at c1, suite prompts and K = auto at c4 and c8, 4 runs in turn with edea70f | c8: 297.7 tok/s decode (edea70f 291.5), +2.2 % (+1.5 to +7.4); c4: −0.5 % (−2.4 to −0.4); c1: +0.1 to +0.2 % | [MEASURED] on #159, named in #161, entered by hand |
| 2026-12-24 | cb8c845 | 1.4–8.8 | prod-bench decode, recipe `mxfp4`, 256 tokens, T = 0, 3 warm passes, prod-bench's bench prompt at c1, suite prompts and K = auto at c4 and c8, 4 runs in turn with 9896308 | c1: 105.5 tok/s decode at K = 2, 106.5 at K = auto; c4: 220.7 tok/s decode; c8: 300.1 tok/s decode | [MEASURED] #161, entered by hand |
| 2026-12-24 | 9896308 | 1.4–3.1 | prod-bench decode, recipe `mxfp4`, 256 tokens, T = 0, 3 warm passes, prod-bench's bench prompt at c1, suite prompts and K = auto at c4 and c8, 4 runs in turn with cb8c845 | c1: 106.9 tok/s decode at K = 2, +1.3 % (+0.8 to +1.5), 107.7 at K = auto, +1.1 % (+0.8 to +1.2); c4: 225.5 tok/s decode, +2.3 % (+1.9 to +3.3); c8: 305.7 tok/s decode, +2.0 % (+1.7 to +2.3) | [MEASURED] #161, entered by hand |
| 2026-12-24 | cb8c845 | 1.5–9.8 | cold prompts, recipe `mxfp4`, median of 3 a length after three prompts of 8,191 tokens, 4 runs in turn with 9896308 | 4,096 tokens in 1.029 s, 8,192 in 1.940 s, 32,768 in 8.141 s | [MEASURED] #161, entered by hand |
| 2026-12-24 | 9896308 | 1.3–5.1 | cold prompts, recipe `mxfp4`, median of 3 a length after three prompts of 8,191 tokens, 4 runs in turn with cb8c845 | 4,096 tokens in 1.030 s, 8,192 in 1.936 s, 32,768 in 8.128 s; time −0.3 % (−2.0 to +0.1), −0.5 % (−11.6 to −0.1) and −0.2 % (−0.6 to +0.1) | [MEASURED] #161, entered by hand |
| 2026-12-24 | 9896308 | 1.4–2.1 | prod-bench decode, the default recipe, 256 tokens, T = 0, 3 warm passes, prod-bench's bench prompt at c1, suite prompts and K = auto at c4 and c8, 1 run in turn with cb8c845 | c1: 113.4 tok/s decode at K = 2 (cb8c845 113.6), 112.4 at K = auto (112.5); c4: 249.1 tok/s decode (249.6); c8: 340.7 tok/s decode (339.9) | [MEASURED] #161, entered by hand |
| 2026-12-24 | 9896308 | 1.4 → 1.6 | cold prompts, the default recipe, median of 3 a length after three prompts of 8,191 tokens, 1 run in turn with cb8c845 | 4,096 tokens in 0.961 s (cb8c845 0.962), 8,192 in 1.851 s (1.841), 32,768 in 7.784 s (7.795) | [MEASURED] #161, entered by hand |
| 2026-12-24 | 9896308 | 1.3–5.1 | serve, recipe `mxfp4`, its own time from start to ready, 4 starts; how much of the file was in the page cache was not controlled | ready in 6.761, 7.716, 10.711 and 31.538 s; weights 50.576 GiB in device memory | [MEASURED] the servers' logs of the runs above, entered by hand |
| 2026-12-24 | 9896308 | 1.4 | serve, the default recipe, its own time from start to ready, 1 start, right after one of cb8c845 on the same file | ready in 2.606 s (cb8c845 before it 8.663 s); weights 29.576 GiB in device memory | [MEASURED] the server's log of the run above, entered by hand |
