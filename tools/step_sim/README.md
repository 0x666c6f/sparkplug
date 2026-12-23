# step_sim: how long a decode step takes

It answers three questions without a GPU: how long would a step of these streams, windows and drafts take, what
would a faster kernel save, and what should the engine reckon with when it picks K. It needs Python 3 and its
standard library, and `tools/kernel_lab` beside it.

```sh
python3 -IB tools/step_sim/step_sim.py                               # selected stream counts with every window
python3 -IB tools/step_sim/step_sim.py --streams 16 --k 1            # one 32-row step
python3 -IB tools/step_sim/step_sim.py --streams 1 --k 7 --drafts 0  # eight rows that the host drafted
python3 -IB tools/step_sim/step_sim.py --streams 8 --k 1 --if "head screen=0.5"   # a call in half its time
python3 -IB tools/step_sim/step_sim.py --streams 8 --k 1 --build 3a718e6 --if experts=once   # each byte read once
python3 -IB tools/step_sim/step_sim.py --check                       # against the steps timed so far
python3 -IB tools/step_sim/step_sim.py --against <export.sqlite>     # against the steps of an nsys export
python3 -IB tools/step_sim/step_sim.py --json <file>                 # the costs of all steps
python3 -IB tools/step_sim/step_sim.py --json <file> --build 816f28d # the same by older kernels
```

Every time it prints is an `[ESTIMATE]` for a quiet host, by the kernels of 6562d82 unless `--build` names
another commit: e9a437f, eb5799b, 3a718e6, bbb05c4, 5b6fe71, 7a314ff, 816f28d or 5fcf539.

It refuses what it has no answer to, with exit status 2 and a line that says why:

- A step that no program takes: one of less than one stream, of more than 16 streams, 32 rows or 8 rows a window (4 on
  e9a437f and eb5799b), or one that makes more drafts than the next window has room for. A table leaves out the steps
  that are too large and says which, or how many, unless no step is left.
- An option that means nothing beside the others. `--json` takes `--build` alone. `--check` goes through every build and
  `--against` reads the build off the export, so they take none of `--streams`, `--k`, `--drafts`, `--same-text`, `--if`
  and `--build`.
- A second value for an option, as in `--streams 1 --streams 8`. Only `--against` and `--if` take several, and `--if` one
  for each call.
- A factor of `--if` below 0 or above 1000, or one that is no number.
- An export that cannot be read, or that has no step `plan.py` knows. The others given with it are compared all the same.

It also ends with 2 when what it has to say cannot be written, as on a full disk. A file that `--json` was to replace
then stays as it was. `--json /dev/stdout` writes the costs alone, for a pipe; the line about them goes to the standard
error.

## The model

`tools/kernel_lab/plan.py` lists the calls of a step, their launches and their bytes. Then:

1. A call alone takes 2 µs a launch, its bytes at 233 GB/s, and what its kernel computes on top.
2. Calls on one lane follow each other.
3. The two lanes of a fork share the memory. So a fork takes as long as its longer lane, or as the bytes of both
   lanes and a few µs in which not both of them read, whichever is more. In nearly every fork it is the bytes.

What the kernels compute on top was read off nsys recordings, call by call, and stands at the top of
`step_sim.py`. Two things are fits to whole steps:

- An expert's bytes count 65 % when a step reads them again. The rest comes from the L2 cache.
- Beyond its bytes a fork takes 4.5 µs for each of the first 16 rows of the step and 12 µs for each one more.
  Recordings have 1 to 5 µs a row up to 16 rows.

How many different experts a step needs is a fit to counted ones (docs/KERNEL_LAB.md §3.4).

## How good it is

`--check` compares it with 49 steps timed without nsys, on nine builds. 48 of the errors lie between −4.4 and +4.2 %.
One step is 8.0 % too long (see [below](#where-it-is-wrong)); any other beyond 5 % fails the check. The table has the
steps of M2_NOTES.md as it was at 6562d82 and as it is now, the same device code as e9a437f on a calm host (eb5799b),
and today's kernels:

| Step | Kernels | Streams × rows | Host load | Measured | Model | Error |
|---|---|---:|---:|---:|---:|---:|
| c1, K = 2 | 3a718e6 | 1 × 3 | 3–4 | 18.15 ms | 18.56 ms | +2.3 % |
| c1, K = 3 | 3a718e6 | 1 × 4 | 3–4 | 20.89 ms | 21.29 ms | +1.9 % |
| c1, K = 4 | 3a718e6 | 1 × 5 | 3–4 | 23.21 ms | 23.35 ms | +0.6 % |
| c1, K = 5 | 3a718e6 | 1 × 6 | 3–4 | 26.66 ms | 25.50 ms | −4.4 % |
| c1, K = 7 | 3a718e6 | 1 × 8 | 3–4 | 29.87 ms | 29.61 ms | −0.9 % |
| c4, eight prompts | e9a437f | 4 × 2 | 15–23 | 29.25 ms | 29.58 ms | +1.1 % |
| c8, eight prompts | e9a437f | 8 × 2 | 15–23 | 45.55 ms | 44.23 ms | −2.9 % |
| c4, one prompt | e9a437f | 4 × 2 | 13–21 | 25.48 ms | 26.56 ms | +4.2 % |
| c8, one prompt | e9a437f | 8 × 2 | 13–21 | 40.02 ms | 38.57 ms | −3.6 % |
| c4, eight prompts | eb5799b | 4 × 2 | 2 | 27.18 ms | 27.99 ms | +3.0 % |
| c8, eight prompts | eb5799b | 8 × 2 | 2 | 41.77 ms | 41.85 ms | +0.2 % |
| c4, one prompt | eb5799b | 4 × 2 | 2 | 23.17 ms | 25.03 ms | +8.0 % |
| c8, one prompt | eb5799b | 8 × 2 | 2 | 34.96 ms | 36.35 ms | +4.0 % |
| c1, K = 0 | 6562d82 | 1 × 1 | 3 | 13.81 ms | 14.12 ms | +2.3 % |
| c1, K = 2 | 6562d82 | 1 × 3 | 2 | 17.96 ms | 18.48 ms | +2.9 % |
| c1, K = 4 | 6562d82 | 1 × 5 | 2 | 21.91 ms | 22.27 ms | +1.6 % |
| c1, K = 7 | 6562d82 | 1 × 8 | 1 | 27.11 ms | 27.31 ms | +0.7 % |
| c4, eight prompts | 6562d82 | 4 × 2 | 2 | 26.30 ms | 26.37 ms | +0.3 % |
| c8, eight prompts | 6562d82 | 8 × 2 | 2 | 38.29 ms | 37.29 ms | −2.6 % |
| c4, one prompt | 6562d82 | 4 × 2 | 2 | 20.64 ms | 21.41 ms | +3.7 % |
| c8, one prompt | 6562d82 | 8 × 2 | 2 | 25.98 ms | 26.53 ms | +2.1 % |
| c8, K = 2 | 6562d82 | 8 × 3 | 1–2 | 47.69 ms | 47.48 ms | −0.5 % |

Measured is the median time between a stream's chunks, and at K = 0 what 72.4 tok/s come to. The first five are
M2_NOTES.md §12; all others stand in docs/PERF_LEDGER.md.

- **Thirteen steps were timed after the model was set,** and nothing was fitted to them: all eight of eb5799b, and those
  of 6562d82 from M2_NOTES.md §1 and §10. The one at 8.0 % is among them. The others are off by −2.6 to +4.0 %.
- **A busy host** makes every step longer, and more so the more streams it has. Against eb5799b at a load of 2, the same
  device code at 13 to 23 (e9a437f) took 6 % longer at c1, 8 to 10 % at c4 and 9 to 14 % at c8. The rows of e9a437f
  scale the model by their c1 step alone: 19.18 and 19.26 ms instead of 18.15.
- **One prompt in every stream** is faster, because the streams need the same experts. prod-bench also gives them the
  same seed, so they run one text, and its raw reports show them at two places of it, one step apart. The model
  (`--same-text`) puts half of them at each. How many really stood at each changed a step by less than 2 %.
- **nsys recordings** fit part by part (`--against`). In ten of today's kernels a step comes out 1.0 to 3.4 % too long
  at eight streams, 1.5 to 3.2 at four and 2.3 to 2.6 at one. Most of that is in the forks, 0.2 to 1.0 ms; every other
  part is within 0.3 ms. Two of the ten, `x-f8-a` and `x-f8-b`, were not quiet: their head screen took 0.2 ms longer than
  in the other two of eight streams.
- **ADR-003's 13 steps** (2 to 8 streams, K = 0 to 2) ran on an older build with slower kernels. They took 0.99 to
  1.10 times what the model gives for 3a718e6, so it follows them over streams and K.

## Where it is wrong

- **Four streams with one prompt on eb5799b: 8.0 % too long,** 25.03 ms instead of 23.17. Two smaller misses add up. On
  these kernels four streams come out 0.8 to 0.9 ms too long with different prompts as well, and on today's kernels
  equal texts are 0.8 ms too long. A cheaper second read of an expert does not explain it: four streams would need a
  price of 31 % and eight one of 56 %. Since bbb05c4 a step reads each expert once.
- **From five rows to six a c1 step got 3.45 ms longer, and the model says 2.1.** Nobody knows why yet. It is 0.6 % too
  long at five rows and 4.4 % too short at six. That was 3a718e6; six rows at c1 have not been timed since.
- **What a change to a kernel saves is known less well than a step.** The measured ones are medians of nsys recordings
  `[MEASURED: MEASURED.md, R4, R6 and R8]` and of runs through the server in turn (docs/PERF_LEDGER.md):

  | Change | Step | Model | nsys | Server |
  |---|---|---:|---:|---:|
  | experts read once, bbb05c4 | 4 × 2 | −1.4 ms | −1.1 ms | −0.9 ms |
  | | 8 × 2 | −2.1 ms | −3.0 to −3.2 ms | −2.4 ms |
  | | 8 × 3 | −7.2 ms | −4.9 ms | −6.4 ms |
  | K03's blocks for 16 rows, 5b6fe71 | 8 × 2 | −2.5 ms | −3.1 ms | −1.1 ms |
  | weights asked for earlier, 816f28d | 8 × 2 | 0 | | −0.4 ms |
  | experts start earlier, 5fcf539 | 8 × 2 | 0 | −0.8 ms | −0.6 ms |

- **Equal bytes do not give equal times.** Trials of the kernel that reads each expert once took 37.5 to 44.8 ms for an
  8 × 2 step, only by how many blocks shared an SM. The model does not know about blocks, nor about how far ahead a
  kernel asks for its weights, nor about which kernel of a block starts first.
- **Where nobody has counted or timed.** Experts were counted for three rows of one text and for 9 to 16 rows of several.
  The 30 to 39 of five to eight rows of one text and the 89 of 24 rows continue that fit. Between 17 and 23 rows no step
  has been timed on kernels newer than 3a718e6.
- **A step of one row** has a constant of its own, from one measurement (G-D0, 14.3 ms on 2762403). On today's kernels it
  is 0.3 ms too long. In recordings such steps, the first ones of a request, come out 4 to 7 % too short.
- **Windows drafted by the host have not run yet.** The nearest that has are last steps of requests: two rows and a
  drafter that only keeps its KV rows, 15.2 to 15.3 ms with nsys where the model has 15.4. Eight rows would take
  22.4 ms.
- **On builds before e9a437f,** which only `--against` meets, the heads ran stream after stream. The model has the
  launches and the bytes of that, but what the kernels compute on top as for one batch. By its own figures for two rows a
  step of 8 × 2 would take 0.65 ms longer, of 46.
- **Not in it:** what the host does between steps, prefill, windows that are trees, the full LM head, and more than
  16 streams or 32 rows, which no step program takes (docs/KERNEL_LAB.md §3.7).

## The costs, as JSON

`step_costs.json` is what `--json` writes for today's kernels; a test fails when it is no longer what the model gives.
For the engine's choice of K:

```json
{
  "format": "sparkplug-step-costs/1",
  "unit": "ms",
  "kernels": "6562d82",
  "measured": [{"streams": 1, "window": 3, "drafts": 2, "ms": 17.96, "load": "2", "source": "…"}],
  "steps": [{"streams": 1, "window": 3, "rows": 3, "off": 16.95, "track": 17.11, "draft": [17.78, 18.48, …]}]
}
```

- `window`: the rows of each stream, that is one token and `window - 1` drafts to verify. All 69 shapes of up to 16
  streams and 32 rows are ordered by stream count, then window. Costs above 24 rows extrapolate
  from the 24-row model. The draft screen charges for launches of up to eight entries each.
- `off`: no drafter in the program. `track`: the drafter only keeps its KV rows, which is what a window drafted by
  the host needs. `draft[n - 1]`: the MTP drafter makes `n` drafts for the next step, as many as the next window has
  room for.
- What a draft costs is a difference: `draft[1] - draft[0]` for the second one, `window` + 1 for its row.
- `kernels`: the commit whose kernels the times are of, as `--build` names it. The engine does not compare it with the
  kernels it runs, and the difference counts: at the average acceptance a second draft pays up to two streams by the
  table of 3a718e6, and up to five by that of 6562d82 `[ESTIMATE: the engine's KRule::make over both]`. There is no table
  for e9a437f and eb5799b: their windows end at four rows, and the engine refuses a table with a hole.
- `measured` holds steps timed on the kernels of `kernels` and a calm host (a load of up to 6), with different prompts,
  each shape once. bbb05c4 and 5b6fe71 have none. `drafts` is 0 for a step without a drafter, that is of `off`, and `n`
  for one of `draft[n - 1]`. Use these in place of the model's times where both are there, or scale.
- The choice of K rests on the ratios between steps. A busy host shifted those between c1 and c8 by up to 8 %. Those
  between values of K have only been timed on calm hosts.
- A reader should refuse another `format`, and may ignore keys it does not know.

## After a change to the kernels

1. Follow the launchers in `tools/kernel_lab/limits.py` and `plan.py`, until `plan.py --check` accepts a new export.
2. `--against <export>` shows which part of the step moved. Set the constants of its kernels by
   `anatomy.py <export> --by call`.
3. Add the build to `BUILDS`, with what it did before as an option of `plan.py`'s `Build`, and set `KERNELS`.
4. Put the new steps into `CASES`, write `step_costs.json` again, and run `test_step_sim.py`. It also compares the table
   above with the model.
