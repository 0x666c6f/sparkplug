# The MTP drafter: how to improve it, and three drafters compared

**Status:** study, 2026-12-23. It carries out the decision of
[ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §12: the MTP block that ships in the checkpoint is the
drafter that Sparkplug relies on and improves, and I train no EAGLE-3 drafter of my own. No training was started for
this document. The trial that I propose is in §8, to be accepted or refused.

**Tags.** `[MEASURED]` on one GB10 with this engine, `[MEASURED-CPU]` on its CPU, `[PUBLISHED: source]` somebody else's
figure, `[ESTIMATE]` computed, with the formula beside it, `[ASSUMPTION]` a value that nothing here supports. E[L] is
the mean number of tokens a step emits (`mean_a`), and position 1 is the first draft of a step.

**In short**

| Same model, same texts | MTP block | 3-tap EAGLE-3 v9 | DFlash-2 |
|---|---:|---:|---:|
| Tokens a step on 48 texts, K = 2, 2.25-bit and 4-bit experts `[MEASURED: replay]` | 2.038, 2.028 | 2.052, 2.054 | 1.890, 1.881 |
| The same at K = 7 | 2.397, 2.373 | 2.543, 2.528 | 2.181, 2.144 |
| tok/s at c1, K = 2, five kinds of text | 122.6, 106.7 `[MEASURED]` | 122.9, 107.1 `[MEASURED]` | |
| tok/s at c1, K = 2, gate prompt | 114.2, 92.4 `[MEASURED]` | 106.5, 87.0 `[MEASURED]` | |
| tok/s at c1, K = 2, by the cost line and the 48 texts, DFlash-2 in INT4 | 110.8, 110.9 `[ESTIMATE]` | | 98.4, 98.5 `[ESTIMATE]` |
| tok/s at c8, K = 1 | 344.0, 231.3 `[MEASURED]` | 331.7, 223.6 `[MEASURED]` | |

The second figure of a pair is for 4-bit experts. **Those that are `[MEASURED]` in tok/s are from before 2026-12-24**, when the kernels of these experts
became faster ([CUDA_KERNELS.md](CUDA_KERNELS.md) K08): the MTP block makes 106.9 tok/s at c1, K = 2 and 305.7 at c8 with the engine's own K since `[MEASURED: CUDA_KERNELS.md
K08]`. The 3-tap drafter has not been timed again. The rows of estimates, and §5, §6 and §9.3, go by the steps of today (§6.1).

- **The shipped block stays the drafter.** No other file here is faster over all, and one of them would need a port that cannot pay on this machine.
- **It does not measurably lose acceptance to the 2.25-bit experts**, so there is nothing to repair now. A realignment could gain 0 to 3 % at K = 2 `[ESTIMATE]`.
- **I recommend no full realignment now.** §8 has a trial of 1.7 to 3.3 hours of the machine that can be accepted or refused.
- **FuseSpec does not fit one GB10**: its extra rows cost more than its drafts save, and training it needs a differentiable trunk (§7).

## 1. The premise: the drafter follows the trunk that is served

A learned drafter reads the hidden states of its target and imitates its next tokens. Both change with the target.
NVIDIA's article says so of every change to a checkpoint, quoted in ADR-013 §12.2: remeasure after changing the target,
and realign the MTP block "in a dedicated follow-up stage".

Sparkplug has two targets made from one checkpoint. Recipe `w25` stores the trunk's routed experts in 2.25 bits, and
recipe `mxfp4` in the checkpoint's own 4 bits. The MTP block was trained beside the checkpoint. Its own experts are
MXFP4 in both artifacts, and its other weights are the same bytes. So:

1. **A realignment starts from the 4-bit artifact.** Texts, taps and teacher logits all have to come from the target that
   will be served, and the 4-bit one is the nearest to what the block was trained beside. A block that is fitted to
   the 2.25-bit trunk learns that trunk's rounding, and has to be fitted again when the experts change.
2. **Going from 2.25 to 4 bits is itself a change of the target.** The acceptance is to be measured again before
   anything is trained. §9.2 has that measurement.
3. **Four bits cost time on a GB10**, whatever the drafter does (§6.1). The case for serving them is quality. A
   realignment does not make that case, and has to be judged against the same recipe without it.

**Measured, the second change is small** `[MEASURED: taps on a GB10, replay on its CPU]`. The two artifacts differ in 28 tensors, the experts of the
trunk's MoE layers, and their MTP sections have the same digest. Each wrote its own greedy answers to the same 48 prompts (code 12, mathematics 10,
chat 10, JSON 8, prose 8; 384 tokens at most, which is mostly reasoning), and the same MTP block was replayed on both:

| Tokens a step of the shipped block | K = 1 | K = 2 | K = 3 | K = 7 | Drafts kept by position, K = 3 |
|---|---:|---:|---:|---:|---|
| 2.25-bit trunk, 16,046 tokens | 1.660 ± 0.009 | 2.038 ± 0.018 | 2.230 ± 0.026 | 2.397 ± 0.036 | 0.638, 0.382, 0.216 |
| 4-bit trunk | 1.664 ± 0.008 | 2.028 ± 0.018 | 2.213 ± 0.026 | 2.373 ± 0.036 | 0.641, 0.367, 0.212 |

At K = 2 that is a difference of −0.5 % with a standard error of 1.2 %, on texts that are not the same from their first difference on. **So the
block does not measurably lose acceptance to the 2.25-bit experts, and there is no loss there for a realignment to win back.** What a
realignment can still gain has to come from training the block on its own chain of drafts. The premise keeps its force for a change of
the checkpoint itself, such as a fine-tuning. For that, starting from the 4-bit artifact stays the rule.

## 2. Which weights could be trained

`DrafterKind::Plain` in `crates/sparkplug-eagle3/src/inventory.rs` is the overlay of the MTP block without the fusion of
three taps: 24 tensors, 17 of them BF16 weights and 7 F32 scales that are computed from the weights.
`sparkplug convert --base … --eagle3 …` grafts such a file as it grafts a 3-tap one.

| Part | Tensors | Parameters | In a realignment |
|---|---|---:|---|
| fuses token and hidden state | `mtp_linear` [3072, 6144] | 18,874,368 | **trained first** |
| norms | `mtp_norm`, `mtp_norm_e`, `mtp_norm_h`, and in the block `attention_norm`, `ffn_norm`, `shortcut_moe_pre_norm`, `routed_expert_norm` | 19,200 | **trained first** |
| attention | `mtp_layers.0.attention.{wq, wk, wv, wo}` | 26,738,688 | second stage |
| shared expert | `mtp_layers.0.shared_experts.{w1, w2}` | 25,165,824 | second stage |
| router and latent projections | `gate`, `routed_expert_down_proj`, `routed_expert_up_proj` | 6,291,456 | last: a changed gate sends rows to other frozen experts |
| **all 17 BF16 weights** | | **77,089,536** | 154 MB in BF16 |
| routed experts | 512 × (4,096 × 768 × 2), MXFP4 | 3,221,225,472 | frozen: 97.7 % of the block's weights, in 4 bits already |
| router biases, indexer | `mtp.moe.router_biases`, `mtp.dsa.indexer.*` | | frozen: no file of the overlay has them |
| embedding, LM head, draft head, shortlist | `EMBED_TOK`, `HEAD_INT4`, `MTP_DRAFT_HEAD`, `MTP_SHORTLIST_IDS` | | frozen: the first two are the model's. The draft head is a cut of the full head (44,800 tokens) |

None of these is read by the trunk, so **no choice here can change a token of the answer**: a draft is kept only if it is
the token that the trunk gives. What a bad drafter costs is speed.

The parts are stored at the recipe's precisions: `mtp_linear` and the shared expert in INT4 with groups of 32, attention and latent
projections in MXFP8. So 57 % of the trained weights (44.0 M) are rounded to 4 bits after the training and 41 % (31.5 M) to 8.
The gate and the norms stay in BF16. §4 has that rounding as a gap.

## 3. What exists for it

| Tool | For a realignment of the MTP block |
|---|---|
| `build_prompts.py`, `generate_onpolicy.py` | as they are. The trunk writes the texts, so the server has to run the 4-bit artifact, with the router flags of the one that will serve |
| `taps_input.py` | as it is. §3.1 |
| `sparkplug export-taps --raw-taps` | as it is. It writes three taps a row, and the plain drafter reads only the last: 12,288 of the 18,820 bytes a row are for nothing |
| `convert_taps.py`, `taps.py`, `dataset.py` | as they are. `MmapShardDataset` reads any number of shards of a directory |
| `trunk.py` | as it is for its input: it reads the embedding, the draft head, the router biases and the experts of the MTP layer, never those of the trunk. So the recipe of the trunk makes no difference to it |
| `model.py`, `train_hass.py` | small changes. `HassConfig.use_3tap = False` trains the plain drafter, and no option of the command line sets it. Nothing freezes a part of the weights or gives it a learning rate of its own |
| `sparkplug convert --base … --eagle3 …` | as it is for the 24 tensors. There is a test that such a graft is the conversion of the patched checkpoint |
| the `replay` example of `sparkplug-eagle3` | as it is. It judges a drafter offline on held-out texts, and its steps are the engine's (ADR-013 §2.7) |

### 3.1 What ran on the real model for this study

The README of the trainer said that no real server had been asked and that no artifact of a real model had been read. Both have
been done now, on a GB10 `[MEASURED]`:

| Step | Default artifact, 2.25-bit experts | `mxfp4` artifact |
|---|---|---|
| `generate_onpolicy.py` against `sparkplug serve --mtp-k 0`, 48 prompts, 8 at a time, at most 384 tokens, temperature 0 | 48 of 48, 16,108 tokens in 68.9 s, 233.9 tok/s with its start and end | 48 of 48, 15,721 tokens in 105.2 s, 149.4 tok/s |
| `taps_input.py --server` | 48 of 48 sequences have the lengths that the server had counted, 17,943 tokens | 48 of 48, 17,556 tokens |
| `sparkplug export-taps --raw-taps`, with the streams of five layers beside the shard | 17,943 rows in 27 s with the start, 337.7 MB of shard | 17,556 rows in 2 min 18 s with the start, 330.4 MB |
| `trunk.load_trunk_hooks`, on the CPU | embedding, draft head, router biases and experts read with their checksums in 43 s | the same tensors |

Two things came out of it:

- **The replay could not tell where the prompts end.** It took a text as greedy only if every token behind the prompt is the best
  one of the prefill, and at near-ties a decode step decides otherwise. It takes the lengths from the manifest of `taps_input.py`
  now (`replay --manifest`).
- **`export-taps` can write more than three taps** (`--streams-after`, [API_AND_CLI.md](API_AND_CLI.md) §5.1), which §9.3 needed.

## 4. What is missing before a real run

In the order in which it would stop one:

1. **PyTorch with CUDA on the GB10.** The environment that the tools were tested in has a CPU build. No step of full size has run on
   any device, so the memory and the time of one are estimates (§5).
2. **The weights to start from.** An artifact has the block at its recipe's precisions, and `--init-from-checkpoint` takes the 17
   BF16 tensors under their Hugging Face names. They have to be cut out of the checkpoint's own files. That option has not met
   the real tensors yet.
3. **A plain run from the command line**: a flag for `use_3tap = False`, and one that names the tensors to train. Both are a few
   lines each, with tests.
4. **The rounding of the weights.** The trainer's weights have the values of BF16, and the artifact stores INT4 and MXFP8. A
   small change of a weight can be rounded away or doubled. Either the rollout rounds as the converter does, with the gradient passed
   straight through, or the gate is on the grafted artifact alone. For a first trial the second is enough: §6.3 judges only what was grafted.
5. **Taps of a prefill against taps of a step.** `export-taps` reads a text in prefill passes. The drafter of a running engine reads
   the taps of decode steps, which differ by 2.6 % at the last layer (relative L2 norm, the mean of 155 rows, up to 31 % in one row,
   with the same best token in all) `[MEASURED: docs/API_AND_CLI.md §5.1]`. The plain drafter reads that layer alone. Whether that costs
   acceptance shows in the engine, not in the replay, so the gate has a run of both.
6. **Resuming.** `--resume` goes on with an unfinished run and refuses a damaged state. It has been tested on the tiny architecture only.
7. **Contexts beyond 2,048 rows.** The trainer has no indexer, so a chain attends to all rows and `--max-seq-len` ends at 2,049. The
   engine's indexer selects 2,048 rows of a longer text. The held-out texts need some that are longer.

Not missing: support for a 4-bit trunk. The trainer never reads the trunk's experts, and the capture is the engine's.

## 5. What it would cost on one GB10

Every row is an `[ESTIMATE]`, with T the tokens of the sequences, of which the trunk wrote A.

| | Formula | For the trial of §8: T = 0.6 M, A = 0.5 M | For a full run: T = 4 M, A = 3 M |
|---|---|---:|---:|
| Writing the texts | A ÷ 300 tok/s, eight streams of different texts: 290.5 tok/s with 2.25-bit experts `[MEASURED: docs/PERF_LEDGER.md]`. With 4-bit experts 305.7 `[MEASURED: docs/CUDA_KERNELS.md K08]`, eight streams with the engine's own K | 0.5 h | 2.8 h |
| Capture | T ÷ 1,100 tok/s `[MEASURED: docs/API_AND_CLI.md §5.1]` | 0.2 h | 1.0 h |
| SPK3TAPS shards | T × 18,820 B | 11.3 GB | 75.3 GB |
| `.e3hs` shards | the same again, until the first are deleted | 11.3 GB | 75.3 GB |
| … if both held the last tap only | T × 6,532 B | 3.9 GB | 26.1 GB |
| Training | see below | 0.2 to 0.6 h an epoch | 1.2 to 3.5 h an epoch |

**The work of a training step.** One pass of the block is 77.1 M (the overlay) + 62.9 M (ten routes of 2 × 4,096 × 768) + 137.6 M
(the draft head, 44,800 × 3,072) = 277.6 M multiply-adds a row. A chain of K = 5 passes, times 3 for forward and backward, is 4.16 G
a row. Over A = 0.5 M rows that is 2.1 × 10¹⁵, or 0.06 h at 9 T multiply-adds a second and 0.19 h at 3 T. The engine's own
prefill reaches 35 T `[MEASURED: docs/M1_NOTES.md]`, and I take a tenth to a quarter of it for PyTorch `[ASSUMPTION]`. The attention over the
context, the loss and routing with one matrix product per expert come on top. The table has three times the result for that
`[ASSUMPTION]`. The first step that runs replaces all three.

**Memory.** Experts in FP32 12.88 GB, embedding in BF16 1.61 GB, draft head in FP32 0.55 GB, the trained weights with gradient and two
moments of Adam 77.1 M × 16 B = 1.23 GB: 16.3 GB before any activation. The activations of 4 sequences of 1,024 rows and 5 passes are,
at some 40 stored vectors of 3,072 to 4,096 FP32 values a pass and row `[ASSUMPTION]`, 4,096 × 5 × 40 × 4,096 × 4 B = 13.4 GB. About 30 GB
together, which fits beside nothing that serves: the engine with 4-bit experts holds 50.6 GiB of weights, 6.6 GiB of KV and rings for eight slots, and up to 4 GiB of
checkpoints `[MEASURED: the server's memory plan]`. So the trunk writes texts and taps first
and is stopped, and then the block is trained.

**Against the article's range.** Table 1 has 1 to 10 billion tokens for a separate head. One billion tokens are 1 × 10⁹ ÷ 1,100 tok/s
= 10.5 days of capture and 18.8 TB of shards on this machine `[ESTIMATE]`. That is the plainest reason why training a head from
nothing is not a project for one GB10, and why moving weights that are already good may be one.

## 6. What it could gain, and how it is judged

### 6.1 The step that the drafts have to pay for

The engine's own cost line for a single stream (`CostLine::default`, fitted to steps timed on a GB10 with the default recipe, within
3 %) is

```
step(K) = 12.7 ms + 1.3 ms × (1 + K) + 0.09 ms + 0.85 ms × K                       2.25-bit experts
```

For 4-bit experts I first added what their bytes take, 3,342,336 B an expert against 1,769,472, and had 22.6 ms at K = 2. Since 2026-12-24 a step no longer
reads all of them: nine in ten columns of W2 have an activation of zero and are skipped, and W1 is read once for all rows that need it
([CUDA_KERNELS.md](CUDA_KERNELS.md) K08). So the steps are timed now, on `main` 4e19e466, the median time between two chunks of a stream over 4 servers with prompts of
SPEED-Bench at temperature 0 `[MEASURED]`:

| Streams | K = 0 | K = 1 | K = 2 | K = 3 |
|---:|---:|---:|---:|---:|
| 1 | 14.2 ms | 16.2 ms | 18.3 ms | 20.8 ms |
| 2 | 16.0 ms | 20.4 ms | 23.7 ms | 27.1 ms |
| 3 | 18.1 ms | 24.0 ms | 29.3 ms | 34.2 ms |
| 4 | 20.8 ms | 27.4 ms | 34.4 ms | 40.4 ms |
| 6 | 24.7 ms | 35.1 ms | 45.3 ms | 53.5 ms |
| 8 | 28.6 ms | 42.0 ms | 54.3 ms | 69.5 ms |
| 12 | 37.1 ms | 56.2 ms |  |  |
| 16 | 44.1 ms | 72.1 ms |  |  |

One stream takes the steps of the line above within 3 %. Eight take 8 to 9 % more than the engine's table for the default recipe has at K = 1 and 2, 4 %
more at K = 0 and 16 % at K = 3. More drafts than three were not timed with these kernels.

**`--k-policy auto` keeps one table of steps for both recipes.** It weighs drafts by the engine's own table ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md)). I gave it the
steps above in its place, all of them up to 16 streams, and ran 4-bit experts with either table by turns, beside fixed K: SPEED-Bench, 11 categories, temperature 0, five
rounds. The second table changed the decode rate by +0.5 % at one stream (−0.1 to +0.6 by round), −1.7 % at four (−1.9 to +2.6) and +1.3 % at eight (−1.9 to +2.5)
`[MEASURED]`, which is no gain. At eight streams the engine even used one draft in the same share of its steps, 67 %, with either table. A K is picked by the ratio of the
steps to each other, and up to eight streams that has hardly moved. The best fixed K is 2 at one stream and 1 at four and eight, and `auto` is 0.4 % ahead of it, 1.1 % ahead and
1.1 % behind (medians). For the six numbers of `--step-costs`, `pass=11.80,row=1.47,batch=0.10,entry=0.63,draft=0.85,draft-entry=0.11` misses none of the steps above by more than 3.5 %.

**Why `auto` stays behind one draft at eight streams.** The draft head is surer than it is right. I recorded its drafts and their scores behind every token of 152 answers of
SPEED-Bench, 11 categories, temperature 0, up to 256 tokens, and what the model then said `[MEASURED]`:

| | 4-bit experts: score | history | right | 2.25-bit: score | history | right |
|---|---:|---:|---:|---:|---:|---:|
| First draft | 0.762 | 0.676 | 0.659 | 0.765 | 0.688 | 0.674 |
| Second draft, behind a right first one | 0.725 | 0.601 | 0.594 | 0.733 | 0.618 | 0.612 |
| Both | 0.544 | | 0.391 | 0.554 | | 0.413 |

The history is how often the drafts of the request were right so far, as `k::Acceptance` counts them. `auto` picks the rows of a step by the score, and the drafts to be made
by the mean of score and history. The scores are too high in each of the 11 categories; only over the first eight tokens of an answer are they not. At eight streams with 4-bit
experts a second row pays if both drafts are right in about 44 % of the cases `[ESTIMATE: from the steps timed]`. In the steps that `auto` ran with two, the scores said 61 %
and it was 47 %, so they bring next to nothing. And 22 % of the second drafts made there were never verified, which makes a step 1.9 ms longer for nothing, 42.8 ms in place
of 40.9 `[MEASURED: 11 categories, 96 tokens an answer]`.

**A better estimate wins too little, so the engine keeps its own.** I replayed these answers with the engine's planner and the steps it was timed at, one category at a time,
each number from 24 draws of the texts. Decode rate against `auto` in % `[ESTIMATE: replay with measured steps]`:

| Streams, 4-bit experts | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Scores corrected to what was right, drafts made by the history alone | +0.3 | +0.5 | +0.8 | +0.3 | 0.0 |
| K = 1 | −6.1 | −4.4 | +0.7 | +0.7 | +0.2 |
| K = 2 | −0.5 | −0.2 | −2.8 | −5.1 | |
| The best K up to 2 for each step, known in advance | +12.5 | +9.1 | +6.8 | +4.7 | +5.5 |

| Streams, 2.25-bit experts | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Scores corrected to what was right, drafts made by the history alone | +0.2 | +0.5 | −0.2 | +0.2 | 0.0 |
| K = 1 | −8.1 | −4.6 | −1.2 | +0.7 | +0.1 |
| K = 2 | −0.4 | −0.2 | −1.1 | −4.1 | |
| The best K up to 2 for each step, known in advance | +10.4 | +8.0 | +6.1 | +4.8 | +4.5 |

The last row is out of reach: it knows which drafts are right. With what the engine knows when it picks, I found no rule that wins more than 0.8 % at eight streams with the
4-bit experts and one category at a time. With the categories mixed the corrected scores win 0.7 % there and lose 0.3 % at four streams with 2.25 bits; a limit of one draft
from five streams on wins 0.6 % by category and 1.1 % mixed, but a text whose drafts are right nine times in ten would lose about 11 %. The steps of 2 and 16 streams with
2.25 bits are those of `CostLine::default`, the others were timed. Answers of up to 1,024 tokens and temperature 1 change nothing: +0.3 and +0.5 % at eight streams with 4-bit
experts. The recording stands for the real steps: these left the same drafts at all 34,703 places I compared, with `auto`, K = 1 and K = 2 and 1 to 16 streams, and the same
scores wherever `auto` asked for them `[MEASURED]`.

### 6.2 The gain

**There is a published example of what such a training gives**: the 3-tap file of §9 is this very block, trained on chains of five passes over 19,996
prompts, with a fusion of two more taps on top. On the 4-bit trunk it keeps more drafts than the shipped block by
`[MEASURED: replay, same texts for both]`

| K | 1 | 2 | 3 | 5 | 7 |
|---|---:|---:|---:|---:|---:|
| Tokens a step, against the shipped block | +0.6 ± 0.3 % | +1.3 ± 0.4 % | +2.7 ± 0.5 % | +5.5 ± 0.7 % | +6.5 ± 0.7 % |

The gain grows with K, since training on chains mends the later drafts. But a GB10 runs fastest at K = 2, where it is small. With E[L] of the 4-bit
trunk and the steps of §6.1, tok/s = E[L] ÷ step `[ESTIMATE]`:

| 4-bit experts | E[L], K = 2 | tok/s, K = 2 | E[L], K = 3 | tok/s, K = 3 |
|---|---:|---:|---:|---:|
| The shipped block | 2.028 | 110.9 | 2.213 | 106.5 |
| As good as the 3-tap file | 2.054 | 112.3 | 2.273 | 109.4 |
| The gate of the trial, +3 % at K = 2 | 2.089 | 114.3 | | |
| Every draft kept, the limit | 3 | 164.1 | 4 | 192.5 |

**What I expect of a realignment is 0 to 3 % at K = 2, 0 to 3 tok/s** `[ESTIMATE: the row of the 3-tap file, twice its gain at the most]`. That is
less than what the faster kernels of 2026-12-24 brought.

### 6.3 The gates

In this order, and each one stops the trial if it fails:

1. **Offline, on held-out texts** of the 4-bit trunk that no training shard has: `replay` of the shipped block and of the grafted
   one. Tokens a step at K = 2 at least 3 % higher, with the lower end of the 95 % interval above 0. The interval comes from
   resampling whole texts, not tokens. No kind of text (code, mathematics, JSON, chat, prose) may lose more than 2 %.
2. **Exactness.** `bench --suite exactness` on the grafted artifact: 32 of 32 prompts with the text of K = 0 at temperature 0. A
   drafter cannot change a token, so a difference is a defect of the graft or of the engine, never a price to pay.
3. **In the engine.** At least five alternated pairs at c1, each pair in one session: median tok/s at K = 2 at least 2 % higher,
   and every pair on the same side. The acceptance at each position within two standard errors of the replay's, which is the check for
   §4, point 5.
4. **Eight streams.** At K = 1, on eight different prompts, no slower than the shipped block within the spread of the pairs.

A result between 0 and 3 % at gate 1 is written down and not served: the artifact, its provenance and one more thing to keep apart cost more
than that is worth.

## 7. FuseSpec: the target drafts for itself

arXiv 2612.37709, "FuseSpec: Draft and Verify in Parallel with a Unified Model for Efficient Self-Speculative Decoding",
22 December 2026. All figures of the paper are `[PUBLISHED: arXiv 2612.37709]`.

**What it is.** The target stays frozen. A LoRA adapter of rank 512 on its attention projections, and on selected projections of recurrent layers
in hybrid models, is switched on row by row. One pass verifies the last drafts (adapter off) and at the same time makes the
next ones (adapter on): for M prefixes that may turn out to be accepted, a block of B = 16 rows of mask tokens each. A small network
estimates which prefixes are worth it, and a head on pairs of tokens corrects the draws. So there is no pass of a drafter, but M × B more rows in
the pass of the target.

| | FuseSpec | EAGLE-3 | DFlash | DSpark |
|---|---:|---:|---:|---:|
| Parameters added to Gemma4-26B-A4B | 373 M | 133 M | 430 M | 564 M |
| Tokens per pass of the target, Gemma4-26B-A4B, greedy, mean of five input lengths, trained on the same data | 4.6 | 2.4 | 2.7 | 2.8 |

The training: about 1.58 million trajectories (prompts of up to 4,096 tokens, answers of up to 2,048), and 25,000 updates for the
Gemma4 target. The timings are from one GB200. The paper announces trained weights. On 2026-12-23 the four repositories that it names were not
public (HTTP 401), and none of them is for this model.

**What it would cost to run here.** On a GB200, 16 more rows cost a dense 14B target 1.8 % of a round (M from 1 to 2). In this model on
a GB10 every row reads routed experts of its own. With the cost line of §6.1, 2.7 ms for a program with more than one entry, and 97 M parameters of adapter for the
nine attention layers alone (rank 512 × (2 × 7,168 + 2 × 3,328) × 9, in BF16 193 MB or 0.83 ms a pass), `[ESTIMATE]`:

| Verified rows + M × B | Rows | 2.25-bit pass | tok/s if 4.6 tokens are kept | 4-bit pass | tok/s if 4.6 are kept |
|---|---:|---:|---:|---:|---:|
| 8 + 1 × 16 | 24 | 47.5 ms | 97 | 63.0 ms | 73 |
| 8 + 2 × 16 | 40 | 68.3 ms | 67 | 85.3 ms | 54 |

The 4-bit columns are older than the kernels of 2026-12-24 and too pessimistic: a step of 24 rows, eight streams at K = 2, takes 54.3 ms with its drafts `[MEASURED: §6.1]`.
The verdict does not rest on them, for the 2.25-bit pass is still the shorter one.

The 4.6 is Gemma4's figure from windows of up to 16 verified rows, and the engine has 8, so both columns flatter it. The MTP block runs at
110 to 115 tok/s at K = 2 `[MEASURED: §9.2; docs/M2_NOTES.md §12]`. With one block of 16 rows FuseSpec has to keep 47.5 ms × 115 tok/s = 5.5 tokens a pass to be as fast, which is more than any figure of the
paper for its MoE target. For several streams it is worse, since every stream brings its own M × B rows: eight streams would run
at least 8 × 24 = 192 rows a pass, where a program has 32.

A block of four rows behind four verified ones would be a 24.0 ms pass, and break even at 2.8 tokens a pass `[ESTIMATE]`. That is the only shape that
could pay on this machine. Nobody has published it.

**What it would cost to train.** 25,000 updates of 2,043 blocks of 32 tokens are 1.63 × 10⁹ tokens through the whole target, forward and backward.
At a third of the engine's cold prefill rate (3,520 ÷ 3 = 1,173 tok/s) that is 16 days without a pause `[ESTIMATE]`, and the engine has no backward pass. The gradient has to go through all 40
blocks and their quantized experts, in a differentiable copy of the trunk that does not exist. A realignment of the MTP block reads
stored taps, and never runs the trunk while it trains: hours instead of weeks (§5).

**Assessment.** Not for one GB10: the rows cost too much in a MoE model whose memory is the bound, and the training is out of reach. What is worth
keeping in mind is the direction. If weights for this model are published, the first thing to measure is the short block, offline, and only then the engine.

## 8. Recommendation, and a first trial

**Recommendation: rely on the block as it ships, with K = 2 for one stream and K = 1 for eight, and start no full realignment now.** Four
findings carry it:

- There is no loss from the 2.25-bit experts to win back (§1): −0.5 ± 1.2 % at K = 2.
- The nearest published example of the training, with 19,996 prompts and a fusion on top, gains 1.3 % at K = 2 (§6.2).
- A single stream is fastest at K = 2, and training mends mostly the drafts behind that.
- Other shapes of draft do not use the block better at this K. In the replay the second candidate was right in 839 of the 2,485 steps whose
  first draft was wrong `[MEASURED: 2.25-bit trunk]`. As a second row that is worth 0.36 × 0.34 = 0.12 tokens a step, where the
  second draft of the chain is worth 0.38.

A realignment becomes the right work when the trunk changes in more than its rounding: a fine-tuned or a new checkpoint. Then the
first step is a replay like the one of §1, which costs minutes, and only a loss that it shows is a reason to train.

**A first trial, to be accepted or refused.** It answers one question that no measurement here can: does training the shipped block on
its own chain gain anything at K = 2, without the other two taps? It is the smallest run that would tell.

| | |
|---|---|
| Trunk | the `mxfp4` artifact, unchanged and frozen, K = 0 while it writes |
| Texts | 1,200 prompts of `build_prompts.py`, answered by the trunk at temperature 0, at most 512 tokens: about 0.6 M tokens, 0.5 M of them answers `[ESTIMATE]`. 60 more prompts are set aside before anything is trained |
| Start | the shipped block's 17 BF16 weights, `use_3tap = False` |
| Trained | stage A: `mtp_linear` and the norms, 18.9 M parameters. Stage B, only if A gains something on the held-out texts: all 77.1 M |
| Loss | the trainer's own, over chains of three passes instead of five, since the engine runs two |
| Work before it | points 1 to 3 of §4: PyTorch with CUDA, the 17 tensors cut from the checkpoint, two options of `train_hass.py` with their tests |
| Machine time | 0.5 h of texts, 0.2 h of capture, at most 4 epochs of 0.2 to 0.6 h, about 0.2 h for graft and replay: 1.7 to 3.3 h `[ESTIMATE: §5]` |
| Disk | 23 GB of shards, and 54.4 GB for the one grafted artifact while it is judged `[ESTIMATE: §5]` |
| Judged by | the gates of §6.3, in their order |
| Stops | after stage A if the held-out texts show no gain at K = 2. After stage B below +3 %. After 4 epochs in any case |

**What I expect:** that it ends at gate 1, with a gain between 0 and 3 % `[ESTIMATE: §6.2]`. So refusing it costs little. Accepting it buys a certain answer for an
afternoon of the machine, and tools that are proven for the day the checkpoint changes. **It has not been started, and is not to be started without approval.**

## 9. Three drafters on the same model

### 9.1 What they are

| | MTP block | 3-tap EAGLE-3 | DFlash-2 |
|---|---|---|---|
| Source | the model's checkpoint | [andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap](https://huggingface.co/andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap), `eagle3_v9_stock_20k.safetensors`, revision `26fc6495` | [TensorFold/NemoChonk-Nano-95B-A7B-DFlash2](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2), revision `58774b4a` |
| File | in the artifact | 219,652,592 B, SHA-256 `832b1e55…` | 1,843,449,008 B, SHA-256 `7c0a4ac7…` |
| Licence | Mistral 5 Ecosystem Open-Weight License | the same | the same |
| Drafts | one layer, one pass for each draft | the same block with other weights, and a matrix that fuses three taps | five layers, one pass for a block of 16 rows, and a selector over 32 candidates a row |
| Parameters beside the frozen parts | 77.1 M | 105.4 M | 921.7 M, 134.2 M of them two tables of the selector |
| Reads of the trunk | the final readout | the residual behind layers 2 and 20, and the final readout | the readout behind blocks 0, 10, 19, 29 and 39 |
| Trained on | not known | 19,996 prompts; the author's engine runs the checkpoint's 4-bit experts `[PUBLISHED: HF model card]` | 84,987 conversations, 46.28 M tokens, seen 250.08 M `[PUBLISHED: TensorFold HF]` |

**Licences.** Both repositories carry the same `LICENSE.md`, byte for byte, the Mistral 5 Ecosystem Open-Weight License: a changed MIT
license that asks operators of a model as a service, and companies above a revenue limit, for a commercial licence, and exempts
internal tests and benchmarks. Weights of either are therefore measured here and not redistributed. The engine that the EAGLE-3 file comes from
is under the MIT licence. No code of it was taken for this work, and what `crates/sparkplug-eagle3` owes it is in [NOTICE](../NOTICE), as before.

### 9.2 MTP against the 3-tap EAGLE-3

**The file fits as it is** `[MEASURED-CPU]`. Its 25 tensors have the names, types, shapes and offsets of `hf_tensors` in
`crates/sparkplug-eagle3/src/inventory.rs`, its scales are the ones the converter computes, and `sparkplug convert --base … --eagle3 …`
wrote and verified a grafted artifact without a change to the code: ten tensors of the MTP section replaced, `mtp.eagle3.fc_3tap` and
`mtp.eagle3.taps` added, every other section byte for byte the base's.

**It runs end to end on the GPU** `[MEASURED]`: capture of the three taps, fusion (`kernels/eagle3.cu`), drafts, several streams. Every one of
the 13 answers whose text the harness keeps (five kinds of text at K = 2 and 3 at c1, eight prompts at c8) is the same with both drafters.

**Speed on the default artifact, 2.25-bit experts** `[MEASURED]`. The file's author runs 4-bit experts, so this is not the trunk that it was trained for, and the table
after the next one is the fair comparison. Six alternated pairs of one server each, `prod-bench decode`, 256 tokens at temperature 0, host load 2 to 12. Decode
tok/s, medians; in brackets the lowest and the highest pair:

| c1 | K = 2, MTP | 3-tap | Difference | K = 3, MTP | 3-tap | Difference |
|---|---:|---:|---:|---:|---:|---:|
| the prompt of gate G-D1 | 114.2 | 106.5 | −6.8 % (−7.3, −6.0) | 109.8 | 100.8 | −8.5 % (−8.6, −7.7) |
| edit of a file | 145.8 | 149.5 | +2.5 % (+2.2, +3.0) | 158.7 | 170.4 | +7.5 % (+6.6, +8.2) |
| JSON | 118.2 | 126.1 | +6.4 % (+5.8, +7.5) | 115.2 | 119.7 | +4.1 % (+3.4, +4.6) |
| quotations | 113.0 | 104.6 | −7.7 % (−14.4, −5.8) | 103.4 | 102.0 | −1.2 % (−2.4, −0.8) |
| prose | 122.1 | 129.5 | +6.1 % (+5.1, +9.5) | 117.8 | 130.1 | +10.6 % (+9.6, +22.4) |
| code | 119.7 | 115.2 | −3.9 % (−4.3, −2.2) | 113.8 | 109.7 | −3.5 % (−4.8, −3.2) |
| the five kinds together, same number of tokens each | 122.6 | 122.9 | +0.3 % (−1.4, +1.3) | 119.3 | 122.4 | +2.9 % (+1.8, +5.1) |

At eight streams with eight prompts and K = 1, three pairs: 344.0 against 331.7 tok/s, −3.4 % (−3.6, −3.0).

| Drafts kept per step, by position, and tokens a step | MTP | 3-tap |
|---|---|---|
| gate prompt, K = 2 | 0.691, 0.366: 2.057 | 0.595, 0.336: 1.931 |
| gate prompt, K = 3 | 0.703, 0.378, 0.189: 2.270 | 0.617, 0.333, 0.150: 2.100 |
| five kinds, K = 2 | 0.727, 0.506: 2.233 | 0.718, 0.531: 2.249 |
| five kinds, K = 3 | 0.711, 0.477, 0.285: 2.473 | 0.707, 0.507, 0.346: 2.560 |
| eight streams, K = 1 | 0.689: 1.689 | 0.653: 1.653 |

A step takes 18.0 ms with the MTP block and 18.1 ms with the 3-tap one at K = 2 (tokens a step ÷ tok/s), so the fusion costs about 0.1 ms and the rest is
acceptance.

**Speed with 4-bit experts, the fair comparison** `[MEASURED, with the kernels of before 2026-12-24]`: the author's v9 engine uses the checkpoint's native 4-bit experts. The `mxfp4` artifact and
the same file grafted onto it, five alternated pairs, otherwise as above:

| c1 | K = 2, MTP | 3-tap | Difference | K = 3, MTP | 3-tap | Difference |
|---|---:|---:|---:|---:|---:|---:|
| the prompt of gate G-D1 | 92.4 | 87.0 | −5.8 % (−6.2, −5.5) | 84.1 | 81.4 | −3.4 % (−3.5, −2.8) |
| edit of a file | 124.3 | 121.5 | −2.3 % (−2.4, −2.0) | 132.3 | 139.0 | +5.3 % (+4.3, +5.5) |
| JSON | 101.6 | 109.7 | +7.9 % (+7.4, +8.1) | 96.9 | 105.3 | +8.7 % (+8.6, +9.1) |
| quotations | 103.6 | 108.5 | +4.7 % (+1.9, +5.3) | 98.9 | 107.8 | +8.7 % (+8.5, +9.5) |
| prose | 107.6 | 108.0 | +0.3 % (−0.1, +0.6) | 108.4 | 106.9 | −1.2 % (−2.2, +7.8) |
| code | 99.8 | 92.7 | −7.1 % (−7.3, −7.0) | 95.7 | 87.9 | −8.1 % (−8.4, −7.9) |
| the five kinds together, same number of tokens each | 106.7 | 107.1 | +0.5 % (−0.2, +0.7) | 104.8 | 107.0 | +2.1 % (+2.0, +3.8) |

At eight streams and K = 1, five pairs: 231.3 against 223.6 tok/s, −3.5 % (−3.6, −2.9). Drafts kept per step, MTP and 3-tap: gate prompt at K = 2
0.635, 0.373 and 0.602, 0.301; five kinds at K = 2 0.776, 0.569 and 0.773, 0.603; at K = 3 0.778, 0.563, 0.352 and 0.762, 0.585, 0.417; eight streams 0.664 and
0.633. So **the 4-bit trunk does not change the picture**: the two are level at K = 2 over the kinds, the 3-tap file is 2 % ahead at K = 3, and it loses on the gate prompt, on code
and at eight streams.

**On 48 texts, by replay** `[MEASURED: taps on a GB10, replay on its CPU]`, each trunk with its own greedy answers and both drafters on the same ones:

| Tokens a step | 2.25-bit: MTP | 3-tap | Difference | 4-bit: MTP | 3-tap | Difference |
|---|---:|---:|---:|---:|---:|---:|
| K = 1 | 1.660 | 1.664 | +0.2 ± 0.3 % | 1.664 | 1.673 | +0.6 ± 0.3 % |
| K = 2 | 2.038 | 2.052 | +0.7 ± 0.4 % | 2.028 | 2.054 | +1.3 ± 0.4 % |
| K = 3 | 2.230 | 2.276 | +2.1 ± 0.6 % | 2.213 | 2.273 | +2.7 ± 0.5 % |
| K = 7 | 2.397 | 2.543 | +6.1 % | 2.373 | 2.528 | +6.5 ± 0.7 % |

**What this says of the decision.** The article's "lower AL than MTP" does not hold for this file on this model: over the 48 texts it is level at
K = 1 and a little ahead at K = 2 and 3. It is also not a better drafter to serve. The sign depends on the text, by −9 to +11 %, the gate prompt and eight streams lose on both trunks, and at
K = 2, where the gate prompt and most kinds of text run fastest, the mean gain is at most about one per cent. The reasons of ADR-013 §12.3 that carry the decision are the other ones: the block comes with
the checkpoint, costs the same step, and is what follows the checkpoint when that changes.

### 9.3 DFlash-2, offline

**The author's figures** `[PUBLISHED: TensorFold HF]`, on an M5 Ultra with the checkpoint's 4-bit experts: 2.57 tokens a round at
temperature 0 and 2.42 at 1.0 over 18 prompts. Over 11 prompts a mean of 150.2 tok/s, against 130.9 for the author's adaptive tree of MTP drafts and 98.5
without drafts.

**How it was measured here.** `sparkplug export-taps --streams-after 0,10,19,29,39` writes the wide residual behind the five blocks, and a
forward of the drafter in FP32 on the CPU drafts behind every token that the trunk wrote. So the texts, and the trunk behind them,
are the same as for the other two drafters. The forward is mine, written from the tensors, `config.json` and the scheme of Muse's drafter; there
was no reference output to hold it against.

**How the taps are to be read is the one thing the file leaves open.** I tried the conventions on the first draft of 861 positions of 16
texts and more `[MEASURED: taps on a GB10, drafter on its CPU]`. The residual without a norm gives 0.56 to 0.63, any normed one 0.63 to 0.64, and
the best is the one of the next block's gains, normed: 0.637, 0.488 and 0.350 kept at the first three positions behind any token. The model card has 0.682, 0.502
and 0.398 on its own texts `[PUBLISHED: TensorFold HF]`. The figures below are for that convention. The second best, the final readout with its norm, is
1 to 3 % lower.

**Tokens a step on the same 48 texts** `[MEASURED: taps on a GB10, drafters on its CPU]`; in brackets the 95 % interval from resampling whole texts:

| K | 2.25-bit: MTP | DFlash-2 | 4-bit: MTP | DFlash-2 |
|---|---:|---:|---:|---:|
| 2 | 2.038 | 1.890 (1.838–1.944) | 2.028 | 1.881 (1.824–1.941) |
| 3 | 2.230 | 2.041 (1.973–2.114) | 2.213 | 2.008 (1.936–2.084) |
| 5 | 2.370 | 2.155 (2.068–2.251) | 2.344 | 2.112 (2.022–2.210) |
| 7, the engine's limit | 2.397 | 2.181 (2.090–2.283) | 2.373 | 2.144 (2.048–2.251) |
| 15, all that it drafts | | 2.200 (2.104–2.309) | | 2.159 (2.059–2.270) |

| Drafts kept by position, K = 7 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MTP, 2.25-bit | 0.628 | 0.366 | 0.200 | 0.110 | 0.061 | 0.027 | 0.015 |
| DFlash-2, 2.25-bit | 0.548 | 0.292 | 0.160 | 0.088 | 0.051 | 0.028 | 0.017 |
| DFlash-2, 4-bit | 0.547 | 0.273 | 0.143 | 0.083 | 0.051 | 0.030 | 0.019 |

| Tokens a step at K = 7, 2.25-bit | JSON | code | mathematics | chat | prose |
|---|---:|---:|---:|---:|---:|
| MTP | 3.07 | 2.55 | 2.80 | 2.08 | 2.03 |
| DFlash-2 | 2.80 | 2.20 | 2.53 | 1.96 | 1.91 |

**DFlash-2 gives fewer tokens a step than the block that ships, at every K of the table and on every kind of text**: 7 % at K = 2, 9 to 10 % at K = 7. MTP is ahead in
43 of the 48 texts. It does not suffer from the 2.25-bit trunk either. The author's 2.57 tokens a round are another set of 18
prompts. Mine are mostly reasoning, where both drafters are weak, so the two totals do not contradict each other, and a fault in
my forward is not excluded.

**What that would be in tok/s** `[ESTIMATE]`: E[L] ÷ (12.7 + 0.09 + 1.3 × (1 + K) + the drafter's pass, and the bytes of §6.1 for 4-bit
experts). The drafter's pass is taken as its bytes ÷ 233 GB/s, which is the least it can cost: 585 MB in INT4 (2.51 ms), 954 MB in MXFP8
(4.09 ms), 1,717 MB in BF16 (7.37 ms).

| | 2.25-bit, K = 2 | K = 3 | K = 7 | 4-bit, K = 2 | K = 3 | K = 7 |
|---|---:|---:|---:|---:|---:|---:|
| **MTP**, by the same formula | **110.8** | 108.6 | | **110.9** | 106.5 | |
| DFlash-2 in INT4 | 98.4 | 99.6 | 84.9 | 98.5 | 96.8 | 61.7 |
| DFlash-2 in MXFP8 | 91.0 | 92.4 | 80.0 | 91.0 | 90.0 | 59.0 |
| DFlash-2 in BF16, as published | 78.6 | 80.5 | 71.4 | 78.5 | 78.4 | 54.1 |
| DFlash-2 if its pass took no time | 113.2 | 113.5 | 94.1 | 113.4 | 110.1 | 66.5 |

For 4-bit experts, K = 2 and 3 are E[L] ÷ (the step of §6.1 without its MTP drafts, 0.85 ms each, + the drafter's pass). K = 7 has not been timed with the
kernels of 2026-12-24: that column, and what follows from it below, still has the bytes of whole experts and is too low.

The last row does not depend on how well the drafter would be ported: even for free it would be 2 % faster than the block that ships. With the author's own
2.57 tokens a round at K = 7 and an INT4 pass it would be 100.0 tok/s on 2.25-bit experts and 73.9 on 4-bit ones. To draw level with
MTP at K = 7 it needs 2.85 and 3.12 tokens a step. **The reason is the machine.** On a GB10 a verified row costs 1.3 ms and more with 4-bit
experts, so long blocks of drafts do not pay, and one MTP draft costs only 0.85 ms.

### 9.4 What Sparkplug has for a DFlash-2 already

Muse-Glimmer has a DFlash-2 drafter of its own ([MUSE_W7.md](MUSE_W7.md) §4). That model stays paused. This is only about its code:

| Part | Where | For this drafter |
|---|---|---|
| The algorithm: `attend_block`, `grouped_conv`, `select_drafts`, `copy_rows` on the reference backend | `crates/sparkplug-core/src/reference/v3/dflash.rs`, `reference/k15.rs` | as it is. The sizes are arguments, and rotation by halves is the same |
| Launch order of `tap`, `track` and `draft`, and where K and V stand | `crates/sparkplug-models/src/dflash.rs` | mostly. It wants its matrices in Muse's packed INT4, keeps K and V in the rows of a dense model's arena, takes the model's rotation table, uses the full head, and rotates every layer |
| Converter | `crates/sparkplug-format/src/convert/dflash.rs` | the shape checks. It refuses this file for being without a `quantization_config`, for the base (only Muse is taken), for its rotation (this drafter has a θ of 10,000 of its own) and for keys it does not know (`no_rope_layers`, `tap_mode`). A tap behind the last layer is refused too |
| Roles `0x00C0` (`DFLASH_TAP_PROJ`) to `0x00CD` | [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) | as they are, with other formats: the file is BF16, and has to be quantized |
| CUDA kernels for the block attention, the convolution, the selector and the copy | none | to be written. Muse never had them |
| Tap of a middle block | the K02 launch of the next block, as for the 3-tap drafter | the plumbing. The 3-tap drafter reads what the next mixer reads, and this one reads with the gains of the final readout, so K02 needs a second output or a launch of its own |

### 9.5 A port, as a proposal

Not started, and **not recommended**: by the last row of §9.3 no port, however fast, reaches the 5 % that its last stage asks for at the acceptance that I
measured. It would take another drafter file, or a machine where a row costs less. If one comes, in stages, each of which can end it:

| Stage | Content | Size `[ESTIMATE: the files of the same kind named behind it]` | Ends it |
|---|---|---:|---|
| 1 | Converter and graft: read the BF16 file, quantize (INT4 for the matrices, BF16 for norms and convolution bases), a table for the rotation | 500 to 800 lines (`convert/dflash.rs` has 409, the graft 1,120) | acceptance of the quantized drafter more than 2 % below BF16, offline |
| 2 | Hybrid program: five taps, an arena for the drafter's K and V, `track` and `draft` behind the trunk, on the reference backend | 700 to 1,000 lines (`models/dflash.rs` has 679) | a text that differs from K = 0 |
| 3 | Kernels: block attention over up to 4,096 rows and in one layer over all, grouped convolution, selector, copy, SwiGLU | 1,500 to 2,500 lines (`k11_dsa.cu` has 1,361, `k13_screen.cu` 825) | a drafter's pass above 2.5 ms, the INT4 row of §9.3 |
| 4 | Engine: cost of a one-pass drafter in the planner, rollback, prefix cache, several streams | 500 to 1,000 lines | less than 5 % over the MTP block at c1 |

- **Memory.** K and V are 8 heads × 128 × 2 × 2 B = 4,096 B a row and layer. Four layers keep 4,096 rows and one keeps all: at 524,288
  rows that is 2.15 GB a slot, against 528 + 132 B × 524,288 = 0.35 GB a KV layer for the trunk `[ESTIMATE]`.
- **Windows.** The engine takes seven drafts a step at most. The drafter makes 15.

## 10. What was not run

- **No training**, and no training step of full size. PyTorch with CUDA was not installed. The 17 tensors were not cut from the checkpoint.
- **DFlash-2 in the engine.** Its acceptance is offline and at temperature 0 only, its speed an estimate. My forward had no reference output to be held against.
- **Acceptance at temperatures above 0** for any of the three.
- **`bench --suite exactness` on the grafted artifacts.** What was compared are the 13 answers of §9.2, which are the same with both drafters.
- **The BF16 `fc_3tap`**, so G-TAP3 has its INT4 half only, and the device test of G-TAP2.
- **Contexts beyond the prompts of the harness**: every text of the replay is shorter than 500 tokens.
- **More than eight streams, and K = 2 or 3 at eight streams**, for the 3-tap drafter. The steps with the MTP block are in §6.1.
