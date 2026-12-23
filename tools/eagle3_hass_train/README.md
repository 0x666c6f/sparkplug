# EAGLE-3 3-Tap HASS Drafter Trainer (`ADR-013`)

Self-contained PyTorch training and on-policy data pipeline for the 25-tensor 3-tap EAGLE-3 drafter consumed by `crates/sparkplug-eagle3` and `sparkplug convert --base ... --eagle3 ...`.

- **100% lossless target distribution**: the 95B trunk, routed experts, router biases, embeddings, and LM head remain frozen. Only the ~110M-parameter MTP overlay (`219.6 MB`, 18 BF16 weights + 7 F32 `qscale_weight` tensors) is trained and exported.
- **Exact sparkplug parity**: tensor names, shapes, BF16/F32 dtypes, F32-then-BF16 SafeTensors payload ordering, `compute_mxfp8_qscale_f32` upward power-of-2 scales, tap indices `{2, 20, 39}`, and `__metadata__` keys match `crates/sparkplug-eagle3/src/inventory.rs` and `forward.rs`.
- **The engine's own draft chain**: the K-step rollout that the loss runs through drafts what `forward.rs::draft` drafts, token for token and with the same logits (`test_rollout.py`). It rounds where the engine rounds, with autocast and without: K and V are stored in FP8, attention, routing and experts run in FP32, and the weights have the BF16 values that the file will hold.

Prompt sets, shards, drafters and the state of a run are written beside their place and moved there when they are complete, so a crash or a full disk leaves the old file. Trajectories are added one by one to the end of theirs.

## 1. Collect On-Policy Trajectories

`build_prompts.py` makes a deduplicated prompt set of a given mix of code, math, JSON and chat, from local files, public data sets or built-in templates (`--help` has the options). Lines that are no JSON object and rows without a user's text are left out and counted on stderr.

```bash
python3 tools/eagle3_hass_train/build_prompts.py --out-dir prompts --count 5000 --hf
```

Run against a live Sparkplug OpenAI-compatible server (`c16` default concurrency, resumable JSONL):

```bash
python3 tools/eagle3_hass_train/generate_onpolicy.py \
  --prompts prompts/train.jsonl \
  --output trajectories.jsonl \
  --url http://127.0.0.1:8000/v1/chat/completions \
  --model nemochonk-nano \
  --concurrency 16 \
  --max-tokens 1024 \
  --temperature 0.0
```

Each input line accepts `{"id": "...", "messages": [...]}` or `{"id": "...", "prompt": "..."}`. A line that is neither, or that has the id of another, is an error before anything is asked.

- **What is recorded**: the conversation with the server's message as it came, reasoning included. The server reasons by default, so that is most of the tokens. `completion` is the content alone.
- **Resuming**: the same command goes on with the prompts whose ids the output does not have. The start of a record that a killed collector left is removed first. Two collectors cannot write to one output. Records without the reasoning, as this tool once wrote them, count as done, so begin a new file instead of going on with such a one.
- **Errors**: 408, 425, 429, 5xx, a broken connection and an answer that is no completion are tried again, up to `--max-retries` times, each after the time that `Retry-After` asks for (a minute at most). Any other refusal is final and is reported with the server's message. The exit code is 1 if a prompt has no trajectory, and 2 if the arguments or files do not allow a run.

## 2. From Trajectories to Shards

The trunk makes the taps and the teacher's logits itself: `sparkplug export-taps` runs every sequence through it once more and writes SPK3TAPS shards. Two tools stand around that command.

### 2.1 `taps_input.py`: trajectories to the input of `export-taps`

```bash
python3 tools/eagle3_hass_train/taps_input.py \
  --trajectories trajectories.jsonl \
  --server http://127.0.0.1:8000 \
  --output taps_input.jsonl
```

`export-taps --input` reads one JSON object per line with exactly one of `token_ids`, `tokens`, `prompt` or `text`. A text is tokenised as with `run --raw`, which makes no special token of it, so a conversation written as text is not what the trunk read. This writes `{"token_ids": [...]}` and nothing else per line, and beside it `taps_input.jsonl.manifest.jsonl`, which has for each line where the trajectory is in its file, its id, its length, how many of its tokens are the prompt, and the SHA-256 of the ids.

- **Where the ids come from**: the `/tokenize` of the server that gave the answers, which lays a conversation out by the code of its chat endpoint. It is asked for the conversation up to the answer, and for the conversation with the answer as a message to go on with (`continue_final_message`). The second must begin with the first, and what follows is what the trunk wrote, without the end-of-sequence token of a finished answer: that token is for the last row to predict. Reasoning goes in as a thinking part, left open when the answer was cut off while it reasoned.
- **What is checked**: the `prompt_tokens` and `completion_tokens` that the server counted when it answered. A trajectory whose sequence has other lengths was not laid out as it was generated, and is an error with its line number. So is a line that is no trajectory, an answer that ends in tool calls (the server lays those out in no message to go on with), and a sequence longer than the model's context. Then nothing is written. `--bad skip` leaves such trajectories out and names each on stderr, and `--counts ignore` does not look at the counts.
- **What is not**: the text of an answer is tokenised again. Where the trunk wrote a piece of text in other tokens than the tokeniser makes of it, the sequence differs from the sampled one, and that shows only if the number of tokens changes. The export is consistent either way, since taps and teacher are made for the ids that are written.
- **Cutting**: `--max-tokens N` cuts longer sequences to their first N tokens and says how many tokens that takes. Without it no sequence is cut.
- A record with `token_ids` and `prompt_tokens` of its own is taken at its word, and such a file needs no `--server`.

The tests run against a stand-in with the layout rules of `crates/sparkplug-server`. Against `sparkplug serve` with the real model, all of 48 trajectories had the lengths that the server had counted, with 2.25-bit and with 4-bit experts (`docs/V2_MTP_DRAFTER.md` §3.1).

### 2.2 `sparkplug export-taps`

```bash
sparkplug export-taps --model nemochonk-nano.splug --input taps_input.jsonl --output taps/ --raw-taps
```

`--raw-taps` is needed: without it the engine norms all three taps to unit RMS, the readout too, and the drafter is given the readout as the trunk left it. The command is the engine's (`docs/API_AND_CLI.md` §5.1), and nothing here runs it.

### 2.3 `convert_taps.py`: SPK3TAPS shards to `.e3hs` shards

```bash
python3 tools/eagle3_hass_train/convert_taps.py \
  --input taps/ \
  --manifest taps_input.jsonl.manifest.jsonl \
  --output data/shards/train \
  --val-output data/shards/val --val-every 20
```

- **A row**: the token ids stay. Taps 0 and 1 become `u(x)`, bit for bit the engine's `unit_rms_bf16`, and tap 2, the readout, stays bit for bit. The teacher's ids and logits stay in their row, since in both formats those of row `i` are for token `i + 1`. BF16 logits become FP16, which has every BF16 value from 2^-14 to 65504.
- **Shards**: a new one begins when the next sequence would take it beyond `--shard-tokens` (262,144). A sequence is never split. Every `--val-every`'th sequence of the run goes to `--val-output`. `convert_taps.json` in each directory says what is there and from which files.
- **Memory**: `--block-rows` rows (1,024) are in memory at a time, and one input file is mapped at a time, whatever the sizes of the files.
- **Prompts**: with `--manifest` each sequence is held against its line there, by its length and the SHA-256 of its ids, and the shards are of version 2. Without it they are of version 1, every row counts in the loss, and the tool says so.
- **What is refused**, with the file, the sequence and the row: a file that is no SPK3TAPS file of version 1, that is cut off or goes on behind its last sequence, or whose lengths do not add up; a token or a teacher's token outside the vocabulary; a NaN logit, a logit that FP16 does not have, and a row that is not best first; a tap that is not finite; taps that the engine normed (no `--raw-taps`); files of two exports in one run; a manifest of another input; an output directory that has shards; and a shard that the trainer would refuse. Then nothing is left in the output directories: the shards are written beside their place and moved there when all of them are written and read back.
- **What cannot be seen**: SPK3TAPS has no checksum. A changed bit that leaves a tap or a logit a number passes.

`taps.py` is the reader. `test_convert_taps.py` builds SPK3TAPS files byte by byte from the documented format and holds them against the engine: `golden_taps.rs` writes the same rows with `sparkplug_eagle3::export`, raw and normed, and prints the digests that the test has. Run it again when `export.rs` writes something else.

## 3. Binary Mmap Shard Format (`.e3hs`)

`dataset.py` provides `ShardWriter`, `write_shard_in_blocks`, which writes the same file from rows that come a block at a time, and `MmapShardDataset` for prefill-extracted trajectories:

| Array | Dtype | Shape | Notes |
|---|---|---|---|
| `seq_offsets` | `int64` | `[num_seqs + 1]` | Prefix sums of sequence lengths |
| `prompt_lens` | `int64` | `[num_seqs]` | Version 2 only: how many tokens of each sequence the trunk was given. The first that it wrote itself is `tokens[prompt_len]` |
| `tokens` | `int32` | `[total_tokens]` | On-policy token IDs: token `i` is what the trunk read at row `i`, as in `export.rs` |
| `taps_bf16` | `uint16` (BF16) | `[total_tokens, 3, d_model]` | `t0 = u(xa_3)`, `t1 = u(xa_21)`, `t2 = fin` (verbatim) |
| `teacher_topk_ids` | `int32` | `[total_tokens, 64]` | Top-64 target logit token IDs of row `i`, which are for token `i + 1`, best first |
| `teacher_topk_logits` | `float16` | `[total_tokens, 64]` | Top-64 target logit values. `-inf` stands for a token that the trunk cannot say |

A shard whose sequences have a `prompt_len` is of version 2. One without is of version 1, byte for byte the file that the writer always wrote, and both are read. A set does not mix the two.

The writer refuses what the format would change without a word (a negative or fractional id, a logit beyond FP16) and values that are not finite, apart from that `-inf`. The reader refuses a file whose size or offsets are not what its header says. `train()` also checks the tap layers, that all ids are in the vocabulary, that each row has its best token first, and that this is a guess at the next token and not at the row's own or the one after the next.

## 4. Train

A run on shards needs what the drafter reads of the trunk that made them, as `FrozenTrunkHooks`: the embedding, the LM head (`head_ids` names the token of each row of a shortlist), the router biases and the routed experts. `--trunk` reads them from the `.splug` artifact that `export-taps` ran:

```bash
python3 tools/eagle3_hass_train/train_hass.py \
  --trunk /path/to/model.splug \
  --train-dir data/shards/train --val-dir data/shards/val \
  --init-from-checkpoint /path/to/base_mtp_weights.safetensors \
  --output-dir runs/eagle3_hass_v1
```

From Python the same hooks come from `trunk.load_trunk_hooks`:

```python
from pathlib import Path

from model import Eagle3Arch
from train_hass import HassConfig, train
from trunk import load_trunk_hooks

train(
    HassConfig(),  # K = 5, scheduled sampling 0 -> 0.35, 0.65 KL + 0.35 CE + 0.05 cosine, lr 3e-4, 3 epochs
    train_dir=Path("data/shards/train"),
    val_dir=Path("data/shards/val"),
    output_dir=Path("runs/eagle3_hass_v1"),
    init_checkpoint=Path("/path/to/base_mtp_weights.safetensors"),
    hooks=load_trunk_hooks("/path/to/model.splug", Eagle3Arch.nemochonk_nano(), device="cuda"),
)
```

`trunk.py` reads the tensors that the engine's drafter reads (`crates/sparkplug-eagle3/src/splug.rs::load`), to the same values:

| Hook | Tensor of the artifact | Value |
| --- | --- | --- |
| `embed` | `EMBED_TOK`, global, `RAW_BF16` | the BF16 bits as they are |
| `lm_head`, `head_ids` | `MTP_DRAFT_HEAD` with `MTP_SHORTLIST_IDS` at the MTP layer, or else the global `HEAD_INT4`, which has no ids | `RAW_BF16` widened, `(code - zero point) * scale` for `INT4G32_T16`, `e4m3(code) * 2^(scale - 127)` for `MXFP8_T16` |
| `router_bias` | `MOE_ROUTER_BIAS` at the MTP layer, `RAW_F32` | as it is |
| `expert_w1`, `expert_w2` | `MOE_EXPERTS` at the MTP layer, `MXFP4` | `e2m1(code) * 2^(scale - 127)`, a record `W1 codes, S1, W2 codes, S2` per expert |

The MTP layer is the number after the last block's. Before a value is used the loader checks the header and the footer with their CRC32C, the size of the file, that the tables and each tensor lie where the header says they can, the shape, format and size of each tensor against `--arch`, the CRC32C of each tensor that it reads, that a shortlist is strictly increasing tokens of the vocabulary, and that no value is a NaN or an infinity. What it finds wrong it says with the path and the name of the tensor, and the run ends before a shard is read.

What it does not check: the BLAKE3 digests of the index and of the payload, which Python has no function for. `sparkplug convert --verify` checks them. The CRC32C is computed in NumPy and takes about as long as reading the tensors; `--trunk-unchecked` leaves it out for an artifact that has been verified. An `MXFP4_S2` artifact is refused: transcode from the `MXFP4` one. A checkpoint that is not a `.splug` artifact, such as the SafeTensors files of the model, is not read.

The engine multiplies an `INT4G32_T16` or `MXFP8_T16` head group by group, the scale after the sum of 32 products, and the trainer multiplies the dense FP32 matrix. The values of the matrix are the same and the logits differ in their last bits.

`test_trunk.py` builds an artifact byte by byte from `docs/WEIGHT_FORMAT.md` and holds the loader to the values that its codes and scales stand for, bit for bit. `golden_trunk.rs` holds it against the engine: it writes the artifact of the crate's own fixture and prints digests of what `sparkplug_eagle3::load` reads of it, which the test has. `E3_GOLDEN_SPLUG=FILE.splug` names that artifact to the test, which is skipped without it since the file is 21 MB. The loader has read the artifact of NemoChonk-Nano, with every checksum, in 43 s on a CPU.

Without hooks `--arch nemochonk` refuses shards: a random trunk would teach the drafter nothing. Hooks without the experts are refused for the same reason, and so are tables of bit patterns or codes instead of values. The head has to make the teacher's logits of the readouts in the shards: one of another trunk, or with its rows in another order than `head_ids`, is refused. Nothing checks the values of the embedding, the router biases and the experts against the shards.

The hooks hold the routed experts in FP32, 12.9 GB for `expert_w1` and `expert_w2` together. In a pass each expert runs once, over all rows that go to it, and the backward pass keeps no copy of its matrices. No step of full size has run yet, so what one needs in memory is not known.

`init_checkpoint` is a SafeTensors file with the whole MTP block, 17 BF16 tensors, or a drafter's, whose fusion is then kept. One that lacks a tensor is refused.

A step has `grad_accum` batches of `batch_size` sequences. Its loss is a mean over the rows of all of them, so a row counts the same in a batch of short sequences and in one of long ones.

Every `save_every` steps the run writes a drafter, `eagle3_hass_step*.safetensors`, and its state, `eagle3_hass_state.pt`. After a crash `train(..., resume=True)`, or `--resume`, goes on from there with the same settings and shards, to the same file as without the crash. Until then the directory takes no other run. The state is deleted when the run is complete.

A state that was damaged on the disk is refused. Its run cannot go on, but the last `eagle3_hass_step*.safetensors` can be the `init_checkpoint` of a new one.

A batch whose loss is not finite is left out, and so is a step whose gradient is not. Ten such steps in a row end the run. A step without a row to learn from, because every row of its batches is a row of a prompt, is skipped too: the optimizer does not step, stderr says so, and its line in the log has `loss=none`, as has that of a step without a finite gradient. A drafter with a value that is not finite is never written, since sparkplug refuses it.

Settings that no run can have, such as `k_steps=6` with five `step_weights`, are refused before anything is read.

A sequence of more than `max_seq_len` tokens is an error, which says how many there are and how long the longest is. `--long-sequences truncate` reads the first `max_seq_len` tokens of each, and `--long-sequences skip` none of them: either way the run says on stderr how many tokens that takes. What a cut takes is the end of a sequence, and so what the trunk wrote.

A run that names a GPU does not go on without one: `--device cuda`, the default, is an error on a machine without CUDA, before anything is read. `--device cpu` is the run on the CPU.

Quick synthetic smoke check on CPU or GPU (no shards required):

```bash
python3 tools/eagle3_hass_train/train_hass.py \
  --arch tiny --device cpu --synthetic-steps 2 --output-dir /tmp/eagle3_smoke
```

### The rollout

`draft_rollout` starts a chain at every row of the trunk. Pass `j` of the chain from row `t`

- reads `tokens[t + 1 + j]`, or its own last draft instead with the probability of scheduled sampling (`j > 0`);
- takes `h_fused` of row `t` for its hidden state (`j = 0`), and then the output of pass `j - 1`, never the trunk's;
- attends to rows `0..t` of the trunk and to passes `1..j` of its own chain;
- is held against row `t + 1 + j` of the trunk: its top-64 logits (KL, CE), without the tokens that a shortlist head does not have, and its readout (cosine, L1).

**Which chains count.** The engine drafts from the last row of a prompt, which pairs with the first token that the trunk wrote, and from every row behind it. A chain from an earlier row of the prompt reads tokens that somebody else wrote, and no engine asks for its drafts. Where the shards say where the prompts end (version 2), those chains count neither in the loss nor in `val_alpha` and `val_E_L`, and the file says `prompt_rows: masked`. They are still run: the rows of a prompt are context for all others. `--count-prompt-rows` counts them all the same. Shards of version 1 do not say, so every row counts as before, and the run says so on stderr.

This is the engine's chain for contexts of up to `idx_topk` = 2,048 rows. Of a longer one the engine's indexer selects some rows, which nothing here does, so `max_seq_len` can be 2,049 at most.

### The metrics

Both are counted over all chains of the validation set that have a row of the trunk to judge each of their K passes, without those that start within a prompt (see above). These chains read the recorded tokens, not their own drafts.

- `val_alpha[j]`: the share of the chains whose draft at pass `j` is the target's best token, whatever came before.
- `val_E_L_K{k}`: 1 + the mean number of drafts accepted before the first refusal, among the first `k`. The product of `val_alpha` is something else (ADR-013 §2.2).

## 5. Graft Into a `.splug` Artifact

```bash
sparkplug convert \
  --base nemochonk-nano.splug \
  --eagle3 runs/eagle3_hass_v1/eagle3_hass_final.safetensors \
  -o nemochonk-nano-eagle3.splug \
  --reproducible

sparkplug convert --verify nemochonk-nano-eagle3.splug
sparkplug convert --inspect nemochonk-nano-eagle3.splug --json | jq .provenance.eagle3
```

## 6. Run Unit Tests

```bash
pytest tools/eagle3_hass_train
# or
python3 -m unittest discover -s tools/eagle3_hass_train -p "test_*.py"
```

They take under half a minute on the CPU. `test_pipeline.py` runs the steps of section 2 and a training run with `--trunk` in a row on the tiny architecture, each on what the one before it wrote; `export-taps` is played there by the writer of `taps.py`, since no test runs the engine. Without PyTorch the tests that need it are skipped, and `tools/ci/ci.sh` runs none of them. The drafts that `test_rollout.py` compares with come from `golden_rollout.rs`: run it again when `forward.rs` computes something else. The shards that `test_convert_taps.py` compares with come from `golden_taps.rs` in the same way. The digests that `test_trunk.py` compares with come from `golden_trunk.rs`, and that test wants the artifact itself: see section 4.
