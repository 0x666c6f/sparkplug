# MODELS-W7: Muse-Glimmer-1.5-30B and Qwen4-35B-A3B on the CPU, for one request and for four

**Status:** 2026-12-22. On the reference backend the programs of both models compute what their reference models
compute, bit for bit, for one request at a time and for four: prompts in passes, decoding, windows of drafts, and all
that a slot goes through between two requests. Chats in both formats are written and read as the releases' own code
does it, and go through the engine turn by turn.

**What this does not show.** Nothing ran on a GPU: a device lacks kernels that both models need, and refuses them by
name (ADR-014 §9). Nothing ran on released weights, which this work did not have. The programs ran on the small
fixtures, whose checkpoints transformers ran too, and on two layers or blocks as wide as the released models, with
random weights. Tokenizers, templates and configurations are the released files. How well either model answers is not
tested here.

ADR-014 describes both models. Tags are those of [SPEC.md](SPEC.md); `[MEASURED]` is Spark A's CPU.

## 1. Which part belongs to which model

Each part was tested in the model that has it.

| Part | Model | What is compared with the reference |
|---|---|---|
| Gated DeltaNet | Qwen4, 30 of 40 blocks | a slot's matrices and convolution windows, at the end of a request and at every checkpoint |
| Sparse attention with an index (QSA) | Qwen4, 10 of 40 blocks | the groups it chooses, the KV rows, the keys, the unfinished group |
| Residual of four branches | Qwen4, before every mixer and every FFN, and before the head | the four streams after the last block |
| PLE, the n-gram layer | Qwen4, once | the rows of its table that it reads, its window, the tokens it remembers |
| Window of 2,048 with RoPE; global layers without positions | Muse, 39 and 13 of 52 layers | the scores and the KV rows, for texts longer than the window too |
| Gated attention, QK-norm, sandwich norms, softcap | Muse | the scores |

Besides these parts, the scores that each token was chosen from are compared in both models; for a request that asks
for logprobs, the logprobs.

## 2. What the suites hold

| Suite in `crates/sparkplug-models/tests` | Tests | What it holds | Time |
|---|---|---|---|
| `muse_program.rs` | 11 | Muse: a scalar reference (`common/muse.rs`) against transformers; the program against it in passes of 1 to 60 tokens and windows of 1, 4 and 16; the engine at one and at four requests, with prompts read beside slots that decode, slots used again, texts copied from slot to slot, cancelled requests, sampling | 26 s (30) |
| `qwen4_program.rs` | 12 | Qwen4: one slot against the reference model, with FP32 rows and with a device's BF16 rows (W6's suite; BF16 is new) | 17 s (30) |
| `qwen4_batching.rs` | 5 | Qwen4: one and four requests at a time, passes beside decoding slots, windows of up to three drafts, sampling | 21 s (43) |
| `qwen4_state.rs` | 8 | Qwen4: what a slot goes through from one request to the next. A new text starts from nothing; the next turn goes on from the last checkpoint; a text is copied out of a busy slot, goes back and another way, is cancelled, bypasses the cache, loses its checkpoints to others | 26 s (64) |
| `muse_chat.rs`, `qwen4_chat.rs` | 6, 5 | the chat formats (§3), and whole chats through the engine | 32 s (25), 13 s (32) |
| all of `sparkplug-models` | 214 | the above, and what was there before (179 tests) | 195 s |

`[MEASURED: cargo test --locked -p sparkplug-models, cargo's test profile]`, 214 passed and none ignored, with the
released files and without them; clippy and the format check are clean. Times are of a machine with much other work, at
a load of 10 to 50. In brackets is the CPU time, which hardly depends on that. The 179 tests from before took 103 s
at a load of about 10.

**2026-12-23:** the table is that of 2026-12-22. `muse_program.rs` has 12 tests now, the new one on the codes of the INT4
release, and `qwen4_program.rs` 22, the new ones on the recipe `nvfp4` and on the drafts of Qwen4's own draft layer. All
of `sparkplug-models` has 421, four of them ignored in cargo's test profile; two of these run in a release build.

Qwen4 runs from the recipe `fp8`: the numbers of the FP8 release as they are, experts in FP8 and the rest in BF16.
W6 held its program to the reference with FP32 rows only. A device keeps rows in BF16, so the reference model can now
round where a device does (`Model::with_rows`), and the program is held to it bit for bit in both formats.

| How far apart | `[MEASURED]` |
|---|---|
| Muse, reference and transformers, FP32 rows | at most 3.2 · 10⁻⁵, on scores within ±20 |
| Qwen4, reference and transformers, FP32 rows | at most 1.51 · 10⁻⁵ |
| Qwen4, scores with BF16 rows and with FP32 rows | 4.8% of the scores' spread, at most 2.49 |
| Either program and its reference, rows in the same format | nothing |

| A step on the reference backend `[MEASURED]` | One request | Four, one step of each |
|---|---|---|
| Muse, the small fixture | 0.39 ms | 1.98 ms |
| Muse as wide as released, 2 of 52 layers | 2.0 s | 9.1 s |
| Qwen4, the small fixture, BF16 rows | 7.4 ms | 32.9 ms |
| Qwen4 as wide as released, 2 of 40 blocks, BF16 rows | 0.45 s | 2.2 s |

These are the best of three rounds. FP32 rows cost Qwen4 the same.

**Do the tests notice mistakes?** A copy of the tree got 31 mistakes, one at a time: in what the pool copies, gives
back and forgets, in the engine's steps, in the kernels, in both programs, in the chat formats and in the
tokenizer. The six suites, without their three slow tests at the released widths, noticed 30 `[MEASURED]`. The other was
in how a Muse turn of two messages ends: the only conversation that had such a turn is one the release refuses.
Since then there is one that it accepts, and the suites notice all 31.

## 3. Chats

`tests/data/chat/generate.py` runs the releases' own code (`chat_template.jinja` and `response_template` of Muse,
`encoding_qwen4.py` of Qwen4) over conversations with system prompts, thoughts, parallel calls, results and awkward
texts. For each turn it stores the number and a hash of the prompt's tokens and of the answer's, and the message that
the release reads in the answer.

| `[MEASURED]` | Muse-Glimmer | Qwen4 |
|---|---|---|
| Conversations in the repository, and how many the release refuses | 45, 15 | 45, 5 |
| Turns compared, and how many do not go on from their prompt | 50, 4 | 67, 4 |
| The same for 6,000 random ones, which are not in the repository | 2,369 refused; 5,191 turns, 389 | 703 refused; 7,840 turns, 107 |
| Differences, with the small tokenizer and with the released one | one number in one conversation (§4) | the same one |
| Special tokens from name to id to text and back; a text that spells one stays text | all | all |

Four conversations then go through the engine side by side, 11 turns for each model. The answers are given, so the
text is the conversation's; the scores are the model's own, and they are the reference's bit for bit. Where the
released tokenizers are present, one conversation goes the whole way with the full vocabulary: converter, artifact,
engine.

## 4. Findings

**For whoever serves these models**

1. **The engine stops by itself on one token only,** the first of `eos_token_ids`. A Muse turn ends on the second,
   `<|eot|>` (200008). Without it as a stop token a request runs on past the end of the turn. sparkplug's server
   passes it.
2. **Muse: a call id must not come back within a conversation.** The template names a result after the *last* call
   with its id. If an id is used again, the older result gets another name and the text differs from there on, so
   nothing after that place is cached. The ids of sparkplug's server are random; a client that numbers its calls from 0 in every
   turn would run into it.
3. **Qwen4 with `preserve_thinking: false` reads much of the chat again at every new question,** from before the first
   thought that is left out. By default thoughts stay, and the next turn goes on from the last checkpoint.
4. The release's own parser drops what Muse says to `commentary`. sparkplug's server shows it to the user.

**For the owner of `sparkplug-format`**

5. **A float in a tool's schema or arguments could end in another digit than Python writes,** when it lay exactly
   between two shortest forms: `1673880298484098.25` became `….3`, in Python `….2`. The prompt then differed from the
   release's. That is mended, and the 6,000 conversations show no difference.

**To decide**

6. **INT4 or NVFP4 for Muse on a GB10.** The release has two 4-bit forms of its own that were trained for it, INT4 in
   asymmetric groups of 256 and NVFP4. The converter keeps the codes of the INT4 and refuses to make its own from the
   BF16 release ([MUSE_W7.md](MUSE_W7.md) §1). Whether NVFP4 suits the machine better is still open (§9 there). Qwen4
   comes in FP8 and in NVFP4, and sparkplug takes both: [ADR-016](ADRs/ADR-016-qwen4-release.md) says which one first.

## 5. Limits

- Muse has no draft layer of its own. Its makers' drafter is a model beside it ([MUSE_W7.md](MUSE_W7.md) §4). Windows
  of up to 16 rows are held to the reference at the program's own entry.
- Qwen4's draft layer is in the artifact and in the reference model. The program has it only where it is asked for
  (`Qwen4Arch::with_drafts`), and no command asks yet.
- On the reference backend four requests take turns, launch by launch. What batching gains on a device is not
  measured here.
- The tests read the end of an answer with a reader of their own, which is not for a server. sparkplug's has another.

## 6. Running it

```sh
cargo test --locked -p sparkplug-models                    # needs no released files
HF_HUB_CACHE=DIR cargo test --locked -p sparkplug-models   # with them: configurations, tokenizers, templates
# More conversations than the 45:
python3 -I crates/sparkplug-models/tests/data/chat/generate.py --muse DIR --qwen4 DIR --random 1000 --seed 1000 --out FILE
SPARKPLUG_CHATS=FILE cargo test --locked -p sparkplug-models --test muse_chat --test qwen4_chat conversations
```

Without the released files the tests whose names end in `_if_present` pass and say `skipped`.
