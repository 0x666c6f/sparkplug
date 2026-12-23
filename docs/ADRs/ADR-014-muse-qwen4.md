# ADR-014: Muse-Glimmer-1.5-30B as a dense tenant, Qwen4-35B-A3B as the next hybrid

**Status:** proposed (2026-12-22). Version 5. **Built with this ADR, on the CPU:** Muse-Glimmer's text model
as a `dense_gqa` artifact and program (§2); the reader of both models' `tokenizer.json`
([WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §5.2) and the renderers of their chat formats
([API_AND_CLI.md](../API_AND_CLI.md) §6.4); for Qwen4 a strict reader of its three released checkpoint forms, a
`.splug` form with its converter (§4), an f32 reference of the whole text model, its n-gram layer and its draft
layer, which runs from a checkpoint or from an artifact (§3), and the program an engine runs, with the model's own
drafts (§3.8); and what both models need beyond K01–K16, as kernel calls with reference kernels (§5). **Specified,
not built:** those kernels on a device (§11). **Nothing here has run on a GPU, and nobody has converted or run the
released weights here.** Parameters, names, types and shapes come from the released files' configuration and
headers; of their payload only Qwen4's hash constants and one scale were read. The numbers come from a tiny
checkpoint of each architecture that transformers ran too, and from artifacts as wide as the released models with
random weights ([WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §10). **Muse-Glimmer's INT4 checkpoint and Qwen4's quantized ones
convert as released, as far as their headers and their tokenizers show** (§2.3, §4.1). Tags as in
[SPEC.md](../SPEC.md), plus:

| Tag | Meaning |
|---|---|
| `[HF]` | read from `config.json`, `generation_config.json` and the SafeTensors headers of `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b405`), `Qwen/Qwen4-35B-A3B` (`c93e56b8`), `Qwen/Qwen4-35B-A3B-FP8` (`96ea0a85`) and `nvidia/Qwen4-35B-A3B-NVFP4` (`00b1f612`) |
| `[SRC]` | read from the source of transformers (`0012fdd5`), vLLM (`a60fea0f`) or SGLang (`9501f018`) |
| `[TEST]` | asserted by a test of this repository: `tests/{muse,qwen4,nvfp4,wide}.rs` of `sparkplug-format`, `tests/{muse,qwen4,qwen4_program}.rs` of `sparkplug-models`, those of `reference/v3` in `sparkplug-core` |
| `[ROOFLINE]` | bytes ÷ bandwidth with no launch term: an upper bound on tokens per second |

**Decisions in one paragraph each.**

1. **Muse-Glimmer is a tenant of the `dense` profile, not an architecture of its own.** What a table can hold
   is folded into tables, so most of its block is kernels that exist. The rest is one `block` object in the
   artifact's parameters, which a runtime reads whole or refuses. Four operations are arguments that the
   device's kernels do not have yet. The reference backend has them; a device is refused by the names of those it
   lacks.
2. **Qwen4 gets a program of its own, and shares kernel families with NemoChonk-Nano.** Its recurrent mixer is
   NemoChonk's with one key per head, and its sparse attention has the shape of DSA. Its residual, its experts'
   format and its n-gram table are new.
3. **The artifact is a quantized release, in the types it was released in.** Qwen's FP8 checkpoint becomes the recipe
   `fp8`, NVIDIA's NVFP4 one the recipe `nvfp4`. Neither quantizes anything, and a program runs either;
   [ADR-016](ADR-016-qwen4-release.md) says which one to take. That costs speed: what both releases leave in BF16
   is 82% of what a token reads in `fp8`, and 89% in `nvfp4`. `int4-fp8` keeps the FP8 codes and makes `INT4G32_T16` of
   the large BF16 matrices, for about twice the tokens per second `[ESTIMATE: §4.6]`. The converter writes and verifies
   it when it is asked for by name, and the program refuses it until G-QW4 says what it costs the model.
4. **The n-gram table stays in the file.** It is 20.5 GB, the largest tensor of the model, and a token reads
   2 KiB of it. It gets a section of its own that no residency tier copies, and is read row by row.
5. **Three rules that the reference leaves open, or that are easy to get wrong, are written down** (§3.3, §3.5,
   §3.6): equal index scores go to the older group, the n-gram hash ends texts on `config.json`'s token and not
   on the one that ends a chat turn, and the draft layer is put together as vLLM and SGLang do it.

## 1. Context

Two models are wanted as tenants in the form they were released in. A one-line description of either is right as far as it goes,
and a runtime that implements only that line produces fluent nonsense. What the checkpoints have beyond it:

| Model | In the usual description | Also in the checkpoint `[HF, SRC]` |
|---|---|---|
| Muse-Glimmer-1.5-30B | 52 layers, d 6,656, SwiGLU 19,968, GQA 32/2 × 128, three layers with a window of 2,048 and RoPE (θ 500,000) to one global layer without positions, gated attention, sandwich norms, untied vocabulary of 202,048 | queries and keys normalised, queries × 3.87; embeddings normalised; ε of the norms after a sublayer 10⁻⁸, of the others 10⁻⁵; norm weights stored as their distance from one, but for the final norm; logits × 0.19612, then a softcap at 20; a chat turn ends on 200008, which only `generation_config.json` says |
| Qwen4-35B-A3B | 40 layers = 10 × (3 Gated DeltaNet + 1 sparse attention), d 2,048, 256 experts of 512, 8 routed + 1 shared, four-branch gated residual of rank 256, an n-gram table at layer 2, one draft layer | no norm before a sublayer but the residual's own; the shared expert has a gate; "layer 2" counts from one; an index key per four tokens, and the tokens after the last complete four always attended to; the n-gram hash resets on 248044 while a chat turn ends on 248046; 16 key heads serve 32 value heads |

None of this is decoration. A test takes eleven parts out of the tiny Qwen4 one at a time: the logits move by
1.4 to 10.7, where the whole model agrees with transformers to 1.5 · 10⁻⁵
`[TEST: every_part_shows_in_the_logits]`.

This work was scoped to `sparkplug-format`, `sparkplug-models`, the docs, and those parts of `sparkplug-core` that
no other branch was changing: ids, what the bytes of a format mean, and files of its own. That is why the new
kernel calls have argument structs of their own beside the C header (§5.4), and why §5 owes a device its kernels.

## 2. Muse-Glimmer-1.5-30B

### 2.1 The block, and where each part went

With `rms(x, ε) = x / √(mean(x²) + ε)`, per layer:

```
h0 = rms(embed[id], ε)                                once, before the first layer
xn = rms(h, ε) · (1 + w_in)
q, k = rms(W_q·xn, ε) · 3.87, rms(W_k·xn, ε)          per head; v = W_v·xn, g = W_g·xn
q, k rotated by RoPE in a sliding layer, left alone in a global one
a  = attention over the last 2,048 positions, or over all of them
h += rms(W_o · (a ⊙ σ(g)), 10⁻⁸) · (1 + w_post)
h += rms(SwiGLU(rms(h, ε) · (1 + w_pre)), 10⁻⁸) · (1 + w_post_ffn)
logits = 20 · tanh(0.19612 · W_head · (rms(h, ε) · w_final) / 20)      after the last layer
```

| Part | Folded into the artifact by the converter | Left to the program |
|---|---|---|
| Embedding norm | behind each row of `EMBED_TOK`, one over its RMS | K01 `embed_packed` multiplies by it |
| Norm weights | two rows per sublayer: before it, after it; `w` as released | K02 `centered_norm`, twice per sublayer: it adds the one in FP32 |
| Attention gate | the last rows of `ATTN_QKV` | `a ⊙ σ(g)`: K03 `linear_gate` |
| Layers without positions | row 1 of `ROPE_INV_FREQ` is zeros, and a rotation by zero is none | which row a layer takes |
| QK-norm, query scale | — | `qk_norm`, before K15 |
| Sliding window | — | `attend_window` in the sliding layers; K16 runs the global ones |
| Output multiplier, softcap | — | `softcap`, after K13 |

Four of the operations with a name are §5.1's. `embed_packed` and `centered_norm` read what the INT4 release has
([MUSE_W7.md](../MUSE_W7.md) §3.6, §3.7). [WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §4.5 and §5.1 are the exact layout. The
vision tower (1,309 tensors) is left out by name, and any other tensor the converter does not read is an error.

### 2.2 How it was checked

transformers' own model ran on the fixture's checkpoint; the fixture's f64 oracle agrees with it within
2.0 · 10⁻⁵ on logits that span ±20 `[TEST]`. The engine agrees with the oracle within 4.4 · 10⁻⁷ standard
deviations of the logits once the oracle rounds to BF16 what the artifact stores in BF16, and with an oracle
that lacks any one part of the block it does not `[TEST]`. Prompt passes of any length, decoding, draft
windows, prefix-cache hits and a second slot give the same bits `[TEST]`; so do passes, draft windows and decoding
of two layers at the released widths `[TEST]`. Window, missing positions and gate are also held to what they mean:
a change outside a window reaches nothing, a layer without positions sees a set, a shut gate cuts a token off
`[TEST]`. And a chat request becomes text by what an artifact holds and nothing else: its tokenizer, the model's
chat format, its end of turn `[TEST]`.

### 2.3 What it costs

| | |
|---|---:|
| Text parameters | 27,854,780,928 |
| Artifact, recipe `packed-int4`: 368 tensors `[TEST]` | 14,369,536,000 B |
| Read per step `[TEST]` | 13,671,257,600 B |
| … at 233 GB/s | 17.0 steps/s `[ROOFLINE]` |
| KV rows | 53,248 B per token |

The recipe is the INT4 release with its codes unchanged. sparkplug's own `int4`, made of the BF16 release, read 15,328,042,496 B
per step; it re-rounded weights that were trained for other codes, and is retired for this model ([MUSE_W7.md](../MUSE_W7.md)
§1). That document also has Meta's drafter, the ring of §2.3 and what a kernel has to do for each.

**One token per step is about 17 tokens per second at best.** The dense profile's windows are what makes this
model usable: a pass over 8 rows reads the weights once, like a pass over one, and 16 are planned
([ADR-011](ADR-011-dual-runtime-profiles-moe-dense.md)).

**Three quarters of the KV rows die young.** 39 of the 52 layers never look back more than 2,048 positions, and
the arena keeps all their rows. A context of 131,072 tokens costs 6.98 GB per slot; with a ring for the sliding
layers it costs 1.87 GB (`DenseArch::with_kv_ring`, [MUSE_W7.md](../MUSE_W7.md) §6): 2,048 rows and as many more as a pass
has. At the model's limit of 1,048,576 tokens it is 55.8 GB against 14.1 GB. A prefix then resumes only where a copy
of the ring was kept.

**The Q2 screen stays off** `[TEST]`. Its margin is a distance between raw logits, and the program caps them
before anyone compares. K13 with the softcap built in (§5.1) can screen first and cap last, which saves
up to 357 MB per step.

**The released checkpoint has all that the converter asks for.** Its tokenizer is a `tokenizer.json`, which the
converter reads: 200,000 regular and 2,048 special tokens, and the ids of Hugging Face's `tokenizers` on every
text compared `[TEST]`. The layout is planned and checked from the released headers. The weights, 59.6 GB with the
vision tower, have not been downloaded here (G-MG2). The converter has since moved to the INT4 release, and refuses
this one, which is in BF16 ([MUSE_W7.md](../MUSE_W7.md) §1).

## 3. Qwen4-35B-A3B, exactly

`sparkplug_models::qwen4` is this section in code: f32 values, sums in f64, one token at a time, every part
callable by itself so that a kernel's test can feed both the same numbers. Its weights come from a checkpoint or
from an artifact (§4). **It is the reference.** What an engine runs is the program of §3.8, which is held to it.
35.0 billion parameters of text model, a table of 20.5 billion, a draft layer of 0.86 billion `[TEST]`.

```
h_b = embed[id]                                    b = 0 … 3: four streams, equal at first
before block 1:   h_b += n-gram features(ids, h)   §3.5
per block:        x, g = mix(h);  h_b += g_b · mixer(x)
                  x, g = mix(h);  h_b += g_b · moe(x)
logits = W_head · mix(h)
```

### 3.1 The gated residual (`residual.rs`)

Every sublayer reads its own mix of the four streams, element by element, and writes back into each stream with
a gain of its own. `n_b = rms(h_b, 10⁻⁶) ⊙ w_b`, and `N` is the four `n_b` one after another, 8,192 values:

```
s   = silu(W_in · N / 4)                   256 values
x   = ¼ Σ_b σ(W_out[b] · s) ⊙ n_b          the sublayer's input: no other norm comes before it
g_b = 2σ(W_g[b] · N / 4)                   a gain per stream
```

There are 81 such mixes in the model (two per block, one before the head, which has no gains). They hold 343
million parameters and are read whole for every token: 686 MB in BF16.

### 3.2 Gated DeltaNet (`delta.rs`), blocks where `i mod 4 ≠ 3`

`q, k, v = silu(conv₄(W·x))` with 16 heads of q and k and 32 heads of v, all 128 wide; value head `j` uses key
head `⌊j/2⌋`. Per value head, with `k̂ = k/√(‖k‖² + 10⁻⁶)`, `β = σ(b·x)` and
`g = −exp(A)·softplus(a·x + dt)`:

```
S ← e^g · S
S ← S + β · (v − S·k̂) ⊗ k̂
y = rms(S·q̂ / √128, 10⁻⁶) · w ⊙ σ(z)       z = W_z · x; one w of 128 values for all heads
```

This is K09's recurrence with `householder = 1`, in K09's orientation of the state (value × key).

### 3.3 Qwen Sparse Attention (`sparse.rs`), blocks 3, 7, …, 39

16 query heads over 2 KV heads of 256, queries and keys normalised with a weight, RoPE (θ 10⁷) on the first 64
elements of a head only, a sigmoid gate per element of the output. It attends to what an index picks:

```
key of a group    rotate(rms(mean of k over 4 consecutive tokens) · w_k, position of the first)      128 values
score             Σ over 4 heads of relu(rotate(rms(q_h) · w_q, own position) · key) / √128
attended to       the 512 best complete groups, and every token after the last complete group
```

A group is complete for the token that completes it. The tokens after the last complete group come on top of the
budget of 2,048. Up to 2,051 tokens of context the attention is therefore dense.

**Equal scores.** A sum of ReLUs is often exactly zero, so when fewer than 512 groups score above zero, zeros
compete for what is left of the budget. transformers' default `topk`, vLLM and SGLang leave their order open
`[SRC]`. **The older group wins here**, which is what transformers' own deterministic variant does. K11 today
gives ties to the newer position.

### 3.4 The MoE (`moe.rs`)

`y = σ(w_s·x) · shared(x) + Σ_{e in the best 8} p_e · expert_e(x)`, `p` the softmax over the eight chosen
logits. All experts are SwiGLU of 512 at the model's full width: no latent as in NemoChonk-Nano, no bias, no
pruning.

### 3.5 The n-gram layer (`ngram.rs`), added to the streams before block 1

The checkpoint calls it PLE. For the token at `t`, eight rows of a hashed table for the last two tokens and
eight for the last three, 128 values each:

```
row = ((id_t · m0) xor (id_{t−1} · m1) [xor (id_{t−2} · m2)]) mod p_head + offset_head
e   = the 16 rows, 2,048 values;  k_b = rms(W_k[b]·e) · w;  v = W_v·e
a_b = k_b · (rms(h_b) · w') / √2048
y_b = σ(sign(a_b)·√|a_b|) · v
out = y + silu(conv(rms(y) · w''))         depthwise per element of each stream, over the tokens 0, 3, 6, 9 back
```

- **The rows depend on token ids alone.** They are known when the token is, and for a whole prompt at once.
- **The end of a text is `config.json`'s `eos_token_id`, 248044.** N-grams do not reach across it. A chat turn
  ends on 248046, which is a token like any other here. Resetting on the generation's end instead would read the
  rows of other n-grams after every turn, and nothing would fail.
- **The hash constants are derived**, from the vocabulary, a base size and a seed (splitmix64; the 16 primes
  that follow 10,000,000), and also stored. `check` refuses a checkpoint in which the two differ: a table
  made with another hash has every row, each for another n-gram.

### 3.6 The draft layer (`draft.rs`)

`h_b = W_h · norm(streams)_b + W_e · norm(embed[next])`, where `streams` are the target's four before its last
mix, normalised over all 8,192 values at once. Then one block (sparse attention, MoE), a last mix of its own and
the target's head. Its own streams stand in for the target's when it drafts again. It has its own KV rows and
index. transformers does not run it: it ignores `mtp.*` `[SRC]`. This is vLLM's and SGLang's glue, which agree.

### 3.7 How it was checked

| Claim | Held to | Result `[TEST]` |
|---|---|---|
| The reader wants the right tensors | the headers of the three releases: the text model's 1,133, 64,028 and 123,934 names with type and shape, and nothing beside them but the vision tower's 333 | equal |
| The hash is right | the constants the released shards store | equal |
| The model is right | transformers on the fixture's checkpoint: 44 tokens with three ends of text, nearly three times the index's budget | logits within 1.51 · 10⁻⁵ (transformers' own decoding differs from its prompt pass by 2.7 · 10⁻⁵); groups attended to and n-gram rows equal at every position, two choices between equal scores included |
| The draft layer is right | transformers' classes, glued as in §3.6 | within 1.42 · 10⁻⁵, a chained draft included |
| Each formula of §3.1–§3.5 is what the code computes | small cases, worked out by hand | equal but for rounding |
| The two forms are one model | the same fixture written as BF16 and as FP8 | equal, bit for bit; every tensor is used |
| A code of NVFP4 is the right weight | ModelOpt's own steps in PyTorch: all 16 codes in each of 64 blocks, with scales of every exponent, the smallest and the largest among them | equal, bit for bit |
| … on the released files, too | the experts of both quantized releases, which come from the same weights: only one of the two orders of a byte's halves can correlate | **open:** the tool is there (`the_released_codes`), and settles the order on small checkpoints whose order is known. It needs a shard of each release |
| An artifact is the model of its checkpoint | every parameter and every n-gram row, read from both, for FP8 and for NVFP4 | equal, bit for bit, once the checkpoint's is rounded to the format it is stored in. Of NVIDIA's tensors only the scales of activations have no use |
| The program is the model (G-QW2) | the reference model, on the same `fp8` artifact and in FP32 rows: 150 tokens with four ends of text, decoded one by one | streams, logits, n-gram rows and attended groups equal at every position, bit for bit; within 1.51 · 10⁻⁵ of transformers |
| … from NVIDIA's codes, too | the same, on an `nvfp4` artifact against the reference on the weights its codes stand for | equal, bit for bit |
| … as wide as the released models, too | the same, on two blocks of random weights and the draft layer, in FP8 and in NVFP4: a prompt pass, then steps with drafts | equal, bit for bit |
| It drafts what the model drafts | the reference's draft layer over the same 150 tokens: steps with one and two drafts, from the whole head and from a list, whatever the steps before refused | the streams it drafts from and every draft equal, bit for bit |
| A refused draft leaves nothing | the slot after 150 tokens of such steps, against a slot that drafted nothing: KV rows, index keys, and the ring entry with the recurrent states and the window of the n-gram layer | equal, byte for byte, in FP32 and in BF16 rows |
| Speculation changes no token | an engine at K = 1 and K = 2 against K = 0 over 150 new tokens: the model's own drafts, and scripted ones accepted and refused in every order; the fixture and the released widths; FP8 and NVFP4; greedy, and drawn by K14 or by the host | the same tokens, and the same next turn from a checkpoint a window left |
| … whatever the way to a position | prompt passes of any length, and windows of which any number of rows is accepted, against decoding | the same logits and the same slot, bit for bit |
| A slot can go back | checkpoints at every position, up to six tokens ahead, into the middle of a group | equal, bit for bit |
| A chat works end to end | a request in the model's format, answered from an artifact by the reference and turned into text | it ends with the turn, and the next turn, resumed from a checkpoint of the slot, is a cold run's bit for bit |

**What this does not show:** the released weights have not been run here. The fixtures are small (d 192, 5 blocks,
8 experts), or as wide as the model with random weights, so nothing above speaks for the numerical range of the
trained model.

### 3.8 The program (`program.rs`)

`Qwen4Arch` is the text model as launches of §5.2's operations, with K14 to sample, 561 per token (§4.6). An engine
runs it like any other architecture: a prompt in passes of any length, decoding, windows of tokens drafted by the
model or by the host, several slots, and the next turn from a checkpoint of the last `[TEST]`. It has three limits,
and says so before it launches anything `[TEST]`:

- **The recipes `fp8` and `nvfp4`.** An `int4-fp8` artifact is refused by name; G-QW4 decides whether that changes.
- **At most two drafts a step.** The second comes from the draft layer's own streams, one position on, and a third
  would have to begin from a ring entry that no launch can name.
- **The reference backend alone** (§5.4).

**The draft layer** is part of a program that asks for it (`Qwen4Arch::with_drafts`), since nobody has measured
whether its drafts pay (§4.6). Without it there are neither its launches nor its state. With it:

- It has a row for every token but the newest one: the trunk's streams after the token, paired with the token that
  followed. A step gives it the rows of its window with the tokens sampled from them. So a row that verification
  refuses is written again by the next step, and nothing has to be undone.
- A step takes 589 launches with one draft and 614 with two, and a slot 2,112 B more per token (§4.7).
- **It drafts from the whole head or from a list** of tokens, by their rows of the head as they are (K13
  `draft_head`). `convert --shortlist FILE` stores the ids; the rows are not stored twice. NemoChonk-Nano's list has
  44,800 ids; nobody has made one for Qwen4.
- A request that does not speculate leaves the layer's rows unwritten. A later one that drafts does not go on from
  such a prefix, but reads that text again (`StatePool::drafted`). The hybrid program behaves alike.

Rows between launches, and in a slot, are FP32 or BF16 (`Elem`). In FP32 the reference kernels add up as the
reference model does, so the two can be compared bit by bit, and are equal. In BF16 they are what a device would
hold: KV rows of half the bytes, and other sums. On the fixture that moves the logits by 4.8% of their spread (rms;
the test's limit is 10%).

## 4. Qwen4 as an artifact: memory, bandwidth and format

### 4.1 Today

`sparkplug convert` makes an artifact of either quantized release: every tensor is checked
(`convert::qwen4::check`), and it is planned, written and verified like any other model's. **By default it holds the
release as it is** (recipe `fp8` for Qwen's, `nvfp4` for NVIDIA's): the codes of the experts, the BF16 matrices, and
the factors of the norms in FP32, in which the model computes them. The recipe `int4-fp8` makes INT4 of the FP8
release's matrices, and has to be asked for by name. The BF16 release passes the same checks and is then refused by
name, because its experts would have to be quantized here (§8). `sparkplug_models::qwen4::Artifact` gives the
reference its parameters out of a file of any of the three recipes, and the n-gram rows out of the mapping. The
program (§3.8) runs over an `fp8` or an `nvfp4` one.

The repository ships its tokenizer twice, as `tiktoken.model` and, for transformers, as
`tokenizer-compat/tokenizer.json`. The two have the same 248,044 regular tokens. The converter reads the second,
which has the control tokens too, and it gives the ids of `tokenizers` and of `tiktoken` on every text compared
`[TEST]`.

### 4.2 Canonical parameters

`META_PARAMS` holds what the converter's `Config::to_canonical` writes. `--verify` (`Config::from_canonical`) and the
runtime (`sparkplug_models::qwen4::Config`) read it, and both refuse a key they do not know. How the weights are
stored is not in it: the three releases give the same object `[TEST]`.

```json
{"sparkplug_arch": "qwen4_moe", "vocab_size": 248320, "dim": 2048, "norm_eps": 1e-6,
 "max_position_embeddings": 1048576, "bos_token_id": 248044, "eos_token_ids": [248046, 248044],
 "mixers": ["delta_net", "delta_net", "delta_net", "sparse_attention", "… 40 in all"],
 "residual": {"branches": 4, "rank": 256},
 "delta_net": {"key_heads": 16, "value_heads": 32, "key_dim": 128, "value_dim": 128, "conv": 4, "gate": "sigmoid"},
 "sparse_attention": {"q_heads": 16, "kv_heads": 2, "head_dim": 256, "rotary_dim": 64, "rope_theta": 1e7,
                      "index": {"heads": 4, "dim": 128, "group": 4, "budget": 2048}},
 "moe": {"experts": 256, "top_k": 8, "hidden": 512, "shared_hidden": 512},
 "ngram": {"block": 1, "embed_dim": 2048, "heads_per_n": 8, "max_n": 3, "conv": 4, "eos": 248044,
           "table_rows": 160003584, "multipliers": ["3 numbers"], "head_rows": ["16"], "head_offsets": ["16"]},
 "draft": true}
```

### 4.3 Ids and tensors

| Kind | Value | Name |
|---|---:|---|
| `ArchId` | 3, 0x8000_0003 | `QWEN4_MOE`, `TINY_QWEN4` |
| `RecipeId` | 5, 7, 4 | `fp8`, `nvfp4`, `int4-fp8` |
| `TensorFormat` | 4 | `RAW_E4M3`: a code per byte, `aux` holds the f32 bits of the tensor's one scale |
| `TensorFormat` | 23, 25 | `FP8B128`, `NVFP4`: the expert records of §4.4 |
| `SectionKind` | 21 | `NGRAM`: not `HOT`, never copied by a residency tier |
| `TensorRole` | 0x00A0–0x00AE | fifteen that no other model has: the mixes of the residual, the norms and the index of the attention, the n-gram layer, the draft layer's projections and norms |

**[WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §4.6 is the list of tensors**, with shape, format and source of each. Every
role that NemoChonk-Nano or Muse-Glimmer has keeps its meaning, with this model's shapes: the recurrent mixer has
the `GDP_*` roles, the attention `ATTN_QKV` with its gate last, as in Muse. The draft layer's block is layer 40, as
NemoChonk-Nano's drafter is, and a list of the tokens it drafts has the role that NemoChonk-Nano's has. The released
model has 660 tensors in `fp8` and in `nvfp4`, and one more with such a list; in `int4-fp8` it has two more, the Q2
screen of its head `[TEST]`. In `nvfp4` the draft layer's experts are `RAW_BF16`, as NVIDIA left them.

### 4.4 The expert records, `FP8B128` and `NVFP4`

Both are the released bytes, concatenated.

**`FP8B128`:** 2,097,152 codes of gate and up projection, 512 B of scales, 1,048,576 codes of the down projection,
256 B of scales; 3,146,496 B, padded to a stride of 3,149,824 (769 pages). A weight is
`e4m3(code) · scale[row / 128, column / 128]` ([WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §6.9). A 128-byte load of one row
has exactly one scale, so the released order already obeys the whole-lines rule of [CUDA_KERNELS.md](../CUDA_KERNELS.md)
§1.2.

**`NVFP4`:** 1,048,576 B of codes of the gate and the up projection, a row of 1,024 B holding 2,048 of them; their
scales, 128 a row, 131,072 B; 524,288 B of codes of the down projection; its scales, 32 a row, 65,536 B; then six
FP32: `weight_scale_2` of gate, up and down, and `input_scale` of the same. 1,769,496 B, padded to a stride of
1,773,568 (433 pages). A weight is `e2m1(code) · (e4m3(scale[row, column / 16]) · scale_2)`, the product in
parentheses first, in FP32. **An even column is in the low half of its byte**: ModelOpt packs
`q[1::2] << 4 | q[0::2]`, and vLLM unpacks the low half first `[SRC: ModelOpt 29d505ac, vLLM e5888557]`. Nothing reads
`input_scale`: it is for quantized activations, and the program has none
([ADR-016](ADR-016-qwen4-release.md)). §11.2 has the same as offsets.

### 4.5 The n-gram table

A token needs 16 rows of 128 B from 16 different pages. That is no bandwidth, but it is latency, and it falls
early: the rows are due before block 1. The seam is the trait `qwen4::NgramTable`: `prefetch(rows)` when the
token is known, `gather(rows)` after block 0 `[TEST]`. An artifact is such a table. The program has the same two
moments in launches of their own: `ngram_rows` before all others, `ngram_gather` after block 0. No residency tier
copies, locks, registers or reads ahead the `NGRAM` section, and in all of them the rows come from the file's mapping
`[TEST]`. Two ways to bring them to the device, and the first is enough for K = 0:

1. **The host gathers.** It hashes the token it has just read back, copies 2 KiB from the mapping into the
   step's staging buffer, and the graph reads that.
2. **The device gathers**, from the mapping, through the host's page tables or a registration of this section's own.
   Drafted tokens are born on the device in the middle of a step, so a window with drafts needs this, and the hash
   (64-bit multiply, xor, 16 remainders) in K14.

Kept resident, the table takes 20.5 GB of the machine's 128. What the first way takes for the 16 rows of a token, one
token every 25 ms, from a table of the released size `[MEASURED-CPU: time_the_pages_of_the_table on a GB10, five runs
beside other programs' builds, load 21 to 48]`:

| Where the 16 pages are | p50 | p99 | Tokens |
|---|---:|---:|---:|
| in memory and mapped | 2 µs | 2 to 4 µs | 2,000 |
| in memory, not mapped yet | 0.09 ms | 0.12 to 0.17 ms | 2,000 |
| on the SSD, in a second when nobody else used it | 0.21 ms | 0.33 ms | 2,000 |
| on the SSD, beside the builds | 1.7 to 2.1 ms | 9 to 256 ms | 8,309 |

Block 0 takes 0.57 ms in `fp8` and 0.52 ms in `nvfp4` `[ESTIMATE: its 121 or 110 MB of §4.6 at 225 GB/s, and 13 launches
of 2.5 µs]`. **From memory the rows are always there in time. From the SSD they are while nobody else uses it, and not
beside other programs' writes** (G-QW5). The calm second had one token right after the other. The builds left the SSD
alone for shorter times, too: 206 more tokens like these had a p99 of 2.0 ms, and 91 with the pause took 0.3 ms and at
most 0.58.

- **All 16 rows have to be announced at once**, by `madvise(MADV_WILLNEED)` on the page of each, as the test does. One
  after the other they take five to seven times as long `[MEASURED-CPU]`. `prefetch` is the place for it; an artifact's
  does nothing yet.
- **A cold table stays cold for long.** Every token asks for other pages: 100,000 tokens of random rows touch 27% of
  them `[ESTIMATE: 1.6 million draws from 5.0 million pages]`. One thread reads the whole table in 35 to 50 s, and in
  100 s beside the builds `[MEASURED-CPU]`. The loader should do that in the background; no residency tier does.
- A prompt of 8,192 tokens needs 131,072 rows: 0.3 to 0.4 s from memory where the pages are not mapped, 0.8 to 1.3 s
  from the SSD `[MEASURED-CPU]`.

### 4.6 What a token reads

Of the target's weights, K = 0, by the converter's own plan and tile rule `[TEST]`. `fp8` and `nvfp4` are the
releases, but for 1.4 MB that their norms' factors take more in FP32:

| Part | `fp8` (MB) | `nvfp4` (MB) | `int4-fp8` (MB) | and INT4 experts (MB) |
|---|---:|---:|---:|---:|
| Head | 1,017.1 | 1,017.1 | 294.0 | 294.0 |
| Gated residuals | 687.4 | 687.4 | 206.5 | 206.5 |
| Gated DeltaNet | 2,023.1 | 2,023.1 | 591.8 | 591.8 |
| Sparse attention | 571.5 | 571.5 | 165.2 | 165.2 |
| Routers, shared experts | 293.8 | 293.8 | 114.9 | 114.9 |
| N-gram layer | 42.1 | 42.1 | 12.2 | 12.2 |
| 320 routed experts | 1,006.9 | 566.2 | 1,006.9 | 582.0 |
| **Weights** | **5,641.9** | **5,201.2** | **2,391.4** | **1,966.5** |
| Recurrent states and convolution windows, read and written | 129.1 | 129.1 | 129.1 | 129.1 |
| KV rows of 2,048 tokens and the open group | 42.0 | 42.0 | 42.0 | 42.0 |
| Index keys, at 32,768 tokens of context | 21.0 | 21.0 | 21.0 | 21.0 |
| **Streamed** `[ESTIMATE: the sum of these rows]` | **5,833.9** | **5,393.3** | **2,583.5** | **2,158.6** |
| tok/s `[ESTIMATE: 225 GB/s and 561 launches of 2.5 µs]` | **37** | **39** | 78 | 91 |
| tok/s at 233 GB/s `[ROOFLINE]` | 40 | 43 | 90 | 108 |

The launches are the program's (§3.8): 13 per recurrent block, 16 per sparse one, and 11 outside, K14 included.
M1 measured 6–11 µs of fixed cost per launch where the model says 2.5 ([CUDA_KERNELS.md](../CUDA_KERNELS.md) §1.3),
so these are the step model's figures, not a forecast.

- **The released forms are the slow way to run this model, and the default.** Both releases leave everything but experts
  and table in BF16, and that is 4.6 of the 5.6 or 5.2 GB. INT4 would halve the time of a token, at a cost to the
  model that nobody has measured (G-QW4).
- **The index scan grows with the context**, 640 B per token of it: 671 MB per decoded token at 1,048,576.

**When a draft pays.** One more row reads its own experts, and writes a ring entry and KV rows of its own. The draft
layer reads weights of its own, 290.1 MB of them in BF16: 106.6 MB of matrices and 183.5 MB of head, if it drafts from a
list of 44,800 tokens like NemoChonk-Nano's. Its eight experts take 25.2 MB more in `fp8`, and 50.3 in `nvfp4`, where
NVIDIA left them in BF16. `[ESTIMATE: the same step model, no expert shared between rows]`:

| | `fp8` | `nvfp4` |
|---|---:|---:|
| One draft reads and writes, on top of the step (MB) | 1,439.3 | 1,023.8 |
| … and makes the step longer by | 24% | 18% |
| **It pays when it is accepted more often than** | **0.24** | **0.18** |
| … tok/s at an acceptance of 0.5; of 0.7 | 44; 50 | 50; 57 |
| Two drafts beat one when each is accepted more often than | 0.54 | 0.48 |
| … tok/s with two drafts, at an acceptance of 0.5; of 0.7 for each | 43; 54 | 51; 63 |
| One draft from the whole head pays above | 0.37 | 0.33 |

- **Drafts pay sooner in a released form than in `int4-fp8`,** where the same draft would make a step 43% longer: the
  step they are added to is twice as long, and what a row adds is mostly experts. If the rows of a window took the
  same experts, one draft would cost 7 to 8%; the truth lies between, and G-QW6 measures it with the acceptance.
- **K = 1 comes first.** The second draft counts only behind an accepted first one. At an acceptance of one half it
  gains nothing in `fp8` and 1% in `nvfp4`; at 0.7 it gains 8 and 12%.
- **The list matters.** Drafting from the whole head reads 834 MB more, and moves the break-even by 0.14.

In memory, `fp8` holds 59.3 GB: experts 33.1, the draft layer's included, table 20.5, everything else 5.8 `[TEST]`.
`nvfp4` holds 46.0: experts 18.2, the draft layer's 1.6, table 20.5, everything else 5.8 `[TEST]`. In `int4-fp8`
everything else is 2.6, and the whole 56.1 `[TEST]`. The BF16 release holds 112.8 `[TEST]`, which would leave 15 GB
of a 128 GB machine for everything else.

### 4.7 What a slot holds

| | Qwen4-35B-A3B | NemoChonk-Nano |
|---|---:|---:|
| Per token, for good; with the drafter's | 21,120 B; 23,232 B `[TEST]` | 5,280 B; 5,940 B |
| Per position it may go back to | 64,544,264 B `[TEST]`; in the program 64,544,384 B, whole lines of 128, and with drafts 64,545,152 B `[TEST]` | 28,409,856 B |
| … on the 64-token grid | 64,536,584 B | 28,409,856 B |

- KV rows are BF16, the type the released model computes in `[HF]`: 692 MB at 32,768 tokens, 5.5 GB at 262,144; with
  the draft layer's 761 MB and 6.1 GB.
- The ring of a slot has two entries without drafts, three with one draft a step and five with two: the state before
  the window, one entry for each of its rows, and with two drafts one for the chained pass `[TEST]`.
- The recurrent states are 62.9 MB of the 64.5. The 4 GiB checkpoint budget of
  [ADR-006](ADR-006-64-token-hybrid-kv-gdp-prefix-cache.md) holds 66 checkpoints instead of 151.
- **An index key cannot be taken apart.** It is the norm of a mean of four, so going back into the middle of a
  group needs the raw keys of its tokens: 768 B per sparse block, part of the figure above. On the 64-token grid
  no group is ever unfinished.

## 5. Kernel work owed

Every operation of this section is a kernel call with a reference kernel, and the programs of both models are made
of them (§5.4). What is owed is each of them on the device.

### 5.1 For Muse-Glimmer

| Operation | Owed | Arguments |
|---|---|---|
| `qk_norm` | K15: normalise the q and k heads of a row before rotating them | ε; the query scale |
| `attend_window` | K16: a row at `p` attends to `p − window + 1 ..= p` of its own context; in a tree, to the committed rows and its ancestors | `window`, 0 for none. While the context fits, the bits are K16's `[TEST]` |
| `linear_gate` | K03/K04: the epilogue `y = add ⊙ σ(W·x)` | |
| `softcap` | K13: `cap · tanh(z · multiplier / cap)` on the logits it writes, after the screen and the rescore | two floats; a logit that is not finite must stay so `[TEST]` |

K03's `SWIGLU_BF16` epilogue and K15/K16 themselves are still ADR-011's debt on the device. The codes of the INT4
release are a format of K03, K04 and K13 and an operation of K01, and its norms one of K02; the drafter needs K19 and
two more launches of K15 and K16; the ring needs three. [MUSE_W7.md](../MUSE_W7.md) §3, §5 and §6.3 specify them.

### 5.2 For Qwen4

Two families are new: **K17**, the linear recurrence of Gated DeltaNet, and **K18**, the attention over the groups an
index picks and what else only this block has. The other operations are arguments for families that exist. §11 has
what whoever writes them needs besides: bytes, layouts, shared memory and vectors to test by.

| Operation | What there is today | Qwen4 needs |
|---|---|---|
| K01 `embed_streams` | K01 writes three streams | a stream count; for the draft layer, rows picked from a launch's own output |
| K03 `linear_mix_in`, `linear_mix_out` | — | the two products of a residual mix, with the epilogues `silu(y/4)` ‖ `2σ(y/4)` and `¼ Σ_b σ(y) ⊙ n_b` |
| K03 `linear_swiglu` | the dense profile's epilogue, over two matrices | both halves from one matrix, for the shared expert |
| K03 `linear`, K13 `head` | K03, K13 | nothing on BF16 rows; FP32 ones are for the comparison of §3.8 |
| K13 `draft_head` | K13 over a second, short table of the drafter's own | the best of the rows a list names, in the head as it is; ties to the first in the list |
| K15 `qkv_append` | K15 rotates whole heads | Muse's QK-norm, with a weight; the rotation as it is (§5.3) |
| **K17** `gated_delta` | K09, K10: a key head per value head; gate, then norm (ε 10⁻⁵, a weight per element) | a key head for two value heads; norm (ε 10⁻⁶, one weight of 128), then `σ(z)` |
| **K18** `group_index` | K11: a key per token; LayerNorm with bias; learned head weights; no positions; ties to the newer | §3.3: a key per four tokens, RMSNorm, rotation, no head weights, a budget of groups, ties to the older; the unfinished group's raw keys in the slot |
| **K18** `attend_groups` | K12: one KV head, FP8 rows | two KV heads, BF16 rows, positions in runs of four and the tail after them, `⊙ σ(gate)` on what comes out |
| **K18** `stream_mix` | K02 mixes three streams with scalars | the write `h_b += g_b · u` and the norm of four streams in one launch |
| **K18** `route` | K05 sorts by `σ(z) + bias`; weights `σ(z)`, renormalised and scaled | weights are the softmax over the chosen; the last row of the table is the shared expert's gate, not a candidate |
| **K18** `experts` | K06–K08: clamped-ReLU² experts behind a latent | `FP8B128` or `NVFP4` SwiGLU experts at the model's width, `RAW_BF16` ones in the draft layer of `nvfp4`; added to the shared expert's output |
| **K18** `ngram_rows`, `ngram_gather` | — | the hash of §3.5, over the tokens a slot remembers; 16 rows of the table. In K14, the hash of the tokens it commits, once the device gathers (§4.5) |
| **K18** `ngram_mix` | — | §3.5 after its projections: norms, four dot products, the gates, the convolution over a ring of nine rows |

What `gated_delta`, `group_index`, `ngram_rows` and `ngram_mix` remember of the tokens before is one entry of the
slot's ring, each at the offset its launch names. A step leaves an entry per row, a prompt pass its last one and the
checkpoints of the 64-token grid, as K09 does (`SpkRowsAt`).

The SwiGLU epilogue serves every dense model and the shared expert: it comes first.

### 5.3 Three foldings that save a kernel

The converter does all three, and the program runs on the tensors as they are. The reference, which reads an
artifact, undoes them and has the checkpoint's order back `[TEST]`.

1. **A partial rotation is a whole one in another order.** K15 turns element `i` with `i + hd/2`; Qwen4 turns
   `i` with `i + 32` in the first 64 elements. The converter permutes the rows of q and k, and their norm
   weights, the same way within every head, so that the turning pairs lie `hd/2` apart, and gives the others a
   frequency of zero. A dot product of q and k does not see the permutation, and v is not rotated. Bit for bit
   the same rotation `[TEST: a_partial_rotation_is_a_whole_one_in_another_order]`.
2. **The shared expert's gate is a row of the router.** One row more in a BF16 table that is read anyway,
   instead of 40 launches.
3. **`MIX_OUT` is stored by element, not by stream:** row `4i + b` is element `i` of stream `b`. The mean over
   the streams then stays inside a tile of 16 rows, and can be an epilogue. INT4 groups run along a row, so the
   order of rows changes no code. And the four gain rows sit in `MIX_IN`, in INT4 in a tile of their own that
   costs 6.1 MB per token, against one more launch for each of 80 mixes.

### 5.4 In `sparkplug-core`

- The ids of §4.3 are there, and what the bytes of the three new formats mean.
- **`backend_v3` is the seam:** a struct of arguments for each launch, a name for each of the 33 operations (`V3Op`:
  the 21 of this section, and 12 of [MUSE_W7.md](../MUSE_W7.md) §3, §5 and §6.3),
  and two methods of the `Backend` trait. `supports_v3(op)` is answered per operation, so a device can gain them one at
  a time, and a backend that does not answer has none. `launch_v3(call)` runs one.
- **A program says which of them it launches** (`ModelArch::needs_v3`). `Engine::open` asks the backend for each, and
  refuses one that lacks any, by the names of what is missing `[TEST]`. Qwen4's asks for `draft_head` only when it
  drafts.
- **To an engine such a launch is like any other:** a graph records and replays it, launch counts have its name, and a
  backend that wraps another one hands it on `[TEST]`.
- **`reference::v3` has a reference kernel for each,** over anything that can load and store bytes. On BF16 rows
  `linear` is K03, `qkv_append` without a norm K15, and `attend_window` without a window K16, bit for bit `[TEST]`.

## 6. Gates

| Gate | Where | Passes when | Status |
|---|---|---|---|
| G-MG1 | CPU | transformers = oracle = engine on the fixture, and no part of the block can be missing | **passed** |
| G-MG2 | CPU | the released INT4 checkpoint converts and `--verify` holds it to its source; 14,369,536,000 B of tensors, and 1,750,402,048 B of its drafter | open: needs the weights. The tokenizer is read and compared `[TEST]` |
| G-MG3 | GPU | the four operations as kernels, against `reference::v3` on the fixture and at the released widths | open |
| G-MG4 | GPU | on the released model, a pass of 8 rows takes at most 10% longer than a pass of one (16 rows: ADR-012's G-W16) | open |
| G-QW1 | CPU | the three released inventories, the hash constants, and transformers' logits, groups and rows on the fixture | **passed** |
| G-QW2 | CPU | a `.splug` of the fixture, run by a program on the reference backend, gives what `models::qwen4` gives on the same weights | **passed** with the weights of either quantized release (`fp8`, `nvfp4`), bit for bit, at the released widths too, and with the draft layer's drafts (§3.7) `[TEST]` |
| G-QW3 | GPU | each operation of §5.2 against its reference kernel, on the fixture and at the released widths | open |
| G-QW4 | GPU | the harnesses of G-Q1 and G-Q2 ([SPEC.md](../SPEC.md) §10), `int4-fp8` paired with the released form instead of the baseline: McNemar p ≥ 0.05 on both. The KL per token is reported with the residual mixes alone in INT4; they stay BF16 if they are what fails. It decides whether the program takes `int4-fp8`, which it refuses today | open |
| G-QW5 | CPU | 16 random rows of the mapped table, resident and cold: p99 below the time of block 0 (0.57 ms in `fp8`, 0.52 ms in `nvfp4` `[ESTIMATE: §4.5]`) | **Resident: passed**, 0.17 ms. **Cold: passed only while nobody else uses the SSD**, 0.33 ms; beside other programs' builds 9 to 256 ms (§4.5) `[MEASURED-CPU]` |
| G-QW6 | GPU | on real prompts the drafts are accepted more often than §4.6's break-even: 0.24 in `fp8`, 0.18 in `nvfp4`. An engine at K = 1 counts it, and how many experts the rows of a window share | open: needs the kernels |
| G-QW7 | CPU | the released quantized checkpoints convert and `--verify` holds each to its source; 59,299,816,192 B of tensors from Qwen's, 46,011,212,544 B from NVIDIA's. Between the two, §3.7's tool settles the order of NVFP4's codes | open: needs the weights. The plans are held to the released headers `[TEST]` |

## 7. Order of work

1. ~~A `tokenizer.json` reader (CPU).~~ **Done.** Llama-3's file is of the family it reads; what a plain dense
   model lacks is a chat format other than Mistral's ([WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §4.4).
2. **K03's epilogues** (GPU), behind the seam of §5.4: SwiGLU for every dense model and for Qwen4's shared expert, the
   gate for Muse, the two of a mix for Qwen4.
3. **K15, K16 and K13 for Muse, and K01, K03, K04 and K13 for the codes of its INT4 release** (GPU, G-MG3; the order is
   in [MUSE_W7.md](../MUSE_W7.md) §8), then G-MG4. Muse is a dense program that already runs, so this is
   the shortest way to a second released model.
4. ~~Core ids, converter and program for Qwen4 (CPU, G-QW2).~~ **Done.**
5. **Qwen4's kernels**, by the bytes a token moves through them (§11.1): K03 and K13 on BF16 matrices, with the
   epilogues of step 2, are 4,580 MB, whichever release it is; the experts 566 in `nvfp4` and 1,007 in `fp8`; DeltaNet's
   recurrence 139; the attention's rows and keys 63; the router 42.
6. ~~The draft layer in the program (CPU).~~ **Done**, for both quantized releases (§3.8). On a device it needs one
   more kernel, `draft_head`, which is step 5's first loop over listed rows. **Turning it on waits for G-QW6**, and
   for a list of tokens: without one the break-even is 0.37 in `fp8` and 0.33 in `nvfp4`.

## 8. Considered options

| Option | Why not |
|---|---|
| **Muse in `dense_gqa`, with a `block` object** | **chosen** |
| An architecture id for Muse | a second dense program for four operations |
| Loose flags on the dense parameters | a runtime that skips a flag it does not know writes fluent nonsense. `block` is read whole or refused |
| Host math for Muse on a device | four round trips per layer and token |
| **Qwen4 as a program of its own over shared kernel families** | **chosen** |
| Qwen4 inside `HybridArch` | that program is built on NemoChonk's inventory: three streams, latent MoE, shortcut reads. Nearly every launch would sit behind a switch |
| An artifact of Qwen4 only once its kernels exist | a kernel's test needs the tensors it will be given and a reference on the same ones. Version 1.0 lets sections, roles and formats be added ([WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §3.1), and no other branch had taken the ids |
| **Each quantized release as a source, as it is** | **chosen**; [ADR-016](ADR-016-qwen4-release.md) compares them |
| The BF16 release as the source | 112.8 GB to read, and its experts would have to be quantized here: another model than either release. It stays readable, to compare with |
| **The release's own types by default (`fp8`, `nvfp4`)** | **chosen**: it is the model that was released. `fp8`'s answers can be held to transformers', `nvfp4`'s to the reference on the weights its codes stand for |
| INT4 for the BF16 matrices by default (`int4-fp8`) | twice as fast `[ESTIMATE: §4.6]`, but quantized here, without calibration. It is there by name; G-QW4 decides |
| INT4 experts, too | 425 MB less per token `[TEST]`, but requantized without calibration. A recipe for later, behind G-QW4 |
| **The n-gram table in the file** | **chosen** |
| … in device memory | 20.5 GB of it for 2 KiB per token |
| … in fewer bits | saves capacity only: a row is read alone, whatever its size |
| Ties as `torch.topk` breaks them | not specified, so not the same on two devices |
| **Operations with names, asked for one by one** | **chosen** (§5.4) |
| One more question like `has_dense_kernels` | a device would have to bring every operation before either model runs on it. Muse needs four |
| Kernels of FP32 rows on a device | nothing but the comparison with the reference needs them |
| **A program without the draft layer unless it is asked for** | **chosen** until G-QW6: its state is 10% more per token, and its drafts may not pay |
| The rows of the drafted tokens, copied into a table of their own | 183.5 MB of the head a second time. They are whole lines where they stand |

## 9. Consequences

- **`sparkplug convert` writes artifacts of Muse-Glimmer and of Qwen4's quantized releases** (§4.1), text only, with the
  checkpoint's own `tokenizer.json`. An image token has no meaning in them.
- **A chat with either model needs two things from its server:** the other ids of `eos_token_ids` as stop tokens
  of the request (the engine stops by itself on the first one only; a Muse turn ends on 200008, which is the
  second), and the model's chat format. `sparkplug_format::chat` renders both formats, held to the models' own
  renderers `[TEST]` ([API_AND_CLI.md](../API_AND_CLI.md) §6.4). `sparkplug serve` gives its models both, and reads
  their answers with parsers of its own; `sparkplug run` does not yet.
- **On any backend but the reference one, both models are refused**, by the names of the missing kernels.
- **An engine runs Qwen4 from an `fp8` or an `nvfp4` artifact on the reference backend**, with the model's own drafts
  if the program was asked for them `[TEST]`. That is for fixtures and for comparing kernels: two blocks at the
  released widths take about 0.4 s a token in cargo's test profile, and 7 s in its dev profile, which leaves the
  workspace's own crates unoptimised `[MEASURED-CPU]`. `sparkplug run`, `serve` and `bench` choose that backend for
  it, and refuse a device (exit code 4) `[TEST]`.
- The reference model runs one token at a time over weights in FP32, 144 GB of them for the released model: it is
  for fixtures, too.
- The converter refuses a checkpoint with a tensor it does not read, for every dense model, not only for these.
- The dense rotation is now read from every spelling the released files use, YaRN included
  ([WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §4.4, §5.1). **An artifact converted before that from a transformers-5
  `config.json` or from a Mistral `params.json` with `yarn` may hold the wrong frequencies**; `--verify` with
  its checkpoint tells.
- `[UNVERIFIED]`: every speed in this ADR; the quality of INT4 in the residual mixes; the acceptance of the draft
  layer; which half of a byte is the even column in NVIDIA's own files (§3.7); how often scores tie on the released
  weights.

## 10. Adversarial Q&A

**1. The fixture and the reader were written by the same hand. What if both are wrong the same way?** Then
transformers would not load the fixture, or would compute something else from it. The golden script refuses a
checkpoint with a missing, an unexpected or a misshapen tensor, and the reader's inventory is compared with the
headers of the released files, which that hand did not write.

**2. The logits agree to 10⁻⁵ on a toy. Why trust the full model?** Structure and conventions are what a toy can
show, and are what usually goes wrong: orders of rows, offsets of one, which end of text counts. Range and
precision it cannot show. G-QW4 is on real prompts for that reason.

**3. You settle ties by a rule the engines do not follow. Will the tokens differ from vLLM's?** They can, where
zero-score groups fill the budget. vLLM's own can differ from one device to the next for the same reason. A rule
that is written down can be tested; an unspecified one cannot.

**4. INT4 for the residual mixes? There are 81 of them in a row, each behind a sigmoid.** It is the riskiest
part of `int4-fp8`, which is why G-QW4 measures it alone. Keeping them in BF16 there costs 480 MB per token, 2.1 ms
at 225 GB/s: about 14% of the speed. That is the price of being careful, known in advance.

**5. Why is the slow form the default?** Because it is the model that was released: nothing in it was quantized here,
and what runs it can be held to transformers' logits. INT4 would give 78 tokens per second instead of 37 or 39
`[ESTIMATE: §4.6]`, and nobody knows what it costs in quality. The BF16 parts, not the experts, are what makes the released
forms slow: that is why NVFP4's smaller experts gain less than three tokens per second.

**6. The model has a draft layer. Why does a program open without it?** Because nobody has measured how often its
drafts are accepted, and below 0.24 in `fp8` or 0.18 in `nvfp4` they make the model slower. That is a low bar:
NemoChonk-Nano's drafter reaches 0.65 and 0.62 at its two positions
([ADR-012](ADR-012-200tps-c1-roofline-and-rd-plan.md)). But that is another model's drafter, and its intuition
does not carry over: its K = 2 step is 28% longer than its K = 0 step, and this model's is 47% longer in `fp8` and 36%
in `nvfp4`, because a verified row can take up to 1,007 MB of experts of its own.

**7. A 20 GB table for 2 KiB a token: why not drop it?** It is part of the trained model. Without its
convolution alone, or its keys alone, the fixture's logits move by 5.3 and by 2.4 `[TEST]`. It costs capacity, and
there is room for it.

**8. Is Muse-Glimmer worth running at 17 steps per second?** One token at a time, hardly. With windows of
accepted lookup or drafter tokens a step returns several for the same bytes, and that is what the dense profile
is for. Meta's drafter shares the target's embeddings, and the artifact has them as they are released.

**9. The program runs on the reference backend. What does the device still lack?** The operations of §5.2, which §11
specifies for whoever writes them. The program, the artifact and the slot's layout are there, and are the same for a
device, with BF16 rows. Each operation has a reference kernel to be held to, launch by launch, on the artifact's own
weights, and there are artifacts as wide as the released model, so that the kernels a test reaches are the ones the
model will run on ([WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §10).

**10. On the fixture, an `int4-fp8` artifact's logits have a cosine of only 0.88 to transformers'. Is the recipe
broken?** That number says nothing about the released model. The fixture's weights are random, so what INT4 rounds
off is as large as it gets, and a route or a group of tokens is chosen by a hair. For that reason no test asks more
of these logits than to be alike (a cosine above 0.8), and the parameters are compared instead, one by one and bit
for bit. What INT4 costs the trained model is G-QW4's question, and it is open.

**11. Model, kernels and program were written by the same hand. What does "bit for bit" prove?** That cutting the
model into launches, state in a slot and passes of any length changed nothing. That the formulas are right is what
transformers says, of the reference and of the program alike (§3.7).

## 11. K17 and K18 for a device

For whoever writes the kernels of §5.2 for the GB10 (G-QW3). What an operation computes stands beside its struct in
`backend_v3.rs`, and its reference kernel computes it. This section has the rest: what a launch reads and where that
lies, what the nearest kernel on `main` (`6562d82`) does otherwise, a layout with its shared memory, and numbers to
check a first version by. **Nothing of it has run on a device.** Bytes follow from the released shapes. Times are
`[ESTIMATE: bytes at 225 GB/s]`, the layouts and the shared memory `[ESTIMATE: drawn up from the shapes, not compiled]`.
What is said of the device comes from [CUDA_KERNELS.md](../CUDA_KERNELS.md) §1 and [M1_NOTES.md](../M1_NOTES.md) §5.2 as they
are on `main`; `[PTX]` is NVIDIA's [PTX reference](https://docs.nvidia.com/cuda/parallel-thread-execution/), ISA 9.5.

### 11.1 In the order of the bytes

One token at 32,768 tokens of context, BF16 rows, no drafts, NVIDIA's release:

| | Operation | Launches | Weights (MB) | States, KV rows, keys (MB) | A launch (µs) | Nearest on `main` |
|---|---|---:|---:|---:|---:|---|
| §11.4 | K03 and K13 on BF16 matrices | 334 | 4,580.2 | | 9 to 224, the head 4,520 | K03 `k_linear_decode_bf16`, K05 `k_router_gate` |
| §11.5 | K18 `experts` | 40 | 566.2; in `fp8` 1,006.9 | | 63; 112 | K06 `k_expert_line` |
| §11.6 | K17 `gated_delta` | 30 | 9.8 | 128.8 | 21 | K09 `k_gdp_step` |
| §11.7 | K16 as K18 `attend_groups` | 10 | | 42.0 | 19 | K12 `k_smqa` |
| §11.8 | K18 `route` | 40 | 42.1 | | 5 | K05 |
| §11.7 | K18 `group_index` | 10 | | 21.0 | 9 | K11's scan and select |
| §11.8 | K18 `stream_mix` | 82 | 2.7 | | 0.1 | K02 |
| | K15, `ngram_*`, K01, K14 | 15 | 0.2 | 0.3 | 0 to 2 | K01, K14 |

- **85% of the bytes are plain BF16 matrices.** The first kernel to write is not a new one.
- **The launches are the second cost.** 561 of them take 1.4 ms at the step model's 2.5 µs, and 3.4 to 6.2 ms at the
  6 to 11 µs that M1 measured for a K03 with its staging, in a step of 25 ms. 244 of them are the residual's, which
  has 13% of the weights.

### 11.2 Where things lie

| | From its beginning, in bytes |
|---|---|
| Expert, `NVFP4`: 1,769,496, stride 1,773,568 | 0: codes of W1, 1,024 rows of 1,024 (512 of the gate, 512 of the up projection); 1,048,576: their scales, 128 a row; 1,179,648: codes of W2, 2,048 rows of 256; 1,703,936: their scales, 32 a row; 1,769,472: six FP32, `scale_2` of gate, up and down, then `input_scale` of the same |
| Expert, `FP8B128`: 3,146,496, stride 3,149,824 | 0: codes of W1, 1,024 rows of 2,048; 2,097,152: FP32 `[8, 16]`; 2,097,664: codes of W2, 2,048 rows of 512; 3,146,240: FP32 `[16, 4]` |
| Expert in BF16 (the draft layer of `nvfp4`): 6,291,456 | 0: W1, 1,024 rows of 4,096; 4,194,304: W2, 2,048 rows of 1,024 |
| KV row of a position: 2,048 a layer, 10 layers or, with the draft layer, 11 | K of KV head 0, K of head 1, V of head 0, V of head 1: 512 each |
| Index keys of a group: 256 a layer | 128 BF16 |
| Ring entry: 64,544,384, with the draft layer 64,545,152 | 0: S of the 30 DeltaNets, 2,097,152 each: value head, value element, key element, FP32. From 62,914,560, for each four blocks: three convolution windows of 49,152 (three tokens, the oldest first; of each q, k, v before the convolution), then the raw index keys of an unfinished group, 768. The draft layer's 768. The n-gram window, 147,456: nine tokens, the oldest first, of four streams. The last two tokens, u32, the last first, each XOR 248,044 |

- **Everything above begins at a whole line of 128 bytes**, ring entries included, and so does every tensor. Two rows
  between launches do not: `MIX_IN` writes rows of 520 B and `route` rows of 36 B. The second row of a window is then
  8 or 4 bytes off a load of 16.
- **An NVFP4 byte holds two columns, the even one in its low nibble.** A weight is
  `e2m1(code) · (e4m3(scale[row, column / 16]) · scale_2)`, the product in parentheses first `[TEST]`. Nothing reads
  `input_scale`.

### 11.3 For every kernel

- **A row has the bits it has alone**, whatever stands beside it, and on the same inputs a prompt pass leaves the state
  that steps leave (K10's rule), since the engine goes from one to the other in the middle of a text. So the order of a
  row's sums is a function of the shapes, never of the grid's load or of the number of rows.
- **Whole lines** ([CUDA_KERNELS.md](../CUDA_KERNELS.md) §1.2, rule 10): a warp's load instruction covers full lines.
  A warp gets a line in about 190 ns, and 1,500 to 2,300 of them fill the memory system.
- **What the `ptxas` of CUDA 13.0.88 takes for `sm_121a`** `[MEASURED-CPU: assembled, not run]`: `cvt.rn.f16x2.e2m1x2`
  and `cvt.rn.f16x2.e4m3x2`, one instruction each; `mul.f16x2`; `mma.sync.aligned.m16n8k16` on BF16 or FP16. It does
  not take the same conversions to `bf16x2`, which came with PTX ISA 9.2 (13.0 has 9.0). It does take
  `mma…m16n8k64…kind::mxf4nvf4.block_scale…e2m1.e2m1`, which multiplies NVFP4 by NVFP4: that instruction is for
  quantized activations, and this program has none ([ADR-016](ADR-016-qwen4-release.md)).
- **What `build.rs` compiles is more than `sm_121a`.** For its `-arch=sm_121a` nvcc assembles the PTX of plain
  `compute_121` as well, and there `cvt…e2m1x2` and the `mma` with block scales are errors that end the build;
  `cvt…e4m3x2` is not. Put them behind `#if __CUDA_ARCH_SPECIFIC__ == 1210`, with `fp4_pair` on the other side. The
  device's code then has the one instruction, `F2FP.F16.E2M1.UNPACK_B` `[MEASURED-CPU: compiled with nvcc 13.0.88, not
  run]`.
- **How close to the reference** is close enough. These limits are chosen here, as those of
  [CUDA_KERNELS.md](../CUDA_KERNELS.md) §6.1 are there, and are read as that section says:

| Operation, BF16 rows | Against its reference kernel on the same inputs |
|---|---|
| `embed_streams`, `ngram_rows`, `ngram_gather`; the streams `stream_mix` writes; in a ring entry the DeltaNets' windows and the raw keys | bit for bit |
| K03, K13 and `route`'s products, on BF16 matrices | `rel ≤ 1e-5`: products of two BF16 numbers are exact in FP32, and only the order of the sums differs |
| Norms and rotations: `stream_mix`, `qkv_append`, the keys of `group_index` | one BF16 step at most |
| `route`; the groups of `group_index`; `draft_head` | the same choice wherever the last one taken and the first one left lie more than 10⁻⁴ apart, as K05 and K11. Ties need tests of their own, on numbers that are equal without rounding, as in §11.10 |
| `experts` | `rel ≤ 1e-3`: the hidden values are rounded to FP16 between the two matrices |
| `gated_delta` | out `rel ≤ 1e-5`, S after 256 tokens `rel ≤ 1e-4`, as K09 |
| `attend_groups`; `ngram_mix` with its window | `rel ≤ 1e-4`, as K12 |

### 11.4 K03 and K13 on BF16 matrices

`main` reads a BF16 matrix in two ways. K03's `k_linear_decode_bf16` loads one element a lane, so a warp's load is half
a line and the memory system is paid twice. K05's `k_router_gate` loads 16 bytes a lane, four whole lines at once, and
adds up in a fixed order: a lane takes the eight columns of a word one after another, its words in order, and then the
warp adds its 32 sums. **Take the second loop for K03**, with a row of any matrix in place of an expert's, ranges of
columns where a matrix has few rows, and the epilogues below. FP32 is enough for it: a row of the window costs
2.3 · 10⁹ fused multiply-adds a token, 0.3 ms at the 8.2 · 10¹² a second that M2 measured, beside 20 ms of loads.

| Matrix | N × K | A token | Lines a row | Ranges | Warps | Lines a warp |
|---|---:|---:|---:|---:|---:|---:|
| DeltaNet, `q ‖ k ‖ v ‖ z` | 12,288 × 2,048 | 30 | 32 | 1 | 2,048 | 192 |
| Attention, `q ‖ k ‖ v ‖ gate` | 9,216 × 2,048 | 10 | 32 | 1 | 2,304 | 128 |
| Output of either mixer | 2,048 × 4,096 | 40 | 64 | 1 | 2,048 | 64 |
| Index, `q ‖ k` | 640 × 2,048 | 10 | 32 | 2 | 1,280 | 16 |
| `MIX_IN` (the last one has 256 rows) | 260 × 8,192 | 81 | 128 | 8 | 2,080 | 16 |
| `MIX_OUT` | 8,192 × 256 | 81 | 4 | 1 | 2,048 | 16 |
| Shared expert, gate and up | 1,024 × 2,048 | 40 | 32 | 2 | 2,048 | 16 |
| Shared expert, down | 2,048 × 512 | 40 | 8 | 1 | 2,048 | 8 |
| N-gram layer, `k ‖ v` | 10,240 × 2,048 | 1 | 32 | 1 | 2,048 | 160 |
| Head | 248,320 × 2,048 | 1 | 32 | 1 | 2,304 | 3,449 |

With 2,304 warps a thread has 42 registers. With 64 registers there are 1,536 warps, each with half as many lines again.

| Epilogue | On | Writes |
|---|---|---|
| `MIX_IN` | FP32 sums of a row's ranges | rows 0 … 255: `silu(y / 4)`; rows 256 … 259: `2σ(y / 4)`; 520 B a row, BF16 |
| `MIX_OUT` | rows 4i … 4i + 3, which one warp holds | `Σ_b σ(y[4i + b]) · n[b][i] / 4`, b from 0 to 3, `n` as `stream_mix` wrote it. It reads the first 256 elements of `MIX_IN`'s rows, `x_stride` 260 |
| `SWIGLU` | rows i and 512 + i, which one block must hold | `silu(y[i]) · y[512 + i]` |

- **Shared memory:** four bytes for each output row a block holds and each row of the window. The input can stay in
  global memory: K05 loads it by whole lines and finds it in L1. Staged, `MIX_IN`'s would take 16 KB a row.
- **The head is a fifth of the step.** It has no Q2 screen, because no release has one. The screen of `int4-fp8` would
  read 159 MB instead of 1,017 and leave the choice to the exact rows, about 3.8 ms a token. That would put
  a tensor that sparkplug made into an `fp8` or `nvfp4` artifact, and is not decided here.

### 11.5 `experts`, against `k_expert_line`

Three stages, as in K06: W1 with the activation, W2, and the sum over a row's routes. For one row in `nvfp4` that is
8 × 13,824 lines and eight of scalars. `k_expert_line` is the pattern: a lane keeps its word of a code line as A row q,
the activations of the same columns are B column q, two lines of the same columns share the MMAs, and the sums stand
on the diagonal. What changes:

| | `k_expert_line`, MXFP4 | NVFP4 | FP8 |
|---|---|---|---|
| Scale | E8M0, a power of two, over 32 columns | E4M3, four significant bits, over 16 columns, and one FP32 a matrix | one FP32 over 128 rows and 128 columns |
| This expert would take | 1,671,168 B | 1,769,496 B: 5.9% more | 3,146,496 B |
| Codes of a lane's word | 8 columns, a quarter of a group | 8 columns, half a group | 4 columns |
| Where the scale goes | after the MMAs: on the sum of a quad of lanes, which is a group | **before them, on the lane's own codes** | after them, on the sum of a line |
| MMAs for a pair of lines | 2 | 2 | 1 |
| Scale lines | one for 16 code lines, at most four a warp | one for 8: one a row of W1, one for four rows of W2 | six for a whole expert |
| Between the matrices | clamped ReLU², times ¼ | SwiGLU: rows i and 512 + i belong together | the same |
| A route's share | its weight, times 4 | its weight | the same |
| In the end | the sum, under an RMS norm unless a flag says no | `share · shared + Σ weight · y`, the first route first, no norm | the same |

**The scale.** An MMA takes 16 columns of a quad, four from each lane, and in NVFP4 those are two groups. So the
diagonal no longer holds the sum of one scale. Multiply first: a code has two significant bits and a scale four, so
their product fits FP16 exactly, from 2⁻¹⁰ to 2,688. A lane's word lies in one group. Its scale is byte
`(lane >> 1) & 3` of lane `4l + (lane >> 3)` in the row's scale line, with `l` the code line in the row; in W2 add
`8 · (row mod 4)` to the lane. One shuffle a line fetches it, one conversion makes it FP16. The MMAs then chain over
the whole row, and `scale_2` multiplies the row's sum once.

**The pairs.** `fp4_pair` makes a byte's FP16 pair in about six instructions, the low nibble in the low half, and is
tested on the device. `cvt.rn.f16x2.e2m1x2` is one instruction, behind the guard of §11.3. Which half it gives the low
nibble the reference does not say `[PTX]`; vector `nvfp4` of §11.10 will.

**The activations** are BF16 and exact in FP16 from 2⁻¹⁴ up. Below that they are subnormal, and how `mma` treats
those is left open `[PTX]`. That costs less than has been lost already: an element near 2⁻⁵ loses as much to BF16 as
the largest of them is worth. They cannot overflow while no factor of the norms reaches 1,447, since an element of
`x` is at most `√2,048` times the largest factor. Check that once, when an artifact is opened.

**The hidden values** have no clamp, and FP16 can overflow. Keep them in FP32. A block of W2 takes the largest of its
route's 512 and stages them times the power of two that brings it below 2¹⁵, and undoes that on its sums. A route's
bits then depend on the route alone.

| Stage | An item | Block | Shared memory | A launch, one row |
|---|---|---|---:|---|
| W1 | 8 rows of the gate and the 8 up rows that go with them, for one route: 144 lines | 128 threads; a warp takes two pairs of rows, 36 lines; each pair shares its MMAs | 4,160 B: the row's 2,048 activations and 16 sums | 512 items on 576 places, 12 blocks an SM: one round |
| W2 | 32 rows for one route: 72 lines | 128 threads; a warp takes 8 rows, 16 code lines and 2 of scales | 1,152 B: 512 hidden values and 32 sums | the same |
| Sum | a row | 256 threads, 8 columns each | none | 8 × 8 KB from L2 |

- Scratch is 16 KB of hidden values and 64 KB of outputs a row of the window.
- The blocks take their items from a queue in device memory, as there. **Two rows of a window that take the same
  expert** need no groups: put the items in the order of the experts' ids, and the second row finds the lines in L2.
  `k_expert_line` stages three routes a block instead; at 4 KB a route that would cost this kernel its twelve blocks
  an SM.
- A pair of lines costs a lane about 40 instructions: 8 conversions of codes and as many products, two shuffles, two
  MMAs, and what leads up to them. M1 counted 141 for one line in the loop that was bound by them.
- BF16 experts are §11.4's loop over 1,024 and 2,048 rows.

### 11.6 `gated_delta`, against K09

A block is a value head and has an SM to itself: 1,024 threads. It holds its head's matrix, 128 × 128 FP32, in
registers for the whole window, 16 values a thread, as K09 does. A warp has four rows of the matrix: 16 whole lines,
lane l the elements l, 32 + l, 64 + l and 96 + l of each. 32 blocks on 48 SMs.

1. `a·x` and `b·x`, rows j and 32 + j of `DECAY_BETA`: 64 BF16 a warp, one line of each of `a`, `b` and `x`. The lanes'
   sums, then the warps' in order.
2. The convolution of 384 channels, 128 of each of q, k, v: six warps of 64 channels. The taps are four lines, two
   channels a lane; the window is three lines, `u` a fourth. Then SiLU, and `x / √(Σx² + 10⁻⁶)` of q and of k.
3. For each row of S: `S ← decay · S`; `t = Σ S · k̂`; `S ← S + (v − t) · β · k̂`; `y = Σ S · q̂`. The two sums are the
   warp's.
4. `y / √128`, over its RMS over the head (ε 10⁻⁶), times `w`, times `σ(z)`.
5. S and the window into the entry of this row: 2,146,304 B a row of the window over all heads. The window is the raw
   `u` of this token and of the two before it. Value heads 2i and 2i + 1 have one key head: both compute its
   convolution, and one stores its window.

| | K09 | K17 |
|---|---|---|
| Heads | 24, each with its own q and three k | 32 with a v and a z of their own, every two with one q and one k |
| S of a head | 64 × 128 | 128 × 128 |
| Updates a token | 3 | 1 |
| Weight of the norm | one per element, ε 10⁻⁵ | one of 128 for all heads, ε 10⁻⁶ |
| Gate | SiLU of z, **before** the norm | σ of z, **after** it |
| Window in the ring | channel by channel | token by token |
| Rows after the first | factor records (lever L3), 2,308 B a head | the whole state again: 9.5 µs a row and launch |

Records would be 1,028 B a head here (`decay`, 128 of k̂, 128 of `(v − t) · β`) instead of 65,536, and would save
0.28 ms for each drafted row of a step. They are worth having after the kernel is right.

**Shared memory:** 2,368 B a row of the window: q̂, k̂, v and y, 512 each, 256 of partial sums, 64 of norms.

**Mistakes to test for:** t from the matrix before its decay; y from the matrix before its update; ε outside a root;
decay or β in BF16; the window of a drafted row in the entry of the row before.

### 11.7 The sparse attention, against K11 and K12

**`qkv_append`** is K15 with a norm in front: 16 heads of q and 2 of k, each over its RMS, times factors in FP32, then
turned. Only the pairs (i, 128 + i) with i < 32 turn; the other frequencies are zero. K and V go to the slot, 2,048 B.

**`group_index`** has two parts.

- *The keys of the window.* Row p completes group p div 4 when p mod 4 is 3. Its key is the mean of four raw keys,
  three of them in the ring entry, over its RMS, times the second half of the factors, turned to position p − 3,
  stored in BF16; that is what a scan reads, this launch's own included. The entry after a row holds the raw keys of
  the group that is open then, in order, and zeros after them.
- *The scan.* Row p sees `(p + 1) div 4` groups. A key is two whole lines, every 2,560 B, or 2,816 with the draft
  layer. A warp takes a key: 8 bytes a lane, the four query heads from shared memory, four sums over the warp,
  `Σ_heads max(sum, 0) / √128`.
- *The choice.* The best 512, by K11's radix select over FP32 scores, then in ascending order, and u32::MAX after them.
  **Of equal scores the older group wins**, where K11 takes the newer; and equal scores are common, since a sum of
  ReLUs is often exactly zero.

| | K11 | `group_index` |
|---|---|---|
| A key | a token: 128 E4M3 and an FP32 scale, 132 B side by side | four tokens: 128 BF16, 256 B, a layer apart |
| Its norm | LayerNorm with a bias | RMS norm |
| Position | none | turned |
| Weights of the heads | learned | none |
| Staged | 256 keys a block | nothing: a key is whole lines |

**`attend_groups`** reads the 2,048 positions of the groups and the up to three after the last complete group, 2,048 B
each: 16 whole lines. K12's method fits: chunks of 32 positions, scores in FP32, a running softmax (the maximum so
far, the sum, a sum a channel), and a second launch that adds up the blocks in order.

| | K12 | `attend_groups` |
|---|---|---|
| KV heads | one, for 16 heads of q | two, for eight each |
| A position | 528 B: E4M3 with four scales | 2,048 B: BF16 |
| A chunk | 32 positions | 32 positions of one KV head: 256 lines, 130 chunks a row |
| Threads | 256: eight warps copy, two blocks an SM | 512: sixteen warps copy, two blocks an SM, or too few warps stream |
| At the end | the output | the output `⊙ σ(gate)`, the gate from the end of `qkv`'s row |

**Shared memory:** 43,236 B a block: 32,768 of K and V, 8,192 of q in FP32, 1,024 of scores, 1,024 of weights, 228 of
positions and running sums. For one row the arithmetic is 1.7 · 10⁷ fused multiply-adds, 2 µs of the device, so the
tensor core can wait.

### 11.8 The small ones

- **`stream_mix`** is K02 with four streams, a gain for each out of the end of `MIX_IN`'s rows, and a norm for each
  stream alone: four sums of squares, no mix. `h ← BF16(h + g · u)`, and the norm reads the rounded value. The factors
  are FP32. A block of 1,024 threads is a row: 16 KB of streams in and out, 4 KB of update, 32 KB of factors, 16 KB
  out. 512 B of shared memory. There are 82 launches, so its fixed cost is what counts: one round trip, as K02 has it.
  The first launch only norms, the one before the n-gram layer only writes and the one after it only norms; all others
  do both. In the draft layer `gains` is NULL: the update goes into every stream as it is.
- **`route`** is K05's gate over 257 rows, best split into four ranges of columns: 1,028 warps of 8 lines. Then K05's
  ranking, with the product itself as the key: no σ, no bias, no pruning, no groups. The weights are the softmax over
  the eight products, the largest subtracted first; the ninth number is σ of row 256, which is no candidate.
- **`ngram_rows`**: u64 products that wrap, two XORs, 16 remainders a row, no memory to speak of. The hash reads the
  tokens from the ring entry (XOR 248,044) and writes them back after each row. A token that ends a text fills both
  places with itself.
- **`ngram_gather`**: 16 rows of one line each, wherever they are in 20.5 GB. One block, a warp a row, so that all 16
  are in flight at once. The table lies in the file's mapping, and the read goes through the host's page tables. The
  host should have asked for the pages when it learned the token (§4.5).
- **`ngram_mix`**: a block of 1,024 threads a row, 8 elements each. It reads k and v (20 KB), the streams, three rows of
  8,192 factors in FP32, four taps for each of 8,192 channels, and the window: tokens 9, 6 and 3 back of the nine in the
  ring. It writes the streams, and the window moved on by a token. The root is `sign(a) · √max(|a|, 10⁻⁶)`, and zero of
  zero.
- **The draft layer** (§3.6) is made of the same operations, with other shapes: `stream_mix` norms one stream, of 2,048
  elements and of all 8,192 at once, and `embed_streams` picks the row a draft begins from, with a launch's streams as
  its table and `ctl->commit_row` as the id. One operation is new. `draft_head` is §11.4's loop over the rows that `ids`
  names, 32 whole lines each wherever they stand in the head, so that no artifact needs a second copy of them. A NaN
  loses to every other product; of equal ones the first in the list wins, which is the lower id.

### 11.9 Shared memory, together

| Kernel | Block | Shared memory, R rows of the window | Blocks an SM |
|---|---|---|---:|
| K03, K13, `draft_head` on BF16 | 256 threads, 8 warps | 4 B · R · output rows of the block: 192 B · R at 48 | 4 to 6 |
| `experts` W1; W2 | 128 threads | 4,160 B; 1,152 B, whatever R | 12 |
| `gated_delta` | 1,024 threads | 2,368 B · R | 1 |
| `attend_groups` | 512 threads | 43,236 B, whatever R | 2 |
| … the sum of its blocks | 256 threads | less than 1 KB | 4 |
| `group_index`, scan; choice | 256; 512 threads | 2,048 B · R; 1.2 KB | 4; 1 |
| `route`, products; choice | 128; 256 threads | none; 1,028 B · R | 8; 1 |
| `qkv_append` | 256 threads a row | 18 sums a warp: 576 B | 4 |
| `stream_mix`; `ngram_mix` | 1,024 threads a row | 512 B; 2,048 B | 1 |

An SM has 102,400 B, 1,536 threads and 65,536 registers.

**Prompt passes** have up to 8,192 rows and need layouts of their own, as K04, K07 and K10 are for K03, K06 and K09.
K04's tensor-core path takes BF16 matrices already, where N is a multiple of 16: all but `MIX_IN`, whose four gain
rows want a launch of their own. The recurrence goes token by token whatever the kernel, and the order of its sums
must be K17's.

### 11.10 Arguments and vectors

`[TEST: the_page_of_the_device_kernels_is_what_they_do]` writes these lines and looks for them here. First the
arguments, as `repr(C)` lays them out: the size of a struct and the offset of each field, in bytes. Then seven cases
small enough to follow by hand, in BF16 rows, and what the reference kernels make of them; a script that has only the
formulas of §3 finds the same numbers. Taps stand in a convolution as PyTorch has them: the first is the oldest
token's. Larger cases come from the kernels themselves: `sparkplug_core::reference::v3` runs on any memory, and
`sparkplug_format::fixture` writes an artifact of every recipe, tiny or as wide as the released model.

```text
SpkWeight 88: dev 0, bytes 8, format 16, n 20, k 24, group 28, tile_rows 32, reserved 36, stride_bytes 40, sub_offsets 48, aux 80
SpkRowsAt 56: ctl 0, slot 8, start_position 16, checkpoint_bitmap 24, checkpoint_out 32, rows 40, from_ctl 44, ring_in 48, ring_out 52
SpkSlotView 296: kv_rows 0, index_keys 128, ring 256, capacity_tokens 264, kv_layers 272, ring_entries 276, recurrent_bytes 280, page_table 288
SpkGatedDeltaArgs 168: at 0, u 56, x 64, out 72, decay_beta 80, conv 88, decay_params 96, norm 104, state_offset 112, window_offset 120, eps 128, gate 132, key_heads 136, value_heads 140, key_dim 144, value_dim 148, taps 152, d_model 156, elem 160, reserved 164
SpkExpertsV3Args 144: experts 0, x 88, shared 96, ids 104, weights 112, out 120, rows 128, top_k 132, elem 136, reserved 140
SpkRouteV3Args 128: gate 0, x 88, ids 96, weights 104, rows 112, top_k 116, elem 120, reserved 124
SpkStreamMixArgs 72: streams 0, update 8, gains 16, weight 24, out 32, eps 40, ops 44, rows 48, branches 52, d_model 56, gain_stride 60, elem 64, reserved 68
SpkGroupIndexArgs 128: at 0, qk 56, weight 64, inv_freq 72, groups 80, ring_offset 88, eps 96, layer 100, layers 104, heads 108, dim 112, group 116, group_cap 120, elem 124
SpkAttendV3Args 136: at 0, q 56, gate 64, out 72, tree 80, groups 88, stride 96, window 100, group 104, group_cap 108, layer 112, layers 116, q_heads 120, kv_heads 124, head_dim 128, elem 132
SpkNgramRowsArgs 384: at 0, ids 56, out 64, ring_offset 72, multipliers 80, head_rows 112, head_offsets 240, max_n 368, heads_per_n 372, eos 376, reserved 380
SpkNgramGatherArgs 120: table 0, index 88, out 96, rows 104, heads 108, elem 112, reserved 116
SpkNgramMixArgs 120: at 0, kv 56, streams 64, weight 72, conv 80, ring_offset 88, eps 96, branches 100, d_model 104, taps 108, dilation 112, elem 116
nvfp4: codes 10 32 54 76 98 ba dc fe, their scale 41, scale_2 0.01
  -> 0 0.0112499995 0.022499999 0.033749998 0.044999998 0.067499995 0.089999996 0.13499999 -0 -0.0112499995 -0.022499999 -0.033749998 -0.044999998 -0.067499995 -0.089999996 -0.13499999
gated_delta: a key head for 2 value heads, all of 2; x 1 -1; DECAY_BETA 1 0 0 1 0 0 1 -1
  A 0 -1, dt 0 1; taps 0.5 1 of every channel; w 1 2
  window 0 0 2 0 0 0 0 1; u 1 2 1 0 1 -1 2 0, z 0 1 -1 2; S 1 0 0 1 0.5 0.5 -0.5 0.5
  -> out 0.49414063 1.484375 0.34570313 1.0390625; S 0.5 0 -0.1344707 0.26894143 1.5977932 0.38746035 0.2279436 0.38746035
route: z 1 2 2 0 0.5, the last of the shared expert; top_k 3
  -> ids 1 2 0, weights 0.42231882 0.42231882 0.15536241 0.62245935
stream_mix: 2 streams of 2, h 1 2 3 4; u 1 -1, g 0.5 2; w 1 2 0.5 4
  -> h 1.5 1.5 5 2; out 1 2 0.65625 2.09375
group_index: a head of 2, groups of 2, the best 2; w_q 1 1, w_k 1 2; frequency 0.5
  keys 1 -1 -1 -1 1 1; at position 6 q 1 1, k 1 0; at 7 q 3 4, k 1 2
  -> groups 0 1 and 1 3; key 3 -1.2734375 -1.8359375
  -> raw keys of the open group 1 0 after 6, 0 0 after 7
ngram_rows: multipliers 23703573157769 20109073645365 8052911324071; end of text 248044
  head_rows 10000019 10000079 10000103 10000121 10000139 10000141 10000169 10000189 10000223 10000229 10000247 10000253 10000261 10000271 10000303 10000339
  a text begins with 9707, ends, and the next begins with 11
  -> 3759915 10772454 21318655 34880915 41145073 52748765 67589494 72350923 87531061 97761344 107615620 117288475 127746522 135470464 146917604 150053842
  -> 1437765 15324796 25706308 38802044 40734155 53346313 60257339 79871699 88873108 94613348 104426621 115228786 122155490 130227409 148344876 150499143
  -> 9914934 12222182 25697930 33511629 43645369 54544310 69023514 75818022 86578273 94321759 106966955 114320395 128417820 135795474 142915504 155106914
  -> remembered 248039 0
ngram_mix: a stream of 2, h 1 -1; k 1 1, v 1 -2; w 1 1, w' 1 1.5, w'' 1 2
  taps 1 0.5 of either element, 2 tokens apart; window 2 -1 4 4
  -> h 3.46875 -1.921875; window 4 4 0.6328125 -2.53125
```
