# ADR-014: Muse-Glimmer-1.5-30B as a dense tenant, Qwen4-35B-A3B as the next hybrid

**Status:** proposed (2026-12-22). Version 4. **Built with this ADR, on the CPU:** Muse-Glimmer's text model
as a `dense_gqa` artifact and program (§2); the reader of both models' `tokenizer.json`
([WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §5.2) and the renderers of their chat formats
([API_AND_CLI.md](../API_AND_CLI.md) §6.4); for Qwen4 a strict reader of both released checkpoint forms, a `.splug`
form with its converter (§4), an f32 reference of the whole text model, its n-gram layer and its draft layer,
which runs from a checkpoint or from an artifact (§3), and the program an engine runs (§3.8); and what both models
need beyond K01–K16, as kernel calls with reference kernels (§5). **Specified, not built:** those kernels on a
device. **Not in the program:** Qwen4's draft layer. **Nothing here has run on a GPU, and nobody has converted or
run the released weights here.** Parameters, names, types and shapes come from the released files' configuration
and headers; of their payload only Qwen4's hash constants and one scale were read. The numbers come from a tiny
checkpoint of each architecture that transformers ran too, and from artifacts as wide as the released models with
random weights ([WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §10). **Both checkpoints convert as released, as far as their
headers and their tokenizers show** (§2.3, §4.1). Tags as in [SPEC.md](../SPEC.md), plus:

| Tag | Meaning |
|---|---|
| `[HF]` | read from `config.json`, `generation_config.json` and the SafeTensors headers of `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b405`), `Qwen/Qwen4-35B-A3B` (`c93e56b8`) and `Qwen/Qwen4-35B-A3B-FP8` (`96ea0a85`) |
| `[SRC]` | read from the source of transformers (`0012fdd5`), vLLM (`a60fea0f`) or SGLang (`9501f018`) |
| `[TEST]` | asserted by a test of this repository: `tests/{muse,qwen4,wide}.rs` of `sparkplug-format`, `tests/{muse,qwen4,qwen4_program}.rs` of `sparkplug-models`, `reference/v3/tests.rs` of `sparkplug-core` |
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
3. **The FP8 release is the source, and by default the artifact is the release.** The recipe `fp8` quantizes
   nothing, and it is the only one a program runs. That costs speed: what is BF16 in the release is 82% of what a
   token reads. `int4-fp8` keeps the FP8 codes too and makes `INT4G32_T16` of the large BF16 matrices, for about
   twice the tokens per second `[ESTIMATE]` (§4.6). The converter writes and verifies it when it is asked for by
   name, and the program refuses it until G-QW4 says what it costs the model.
4. **The n-gram table stays in the file.** It is 20.5 GB, the largest tensor of the model, and a token reads
   2 KiB of it. It gets a section of its own that no residency tier copies, and is read row by row.
5. **Three rules that the reference leaves open, or that are easy to get wrong, are written down** (§3.3, §3.5,
   §3.6): equal index scores go to the older group, the n-gram hash ends texts on `config.json`'s token and not
   on the one that ends a chat turn, and the draft layer is put together as vLLM and SGLang do it.

## 1. Context

Two released models are wanted as stock tenants. A one-line description of either is right as far as it goes,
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

**The stock checkpoint has all that the converter asks for.** Its tokenizer is a `tokenizer.json`, which the
converter reads: 200,000 regular and 2,048 special tokens, and the ids of Hugging Face's `tokenizers` on every
text compared `[TEST]`. The layout is planned and checked from the released headers. The weights, 59.6 GB with the
vision tower, have not been downloaded here (G-MG2).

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
| The reader wants the right tensors | the headers of both releases: 1,466 and 64,361 names with type and shape | equal |
| The hash is right | the constants the released shards store | equal |
| The model is right | transformers on the fixture's checkpoint: 44 tokens with three ends of text, nearly three times the index's budget | logits within 1.48 · 10⁻⁵ (transformers' own decoding differs from its prompt pass by 2.7 · 10⁻⁵); groups attended to and n-gram rows equal at every position, two choices between equal scores included |
| The draft layer is right | transformers' classes, glued as in §3.6 | within 1.44 · 10⁻⁵, a chained draft included |
| Each formula of §3.1–§3.5 is what the code computes | small cases, worked out by hand | equal but for rounding |
| The two forms are one model | the same fixture written as BF16 and as FP8 | equal, bit for bit; every tensor is used |
| An artifact is the model of its checkpoint | every parameter and every n-gram row, read from both | equal, bit for bit, once the checkpoint's is rounded to the format it is stored in |
| The program is the model (G-QW2) | the reference model, on the same `fp8` artifact and in FP32 rows: 150 tokens with four ends of text, decoded one by one | streams, logits, n-gram rows and attended groups equal at every position, bit for bit; within 1.51 · 10⁻⁵ of transformers |
| … as wide as the released model, too | the same, on two blocks of random weights: a prompt pass, then token by token | equal, bit for bit |
| … whatever the way to a position | prompt passes of any length, and windows of which any number of rows is accepted, against decoding | the same logits and the same slot, bit for bit |
| A slot can go back | checkpoints at every position, up to six tokens ahead, into the middle of a group | equal, bit for bit |
| A chat works end to end | a request in the model's format, answered from an artifact by the reference and turned into text | it ends with the turn, and the next turn, resumed from a checkpoint of the slot, is a cold run's bit for bit |

**What this does not show:** the released weights have not been run here. The fixtures are small (d 192, 5 blocks,
8 experts), or as wide as the model with random weights, so nothing above speaks for the numerical range of the
trained model.

### 3.8 The program (`program.rs`)

`Qwen4Arch` is the text model as launches of §5.2's operations, with K14 to sample, 561 per token (§4.6). An engine
runs it like any other architecture: a prompt in passes of any length, decoding, windows of tokens the host drafted,
several slots, and the next turn from a checkpoint of the last `[TEST]`. It has three limits, and says so before it
launches anything `[TEST]`:

- **The recipe `fp8` alone.** An `int4-fp8` artifact is refused by name; G-QW4 decides whether that changes.
- **No draft layer.** Its tensors have to be in the artifact, but no drafter of the model's own can be asked for.
- **The reference backend alone** (§5.4).

Rows between launches, and in a slot, are FP32 or BF16 (`Elem`). In FP32 the reference kernels add up as the
reference model does, so the two can be compared bit by bit, and are equal. In BF16 they are what a device would
hold: KV rows of half the bytes, and other sums. On the fixture that moves the logits by 4.8% of their spread (rms;
the test's limit is 10%).

## 4. Qwen4 as an artifact: memory, bandwidth and format

### 4.1 Today

`sparkplug convert` makes an artifact of the FP8 release: every tensor is checked (`convert::qwen4::check`), and it
is planned, written and verified like any other model's. **By default it holds the release as it is** (recipe
`fp8`): the FP8 codes, the BF16 matrices, and the factors of the norms in FP32, in which the model computes them.
The recipe `int4-fp8` makes INT4 of the matrices, and has to be asked for by name. The BF16 release passes the same
checks and is then refused by name, because its experts would have to be quantized here (§8).
`sparkplug_models::qwen4::Artifact` gives the reference its parameters out of a file of either recipe, and the n-gram
rows out of the mapping. The program (§3.8) runs over an `fp8` one.

The repository ships its tokenizer twice, as `tiktoken.model` and, for transformers, as
`tokenizer-compat/tokenizer.json`. The two have the same 248,044 regular tokens. The converter reads the second,
which has the control tokens too, and it gives the ids of `tokenizers` and of `tiktoken` on every text compared
`[TEST]`.

### 4.2 Canonical parameters

`META_PARAMS` holds what the converter's `Config::to_canonical` writes. `--verify` (`Config::from_canonical`) and the
runtime (`sparkplug_models::qwen4::Config`) read it, and both refuse a key they do not know. How the weights are
stored is not in it: both releases give the same object `[TEST]`.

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
| `RecipeId` | 5, 4 | `fp8`, `int4-fp8` |
| `TensorFormat` | 4 | `RAW_E4M3`: a code per byte, `aux` holds the f32 bits of the tensor's one scale |
| `TensorFormat` | 23 | `FP8B128`: the expert record of §4.4 |
| `SectionKind` | 21 | `NGRAM`: not `HOT`, never copied by a residency tier |
| `TensorRole` | 0x00A0–0x00AE | fifteen that no other model has: the mixes of the residual, the norms and the index of the attention, the n-gram layer, the draft layer's projections and norms |

**[WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §4.6 is the list of tensors**, with shape, format and source of each. Every
role that NemoChonk-Nano or Muse-Glimmer has keeps its meaning, with this model's shapes: the recurrent mixer has
the `GDP_*` roles, the attention `ATTN_QKV` with its gate last, as in Muse. The draft layer's block is layer 40, as
NemoChonk-Nano's drafter is. The released model has 660 tensors in `fp8`; in `int4-fp8` it has two more, the Q2
screen of its head `[TEST]`.

### 4.4 The expert record, `FP8B128`

The released bytes, concatenated: 2,097,152 codes of gate and up projection, 512 B of scales, 1,048,576 codes of the
down projection, 256 B of scales; 3,146,496 B, padded to a stride of 3,149,824 (769 pages). A weight is
`e4m3(code) · scale[row / 128, column / 128]` ([WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §6.9). A 128-byte load of one row
has exactly one scale, so the stock order already obeys the whole-lines rule of [CUDA_KERNELS.md](../CUDA_KERNELS.md)
§1.2.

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

Kept resident, the table takes 20.5 GB of the machine's 128. Cold, a token costs up to 16 page reads from the
SSD, and a prompt of 8,192 tokens 131,072 of them; nobody has measured either here (G-QW5).

### 4.6 What a token reads

Of the target's weights, K = 0, by the converter's own plan and tile rule `[TEST]`. `fp8` is the release, but for
1.4 MB that its norms' factors take more in FP32:

| Part | `fp8` (MB) | `int4-fp8` (MB) | and INT4 experts (MB) |
|---|---:|---:|---:|
| Head | 1,017.1 | 294.0 | 294.0 |
| Gated residuals | 687.4 | 206.5 | 206.5 |
| Gated DeltaNet | 2,023.1 | 591.8 | 591.8 |
| Sparse attention | 571.5 | 165.2 | 165.2 |
| Routers, shared experts | 293.8 | 114.9 | 114.9 |
| N-gram layer | 42.1 | 12.2 | 12.2 |
| 320 routed experts | 1,006.9 | 1,006.9 | 582.0 |
| **Weights** | **5,641.9** | **2,391.4** | **1,966.5** |
| Recurrent states, read and written | 125.8 | 125.8 | 125.8 |
| KV rows of 2,048 tokens | 41.9 | 41.9 | 41.9 |
| Index keys, at 32,768 tokens of context | 21.0 | 21.0 | 21.0 |
| **Streamed** `[ESTIMATE]` | **5,830.6** | **2,580.2** | **2,155.3** |
| tok/s at 225 GB/s and 561 launches of 2.5 µs `[ESTIMATE]` | **37** | 78 | 91 |
| tok/s at 233 GB/s `[ROOFLINE]` | 40 | 90 | 108 |

The launches are the program's (§3.8): 13 per recurrent block, 16 per sparse one, and 11 outside, K14 included.
M1 measured 6–11 µs of fixed cost per launch where the model says 2.5 ([CUDA_KERNELS.md](../CUDA_KERNELS.md) §1.3),
so these are the step model's figures, not a forecast.

- **Stock FP8 is the slow way to run this model, and the default.** The release leaves everything but experts and
  table in BF16, and that is 4.6 of the 5.6 GB. INT4 would halve the time of a token, at a cost to the model that
  nobody has measured (G-QW4).
- **A row more costs a lot.** Its experts are up to 1,007 MB, whatever the recipe: 42% of the weights of a K = 0
  step in `int4-fp8`, where NemoChonk-Nano's are 205–379 MB of 3,070
  ([ADR-012](ADR-012-200tps-c1-roofline-and-rd-plan.md)). With the draft pass and a 44,800-row draft head like
  NemoChonk-Nano's, a step with one draft reads 1.25 GB more than one without: **a draft pays when it is accepted
  about every other time** `[ESTIMATE: 1,249 ÷ 2,580 MB, no expert shared between rows]`. In `fp8` the step it is
  added to is so much longer that one in four is enough `[ESTIMATE: 1,456 ÷ 5,831 MB]`. Longer windows need better
  than that, so K stays small, as the `moe` profile assumes.
- **The index scan grows with the context**, 640 B per token of it: 671 MB per decoded token at 1,048,576.

In memory, `fp8` holds 59.3 GB: experts 33.1, the draft layer's included, table 20.5, everything else 5.8 `[TEST]`.
In `int4-fp8` everything else is 2.6, and the whole 56.1 `[TEST]`. The BF16 release holds 112.8 `[TEST]`, which would
leave 15 GB of a 128 GB machine for everything else.

### 4.7 What a slot holds

| | Qwen4-35B-A3B | NemoChonk-Nano |
|---|---:|---:|
| Per token, for good; with the drafter's | 21,120 B `[TEST]`; 23,232 B | 5,280 B; 5,940 B |
| Per position it may go back to | 64,544,264 B `[TEST]`; in the program 64,544,320 B, whole lines of 64 `[TEST]` | 28,409,856 B |
| … on the 64-token grid | 64,536,584 B | 28,409,856 B |

- KV rows are BF16, the type the released model computes in `[HF]`: 692 MB at 32,768 tokens, 5.5 GB at 262,144.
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
index picks and what else only this block has. The other operations are arguments for families that exist.

| Operation | What there is today | Qwen4 needs |
|---|---|---|
| K01 `embed_streams` | K01 writes three streams | a stream count |
| K03 `linear_mix_in`, `linear_mix_out` | — | the two products of a residual mix, with the epilogues `silu(y/4)` ‖ `2σ(y/4)` and `¼ Σ_b σ(y) ⊙ n_b` |
| K03 `linear_swiglu` | the dense profile's epilogue, over two matrices | both halves from one matrix, for the shared expert |
| K03 `linear`, K13 `head` | K03, K13 | nothing on BF16 rows; FP32 ones are for the comparison of §3.8 |
| K15 `qkv_append` | K15 rotates whole heads | Muse's QK-norm, with a weight; the rotation as it is (§5.3) |
| **K17** `gated_delta` | K09, K10: a key head per value head; gate, then norm (ε 10⁻⁵, a weight per element) | a key head for two value heads; norm (ε 10⁻⁶, one weight of 128), then `σ(z)` |
| **K18** `group_index` | K11: a key per token; LayerNorm with bias; learned head weights; no positions; ties to the newer | §3.3: a key per four tokens, RMSNorm, rotation, no head weights, a budget of groups, ties to the older; the unfinished group's raw keys in the slot |
| **K18** `attend_groups` | K12: one KV head, FP8 rows | two KV heads, BF16 rows, positions in runs of four and the tail after them, `⊙ σ(gate)` on what comes out |
| **K18** `stream_mix` | K02 mixes three streams with scalars | the write `h_b += g_b · u` and the norm of four streams in one launch |
| **K18** `route` | K05 sorts by `σ(z) + bias`; weights `σ(z)`, renormalised and scaled | weights are the softmax over the chosen; the last row of the table is the shared expert's gate, not a candidate |
| **K18** `experts` | K06–K08: clamped-ReLU² experts behind a latent | `FP8B128` SwiGLU experts at the model's width, added to the shared expert's output |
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

- The ids of §4.3 are there, and what the bytes of the two new formats mean.
- **`backend_v3` is the seam:** a struct of arguments for each launch, a name for each of the 20 operations (`V3Op`),
  and two methods of the `Backend` trait. `supports_v3(op)` is answered per operation, so a device can gain them one at
  a time, and a backend that does not answer has none. `launch_v3(call)` runs one.
- **A program says which of them it launches** (`ModelArch::needs_v3`). `Engine::open` asks the backend for each, and
  refuses one that lacks any, by the names of what is missing `[TEST]`.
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
| G-QW1 | CPU | both released inventories, the hash constants, and transformers' logits, groups and rows on the fixture | **passed** |
| G-QW2 | CPU | a `.splug` of the fixture, run by a program on the reference backend, gives what `models::qwen4` gives on the same weights | **passed** with the release's own weights (`fp8`), bit for bit, and at the released widths too (§3.7) `[TEST]` |
| G-QW3 | GPU | each operation of §5.2 against its reference kernel, on the fixture and at the released widths | open |
| G-QW4 | GPU | the harnesses of G-Q1 and G-Q2 ([SPEC.md](../SPEC.md) §10), `int4-fp8` paired with the stock form instead of the baseline: McNemar p ≥ 0.05 on both. The KL per token is reported with the residual mixes alone in INT4; they stay BF16 if they are what fails. It decides whether the program takes `int4-fp8`, which it refuses today | open |
| G-QW5 | CPU | 16 random rows of the mapped table, resident and cold: p99 below the time of block 0 (0.3 ms `[ESTIMATE]`) | open: needs the table |
| G-QW6 | GPU, CPU | the draft layer's acceptance on real prompts is above the break-even of §4.6: the target's streams captured on the device, the draft layer run by `models::qwen4` | open |
| G-QW7 | CPU | the released FP8 checkpoint converts and `--verify` holds it to its source; 59,299,816,192 B of tensors | open: needs the weights. The plan is held to the released headers `[TEST]` |

## 7. Order of work

1. ~~A `tokenizer.json` reader (CPU).~~ **Done.** Llama-3's file is of the family it reads; what a plain dense
   model lacks is a chat format other than Mistral's ([WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §4.4).
2. **K03's epilogues** (GPU), behind the seam of §5.4: SwiGLU for every dense model and for Qwen4's shared expert, the
   gate for Muse, the two of a mix for Qwen4.
3. **K15, K16 and K13 for Muse, and K01, K03, K04 and K13 for the codes of its INT4 release** (GPU, G-MG3; the order is
   in [MUSE_W7.md](../MUSE_W7.md) §8), then G-MG4. Muse is a dense program that already runs, so this is
   the shortest way to a second stock model.
4. ~~Core ids, converter and program for Qwen4 (CPU, G-QW2).~~ **Done.**
5. **Qwen4's kernels**, by the bytes they read per token in `fp8`: DeltaNet (2,023 MB), head (1,017), experts
   (1,007), residual (687), sparse attention (572), routers and shared experts (294), n-gram layer (42).
6. **The draft layer**, if G-QW6 passes. Measuring that takes the target's streams and no kernel of its own.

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
| **The FP8 release as the source** | **chosen** |
| The BF16 release as the source | 112.8 GB to read, and its experts would have to be quantized here: another model than either release. It stays readable, to compare with |
| **The release's own types by default (`fp8`)** | **chosen**: it is the model that was released, and the only form whose answers can be held to transformers' |
| INT4 for the BF16 matrices by default (`int4-fp8`) | twice as fast `[ESTIMATE]` (§4.6), but quantized here, without calibration. It is there by name; G-QW4 decides |
| INT4 experts, too | 425 MB less per token `[TEST]`, but requantized without calibration. A recipe for later, behind G-QW4 |
| **The n-gram table in the file** | **chosen** |
| … in device memory | 20.5 GB of it for 2 KiB per token |
| … in fewer bits | saves capacity only: a row is read alone, whatever its size |
| Ties as `torch.topk` breaks them | not specified, so not the same on two devices |
| **Operations with names, asked for one by one** | **chosen** (§5.4) |
| One more question like `has_dense_kernels` | a device would have to bring all 20 operations before either model runs on it. Muse needs four |
| Kernels of FP32 rows on a device | nothing but the comparison with the reference needs them |

## 9. Consequences

- **`sparkplug convert` writes artifacts of Muse-Glimmer and of Qwen4's FP8 release**, text only, with the
  checkpoint's own `tokenizer.json`. An image token has no meaning in them.
- **A chat with either model needs two things from its server:** the other ids of `eos_token_ids` as stop tokens
  of the request (the engine stops by itself on the first one only; a Muse turn ends on 200008, which is the
  second), and the model's chat format. `sparkplug_format::chat` renders both formats, held to the models' own
  renderers `[TEST]` ([API_AND_CLI.md](../API_AND_CLI.md) §6.4). `sparkplug serve` gives its models both, and reads
  their answers with parsers of its own; `sparkplug run` does not yet.
- **On any backend but the reference one, both models are refused**, by the names of the missing kernels.
- **An engine runs Qwen4 from an `fp8` artifact on the reference backend** `[TEST]`. That is for fixtures and for
  comparing kernels: two blocks at the released widths take about 0.4 s a token in cargo's test profile, and 7 s in
  its dev profile, which leaves the workspace's own crates unoptimised. `sparkplug run`, `serve` and `bench` choose
  that backend for it, and refuse a device (exit code 4) `[TEST]`.
- The reference model runs one token at a time over weights in FP32, 144 GB of them for the released model: it is
  for fixtures, too.
- The converter refuses a checkpoint with a tensor it does not read, for every dense model, not only for these.
- The dense rotation is now read from every spelling the released files use, YaRN included
  ([WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §4.4, §5.1). **An artifact converted before that from a transformers-5
  `config.json` or from a Mistral `params.json` with `yarn` may hold the wrong frequencies**; `--verify` with
  its checkpoint tells.
- `[UNVERIFIED]`: every speed in this ADR; the quality of INT4 in the residual mixes; the latency of the n-gram
  gather; the acceptance of the draft layer; how often scores tie on the released weights.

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
and what runs it can be held to transformers' logits. INT4 would give 78 tokens per second instead of 37, by the
same step model `[ESTIMATE]`, and nobody knows what it costs in quality. The BF16 parts, not the experts, are what
makes the stock form slow.

**6. The model has a draft layer. Why is it last?** Because a verified row costs up to 1,007 MB in experts alone.
Below an acceptance of about one half in `int4-fp8`, and of one quarter in `fp8`, it makes the model slower, and
nobody has measured the acceptance. NemoChonk-Nano's K = 2 step is only 28% longer than its K = 0 step; that
intuition does not carry over.

**7. A 20 GB table for 2 KiB a token: why not drop it?** It is part of the trained model. Without its
convolution alone, or its keys alone, the fixture's logits move by 5.3 and by 2.4 `[TEST]`. It costs capacity, and
there is room for it.

**8. Is Muse-Glimmer worth running at 17 steps per second?** One token at a time, hardly. With windows of
accepted lookup or drafter tokens a step returns several for the same bytes, and that is what the dense profile
is for. Meta's drafter shares the target's embeddings, and the artifact has them as they are released.

**9. The program runs on the reference backend. What does the device still lack?** The operations of §5.2. The
program, the artifact and the slot's layout are there, and are the same for a device, with BF16 rows. Each operation has
a reference kernel to be held to, launch by launch, on the artifact's own weights, and there are artifacts as wide as
the released model, so that the kernels a test reaches are the ones the model will run on
([WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §10).

**10. On the fixture, an `int4-fp8` artifact's logits have a cosine of only 0.88 to transformers'. Is the recipe
broken?** That number says nothing about the released model. The fixture's weights are random, so what INT4 rounds
off is as large as it gets, and a route or a group of tokens is chosen by a hair. For that reason no test asks more
of these logits than to be alike (a cosine above 0.8), and the parameters are compared instead, one by one and bit
for bit. What INT4 costs the trained model is G-QW4's question, and it is open.

**11. Model, kernels and program were written by the same hand. What does "bit for bit" prove?** That cutting the
model into launches, state in a slot and passes of any length changed nothing. That the formulas are right is what
transformers says, of the reference and of the program alike (§3.7).
