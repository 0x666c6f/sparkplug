# sparkplug — Grammar-constrained decoding

`crates/sparkplug-grammar` says which tokens may follow, so that what a model writes is the JSON text of
a value that conforms to a schema. It serves OpenAI's `response_format` (`json_object`, `json_schema`)
and the arguments of tool calls. It compiles a Draft 7 schema into an automaton over bytes, turns the
state of the automaton into a mask over the vocabulary, and does that for every row of a window of
drafts.

**State.** Built in Wave 5 on branch `feat/w5-grammar-constrained`, on the CPU only. The crate has no
dependencies, and nothing uses it yet: the server still refuses `response_format`, and tool arguments are
as the model writes them. Section 7 says where Wave 6 puts it in. Outside the crate and this file, the
branch adds one line to the root `Cargo.toml` and one entry to `Cargo.lock`.

**Tags.** `[MEASURED-CPU]` was measured with this branch on Spark A, on one Cortex-X925 core, with other
work on the machine; the load is given with the tables. `[ESTIMATE]` is a projection.

## 1. In short

| | |
|---|---|
| Correct | 21.6 million random texts got the verdict of an independent validator, 8.4 million of them "conforms" (§6) |
| One mask, NemoChonk-Nano's 262,144 tokens | p50 1.8 µs, p99 29 µs, no allocation `[MEASURED-CPU]` |
| One mask, a synthetic BPE vocabulary of 131,072 tokens | p50 1.4 µs, p99 18 µs, no allocation `[MEASURED-CPU]` |
| The masks of a whole window, 8 rows | p50 17 µs, p99 164 µs; with cold caches and a busy memory p50 0.1 ms, p99 0.5 ms (§5) `[MEASURED-CPU]`. That worst case is 0.6 % and 2.5 % of a K = 2 step `[ESTIMATE: against 19.52 ms, M2_NOTES §9]` |
| Speculation | changes no token, for chains and for trees (§3.4) |
| Text that is certain | 44–63 % of the bytes of the sample tool calls and report; it can be drafted without a model (§3.5) |
| Set-up | the vocabulary once per model: 96 ms and 27 MB; a grammar per request: 2 µs to 0.8 ms `[MEASURED-CPU]` |

The mask is not what a constrained step will wait for. That is the host sampler, which at temperature 0.7
needs about 2 ms for a row inside a string; §7.3 has a way to make it five times faster.

## 2. The interface

```
schema text ──► Grammar ─────────┐
                                 ├──► SpecGrammarSession ──► a mask per row ──► sampler
token bytes ──► VocabMaskIndex ──┘            ▲                                    │
                                              └──────── commit(emitted tokens) ◄───┘
```

| Type | What it is | One per |
|---|---|---|
| `Grammar` | The compiled schema: `json_schema(text, options)`, `tool_arguments(parameters, options)`, `json_object(options)`. `ignored()` lists keywords that have no effect | schema; shared |
| `GrammarOptions` | Which texts of a value are let through (§4.4). `canonical()` is meant for the server | |
| `VocabMaskIndex` | The vocabulary, prepared: `new(&[Vec<u8>])`, `mask(state, mask)`, `fast_forward(state, drafts)` | model; shared |
| `GrammarState` | How far a text has come, in bytes: `advance`, `can_end`, `end`, `forced`, `checkpoint`, `rollback`, `commit`, `fork` | text |
| `SpecGrammarSession` | The same in tokens, with the vocabulary and the terminators: `mask_chain`, `mask_tree`, `check_chain`, `check_tree`, `commit`, `fast_forward`, `fork` | sequence |

- A mask is a `&mut [u64]` of `index.words()` words. Bit `t % 64` of word `t / 64` is token `t`. `mask`
  also returns how many tokens may follow and whether the text may end.
- A token without bytes is a control token. It is never in a mask, unless the session was given it as a
  terminator: then it is there exactly when the text is complete.
- `Grammar` and `VocabMaskIndex` never change once made, and are shared between threads by `Arc`.

The front page of the crate (`src/lib.rs`) has an example of the whole way, from a schema to the end of a
text. It runs with the tests.

## 3. How it works

### 3.1 From a schema to tables

A schema is a list of assertions that all hold, and some of them are choices. The automaton follows all
alternatives at once, so it needs them the other way round: as a list of alternatives that each stand on
their own. The compiler multiplies out (`src/compile.rs`):

- What a value must be is a **set of places** in the schema, all of which it conforms to. `allOf` and
  `$ref` add places to the set, and an `anyOf` makes one alternative per branch.
- A member or an item of an alternative has again such a set, with a place from every assertion that
  speaks of it. The same set is the same **node** of the grammar, which is how recursion ends.
- For every node the compiler knows how deeply its smallest value is nested. Alternatives that no value
  conforms to are dropped, and at run time so are those that no longer fit into the allowed nesting.
  Therefore whatever may follow leads to a complete text: there are no dead ends.
- `oneOf` asks for *exactly* one branch. Branches that exclude each other become plain alternatives: by
  the kind of value, by a required member with different constants (a tag), or by comparing them in
  pairs. A `oneOf` that cannot be decided so is counted at the end of the value. That is still correct,
  but it is the one ordinary case in which a text can get stuck (`is_free_of_dead_ends()` is then false).

### 3.2 The automaton

It takes one byte at a time, so a token may begin and end anywhere: inside an escape, inside a character
of four bytes, or across `"}, {"` (`src/automaton.rs`).

- **Containers.** The structure of JSON does not depend on the schema. All alternatives share one stack
  of open containers, and each level has a list of **threads**: what the container may still be, which
  names it may still use, and which node the value now being written must conform to.
- **Strings.** An automaton of 22 states covers escapes, surrogate pairs and UTF-8. Next to it runs a
  place in a trie of all names and constants that the schema spells out.
- **Numbers.** The digits so far are a place in a sorted table of the digits of all bounds. A number of
  any length has a state of fixed size and is compared exactly, as a decimal.

The levels live in one array that is only appended to, and a level that changes is written anew. So a
state is a small cursor and the length of the array. A checkpoint copies them, a rollback cuts the array,
and `commit` packs it when it has grown.

### 3.3 Masks

The vocabulary is a trie, so tokens with a common beginning are walked once (`src/vocab.rs`).

- **Between strings** JSON allows few bytes. The walk starts only from those, and a refused byte cuts off
  everything below it.
- **Inside a string** nearly every token may follow, but there the answer hardly depends on the grammar.
  A token without a closing quote stays inside, which is one of 22 masks made in advance, one per state
  of the string automaton (`maxLength` picks among more of them, by number of characters). Tokens with a
  closing quote are few: 1,222 of NemoChonk-Nano's 262,144. What follows their quote makes a second,
  small trie, which is walked from the state after the string.
- **Strings the grammar knows**, such as the constants of an `enum` or a name the object already has, are
  looked at one by one.

### 3.4 Windows of drafts

Row 0 of a window is the last emitted token, and every other row is a draft whose parent is an earlier
row. `mask_chain(drafts, masks)` and `mask_tree(tokens, parents, masks)` write one mask per row, for the
state after the path that leads there. The rows share one array and never go back.

**Why speculation changes no token.** The token of a row is a function of its logits, its mask, the seed
and the position. The mask is a function of the grammar and the text before it, that is, the committed
tokens and the path to the row. A decoder without speculation that has written the same tokens has the
same mask. So each row samples what that decoder would sample, and verification keeps a draft only if it
is that token.

**A draft that breaks the grammar costs nothing in correctness.** Its bit is not set in the mask of its
parent, so it is not the token sampled there, and verification stops before it. The mask of its own row,
and of all rows below it, is empty. `check_chain` and `check_tree` say which drafts these are in 0.2 µs,
before the model runs them.

The parents have the form the drafters use: `u8` or `u32`, a parent before its child. Whatever stands for
row 0, such as `SPK_TREE_ROOT`, is not read. A window has at most 64 rows (`MAX_ROWS`).

### 3.5 Text that is certain

`{"name": "` is not a choice. `GrammarState::forced` writes the bytes up to the next real choice, and
`fast_forward` cuts them into the longest tokens that fit, after the drafts that are there already.

They are **drafts, to be verified like any other.** The text is certain, but how the model would cut it
into tokens is not, and other tokens would be another context for all that follows. Only a mask with a
single bit gives a token that needs no model.

As the only drafter, with the text cut by NemoChonk-Nano's own tokenizer
`[ESTIMATE: simulation; assumes the model writes these texts and cuts them as its tokenizer does]`:

| Text | Tokens | Tokens per step, K = 2 | K = 7 | Drafts kept, K = 7 |
|---|---:|---:|---:|---:|
| tool call: weather | 17 | 1.89 | 2.43 | 10 of 10 |
| tool call: search | 73 | 1.66 | 1.78 | 32 of 43 |
| report with long strings | 147 | 1.50 | 1.81 | 66 of 75 |

Nearly every draft that failed was the last one of its run: after a forced `"` the model writes `",` in
one token. A drafter that pays for its rows may leave that last draft out.

## 4. What a schema may say

### 4.1 Supported

| Keyword | Notes |
|---|---|
| `type` | One, or a list. An `integer` is a number without a fraction |
| `enum`, `const` | Any values, arrays and objects included. Equal by value: `1.0` is `1`, and the order of members does not matter |
| `properties`, `required`, `additionalProperties` | `additionalProperties` as a boolean or a schema |
| `items`, `additionalItems` | One schema for all items, or a list of schemas for the first ones |
| `minItems`, `maxItems`, `minLength`, `maxLength` | Lengths count characters (code points), not bytes |
| `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` | Compared as exact decimals |
| `anyOf`, `oneOf`, `allOf` | Inside each other, next to other keywords, and with references |
| `$ref`, `$defs`, `definitions` | Any place in the same document: `#`, `#/$defs/a`, `#/properties/b/items`. Recursion is fine |
| `true`, `false` | As a schema, wherever one may stand |

`title`, `description`, `default`, `examples`, `$schema`, `$comment` and the like are accepted and say
nothing.

### 4.2 Refused

A keyword that restricts the values and cannot be enforced is **never dropped silently**, because the
output would not be what the schema promises. The error names the keyword and its place:

```
`pattern` is not supported in a constrained output (at #/properties/zip)
```

- Of Draft 7: `pattern`, `patternProperties`, `multipleOf`, `uniqueItems`, `contains`, `propertyNames`,
  `minProperties`, `maxProperties`, `dependencies`, `not`, `if`. Forms that restrict nothing pass, such
  as `uniqueItems: false`.
- Of later drafts: `prefixItems`, `unevaluatedProperties`, `dependentRequired` and their like.
- References out of the document, an `$id` below the root that is more than a fragment (it would move
  references), and a schema that refers to itself for the same value.
- A schema that no value conforms to, and one beyond the limits of §4.5.

Parts that cannot matter are never read: a definition nothing refers to, or `properties` of what must be
a string.

### 4.3 Accepted without effect

`format`, keywords next to a `$ref`, and unknown keywords have no force in Draft 7. `Grammar::ignored()`
lists them with their places, so that the server can log them.

### 4.4 Which texts of a value

`GrammarOptions::complete()` lets through every JSON text of every conforming value, up to the nesting
limit. That is more freedom than a model can use, and it includes endless whitespace. `canonical()`
leaves one way to write what the schema decides, and **this is what the server should use**:

| | `complete()` | `canonical()` | Why |
|---|---|---|---|
| `whitespace` | any | one space after `,` and `:` | As Python's `json.dumps`, which is how the chat template shows a model its earlier calls |
| `order` of members | any | as in the schema | More text is certain |
| `numbers` | any form | no exponent, no `-0`, an integer without a point | One form per number |
| `escapes` in names and constants | any | only where needed | Free text may always use escapes |
| `undeclared` names | as in Draft 7 | none, if the schema has `properties` and no `additionalProperties` | A model should not add what the schema does not name |

Whatever the options, what passes conforms to the schema. The order of members is that of the schema's
**text**, so pass the text as the client sent it: `serde_json` would sort it. The server's
`pyjson::dumps` keeps the order.

Some texts that a JSON reader might take are refused under both: a name twice in an object, half of a
surrogate pair, and numbers beyond ±1.7976931348623157e308. Names that the schema does not declare are
told apart by a 64-bit hash and their length. Should two ever collide, the second name is refused; a
duplicate never passes.

### 4.5 Limits

A short schema can ask for more alternatives than there is memory, so the compiler and the state are
bounded.

| Limit | Value | Beyond it |
|---|---:|---|
| Alternatives of one node | 5,000 | refused: "too complex" |
| `allOf`, `anyOf`, `oneOf` inside each other | 200 levels; about 120 if each has three branches | refused |
| Nesting of the schema's own text | 256 | refused |
| Nesting of the output (`max_depth`) | 127 | the grammar does not open another container |
| Work on all nodes together | 2,000,000 places and members looked at | refused |
| Of it, to tell the branches of `oneOf` apart | 200,000 | the `oneOf` is counted at the end of the value (§3.1) |
| Memory of the alternatives at one level | 256 KB | that container cannot begin; known in advance by `is_free_of_dead_ends()` |

The slowest schemas tried `[MEASURED-CPU]`: a union of 4,000 types with members of their own compiles in
0.12 s, 100,000 references in a chain (4 MB of text) in 0.11 s, and an `enum` of 100,000 strings in
29 ms. A short schema that multiplies its alternatives is refused within 3 ms, and a union of 20,000
types (1.8 MB) within 45 ms.

## 5. Latency

`cargo run --release --offline -p sparkplug-grammar --example mask_latency [tokens | tekken.json]`

The benchmark writes documents token by token under seven grammars, cut as a tokenizer would and also at
random. It times the mask at every token: the median of 7 batches of 8 calls. "Cold" is a single call
after 64 MB of other data went through the caches, as after a step of the model. The synthetic vocabulary
is made from a fixed seed by the splitting rules of BPE tokenizers, and has more tokens with quotes than
the real ones. A tree is the window of 8 with up to eight more drafts for each place. All numbers
`[MEASURED-CPU]`, at c1b0e79, with a load of 6 to 25 on 20 cores.

**By vocabulary, in µs:**

| Vocabulary | Tokens | With a quote | Mask: p50 / p90 / p99 / max | Cold: p50 / p99 | Window of 8 rows: p50 / p99 | Tree of 53 rows: p50 / p99 |
|---|---:|---:|---|---|---|---|
| **synthetic BPE** | 131,072 | 2,330 | 1.42 / 8.04 / 18.5 / 70.4 | 8.0 / 60.6 | 16.1 / 113 | 93 / 526 |
| Mistral Small 3.2 | 131,072 | 496 | 0.88 / 4.32 / 8.6 / 20.5 | 5.4 / 45.4 | 10.9 / 59 | 61 / 246 |
| synthetic BPE | 262,144 | 4,221 | 1.98 / 8.82 / 20.0 / 71.0 | 8.9 / 56.9 | 24.7 / 113 | 135 / 572 |
| **NemoChonk-Nano** | 262,144 | 1,222 | 1.80 / 16.4 / 28.9 / 83.5 | 6.4 / 52.6 | 16.7 / 164 | 123 / 1,027 |

Each row covers 4,465 to 5,879 states. The benchmark counts allocations: **0 in 1,155,616 masks.** Making
the index takes 103 ms and 22 MB for the first vocabulary, 96 ms and 27 MB for the last, once per model.

**When the memory is busy.** With cold caches a mask waits for the memory, which the CPU shares with the
GPU and with everything else on the machine. The table above is for a quiet memory. When other work kept
it busy, cold masks took two to four times as long. In µs, at 30fcc41:

| Vocabulary | Memory | 64 MB written in | One mask, cold: p50 / p99 / max | Window of 8 rows, cold: p50 / p99 / max |
|---|---|---:|---|---|
| synthetic, 131,072 | quiet | 2.4 ms | 8.3 / 64 / 73 | 49 / 157 / 191 |
| synthetic, 131,072 | busy | 8.6 ms | 33.9 / 252 / 270 | 110 / 497 / 629 |
| NemoChonk-Nano | quiet | 2.5 ms | 9.0 / 70 / 96 | 66 / 219 / 291 |
| NemoChonk-Nano | busy for part of the run | 2.5 ms, p90 7.6 ms | 16.9 / 173 / 313 | 101 / 494 / 589 |

The benchmark writes 64 MB before each cold mask, and the time that takes shows which of the two states
it met. Ten more runs had numbers like the busy ones: 20 to 43 µs at p50 for one cold mask, 146 to 281 µs
at p99, and 0.39 ms at most. The longest window of all took 0.72 ms. Warm caches hide all this: there p50
stays between 1.4 and 1.5 µs.

**Wave 6 should reckon with the busy rows,** because the engine's own work on the GPU uses the same
memory. But no step has to wait for its masks: they can be made while the GPU works on it (§7.2, item 3).

**By place, synthetic 131,072 tokens, p50 (p99) in µs:**

| Grammar | Between | In a name | In a number | In a string |
|---|---:|---:|---:|---:|
| `json_object` | 1.71 (11.5) | 1.27 (3.9) | 9.13 (9.9) | 1.12 (1.1) |
| `json_object`, `complete()` | 7.15 (18.6) | 2.30 (5.0) | 15.27 (15.9) | 1.42 (1.4) |
| tool: weather | 1.63 (2.3) | 0.74 (0.8) | – | 1.01 (1.2) |
| tool: search | 1.69 (18.4) | 0.65 (1.7) | 9.35 (20.5) | 1.08 (1.9) |
| schema: report | 1.63 (8.6) | 0.66 (1.0) | 8.91 (18.5) | 1.01 (1.1) |
| `enum` of 1,000 strings | 1.58 (2.6) | 0.77 (0.8) | – | 0.82 (14.7) |
| `oneOf` of 150 types that contain each other | 5.23 (17.9) | 2.15 (10.8) | – | 5.18 (70.4) |

"Between" is outside of names, strings and numbers: after a brace, a comma, a colon or a complete value.
Numbers are the slow place, because this vocabulary has all numbers up to three digits, as
NemoChonk-Nano's has. The last grammar is the hard case on purpose: its types are told apart by their
last member, so all 150 stay alive until then.

**Everything else, synthetic 131,072 tokens:**

| Operation | p50 | p99 |
|---|---:|---:|
| `check_chain`, 7 drafts | 0.17 µs | 3.59 µs |
| `checkpoint`, one token, `rollback` | 16 ns | 948 ns |
| `fork_into` | 10 ns | 120 ns |

| Grammar | Compile | One token, `advance` and `commit` | Bytes that are certain |
|---|---:|---:|---:|
| `json_object` | 2 µs | 13 ns | 15 % |
| tool: weather | 4 µs | 18 ns | 63 % |
| tool: search | 24 µs | 19 ns | 59 % |
| schema: report | 33 µs | 17 ns | 44 % |
| `enum` of 1,000 strings | 224 µs | 24 ns | 86 % |
| `oneOf` of 150 types | 786 µs | 408 ns | 81 % |

**With thousands of types** a mask takes longer: at most 0.95 ms for a union of 150 types with members of
their own, and 4.2 ms for one of 4,000 (32,000 tokens).

## 6. How it was tested

94 tests run in about 7 seconds. The judge in the random tests is a JSON reader and a validator in
`tests/common` that share no code with the crate. The schemas are random too: nested, recursive, with
every assertion of §4.1. Texts are written with random whitespace, escapes, number forms and member
orders, and cut into tokens at random places. `GRAMMAR_FUZZ=n` runs n times as many, and `GRAMMAR_SEED`
picks others.

The last long run was on the final code, with seeds 71 to 73. Everything passed:

| Property | Checked |
|---|---:|
| A text is accepted if and only if its value conforms | 8,389,351 texts accepted, 13,210,108 refused |
| Whatever the grammar allows ends in a conforming value | 538,734 texts written by the grammar; 1,110 more got stuck, all where `is_free_of_dead_ends()` had said that it may happen |
| A mask has exactly the tokens that the automaton takes | 2,209,897 states |
| The mask of a row is that of a decoder that went there | 897,819 rows of random trees |
| Speculation changes no token | 451,495 steps with chains and trees; 731,629 drafts kept, 415,103 against the grammar |
| A state is what its text makes it, whatever happened before | 103,304 rollbacks, 215,962 commits, 199,729 forks |
| Forced text is the only text there is | 1,414,973 bytes |

The other tests are written by hand: every keyword with good and bad values, all texts of a few JSON
tokens, every byte and every pair of bytes in a string, every Unicode character, all escapes, the exact
ends of number ranges, refusals with their messages, hostile schemas on a stack of 1 MB, threads, and
payloads as OpenAI's guide, Pydantic and Zod write them.

To see whether the tests notice mistakes, 39 were put into the code on purpose, one at a time. The tests
catch all of them, one only since a test was added for it.

## 7. Wave 6: where it goes in

Line numbers are those of this branch (`b809f2a` for the files of the engine and the server).

### 7.1 Who knows what

A request switches between reasoning, content and tool arguments, and only some of these are JSON. The
engine should not learn that. **Recommendation:** `sparkplug-core` gets a small trait, and the server
implements it for its chat format, with a `SpecGrammarSession` for the parts that are JSON.

```rust
/// What a request may say next. (sparkplug-core)
pub trait Constraint: Send + std::fmt::Debug {
    /// A mask per row of a window: row 0 for the token after the last one emitted, row r + 1 for
    /// the token after `drafts[..=r]`.
    fn masks(&mut self, drafts: &[TokenId], masks: &mut [u64]);
    /// Cuts `drafts[..len]` where they break the rules, writes drafts for what is certain after
    /// them, and returns how many there are then.
    fn draft(&mut self, drafts: &mut [TokenId], len: usize) -> usize;
    /// Takes the tokens that a step emitted.
    fn commit(&mut self, emitted: &[TokenId]);
}
```

The modes, in the terms of [API_AND_CLI.md](API_AND_CLI.md) §6.5:

| Mode | Mask | Ends with |
|---|---|---|
| `Reasoning`, and `Content` without `response_format` | every token | the control tokens of §6.5, as today |
| `Content` with `response_format` | the session. Before its first token, `[THINK]` may come too if the request reasons and has not yet, and `[TOOL_CALLS]` if it has tools | `</s>` |
| `ToolName` | every token | `[ARGS]`: from there on the grammar of the tool with that name |
| `ToolArgs` | the session of that tool | `</s>`, and `[TOOL_CALLS]` unless `parallel_tool_calls` is false |

Where a request starts is known already: `Start` (`prompt.rs` l.68), with which the output parser begins.
It is `ToolArgs` if `tool_choice` names a function. If the prompt ends in the middle of an answer (a
prefix message), the session first takes the tokens of that text with `commit`. If it refuses them, the
request is a 400.

`mask_chain` serves a window within one mode. If a draft switches the mode, go through the window row by
row on a clone of the mode, with `commit` and `mask`. Both are exact, by the argument of §3.4.

The core then needs one function of the crate, `mask_tokens`. As the crate has no dependencies of its
own, depending on it costs nothing.

### 7.2 `sparkplug-core`: the engine

1. **`engine/request.rs` l.16.** `GenerateRequest` gets `constraint: Option<Box<dyn Constraint>>`. It
   derives `Clone`, so the trait also needs a way to clone the box.
2. **`engine/step.rs` l.527, `admit`.** `in_graph` also asks for `constraint.is_none()`. A constrained
   request then takes the host sampler and the full head. The Q2 screen cannot serve it: its candidates
   are the tokens near the best one, and the best allowed one may not be among them.
3. **`engine/step.rs` l.863, `host_sampled`.** For each entry `b`, `masks` is asked with its drafts,
   `pre[b].window_ids[1..=pre[b].k_drafts]`. Rows after those are padding. **The place is between
   `run_step` and `sync()`** (l.866 and 867): masks depend on the drafts and not on the logits, so they
   can be made while the GPU works on the step, and then they cost no time. They are applied after
   `read_logits`, which refuses logits that are not finite.
4. **`engine/step.rs` l.791, `commit_step`.** `constraint.commit(&ids)`, where `ids` joins `a.emitted`.
   The terminators of the session are the stop tokens that the engine has, so the end of the turn must be
   one of them: `ignore_eos` and a constraint exclude each other.
5. **Row 0 without any token** is a dead end (§3.1). The request must end with an error, not with `stop`.

### 7.3 `sparkplug-core`: `sampler.rs`

`Sampler::sample` (l.136) gets the masks as one more argument. In `HostSampler::sample` (l.383) the mask
acts after logit bias and penalties, in place of the call of `sample_logits`:

```rust
/// `sample_logits` over the tokens of a mask; `None` if there are none.
pub fn sample_masked(logits: &[f32], mask: &[u64], temperature: f32, top_k: u32, top_p: f32, min_p: f32, seed: u64, position: Position) -> Option<Sampled> {
    let cands = mask_tokens(mask).map(|t| (t, logits[t as usize]));
    let best = best_of(cands.clone())?;
    if temperature == 0.0 {
        return Some(Sampled { token: best.0, logprob: 0.0 });
    }
    Some(draw(&kept_candidates(cands, temperature, min_p), top_k, top_p, seed, position))
}
```

- `min_p`, `top_k` and `top_p` then apply to what the grammar allows, and the draw stays a function of
  the seed and the position. This code was run against `sample_candidates`: the same tokens.
- **Choose from the mask; do not write −∞ into the logits.** Between strings the sampler then reads a few
  logits instead of all, and an empty mask cannot turn into a token.
- `None` in a later row belongs to a draft that breaks the grammar. Verification stops before it, so any
  token may stand there.
- Log-probabilities stay those of the model, as now.

Time of one row, on made-up logits for 262,144 tokens `[MEASURED-CPU]`:

| Row | Tokens allowed | Greedy | Temperature 0.7, `min_p` 0.01 |
|---|---:|---:|---:|
| no constraint, as now | 262,144 | 755 µs | 2,036 µs |
| before a value | 76 | 1.2 µs | 14 µs |
| inside a string | 257,317 | 309 µs | 2,411 µs |

A K = 2 window inside a string would spend about 7 ms here, more than a third of a step
`[ESTIMATE: three rows]`. Most of it is one exponential per token. A comparison first avoids it: with
`floor = best + t × (ln(min_p) − 0.01)`, only logits of at least `floor` go to `kept_candidates`, which
decides as before. In a random test that kept the same 8.8 million candidates, and it took 412 instead of
2,142 µs `[MEASURED-CPU]`. It helps every host-sampled request, with or without a grammar.

### 7.4 Drafts

- **The drafts at hand**, from the MTP drafter or from a host drafter: `check_chain` says how many follow
  the grammar. A step should not run the others, since each row costs its experts.
- **After them**, `fast_forward(drafts, len)` adds what is certain. On `feat/w5-spec-adaptive-batched`
  the place is `decode_step`, between `propose_beside` and the copy of the proposal into `window_ids`.
- **Trees:** `mask_tree(tokens, shape.parents(), masks)` takes a `WindowShape` of that branch as it is.
- **Count acceptance separately** for constrained requests. Drafts of certain text are kept far more
  often than others and would hide what the drafters themselves achieve.

### 7.5 `sparkplug-server`: `schema.rs` and around it

1. **At start**, next to the tokenizer: `VocabMaskIndex::new` over `tokenizer.token_bytes(t)` for every
   `t` below `vocab_size()`. The masks must have a bit for every logit. Here both are 262,144; otherwise
   pad with empty tokens.
2. **`schema.rs` l.172–185** refuses `json_object` and `json_schema`. Instead, `conversation()` (l.419)
   reads the field as it reads `tools`:
   `read(vec![no_messages(), ("response_format".to_owned(), format)]).map_err(|e| template_error("response_format", e))?.response_format`.
   The template then also writes the schema into the prompt. NemoChonk-Nano has a setting for it,
   `json_schema`.
3. **Compile** in `chat.rs` `start()` (l.516), before the request is submitted:

   ```rust
   let grammar = match &format {
       ResponseFormat::Text => None,
       ResponseFormat::JsonObject => Some(Grammar::json_object(&GrammarOptions::canonical())),
       ResponseFormat::JsonSchema(schema) => Some(Grammar::json_schema(&pyjson::dumps(schema), &GrammarOptions::canonical())
           .map_err(|e| ApiError::invalid_value("response_format", e.to_string()))?),
   };
   ```

   A message then reads: `` `minimum` must be a number (at #/properties/age)``. Compiling takes
   microseconds, but a schema of megabytes takes 0.1 s, which does not belong on a thread that serves
   other connections.
4. **Tools** go through `Grammar::tool_arguments(&pyjson::dumps(&tool.parameters), …)`. Today any schema
   is accepted there, so a refusal must not become an error for clients that work now. With
   `strict: true` it is a 400. Otherwise the tool stays unconstrained, and the log says why.
   `template/request.rs` l.87 drops `strict` today and has to keep it.
5. **An undecided `oneOf`** (`!grammar.is_free_of_dead_ends()`) in `response_format` is best refused,
   with the advice to use `anyOf` or a member with a constant per branch.
6. **`json_object`** means an object here, as OpenAI has it. The template tells the model "object or
   array" (`ResponseFormat::settings_schema`). One of the two should change.

A constrained answer can still be cut: by `max_tokens` (`finish_reason: "length"`), by a `stop` string of
the client, or by a cancellation. Only a text that ended by itself is certain to be complete.

### 7.6 Order of work

| # | Where | What | Done when |
|---:|---|---|---|
| 1 | core | the trait, `sample_masked`, the host path | on the reference backend, K = 2 equals K = 0 under a grammar, as X-15 shows it without one; every finished answer conforms at temperature 0, 0.7 and 2 |
| 2 | server | the index, `response_format` | `json_object` and `json_schema` answer 200 in the contract tests; every refusal names its place |
| 3 | server | the arguments of tools | `sparkplug_tool_call_invalid_json_total` counts only answers cut by a limit |
| 4 | core | drafts from the grammar | more tokens per step on tool calls, measured on the device |
| 5 | cuda | masks in K14 | a constrained step no longer needs the host sampler |

These change with it: `tests/chat.rs` l.237 and the unit test in `schema.rs` l.583, which expect the
refusal; [API_AND_CLI.md](API_AND_CLI.md) §6.1 (the row of `response_format`), §6.5 ("Forcing is by
prompt prefix, not by grammar") and §6.9; [SPEC.md](SPEC.md) item 31 and §11.

For item 5, a mask is 32 KB per row. Greedy decoding may even keep the Q2 screen: if an allowed token is
among the candidates and lies above the screen's bound, the best allowed token is among them too.

## 8. What it does not do

- **`pattern`, `format` and `multipleOf`** are the keywords that clients will miss first. `pattern` needs
  a regular expression automaton next to the string automaton, and the masks inside such a string would
  no longer be ready in advance.
- **The name of a tool** between `[TOOL_CALLS]` and `[ARGS]` is not JSON and is not constrained.
- **The model does not know the grammar.** It is only kept from leaving it. If the prompt does not show
  the schema as well, the JSON is valid and its content may be poor.
- **Quality was not measured.** Nothing here ran a model. How constrained answers compare with free ones
  is a question for the gates, after step 2 of §7.6.
