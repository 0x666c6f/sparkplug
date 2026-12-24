# sparkplug — Grammar-constrained decoding

`crates/sparkplug-grammar` says which tokens may follow, so that what a model writes is the JSON text of
a value that conforms to a schema. It serves OpenAI's `response_format` (`json_object`, `json_schema`)
and the arguments of strict tools, in the chat formats of Mistral, Qwen4 and Muse-Glimmer. It compiles a
Draft 7 schema into an automaton over bytes, turns the state of the automaton into a mask over the
vocabulary, and does that for every row of a window of drafts. It also follows whole answers, with their
reasoning and their calls, and finds the tokens that a sampler has to look at under a mask.

**State.** Built on the CPU only: the automaton and its masks in Wave 5, whole answers and the engine's hook
in Wave 6, the server and the formats of Qwen4 and Muse-Glimmer in Wave 7.

- The crate follows the answers of all three chat formats. It has no dependencies but `sparkplug-core`, and
  that only with its feature `engine`.
- The engine holds a request to the constraint it brings. The server makes one from `response_format`, from the
  `text.format` of `/v1/responses` and from strict tools, or refuses the request with the reason (§7.3).
- It was tested with that engine on the reference backend, with random weights (§6). §7 says how the parts fit
  together and what is open.
- **No real model has written under a grammar yet, and nothing here was measured on the GPU.**

**Tags.** `[MEASURED-CPU]` was measured on Spark A, on one Cortex-X925 core, with other work on the
machine; the load is given with the tables. `[ESTIMATE]` is a projection.

## 1. In short

| | |
|---|---|
| Correct | 50 million random texts and calls got the verdict of an independent validator, 20 million of them "conforms" (§6) |
| Through the server | 10,080 requests with 12,612 random schemas, in three chat formats: all 3,553 texts and calls that ended conform, and no answer depends on its neighbours or on drafts (§6) |
| One mask, NemoChonk-Nano's 262,144 tokens | p50 1.8 µs, p99 29 µs, no allocation `[MEASURED-CPU]` |
| One mask, a synthetic BPE vocabulary of 131,072 tokens | p50 1.4 µs, p99 18 µs, no allocation `[MEASURED-CPU]` |
| The masks of a whole window, 8 rows | p50 17 µs, p99 164 µs; with cold caches and a busy memory p50 0.1 ms, p99 0.5 ms (§5.1) `[MEASURED-CPU]` |
| The masks of a whole step, 16 streams with 3 rows each | 0.25 ms with cold caches. Made while the device computes, they make the step no longer (§5.3) `[MEASURED-CPU]` |
| A token from a row in which 250,000 tokens are allowed | at temperature 0.7 in 0.04 instead of 2.07 ms, greedy in 0.02 instead of 0.30 ms, bit for bit the same draw (§5.2) `[MEASURED-CPU]` |
| Speculation | changes no token, for chains and for trees (§3.4) |
| Text that is certain | 44–63 % of the bytes of the sample tool calls and report; it can be drafted without a model (§3.5) |
| Set-up | the vocabulary once per model: 96 ms and 27 MB; a grammar per request: 2 µs to 0.8 ms `[MEASURED-CPU]` |

## 2. The interface

```
schema text ──► Grammar ─────────┐
                                 ├──► SpecGrammarSession ──► a mask per row ──► Candidates ──► sampler
token bytes ──► VocabMaskIndex ──┘            ▲                                                   │
                                              └────────────── commit(emitted tokens) ◄────────────┘
```

| Type | What it is | One per |
|---|---|---|
| `Grammar` | The compiled schema: `json_schema(text, options)`, `tool_arguments(parameters, options)`, `tagged_arguments(parameters, options, tags)` (§3.9), `json_object(options)`. `ignored()` lists keywords that have no effect, and `obstacle()` says what can lead to a dead end | schema; shared |
| `GrammarOptions` | Which texts of a value are let through (§4.4). `canonical()` is meant for the server | |
| `VocabMaskIndex` | The vocabulary, prepared: `new(&[Vec<u8>])`, `mask(state, mask)`, `fast_forward(state, drafts)` | model; shared |
| `GrammarState` | How far a text has come, in bytes: `advance`, `can_end`, `end`, `forced`, `checkpoint`, `rollback`, `commit`, `fork` | text |
| `SpecGrammarSession` | The same in tokens, with the vocabulary and the terminators: `mask_chain`, `mask_tree`, `mask_after`, `check_chain`, `check_tree`, `commit`, `fast_forward`, `fork` | sequence |
| `AnswerRules` | What the answers to a request may say (§3.8): a grammar for the text, or that there is none, the tools with or without one for their arguments, how many calls. `Marks` are the control tokens: those that end an answer, and the `Layout` of its chat format | request; shared |
| `AnswerSession` | The way of one answer through its parts. The methods of a `SpecGrammarSession`, but for trees, and `resume` (§3.8) | answer |
| `Candidates` | The tokens of a row that a sampler has to look at under a mask (§3.6): `find(logits, mask, temperature, min_p)` | sampler |
| `StepMasks` | The masks of up to 16 streams for one step, made ahead (§3.7): `prepare(windows, budget)`, `row(stream, session, drafts)` | engine |

- A mask is a `&mut [u64]` of `index.words()` words. Bit `t % 64` of word `t / 64` is token `t`. `mask`
  also returns how many tokens may follow and whether the text may end.
- A token without bytes is a control token. It is never in a mask, unless the session was given it as a
  terminator: then it is there exactly when the text is complete.
- `Grammar` and `VocabMaskIndex` never change once made, and are shared between threads by `Arc`.

The front page of the crate (`src/lib.rs`) has an example of the whole way, from a schema to the end of a
text, and `AnswerRules` has one with reasoning and a tool. Both run with the tests.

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
  pairs. Where the options close objects, as `canonical()` does (§4.4), their form decides as well: a tag of one
  constant per branch is always written, required or not, and a name that one branch requires and another does not
  declare tells the two apart.
  A `oneOf` that cannot be decided so is counted at the end of the value. That is still correct,
  but it is the one ordinary case in which a text can get stuck. `obstacle()` then names the `oneOf` and its
  place, and the server refuses the schema.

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
- **With many types to choose from**, as in a large union, the strings that may still come are put together in a
  set, once per mask. A token is looked up there and not in every type.
- **A name in a tag** (§3.9) that the schema does not declare is like any other such name. So the tokens that end
  one are walked once for all of them, from the state after the name. Only those that make a declared name, or one
  that the arguments already have, are looked at by themselves.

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
`fast_forward` cuts them, 256 bytes at most, into the longest tokens that fit, after the drafts that are there
already.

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

### 3.6 The token of a row

Inside a string nearly the whole vocabulary is allowed, and a sampler that goes through it token by token
takes 2 ms per row. But it draws only from tokens near the best one, and these are few. `Candidates` finds
them in two passes over the row, 64 logits at a time beside a word of the mask (`src/candidates.rs`):

1. the best allowed token;
2. every allowed token above a **floor**: `best/T + ln(min_p)`, less a margin, times `T`.

**The draw is the same, bit for bit.** What lies below the floor weighs less than `min_p`, so the sampler
would drop it; what lies above it and is still too light, the sampler drops itself. The margin has to grow
with `best/T`: the sampler divides in single precision, and a fixed margin loses tokens at small
temperatures. With `min_p` 0 nothing may be dropped, and only those tokens are left out that change no sum
in double precision. At temperature 0 the first of the best tokens is the only candidate.

`top_k` and `top_p` act on what `min_p` leaves, so they give the same tokens too. A penalty or a bias has to
be in the logits before. The pairs go to `sample_candidates` of `sparkplug-core`, or `logits()` to any
sampler that takes a whole row.

### 3.7 The masks of a step

A mask depends on the drafts before its row and not on the logits, and the drafts are known when the step
is launched. So the masks of a step can be made while the device computes it (`src/step.rs`):

```
device            |--------------- the step ---------------|
host       launch | masks |            waits               | logits, a token per row, commit
```

`StepMasks::prepare` takes a window per stream, for up to 16 streams, and a time budget. It makes the first
row of every stream, then the second of each, because a row counts only if all drafts before it are kept.
`row` then gives the mask of a row. If that one was not made in time, or was made for another place in the
text, it is made on the spot, so what a row gets never depends on what was prepared. `late()` counts these.

One thread is enough. Helper threads were built, measured and taken out again: with four of them the masks
of 16 streams under the hardest schemas took 6.8 instead of 13.6 ms, and the step, at 102 ms, took no
less time `[MEASURED-CPU]`.

**The engine does not need `StepMasks` today.** It keeps the sampled token if it is allowed, and needs masks only
after a refusal. These it makes in the same gap, beside the head that the device computes for the second draw
(§7.2). `StepMasks` is for a step that needs the mask of every row: one that masks first, or a sampler on the
device that takes masks (§8).

### 3.8 Whole answers

JSON is only a part of what a model says. `AnswerRules` say which parts are held to a grammar, and an
`AnswerSession` follows one answer through them, token by token (`src/answer.rs`). The `Layout` says how a
chat format divides an answer:

| | Reasoning | Text | A call | The end |
|---|---|---|---|---|
| Mistral | `[THINK]` … `[/THINK]` | stands as it is | `[TOOL_CALLS]` name `[ARGS]` JSON | `</s>` |
| Qwen4 | `<think>` … `</think>` | stands as it is | `<tool_call>`, name and arguments between tags, `</tool_call>` | `<\|im_end\|>` |
| Muse-Glimmer | a message to `self` | a message to the `user` | a message to the tool, arguments between tags | `<\|eot\|>`, or `<\|eom\|>` before another message |

What may come in each part:

| Part | If it is free | Under a grammar |
|---|---|---|
| The text of the answer | every token | JSON, and an end where it is complete. In place of its first token also reasoning, once, or a call |
| Reasoning | every token | every token, but no end: the JSON is still to come |
| Words between the parts: the name of a tool, the head of a message | – | one of those that can come, letter by letter, then the mark behind it |
| Arguments | every token (Mistral), or tags with any names and texts between them | what the schema wants, as JSON or between tags (§3.9), and where it is complete an end or another call |

- So an answer with a format is either one JSON text or calls. Beyond `calls(n)` no other call can begin, and
  with `no_text()` the answer has to be a call.
- Where the answer begins is where the prompt has left off: `AnswerStart` is a text, reasoning, a name, or the
  arguments of a tool. `resume` takes what a prompt has of the text already.
- Tools with a grammar and tools without one can stand side by side. A name that several tools begin with is
  followed as far as they agree.
- What is certain goes across the parts: after `[TOOL_CALLS]` the name of the only tool, `[ARGS]` and the
  first key can all be drafts of one window. Tags are certain nearly everywhere, and so is most of the head of
  a message.
- A tool whose name the format would misread is refused when the rules are made: with a `>` in it for Qwen4,
  or `user` for Muse-Glimmer.
- Speculation changes no token here either, by the argument of §3.4.

### 3.9 Arguments between tags

Qwen4 and Muse-Glimmer write no JSON object for a call. Each argument stands by itself, and its value **bare**: a
string without quotes and escapes, anything else as its JSON text (`src/tags.rs`).

```
<parameter=city>                      <atem:parameter name="city">Paris</atem:parameter>
Paris                                 <atem:parameter name="days">3</atem:parameter>
</parameter>                          </atem:invoke>
<parameter=days>                      </atem:function_calls>
3
</parameter>
</function>
```

So `3` may be a number or a string, and only the schema can tell. There is one rule for that, which a reader can
follow with nothing but the name of the argument:

> A text is JSON if it is, exactly as it stands, the JSON text of a value of a kind that this argument may
> have, strings aside. Any other text is a string.

- **A text passes if and only if what this rule makes of it conforms,** with two restrictions. Where an argument
  may be an object as well as a string, no string begins with a brace, and with arrays none begins with a
  bracket. And numbers have the form that the options say.
- **Who reads the call goes by the same rule.** `Grammar::argument(name)` gives the kinds that an argument may
  have, and `Kinds::is_json(text)` the verdict. The server's parser asks for it, so what a client gets is what
  was checked, and not what a more lenient reader would make of the text (`007`, `None`).
- **With alternatives** (`anyOf`) an argument may have the kinds that it has in any of them, since the reader does not
  know which one the call has taken. Each alternative goes by that, also for names that it only does not forbid.
- **The tag after a value is what ends it,** so no string can contain that tag. Until it is complete, the text
  may just as well go on as a string (`src/automaton/bare.rs`).
- **A name is read as the name that was checked.** Muse-Glimmer has `a&b` as `a&amp;b` in a tag. A name that the
  schema does not declare has none of the characters that are special there, so no text of it can be read as
  another one.
- **What cannot be written is refused by its name**, as `"a>b" cannot be written in a call of this model`: a
  declared name that breaks its own tag, and a constant that the tags cannot hold, such as one with the closing tag
  in it, where a required member may have no other value.
- Order, names, lengths, bounds and everything else of §4 hold as in JSON, and so do speculation and masks. What
  the vocabulary has of these tags is prepared once per model (`VocabMaskIndex::prepare`).

## 4. What a schema may say

### 4.1 Supported

| Keyword | Notes |
|---|---|
| `type` | One, or a list. An `integer` is a number without a fraction |
| `enum`, `const` | Any values, arrays and objects included. Equal by value: `1.0` is `1`, and the order of members does not matter |
| `properties`, `required`, `additionalProperties` | `additionalProperties` as a boolean or a schema |
| `propertyNames` | A list of names, however it is written: `enum`, `const`, a reference, or `allOf`, `anyOf` and `oneOf` of these. No other name can occur then. Or what allows any name, or any but the empty one |
| `items`, `additionalItems`, `prefixItems` | One schema for all items, or a list of schemas for the first ones: in `items`, with `additionalItems` for the others, or as later drafts have it in `prefixItems`, with `items` for the others |
| `minItems`, `maxItems`, `minLength`, `maxLength` | Lengths count characters (code points), not bytes |
| `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` | Compared as exact decimals |
| `anyOf`, `oneOf`, `allOf` | Inside each other, next to other keywords, and with references |
| `not` | Only `{}` and `true`, to which no value conforms: a way to say that there can be none. `false` says nothing |
| `$ref`, `$defs`, `definitions` | Any place in the same document: `#`, `#/$defs/a`, `#/properties/b/items`. Recursion is fine. What stands next to a `$ref` holds as well, as later drafts have it: Draft 7 ignores it, but nobody writes it for that |
| `true`, `false` | As a schema, wherever one may stand |

`title`, `description`, `default`, `examples`, `$schema`, `$comment` and the like are accepted and say
nothing. So is OpenAPI's `discriminator`: the branches of a `oneOf` say by themselves which member tells them apart.

### 4.2 Refused

A keyword that restricts the values and cannot be enforced is **never dropped silently**, because the
output would not be what the schema promises. The error names the keyword and its place:

```
`pattern` is not supported in a constrained output (at #/properties/zip)
```

- Of Draft 7: `pattern`, `patternProperties`, `multipleOf`, `uniqueItems`, `contains`, `minProperties`,
  `maxProperties`, `dependencies`, `if`, and any `propertyNames` or `not` that §4.1 does not have. Forms that
  restrict nothing pass, such as `uniqueItems: false`.
- Of later drafts: `unevaluatedProperties`, `dependentRequired`, `minContains`, `$dynamicRef` and their like.
- References out of the document, an `$id` below the root that is more than a fragment (it would move
  references), and a schema that refers to itself for the same value.
- A schema that no value conforms to, and one beyond the limits of §4.5.

Parts that cannot matter are never read: a definition nothing refers to, or `properties` of what must be
a string.

### 4.3 Accepted without effect

`format` and unknown keywords have no force in Draft 7. `Grammar::ignored()` lists them with their places. The
server refuses them in a schema that is said to be `strict`, except those that begin with `x-`, and logs them
in any other.

### 4.4 Which texts of a value

`GrammarOptions::complete()` lets through every JSON text of every conforming value, up to the nesting
limit. That is more freedom than a model can use, and it includes endless whitespace. `canonical()`
leaves one way to write what the schema decides, and **this is what the server uses**:

| | `complete()` | `canonical()` | Why |
|---|---|---|---|
| `whitespace` | any | one space after `,` and `:` | As Python's `json.dumps`, which is how the chat template shows a model its earlier calls |
| `order` of members | any | as in `properties`, and then the names that only a list in `propertyNames` has. An object with such a list and no `properties` is a record: its members come in any order | More text is certain. A list of names is no order |
| `numbers` | any form | no exponent, no `-0`, an integer without a point | One form per number |
| `escapes` in names and constants | any | only where needed | Free text may always use escapes |
| `undeclared` names | as in Draft 7 | none, if the schema has `properties` and neither `additionalProperties` nor a list of names in `propertyNames` | A model should not add what the schema does not name |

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
| Work on all nodes together | 2,000,000 places, members and constants looked at | refused |
| Of it, to tell the branches of `oneOf` apart | 200,000 | the `oneOf` is counted at the end of the value (§3.1) |
| Questions whether a constant or a name conforms | 2,000,000, counted in the same way | refused |
| Places that such a question goes through | 1,000 inside each other, 200 around the names of an object | refused: "refers to itself" |
| Pointers to all places of the schema, written out | 32 MB | refused |
| Memory of the alternatives at one level | 256 KB | that container cannot begin; known in advance by `is_free_of_dead_ends()` |

**Everything counts by its length, and every time it is looked at:** one for a place, a name or a constant, one
more for every 256 bytes of its text, and for a constant with items or members all that is in it. A reference is
short, whatever it leads to: without that count a constant of 100,000 numbers behind 20,000 references took 39 s,
and 4,096 sets of places that come down to the same 20,000 constants took 25 s and 11 GB (at fb6d92d). Schemas like
these are refused within 0.2 s, and one that is only large still compiles `[MEASURED-CPU]`.

The slowest schemas tried `[MEASURED-CPU]`: a union of 4,000 types with members of their own compiles in
0.12 s, 100,000 references in a chain (4 MB of text) in 0.11 s, and an `enum` of 100,000 strings in
29 ms. A short schema that multiplies its alternatives is refused within 3 ms, and a union of 20,000
types (1.8 MB) within 45 ms.

## 5. Latency

Three benchmarks, each with a made-up vocabulary or with that of a `tekken.json`:

`cargo run --release --offline -p sparkplug-grammar --example <name> [tokens | tekken.json]`

### 5.1 Masks

`mask_latency` writes documents token by token under seven grammars, and a call between the tags of two chat
formats, cut as a tokenizer would and also at random. It times the mask at every token: the median of 7 batches of
8 calls. "Cold" is a single call after 64 MB of other data went through the caches, as after a step of the model.
The synthetic vocabulary is made from a fixed seed by the splitting rules of BPE tokenizers, and has more tokens
with quotes than the real ones. A tree is the window of 8 with up to eight more drafts for each place. All numbers
`[MEASURED-CPU]`, at cc95375, with a load of 6 to 25 on 20 cores.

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
it busy, cold masks took two to four times as long. In µs, at 72d73ce:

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

**Reckon with the busy rows,** because the engine's own work on the GPU uses the same memory. Even they may
be kind: writing 64 MB does not empty every cache of this chip, and data used over and over stayed in one of
them (§5.2). But a step need not wait for its masks (§3.7).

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

**With thousands of types** a mask takes longer: with `canonical()` at most 0.02 ms for a union of 150 types and
0.56 ms for one of 4,000, with `complete()` 0.03 and 0.90 ms. That is the slowest place of two documents, median of 15
masks, with 32,000 tokens and warm caches. The types contain each other or have members of their own. Before the
strings of a union were put together (§3.3) the slowest place took 20 ms with 4,000 types `[MEASURED-CPU]`. Before a
number that may be one of 100,000 constants a mask takes 0.27 ms, at 9d4c290 `[MEASURED-CPU]`.

**Arguments between tags** (§3.9) cost what the same arguments cost as JSON. The call of "tool: search" as each
of the two formats writes it, at adef490, at a load of 33 and with a quiet memory (64 MB written in 2.4 ms)
`[MEASURED-CPU]`:

| The call in | In a tag: p50 (p99), µs | In a value: p50 (p99), µs | Compile | `advance` and `commit` | Bytes that are certain |
|---|---:|---:|---:|---:|---:|
| Qwen4's tags | 0.60 (1.8) | 1.42 (20.9) | 22 µs | 19 ns | 70 % |
| Muse's tags | 0.57 (1.8) | 1.41 (20.8) | 21 µs | 18 ns | 76 % |
| JSON, in the same run | 0.66 (1.7) in a name | 1.15 (2.0) in a string, 9.8 (21.1) in a number | 24 µs | 19 ns | 59 % |

### 5.2 The token of a row

`sampler_latency` writes three documents under their grammars, and at every token draws from a made-up row of
logits: from all tokens of the mask, one by one, and from the `Candidates`. The two draws have to agree in
the token and in every bit of its probability. A model that is "sure" has one favourite, one that is "unsure"
many tokens near the best. 262,144 made-up tokens, in µs, at a load of 23 `[MEASURED-CPU]`. At a load of 4
the medians were the same within a few percent.

| Where the text is | Allowed | T, `min_p` | The model is | One by one, p50 | Candidates, p50 / p99 | Tokens left |
|---|---:|---|---|---:|---:|---:|
| between strings, in a name | 2 | 0 | sure | 2.7 | 0.8 / 8.0 | 1 |
| | | 0.7, 0.01 | sure | 10.2 | 1.5 / 18 | 1 |
| in a number | 1,110 | 0 | sure | 4.0 | 0.8 / 0.9 | 1 |
| | | 0.7, 0.01 | sure | 19.0 | 1.6 / 1.6 | 1 |
| | | 1, 0.005 | unsure | 22.0 | 6.0 / 13 | 206 |
| **in a string** | 250,129 | 0 | sure | 303 | **17** / 21 | 1 |
| | | 0.7, 0.01 | sure | 2,068 | **37** / 38 | 2 |
| | | 0.7, 0.01 | unsure | 2,067 | **47** / 104 | 341 |
| | | 1, 0.005 | sure | 2,066 | **37** / 39 | 5 |
| | | 1, 0.005 | unsure | 2,468 | **373** / 1,074 | 6,204 |

So a draw inside a string is 18 times as fast when greedy, and 45 to 55 times at temperature 0.7. The last
row is the worst case: thousands of tokens weigh enough, and most of the time goes into sorting them.

- **At `min_p` 0** nothing may be left out. Sorting what is left takes 16 to 17 ms both ways, and finding it
  0.5 ms. The engine's sampler, which selects instead of sorting, needs 1 ms.
- **A row that no cache has** makes it 40 instead of 17 µs, and 75 instead of 37. To see that it took 64
  different rows, one after the other: a row that was used before came back quickly even after 64 MB of other
  data had been written.
- **Before it is sampled, a row has to be read.** What the engine does for that, a copy of its megabyte and a
  check that all are numbers, takes 60 to 90 µs per row from the host's memory. How long it takes from the
  device's was not measured.

**The engine has a fast sampler of its own** (`RowSampler`). Under a mask it first copied the allowed logits
together, and inside a string these are a quarter of a million. Now it looks only at the tokens near the best,
which is the idea of §3.6 in that sampler. Inside a string, model sure / unsure, p50 in µs, at a load of 9, and
of 25 for the row of today's sampler `[MEASURED-CPU]`:

| | T 0 | T 0.7, `min_p` 0.01 | T 1, `min_p` 0.005 | T 1, `min_p` 0 |
|---|---:|---:|---:|---:|
| `RowSampler` as it was | 144 / 146 | 152 / 169 | 154 / 955 | 983 / 987 |
| `RowSampler` today | 19 / 20 | 42 / 51 | 42 / 132 | 976 / 1,013 |
| `Candidates`, then `RowSampler` | 18 / 17 | 40 / 44 | 40 / 121 | 1,364 / 1,356 |
| `Candidates`, then `sample_candidates` | 19 / 18 | 40 / 49 | 41 / 355 | 17,420 / 16,612 |

### 5.3 The masks of a step

`step_latency` lets a thread stand in for the device. It is busy for as long as a step takes there
`[MEASURED: M2_NOTES.md at eb5799b]`, and writes to memory all the while, so the host works with cold caches.
Sixteen streams took two programs then, of eight entries each; since c533a09 one program takes up to sixteen.
The host makes the masks for three rows per stream, after the step or during it. Then it copies the rows of
logits it samples from, a megabyte each, and draws the tokens. The hard schema is a union of 4,000 types, whose
strings were not yet put together then (§3.3).
Medians in ms, at a load of 32 to 74 `[MEASURED-CPU]`:

| Streams | Schemas | Step | Masks made in | Longer without a grammar | Longer with masks after the step | Longer with masks during the step | Rows copied in | Tokens drawn in |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | usual | 18.8 | 0.04 | 0.01 | 0.07 | **0.01** | 0.14 | 0.10 |
| 4 | usual | 33 | 0.11 | 0.01 | 0.12 | **0.01** | 0.49 | 0.25 |
| 8 | usual | 51 | 0.16 | 0.01 | 0.21 | **0.01** | 0.92 | 0.40 |
| 16 | usual | 102 | 0.25 | 0.01 | 0.26 | **0.02** | 1.75 | 0.68 |
| 1 | hard | 18.8 | 0.67 | | 0.69 | **0.02** | 0.12 | 0.01 |
| 4 | hard | 33 | 4.0 | | 4.3 | **0.02** | 0.42 | 0.02 |
| 8 | hard | 51 | 6.9 | | 6.9 | **0.02** | 0.81 | 0.04 |
| 16 | hard | 102 | 14.6 | | 14.6 | **0.02** | 1.67 | 0.11 |

- **With the masks made during the step** it is as long as without a grammar. In none of these steps did a row
  have to wait for its mask (`late` is 0).
- **Copying and drawing come after the step** in any case, since they need its logits.
- **On so busy a machine single steps** were up to 39 ms late, those without a grammar up to 14 ms. Three more
  runs agree on the medians, except where one of them met a load of 92 during the hard schema. Differences of
  0.1 or 0.2 ms are noise: steps without a grammar had such too, and once 0.65 ms.

## 6. How it was tested

The crate has 223 tests, four examples in its documentation, and six more tests with the feature `engine`. At adef490 there were 181 and two, and the 181 ran in
about 20 seconds. The judge in the random tests is
a JSON reader and a validator in `tests/common` that share no code with the crate. The schemas are random
too: nested, recursive, with every assertion of §4.1. Texts are written with random whitespace, escapes,
number forms and member orders, and cut into tokens at random places. `GRAMMAR_FUZZ=n` runs n times as many,
and `GRAMMAR_SEED` picks others.

The last long run was on the code of adef490, with seeds 91 to 93 and 40 times as many cases. Everything
passed:

| Property | Checked |
|---|---:|
| A text is accepted if and only if its value conforms | 3,339,051 texts accepted, 5,300,600 refused. With other seeds it was 3,352,798 and 5,286,977 in Wave 6, and 8,389,351 and 13,210,108 in Wave 5 |
| Whatever the grammar allows ends in a conforming value | 1,077,550 texts written by the grammar; 2,042 more got stuck, all where `is_free_of_dead_ends()` had said that it may happen |
| A mask has exactly the tokens that the automaton takes | 6,525,265 states |
| The mask of a row is that of a decoder that went there | 1,092,543 rows of random trees |
| Speculation changes no token | 624,806 steps with chains and trees; 1,037,866 drafts kept, 565,947 against the grammar |
| A state is what its text makes it, whatever happened before | 124,730 rollbacks, 260,076 commits, 239,762 forks |
| Forced text is the only text there is | 1,644,103 bytes |
| The candidates give the token and the probability that all allowed tokens give, bit for bit | 720,000 rows, many with logits right at the floor |
| A row of a step gets its mask whatever was prepared, in time or not | 2,466,720 rows; 67,525 steps prepared in full, 28,475 in part |
| An engine writes the same texts at every window, batch and budget | 60,949 texts; 746,723 drafts kept in 152,671 steps |
| **Between tags**, a call is accepted if and only if what its reader makes of it conforms | 4,994,635 calls accepted, 6,059,812 refused, in the formats of Qwen4 and Muse-Glimmer |
| Whatever may follow there leads to a call that conforms | 1,079,243 calls written by the grammar; 757 more got stuck, all where it had been said |
| A mask there has exactly the tokens that can follow | 6,498,520 states |
| Forced text there is the only text there is | 16,053,135 bytes |
| **An answer** is right if and only if every part of it is | 498,716 answers right, 1,181,284 wrong, in all three formats |
| Its mask has the tokens that can come and no other | 1,725,394 places |
| The rows of a window across its parts | 4,532,004 rows |
| What is certain in it is all that can come | 5,622,426 tokens of text, 298,497 control tokens; 1,900,511 places with a choice |
| An engine writes the same answers with drafts and without | 18,000 answers; 531,312 tokens in 224,673 steps |

Since then the compiler has learned `prefixItems`, `propertyNames` and `not` (§4.1), and to count by length (§4.5).
What it makes of the other words is the same: for 554,220 random schemas, under four sets of options, as JSON and
between the tags of two formats, the errors, obstacles, masks and certain text at 35 million places are those of the
commit before 9d4c290.

How often each token comes is tested by itself: 60,000 draws in each of ten cases against the probabilities
worked out by hand, for the draw under a mask and for the rule of ADR-015.

The other tests are written by hand: every keyword with good and bad values, all texts of a few JSON
tokens, every byte and every pair of bytes in a string, every Unicode character, all escapes, the exact
ends of number ranges, refusals with their messages, hostile schemas on a stack of 1 MB, threads, and
payloads as OpenAI's guide, Pydantic and Zod write them. Wave 6 added the edges of what clients send:
objects and arrays in each other, `enum` values that begin alike or look like patterns, cut characters,
members in every order, empty and null values, tools whose names begin alike, and every refused keyword in
15 places. `full_vocabulary` checks masks and times with 262,144 tokens, with cold caches too.

To see whether the tests notice mistakes, faults were put into the code on purpose, one at a time: 39 in
Wave 5, 76 in Wave 6 (11 in the sampler's shortcut, 12 in the masks of a step, 15 for the edges, 38 in
whole answers) and 75 in Wave 7 (arguments between tags, and answers in three formats). The tests notice all but
two, which turned out to change nothing, and some only since a test was added.

**What 40 times as many found in Wave 7.** The first long run with arguments between tags failed, with the usual
number of cases all passing. It showed five mistakes, all in tools that few people write: a panic, two kinds of text
that the reader took for something else, calls refused that conform, and a place without a way out. Each has a test of
its own now. So a change to this crate is worth a long run.

**Schemas as a stranger writes them.** Those above are made of values, so they have one spelling for each number and no
name twice. `schema_texts.rs` writes its schemas as text: repeated keywords, references with escapes into odd places,
numbers of thirty digits, and now and then something that is no schema at all. Each has to get a grammar or a reason
that holds, and the judge of the values is one of its own. The masks are asked for with tokens of any bytes, up to
64 KB long. `schema_growth.rs` writes 34 kinds of long schemas and seven kinds of long answers, and fails where time or
memory grow faster than the length. One cost does by design: a name that no property declares is held against all those
that the object already has. `GRAMMAR_FUZZ` and `GRAMMAR_SEED` are for these too.

A long run with 23 seeds and 100 times as many cases compiled 4,173,739 schemas and refused 1,576,261. Of the texts,
33,316,596 were accepted and 28,514,475 were not, and the judge agreed on each. 6,625,359 masks had the tokens that can
follow and no others `[MEASURED-CPU]`.

**Through the server.** `response_format_fuzz.rs` asks over HTTP, with the real engine and scheduler on the reference
backend, for answers held to random schemas: as `response_format`, or as the arguments of strict tools. The samplers are
random too, and one request in six is free. The model has random weights: more than a third of its tokens were refused and
drawn again. Each request is sent three times: alone and without drafts, then with three and with seven others and with
drafts, in a stream or not. Four seeds with 840 requests per chat format:

| Chat format | Schemas | Requests refused with the reason | Texts that ended | Calls that ended | Answers cut by their budget | Free answers | Tokens drawn again, in all three rounds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mistral | 4,184 | 774 | 921 | 552 | 409 | 579 | 111,384 |
| Qwen4 | 4,277 | 802 | 503 | 366 | 925 | 555 | 319,614 |
| Muse-Glimmer | 4,151 | 795 | 953 | 258 | 599 | 561 | 329,589 |

- **Every text and every call that ended conforms**, by the validator of `tests/common`. Every text that was cut begins like
  one that does.
- **Every answer was the same in all three rounds,** those of the free requests too.
- **Of the drafts that were certain 94 % were kept.** The others stood behind a draft of the model's that was wrong.

**With questions from elsewhere.** The eval harness asks 240 questions with a schema and 240 with strict tools, and has a
validator of its own that shares no code with these tests. A server with random weights took all of them in the formats of
Mistral and Muse-Glimmer, and half of them in Qwen4's. It refused none. Of the replies that ended, 420 were held to a
schema and 190 had calls of strict tools, and all of them conform.

## 7. How it is connected

### 7.1 Who knows what

| | Knows | Where |
|---|---|---|
| The crate | JSON, schemas, the parts of an answer, the vocabulary | `crates/sparkplug-grammar` |
| The engine | that a request may bring a `Constraint`, which says what may come. Nothing of JSON | `sparkplug-core`, `constraint.rs` |
| The server | the chat format, the fields of a request, and what to answer if a schema cannot be kept | `sparkplug-server`, `response_format.rs` |

**Which token comes** is settled in [ADR-015](ADRs/ADR-015-sampling-under-a-grammar.md): the one sampled as
without a grammar, if it is allowed, and else a second draw among the allowed ones.

### 7.2 The engine

```rust
/// Follows the text of one request and says what may come next. (sparkplug-core)
pub trait Constraint: Send + Sync + std::fmt::Debug {
    fn masks(&mut self, drafts: &[TokenId], masks: &mut [u64]);
    fn draft(&mut self, drafts: &mut [TokenId], len: usize) -> usize;
    fn allowed(&mut self, tokens: &[TokenId]) -> usize { … } // by default with `draft`
    fn commit(&mut self, emitted: &[TokenId]);
    fn boxed(&self) -> Box<dyn Constraint>;
}
```

A request has it in `GenerateRequest::constraint`. With the crate's feature `engine` an `AnswerSession` is one, and
so is a `SpecGrammarSession`. It does what is asked for in a line each:

| `Constraint` | Asked for | `AnswerSession` |
|---|---|---|
| `draft` | cut the drafts where they break the rules, go on with what is certain, and say how many there are | `fast_forward(drafts, check_chain(&drafts[..len]))` |
| `allowed` | how many of these tokens may come, one after the other | `check_chain(tokens)` |
| `masks` | a mask per row of the window | `mask_chain(drafts, masks)` |
| `commit` | take the tokens of a step | `commit(emitted)` |
| `boxed` | another one at the same place | `clone()` |

What a step does with it:

1. **Before the step,** `draft` cuts the drafts at hand and adds certain text. The engine runs as many of them
   as pay for their rows, by how often such drafts were right.
2. **The step runs as for any request,** with the Q2 screen and K14, or the host's sampler if the request
   needs that.
3. **After it,** the host asks whether the tokens are allowed, with `allowed`. That takes 0.2 µs, and
   nearly always it is all there is to do.
4. **If one is refused,** the step goes on from its head: the full logits over the readout that the trunk
   left, `masks` for the window, and the second draw. Then the window is verified again. The masks
   are made while the device computes those logits, so nobody waits for them.
5. **`commit`** takes what the step emitted.

- **A refused token costs a seventh of a step** at c1 `[ESTIMATE: the full head 2.19 ms, M2_NOTES.md §8 at
  3a718e6; three rows to read, 0.08 ms each; masks and draw 0.2 ms; of a step of 18.3 ms, ADR-003 at
  1755e1a]`. In a batch the other requests of the program wait for it too. If a model is refused once in
  twenty steps, that is 0.7 %.
- **Where nothing may follow,** the request ends with an error of its own and the engine goes on. The server
  refuses schemas that have such places (§3.1).
- **A token that was not allowed never comes to `commit`.** Should the engine break that promise all the same, the
  session allows nothing from there on, so that request ends with an error, and the engine and the others go on.
- **`ignore_eos` and a grammar** exclude each other, since a text under a grammar ends with a stop token. The one
  constraint that `ignore_eos` goes with is a `Dictation` (`GenerateRequest::dictated` is not 0), with which
  `/v1/completions` lists the tokens of an echoed prompt: behind the dictated text anything may come.
- **`EngineStats`** counts the tokens drawn again (`redrawn`) and the drafts of certain text by themselves
  (`forced_drafted`, `forced_accepted`): they are kept far more often than others and would hide what the
  drafters achieve. `/metrics` has `redrawn` as `constraint_redrawn_total` since #112. It has the drafts of a window
  that ends with certain text under `source="forced"` (`draft_tokens_total`, `draft_tokens_accepted_total`), those
  before that text included.

The engine lane tests its hook with constraints made for the tests (C-1 to C-7, ISO-7 to ISO-9 and ISO-11). Six more
tests were written here before that hook was seen, for a trait of the same shape, and pass on it (CO-1 to CO-6 in
`crates/sparkplug-models/tests/constraint.rs`): what a request says does not depend on K, on the head, on who
samples or on its neighbours, and a dead end fails one request alone.

### 7.3 The server

What `response_format.rs` does (`hold`), for each of the three chat formats:

1. **At start** the index of the vocabulary is made on a thread of its own, so no request waits for it.
   Control tokens, tokens that end an answer and numbers without a token have no bytes in it. Nor has a token
   that a tokenizer writes out like any text although it is a control token, as some do with `<think>`.
2. **`response_format` and `strict`** are read. A format is held or refused, whatever `json_schema.strict` says.
   Tools are held only if they say `strict: true`, because clients send schemas today that nobody has checked.
3. **The schemas are compiled** before the engine gets the request, with `canonical()` and the members in the
   client's order, and those of tools for the way in which the format writes arguments. What cannot be kept is a
   400 with the keyword and its place: `` the schema of `response_format` cannot be enforced: `pattern` is not
   supported in a constrained output (at #/properties/zip) ``. So are

   | | The error |
   |---|---|
   | a schema with dead ends (§3.1) | names the `oneOf` that cannot be decided and its place, with the advice to use `anyOf` or a constant per branch |
   | under `strict`, a word that nobody is held to (§4.3) | names the word and its place |
   | a tool whose name the chat format would misread, and two of a name if one is strict | names the tool |
   | what would do nothing where it stands: a schema beside the type `json_object`, `strict` beside the `json_schema` or the `function`, a mistyped member | names it, and says where it goes |
   | a JSON format in an endpoint that has another name for it, or none, such as `/v1/completions` | names both |
   | `stop` with a JSON format, `ignore_eos` with anything held | names the field |

4. **Where the answer begins** is known from the prompt: before the text, in the middle of reasoning, or in a call
   that `tool_choice` has begun. A `prefix` message may have been begun by somebody else and in another way. If
   it is no beginning of a canonical text, the rules are made again for any way to write JSON, with at most 64
   characters of whitespace in a row. If it is none of that either, the request is a 400.
5. **The answer is read** by the parser of its format, which takes the arguments of a strict tool by the rule of
   §3.9.
6. **The end.** `stop` and `tool_calls` say that the JSON, or every call, is complete. `length` says that
   `max_tokens` cut it. An answer that cannot go on, since the model has no token for what has to come, is a 400,
   or the error event of a stream.

A request without a format and without strict tools gets no rules, and nothing changes for it. The one case with
rules that nobody asked for is Muse-Glimmer with `tool_choice: "required"` and several tools: its prompt cannot
begin a call without saying of which, so the answer is held to one.

The decisions that a client meets are in [M3_SERVER_NOTES.md](M3_SERVER_NOTES.md) §3.6, and the tests in §6.

### 7.4 What is open

- **A real model.** How often is it refused, how much of the certain text does it cut as sparkplug does, what does a
  constrained answer cost, and how good is it? `redrawn` and `forced_accepted` answer the first two.
- **Qwen4 is not told of the format.** Its template has no place for a schema, and a sentence put in its place would
  make a prompt the model has never seen. The answer conforms, but the client has to say what it wants.
- **Masks on the device.** §8 is the specification: 32 KB per row, and nothing would have to be done again after
  a refusal. Whether that pays depends on how often there is one.
- **An error of its own for a dead end.** The engine says it with `EngineError::Config`, which the server knows by
  its text.

A constrained answer can still be cut: by `max_tokens` (`finish_reason: "length"`), by a `stop` string of the
client, or by a cancellation. Only a text that ended by itself is certain to be complete.

## 8. The mask on the device: a specification

For the GPU lane. **None of this is built.** It says what K13 and K14 have to do so that a refused token is
drawn again inside the step's own program, and what has to hold so that the answer stays the one the host
gives today. The names are those of `backend.rs`, `sparkplug_cuda.h` and
[CUDA_KERNELS.md](CUDA_KERNELS.md) K13 and K14, at 48e97d0.

**What it gains.** A refused token costs about 2.6 ms today: the full head, two more waits, and the host's work
on every row (§7.2). With the mask in the program that would be about 0.05 ms (§8.4). Steps without a refusal
gain nothing. At one refusal in twenty steps the gain is 0.7 %, so **count first**: `EngineStats::redrawn`
over the steps, for a real model that is shown its schema.

### 8.1 What has to come out

For row `r` of the window of an entry, with the full INT4 head's logits `l`, the mask `M` of the row and
`at = position + 1 + r`:

```
y = draw(l, every token, at)                    # what K14 does today
if y is not in M:  y = draw(l, M, at | 1 << 63)   # ADR-015; there is none if M is empty
```

`draw(l, S, at)` is the sampler of today over the tokens of `S` alone: `min_p`, `top_k` and `top_p` count among
them and are relative to the best token of `S`; at temperature 0 that token is drawn, ties to the lower id.
Bit 63 of the position is bit 31 of the second word of the Philox counter. On the host this is
`RowSampler::token_among`, and the device has to draw the same token, bit for bit, because the host goes on
drawing wherever the device does not serve a row.

**The mask does not come first.** The first draw stays what it is without a grammar, so a grammar that has
nothing to object to changes nothing, and the screen's usual list serves it.

### 8.2 The data

| What | Where and how |
|---|---|
| The mask of a row | bit `t % 64` of the 64-bit word `t / 64` is token `t`, words little-endian, which is also bit `t % 32` of the 32-bit word `t / 32`. Bits from `vocab` on are not looked at |
| Its size | `mask_stride` = `vocab.div_ceil(64) * 8` bytes, rounded up to 64: **32,768 for 262,144 tokens** |
| The masks of a window | row `r` at `ctl.mask + r * ctl.mask_stride`, for `r` in `0 ..= k_drafts`. Rows after these are padding and have none |
| The buffer | `step entries × (1 + the largest K) × mask_stride` bytes of `MemClass::Control`, made at start: 4 MB for sixteen entries of eight rows, though a program has no more than 32 rows at a time. An entry's place in it never changes |
| In the control block, written by the host | out of `pad0`: `mask: Dev` at offset 208, 0 for a request without a constraint, and `mask_stride: u32` at 216 |
| In the control block, written by K14 | out of `pad1`: `refused: u32` at 384, `unserved: u32` at 388, `dead: u32` at 392, with bit `r` for row `r`, and `mask_count: [u32; 8]` at 396, the length of the second list |
| `flags_out` | two new bits: `CTL_MASK_UNSERVED` = 8 and `CTL_DEAD_END` = 16 |
| The step's shape | `StepShape::masked`, so programs without a constrained entry keep the graphs they have |

An entry with `mask == 0` in a masked program is treated as if all its bits were set.

### 8.3 K14

**`SAMPLE`** clears the three words, and then does for every row of an entry with a mask:

1. The first draw, as today. If its bit is set, that is all.
2. Else bit `r` of `refused` is set, and the row is drawn again: from the full logits if the head is the full
   one, and else from a list of candidates that is complete for `M` (§8.4, §8.5).
3. If `M` has no token, bit `r` of `dead` is set. `sampled[r]` keeps the first draw, so whoever reads it next
   (K01, for the drafter) finds a token.
4. If the row cannot be drawn here, bit `r` of `unserved` is set and `sampled[r]` keeps the first draw. That is
   so if the list was cut to `cap`, if `min_p` keeps more than `SPK_SV_KEEP_MAX` tokens, or if the list is not
   known to be complete.

**`VERIFY`** ends a window before the first row `r` that is `dead` or `unserved`, if it comes that far. Then
`n_emit = r`, **which may be 0**, `emit_ids` has the tokens before it, `commit_row` is `r − 1` or 0, and
`flags_out` gets the bit of the reason. Nothing else in the block counts then, since the host goes back to the
block the step began with, or ends the request. Rows behind the first wrong draft count for nothing, as today,
whatever their bits say.

**The engine** treats `CTL_MASK_UNSERVED` as it treats a refused token now: the tokens emitted stand, and
the host draws the rest from the full head (`graph_sampled`, with `failed[b] = Some(n_emit)`).
`CTL_DEAD_END` ends this request with the error it has today, behind the tokens emitted. The other entries
of the program go on.

**The host still looks at every token** before it goes out, with `Constraint::allowed` (0.2 µs). What a client
is promised never rests on a kernel.

### 8.4 K13: a second list

K13 leaves `approx`, the approximate logit of every token, and nobody writes there before the next step. The
second list is made from it by the rule of the first, among the tokens of `M`:

```
best  = max approx[t]  for t in M
list  = the t in M with rank < min_rank or approx[t] >= best - margin,   by approx descending, then id
        cut to cap;  mask_count[r] = its length;  the exact logits as for the first list
```

- **When.** Between K14's first draw and its second one, for the rows with a bit in `refused` that §8.5 does
  not serve. The launches are always there in a masked program, and a row without work returns at once.
- **How.** The block maxima of `k_head_screen` are of all tokens and do not help. A small launch makes them
  again under the mask; `k_head_collect` takes a token only if its bit is set; `k_head_order` and the
  rescore stay as they are.
- **What it costs** `[ESTIMATE: two passes over 1 MB of approx and 32 KB of mask at 225 GB/s, 16 to 40
  candidates of 28 KB, five launches at 2 to 5 µs (CUDA_KERNELS.md §1.3)]`: 20 to 40 µs in a step with one
  refused row, 10 to 25 µs in one without. The mask first, for every row of every constrained step, would
  cost about as much as a refusal does here, and give other tokens for the same seed.

**Is the list complete?** For the first draw it is, because the exact best token has never been found further
than `margin` below the approximate best one. For the tokens of `M` that is a new claim: where the model's
favourites are all refused, the best allowed token can lie far down, where nobody has looked at how far
`approx` is off. §8.7 asks for the measurement.

### 8.5 When the screen's first list will do

Often no second list is needed: the first one, without its refused tokens, is enough. Let `bound = best −
margin`, so that every token with `approx >= bound` is on the first list, unless that was cut to `cap`. Let
`e = approx − l` be how far off a token's approximate logit is, and `spread` the most by which `e` of one token
exceeds `e` of another.

> **Rule.** The first list serves the second draw if one of its allowed tokens, `a`, has
> `approx[a] >= bound + spread + T · ln(1 / min_p)`. At temperature 0 the last term is 0.

*Why.* Take an allowed token `t` that is not on the list. Then `approx[t] < bound`, and so

```
l[t] = approx[t] − e[t]  <  approx[a] − spread − T·ln(1/min_p) − e[t]
                         =  l[a] + (e[a] − e[t]) − spread − T·ln(1/min_p)   <=  l[a] − T·ln(1/min_p)
```

At temperature 0, `t` is not the best allowed token. Above 0 it weighs less than `min_p` beside `a`, and
even less beside the best allowed token, so the sampler drops it. Either way the draw does not see that it is
missing.

**That an allowed token is on the list is not enough,** greedy or not. Right below the bound there may be an
allowed token with a larger exact logit, and nobody would know. The token has to lie above the bound by as much
as the approximation can be off.

**How large is `spread`?** The screen relies on one already. At temperature 1 and `min_p` 0.005, which it
serves, a margin of 10 is enough only if `spread <= 10 − ln 200 = 4.7`. With that number, the rule says how
near the largest `approx` of the row an allowed token has to be:

| Request | `T · ln(1 / min_p)` | An allowed token within |
|---|---:|---:|
| greedy | 0 | **5.3** |
| T 0.6, `min_p` 0.05 | 1.8 | 3.5 |
| T 0.7, `min_p` 0.01 | 3.2 | 2.1 |
| T 1, `min_p` 0.005 | 5.3 | 0: only if the approximate best token itself is allowed |

So **greedy keeps the screen as long as one of the list's allowed tokens lies within 5.3 of the row's largest
approximate logit**, and K14 can tell by itself: it has the list, the mask and `approx`, and K13's scratch has
`bound`.

### 8.6 How the masks get there in time

A mask depends on the tokens before its row and not on the logits (§3.7), so it can be made once the drafts of
the window are known, which is when the step begins:

```
device            |------------- trunk -------------|- head, K14, drafter -|
host       launch | masks into the buffer | launch  |        waits         | the tokens: are they allowed?
```

- **The program is cut in two**, behind the trunk (`StepPart` has no such part yet). The host launches the
  trunk, lets `Constraint::masks` write straight into the buffer, launches the rest and waits once. For the
  usual schemas the masks take 0.04 ms for one stream and 0.25 ms for sixteen (§5.3), of a trunk of 13 ms or
  more, so the second launch is in the queue long before the device gets there.
- **The control block is written before the trunk** and not touched in between. That is why it holds only the
  address of the masks, which never changes.
- **A mask that is not ready gets all its bits set.** The first draw then stands, the host finds out whether it is
  allowed, and goes the way it goes today. A hard schema can so never hold the device up.
- **A first version may do without the cut**, and make the masks before the step: it is longer by their time.

### 8.7 What has to hold

| | What | How to see it |
|---|---|---|
| M-1 | A mask of ones changes nothing | `sampled` and the control block, but for the new fields, byte for byte those of the unmasked program |
| M-2 | The second draw is the host's | random masks of 1, 16, 2,000 and 250,000 of 262,144 tokens, and all but the first draw; T 0, 0.6 and 1, with `top_k` and `top_p`: the token of `RowSampler::token_among` from the full logits |
| M-3 | An empty mask ends one entry alone | in row 0, 1 and K: the tokens before it stand, and the bytes of the other entries do not change |
| M-4 | The edges of the mask | tokens 0, 63, 64 and `vocab − 1`; a vocabulary that is no multiple of 64, with garbage in the bits behind it |
| M-5 | An answer is the same with the mask on the device and without | the engine, at every K, for 1 to 16 streams, with the screen and with the full head, next to unconstrained ones |
| M-6 | The screen is exact for refused rows as well | the audit: at least 10,000 refused rows of a real model's answers, by the rule of §8.5 and by the second list, against the full head. **No token may differ.** Report the largest `e[a] − e[t]` found, since 4.7 is assumed and not measured `[ASSUMPTION]` |
| M-7 | The time | a step with a refusal at most 0.1 ms longer than one without; a masked step without a refusal at most 0.03 ms longer than an unmasked one |

M-1 to M-4 belong on the reference backend first, as for every kernel, so that the shadow backend can compare.

**In this order.** (1) Count the refusals. (2) K14 with the mask and the rule of §8.5; K13 stays as it is, and what
the rule does not serve is `unserved`. (3) The second list, if step 2 leaves enough of them. The cut behind the
trunk can come before or after.

## 9. What it does not do

- **`pattern`, `format` and `multipleOf`** are the keywords that clients will miss first. `pattern` and
  `multipleOf` are refused, `format` has no effect. `pattern` needs a regular expression automaton next to
  the string automaton, and the masks inside such a string would no longer be ready in advance.
- **The model does not know the grammar.** It is only kept from leaving it. Mistral's template shows it the
  schema, if the tokenizer has a setting for that, as NemoChonk-Nano's has. If the prompt does not show it,
  the JSON is valid and its content may be poor.
- **Quality was not measured.** How constrained answers compare with free ones is a question for the gates.
- **`json_object`** is an object here, as OpenAI has it. Mistral's template tells the model "object or array".
