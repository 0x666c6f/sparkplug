# ADR-015: Under a grammar, the sampled token stays if it is allowed and is drawn again if not

**Status:** proposed (2026-12-22). Version 2, constrained decoding
([V2_GRAMMAR_CONSTRAINED.md](../V2_GRAMMAR_CONSTRAINED.md)). **Built on the CPU:** the engine draws like this, and
the server uses it for `response_format` and strict tools. No real model has run under a grammar yet. It decides
which token a request under a grammar emits. Requests without one are not affected, and no kernel changes. Tags as
in [SPEC.md](../SPEC.md).

A grammar says for every position which tokens may come: the **allowed** tokens, a **mask**. The token of
a position is then found in two draws, of which most positions need only the first:

1. **The first draw** is the token the request would get without a grammar, from K14 or from the host. If
   it is allowed, it is the token.
2. **The second draw** takes its place if it is not: the same sampler over the allowed tokens only.
   `min_p`, `top_p` and `top_k` count among those, so they are relative to the best *allowed* token. Its
   variate is another one of the same seed: that of `position + 2^63`, a position no text has.

Both are functions of the text so far, the logits, the seed and the position. So a request emits the same
tokens at every K, with chains or trees, beside any neighbour, and whether the device or the host samples
it.

## Context

- **A model that is shown the schema says allowed tokens nearly always**, or it could not be used without
  a grammar either. The grammar is there for the other times `[ASSUMPTION: no model was run]`.
- **K14 takes no mask,** and neither does the Q2 screen, whose candidates are the tokens near the best
  one: the best *allowed* token may not be among them. A sampler that applies the mask first therefore
  needs the logits of the full head on the host in every step of a constrained request.
- **That costs every step.** The full head takes 2.19 ms for three rows and the screen 1.25 ms
  `[MEASURED: M2_NOTES.md §8 at 3a718e6]`. On top come, for every row, a megabyte to read, 0.06 to
  0.09 ms, and the draw, 0.04 ms inside a string
  `[MEASURED-CPU: V2_GRAMMAR_CONSTRAINED.md §5.2, made-up logits in the host's memory]`.
- **Speculation must change no token** ([ADR-005](ADR-005-two-milestone-m1-m2-mtp-cuda-graph.md)). A
  draft is kept if it is the token the row gets, so the token of a row has to be a function of the row,
  its mask, the seed and the position, and of nothing else.

## Considered options

`p` is the distribution the request samples from without a grammar: after temperature, `min_p`, `top_k`
and `top_p`. `q` is the same over the allowed tokens only. `p(A)` is how much of `p` is allowed.

| Option | A token comes with | Why not |
|---|---|---|
| **Keep the first draw if it is allowed, else draw from the allowed tokens with a second variate** | `p(t) + (1 − p(A)) · q(t)` | **chosen** |
| Mask first, then sample | `q(t)` | every step needs the full head and the host's sampler, for the sake of the few whose token is refused. K14 and the screen could take masks (32 KB per row), but that is work on two kernels, and nobody has measured whether it pays |
| Second draw with the first variate | not `q` for the second draw | the first variate is known to point at a refused token, so the second draw would depend on where that one was. The test of the crate sees it: chi² is 8 to 260 times what it may be (ten cases, eight seeds each) |
| Draw from `p` until a token is allowed | `p(t)` over `p(A)` | there may be no end: `min_p` and `top_p` can leave no allowed token at all |
| Take the best allowed token instead | — | it is another distribution: at temperature 1 the text would be greedy wherever the model strays |

## Decision details

**How far it is from masking first.** The two distributions differ by `p(A) · d`, where `d` is the
distance (total variation) between the allowed part of `p` and `q`. They are **the same**

- at temperature 0: the best token of all, if it is allowed, is the best allowed one;
- if nothing is cut off (`min_p` 0, `top_p` 1, `top_k` 0);
- if only `min_p` cuts, and the best token of all is allowed. The server's defaults are such: temperature
  1, `min_p` 0.005.

Else they differ in the tail alone: which unlikely tokens stay depends on what the best one is. On made-up
rows of 300 tokens, a quarter of them allowed, the distance is 0.01 to 0.03 at temperature 0.7 and `min_p`
0.01 with the best token refused, at most 0.01 at `top_p` 0.9, 0.10 to 0.16 at `top_k` 12, and 0.04 to 0.11
at `top_k` 20, `top_p` 0.8 and `min_p` 0.02 together `[MEASURED-CPU: tests/candidates.rs]`.

**Rules for whoever implements it:**

- **The first draw is the step's own**, screen and K14 included. Bias and penalties act on the logits
  before both draws.
- **The mask is needed only where a token is refused.** Whether a token is allowed is a question of
  0.2 µs (`check_chain`). A mask depends on the text before its row and not on the logits, so it can be made
  while the device still computes them. When it is made changes no token.
- **A refused token ends the use of the step's rows behind it.** The row gets its second draw from the
  full head's logits, over the readout the trunk left, as after an overflow of the screen. Then the window
  is verified again. A row further on is looked at only if verification reaches it, and then its first
  draw is examined in the same way.
- **A stop token is a token like any other:** allowed where the text is complete, and else drawn again. So are
  the control tokens of a chat format, which divide an answer into reasoning, text and calls.
- **`ignore_eos` excludes a grammar.** An answer under one is over when it is complete, and there would be nothing
  left to allow. The engine refuses the two together, and so does the server, with 400. (2026-12-24: a prompt that the
  engine says itself, for `echo` with `logprobs`, is no grammar: behind it anything may come, so `ignore_eos` goes with it.)
- **No allowed token** at a position that is reached ends the request with an error. It never becomes a
  token, and never `stop`. It is the error of that request: the engine and the other requests go on. The server
  answers 400, since it is what the request asked for that the model cannot say.
- **Log-probabilities** stay those of the model, before the grammar, so a token the grammar insisted on
  can have a very low one.
- **Every site computes the same function.** `position + 2^63` changes the second word of the Philox
  counter and needs no other code. Another independent variate would serve as well, but it must be the
  same on the host, in the reference backend and in a kernel.

**Where it is.** The engine does this (`constraint.rs`, `engine/constraint.rs` and `engine/host.rs` in
`sparkplug-core`), with this second variate. V2_GRAMMAR_CONSTRAINED.md §7.2 follows a step
through it.

**Tests.** `tests/candidates.rs` in `sparkplug-grammar` draws 60,000 tokens for each of ten cases and
compares how often each came with `p(t) + (1 − p(A)) · q(t)`, and checks the distance to `q` against the
formula above. It does the same with the first variate used twice, which must fail. On the engine, test C-1
works out every token of an answer again from the logits of its row, and others show that an answer under a
constraint is the same at every K and beside any neighbour.

## Consequences

- A constrained request keeps the screen, K14 and its place in a batch. Only a step with a refused token
  pays for the full head and the host.
- **A grammar that has nothing to object to changes nothing.** An answer that conforms anyway is the same,
  token for token, with `response_format` and without it (same prompt, same seed).
- The price is a distribution that is not quite `q` at `top_k`, at `top_p`, or where the best token is
  refused. What it keeps instead is what the model would have said.
- A model that keeps writing what the grammar refuses, say line breaks where the grammar wants a space,
  makes every such step expensive. The count of refused tokens (`EngineStats::redrawn`) belongs into
  `/metrics`, because it shows this. (2026-12-23: it is there since #112, as `sparkplug_constraint_redrawn_total`.)
- **On the device it stays like this.** The specification for K13 and K14 (V2_GRAMMAR_CONSTRAINED.md §8) makes the
  same two draws there: masking first would cost every constrained step about as much as a refusal does, and give
  other tokens for the same seed, except in the three cases above.

## Adversarial grill-me Q&A

**1. Why not sample from what was asked for, `q`?** Because "what was asked for" has no one meaning here.
OpenAI's API does not say in which order the grammar and `top_p` act. `p(t) + (1 − p(A)) · q(t)` is `q` in
the cases that matter most (temperature 0, and the server's defaults as long as the model's favourite is
allowed), and elsewhere it stays closer to the model.

**2. Is a second draw not a trick to favour some tokens?** No token is favoured beyond the formula. The
second variate is independent of the first, so given that the first token is refused, the second is
distributed as `q`. The test measures exactly this, and notices if the variates are not independent.

**3. A window of three rows, and the token of the first is refused. What of the other two?** They were
computed for a text that will not be. Verification stops at the first row whose token is not the next
draft, so nothing they say is emitted.

**4. Can the first draw be allowed and still be wrong for the text as a whole?** No. The grammar has no
dead ends (`is_free_of_dead_ends`), except for an undecided `oneOf`, so whatever is
allowed can be completed. (2026-12-23: thousands of alternatives are an exception as well.) Where that does not
hold, the request can end with an error, and the server refuses such a schema before it starts, with the keyword
and its place. What is left are models that have no token for a text that conforms, such as one for a digit.

**5. What if the answer runs into `max_tokens`?** Then it is cut, and `finish_reason` is `length`, as with
OpenAI. A grammar does not make a text shorter.

**6. Why does the mask not decide about `top_k: 1`?** It does, by itself: both draws then take the best
token, so the result is the best allowed one, as at temperature 0.
