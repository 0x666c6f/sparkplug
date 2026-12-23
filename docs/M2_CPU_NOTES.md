# M2 implementation notes — the items that need no GPU

Status of the work items of Milestone M2 ([ROADMAP.md](ROADMAP.md) §5) that can be developed on the
reference backend: items 1 (drafter program), 2 (speculation in the engine), 4 (Q2 screen in the step,
with its audit), 5 (host sampler) and 11 (golden corpus and prompt renderer). Written on Spark A on
2026-12-21, on branch `feat/m2-mtp-speculation`. Same conventions as [M0_NOTES.md](M0_NOTES.md) and
[M1_NOTES.md](M1_NOTES.md): every number below was measured with the code of this branch unless it says
otherwise, and every deviation names the code that carries it.

**Merged into `main` on 2026-12-21.** Two things differed on `main` then from what this file says below:

- `run` and `bench` render their prompt through `sparkplug-server::template` (`MistralV15`, held to the
  T-TOK corpus in `tests/golden/ttok/`), which `main` already had. `sparkplug_core::chat` and its 47-case
  corpus (§7) stay, with their test, but the CLI does not call them: `--reasoning-effort none` still
  means no settings block, the bench prompts keep their lengths, and "What changes for `run` and
  `bench`" at the end of §7 does not apply.
- The reference K13 decodes the Q2 table of a read-only artifact once (`reference::Mem::memo`), not per
  launch (§4 item 11). With the screen on by default, the decode had taken a reference step of the tiny
  fixture from 0.40 ms to 2.09 ms `[MEASURED: bench --suite soak, test profile]`, which halved what the
  CLI's soak test gets through in its six seconds; it is 0.43 ms now. What K13 computes is unchanged.

Most of the device work that §5 lists was done on `main` after this file was written, and is
recorded in [M2_NOTES.md](M2_NOTES.md):

- 408e7b2: K02 `PAIR`, K11's offset and packed norms, K14 keeping the head's flags, the shadow
  backend, and `DeviceCaps` in place of the M1 gate;
- 5b86c77: K14 draws at temperature > 0 (M2_NOTES.md §4);
- 0c38706: K13's `SCREEN` and `RESCORE` run on the device, and the CUDA backend reports
  `head_screen: true` (M2_NOTES.md §8).

The engine has moved on as well. Since c3aec67 a step program advances several slots, up to 16 today
(c533a09), and every one of them can speculate. Since c4dafdd the first decode step samples the first token.
Of M2's gates G-X1, G-D1, G-D2 and G-Q1 pass, and G-Q2 is owed (M2_NOTES.md §1). What follows describes the
branch.

**No GPU was used.** The GB10 was running the M1 performance benchmarks, so nothing here was executed
on a CUDA device: every engine test runs the reference backend on the tiny fixture, and the T-TOK test
(§7) reads the checkpoint's `tekken.json` on the CPU. **M2 was not finished and
none of its exit gates had been run.** What exists is the logic those gates exercise, proven on the
reference backend, and the list of what the CUDA kernels need before a device can run it (§5).

ROADMAP §9 puts all M2 work behind G-D0, which M1 had not passed then ([M1_NOTES.md](M1_NOTES.md) §1). These
items were started in parallel on the maintainer's instruction of 2026-12-21 because they need no GPU; the
ordering rule stands for everything that does.

## 1. Items

| # | Item | State | Test of the roadmap |
|---|---|---|---|
| 1 | Drafter program | written from the descriptions in ARCHITECTURE §9.1, WEIGHT_FORMAT §4.1 and `[STUDY §3.1]`, on the reference backend. **Not transcribed from the baseline's source**, whose tree this work was not allowed to read (§4 item 3) | P-12: not run (needs baseline dumps and a GPU) |
| 2 | Speculation in the engine | done on the reference backend | the logic of G-X1 passes on the tiny fixture (X-15); G-X1 itself is a real-model run: not run |
| 4 | Q2 screen in the step, with its audit | done on the reference backend | the logic of P-13 passes on the tiny fixture (Q-1…Q-7); P-13 itself: not run |
| 5 | Host sampler | done | H-1…H-7, 16 unit tests |
| 11 | Golden corpus and prompt renderer for conversations without tools | done: `ChatDialect::render`, 47 cases from `mistral_common` 2.0.0rc1 (§7) | the T-TOK subset passes, 47 / 47 |

## 2. What exists

### 2.1 Kernel operations (reference backend)

Three operations the drafter needs were missing from the kernel interface. They are new *values* of
existing fields; no struct of the ABI changed size or layout (`sparkplug-core/src/backend.rs`).

| Operation | Meaning | Code |
|---|---|---|
| `SPK_RN_PAIR` (16), with `SPK_RN_PLAIN` | K02 norms two plain inputs (`plain_in` with `weight_a`, `update` with `weight_b`) and stores them side by side: `out_a[r] = [norm_a(plain_in[r]) ‖ norm_b(update[r])]`, `2 · d_model` wide | `reference/k02.rs` |
| `SPK_DSA_PACKED_NORMS` (4), with `SPK_DSA_APPEND` | K11 reads its two indexer norms from the one `[2, d_model + idx_dim]` tensor of the MTP block (`MTP_IDX_NORMS`: weights `q ‖ k`, then biases `q ‖ k`) | `reference/k11.rs` |
| `SpkDsaIndexArgs.start_position` with `from_ctl != 0` | an offset added to `ctl->position` (the trunk passes 0; draft pass `j ≥ 1` runs at `position + j − 1`) | `reference/k11.rs` |

Two behaviours of existing operations were pinned down:

- K13 clears `SCREEN_OVERFLOW` when a screen starts and K14's verification keeps it
  (`reference/k13.rs`, `sampler::verify_commit`), so the flag describes the step that just ran.
- `SpkStepCtl::COMMIT_ROW_OFFSET` and `SpkStepCtl::window_id_offset(i)` name the two places inside the
  step control block that launches address directly: K01 reads the commit row there as a row index, and
  the draft head writes draft `i` into `window_ids[i]`.

### 2.2 The drafter's program (`sparkplug-models/src/hybrid.rs`)

The MTP block has its own KV layer behind the trunk's (`kv_layers = n_dsa + 1`) and no wide residual. A
drafter row at position `q` pairs the trunk's final hidden vector at `q` with the embedding of the token
at `q + 1`, and drafts the token at `q + 2`:

```
mtp_append   K01  embeddings of the paired tokens
             K02  PAIR: [norm_e(embedding) ‖ norm_h(hidden)]
             K03  eagle → h, the block's input
             K02  attention_norm
             K03  qkv
             K11  append: the MTP block's KV row and indexer key at q
mtp_attend   K03  wq_b ; K11 top-k ; K12 ; K03 o_proj, + h → r1
mtp_draft    K02  PAIR: [ffn_norm(r1) ‖ shortcut_moe_pre_norm(h)]
             K05, K03 latent_down, K08, K03 latent_up (+ r1), K03 ×2 the shared expert (+) → out
             K02  mtp_norm(out)
             K13  draft head over the shortlist, argmax → ctl->window_ids[1 + j]
```

The latent MoE is unpruned; its experts are MXFP4 in both recipes ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md)
§4.3). `out = (r1 + routed) + shared`. In the code `mtp_draft` is `mtp_ffn` and `mtp_head` now (5150fc1).

A decode step with a drafter (`BoundHybrid::emit_step`, `after_sampling`):

```
trunk over M = 1 + K rows → K13 → K14 SAMPLE
mtp_append, all M rows at ctl->position + r, paired with the sampled tokens
mtp_attend, all M rows                      (only when drafts are wanted)
K14 VERIFY                                  (advances the control block; sets commit_row)
K01 ×2  gather row commit_row of r1 and of h into one-row scratch
mtp_draft → draft 0
for j in 1 … n − 1:  mtp_append, mtp_attend, mtp_draft on one row at ctl->position + j − 1,
                     pairing the previous pass's normed output with the embedding of draft j − 1
```

`Drafter::Off` leaves the step exactly as in M1 (one K14 launch, SAMPLE | VERIFY). `Drafter::Track`
runs `mtp_append` only: the MTP block's KV rows stay whole while no draft is wanted (K = 0 imposed by
the batch policy, the end of the token budget, the end of the slot). `Drafter::Draft(n)` is the list
above. In launcher calls, against the 25 of a K = 0 step of the tiny fixture: a step with two drafts
is 66, with one draft 47, a `Track` step 32 — that is `21 + 19 · (n − 1)` calls of the drafter for n
drafts, 6 for `Track`, and one more for K14, which is two launches whenever a drafter runs (X-16 pins
these differences). On the real model's 396 launcher calls per K = 0 step
([M1_NOTES.md](M1_NOTES.md) §3) a step with two drafts would be 437 `[ESTIMATE: 396 + 41]`.

Prefill writes the drafter's rows too, for a request that speculates (`PrefillRows.mtp`): `mtp_append`
over each pass, row `r` paired with the next prompt token (the id buffer holds one id more than the
pass has rows). The last pass waits for the first token: `BoundArch::emit_first` runs its `mtp_append`
once that token exists, then K14's verification of the one row, `mtp_attend` and `mtp_draft` on the
last row, and the further drafts. (`emit_first` is gone since c4dafdd: prefill ends before the prompt's last
token, which is row 0 of the first decode step.)

### 2.3 Speculation in the engine (`sparkplug-core/src/engine/step.rs`)

- **Window.** `K = min(drafts at hand, K of the batch policy, tokens left − 1)`, or 0 when the slot has
  no room (`room_to_speculate`: `position + 2·K_max + 2 < capacity`). The control block is written by
  the host only when the window's shape changes.
- **Verification** is K14's (`sampler::verify_commit` on the reference backend): the leading rows whose
  draft equals the token sampled for it are kept; emission stops at the first stop token.
- **Commit.** `StatePool::commit(lease, &pre.window_ids[..n_emit], context_len)`: the tokens fed to the
  kept rows join the slot's history. A grid position `P` inside the commit stores its GDP checkpoint
  from the ring entry that row `P − 1 − position` wrote.
- **Rollback** is what the commit does not do: `context_len` and `ring_base` do not reach the rows after
  the commit row; their KV rows and ring entries are overwritten when those positions are computed again.
- **Randomness** is keyed by `(seed, position)` (Philox), so the token sampled at a position does not
  depend on the window that computed it.
- **Policy.** `drafts_for_batch` (2026-12-22; before, K = 0 above 2 slots): programs of up to 3 decoding
  slots make K drafts for each, larger ones one ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md)). That is the
  rule for a fixed K; `serve` has the engine pick K for each program (`--k-policy auto`).
  `ArchSpec.max_k` is 2 for an artifact with a drafter
  (`WindowLimits::V1`); `--mtp-k` above 2 binds the artifact with longer windows (`arch_with_window`).
- **Where it runs.** On this branch `Runner::start` allows K > 0 and the screen only when
  `backend.caps().is_reference`, and a CUDA device runs M1's program: K = 0, full head (§5). On `main`
  `DeviceCaps::mtp_drafter` and `DeviceCaps::head_screen` decide, and the CUDA backend has both (408e7b2,
  0c38706).

### 2.4 The Q2 screen and its audit

`HeadMode::{Full, Screen, Audit}`; `BoundArch::enable_screen(margin, cap)` turns the screen on at
start-up when the artifact has the screen tensors and `EngineConfig.head.screen` is set.

- A request is **screened** when K14 samples it (§2.5) and the screen is on. Its steps run
  `HeadMode::Screen`: K13 `SCREEN | RESCORE` with `min_rank = 16`, then K14 from the candidates.
- **Overflow.** A step whose screen kept more than `cap` candidates (`SCREEN_OVERFLOW`) in a row it
  emits (rows `0 ..= commit_row`; refined on `main`, [M2_NOTES.md](M2_NOTES.md) §8) is finished
  from the full head: the control block is put back as the step found it, the head runs again in full
  over the final hidden vectors the trunk left (`StepPart::HeadOnly`), the host samples its logits, and
  verification and the drafter follow as for any host-sampled step.
- **Audit.** With `head.audit_every = N`, every N-th screened step runs `HeadMode::Audit`: K13
  `FULL | SCREEN | RESCORE` in one launch. The host samples the full logits of the emitted rows and
  compares with what K14 emitted (`Runner::audit_disagrees`). A disagreement is counted, and the step is
  finished from the full logits it already has (§4 item 7). (Since 487c11b N is 128 by default; before, no step
  was audited unless one asked for it.)
- Telemetry: `head_steps_total{mode}`, `head_rescore_candidates_total`,
  `head_screen_fallback_total{reason="overflow"|"audit"}`, `head_audits_total`,
  `head_audit_disagreements_total`.

### 2.5 The host sampler (`sparkplug-core/src/sampler.rs`)

- One definition of sampling for both sites, `sample_candidates`: with weights
  `w = exp((logit − logit_max) / T)`, `min_p` keeps `w ≥ min_p`, `top_k` the first k of those, `top_p`
  the shortest prefix whose share of the kept weight reaches `top_p`; then an inverse-CDF draw with the
  Philox variate of `(seed, position)`. Temperature 0 is the argmax, ties to the lower id.
  `sample_logits` is the same over a full row.
- `HostSampler`, in this order: logit bias; repetition penalty over the tokens of the prompt and the
  emitted ones (a positive logit is divided, the others multiplied); frequency and presence penalties
  over the emitted tokens; then the definition above. Temperature above 1 is allowed.
- Under speculation it samples every row of a window; a row counts the tokens sampled for the rows
  before it as emitted, so penalties give the same tokens at every K.
- Log-probabilities are the model's: the log-softmax of the raw logits, one `TokenLogprobs` per emitted
  token with its top-N.
- **Sites** (`Runner::admit`): K14 samples a request when `SamplingParams::in_graph` holds (temperature
  0, or 0 < temperature ≤ 1 with `min_p ≥ 0.005`; no logprobs, bias or penalties) and it is greedy or
  the backend draws in the graph (until 5b86c77 only with the screen on). Everything else is the host's, from
  the full logits, as a split step: `TargetOnly`, the host's samples written to `outputs.sampled`, then
  `DraftOnly`.

## 3. Tests

All on the reference backend, tiny fixture (2 blocks, `d_model` 64, vocabulary 512, both recipes where
it matters). `cargo test --workspace`: every suite passes at the head of the branch.

| Suite | Tests | What it shows |
|---|---|---|
| `sparkplug-core` `reference::tests` | 6 new | PAIR equals two plain norms side by side; packed norms and an offset from the control block address the same row as the trunk's form; K01 gathers the commit row of scratch rows; the draft head writes its draft into the window; the screen keeps the margin, rescores exactly and flags an overflow per step; K14 samples a window, then verifies it in a later launch |
| `sparkplug-core` `sampler::tests` | 16 | the definition of §2.5: candidates ≡ full row, `min_p`/`top_k`/`top_p` supports, seeds, penalties, bias, windows of rows, `verify_commit` |
| `sparkplug-models` `tests/speculation.rs` | X-1…X-16 | below |
| `sparkplug-models` `tests/sampling.rs` | H-1…H-7 | logprobs and their independence of K; logit bias; penalties at every K; temperature above 1; the sampler site per parameter set |
| `sparkplug-core` `chat::tests` | 7 | the renderer's rules of §7 on a byte tokenizer, without the real vocabulary |
| `sparkplug-format` `tests/tok_golden.rs` | T-TOK subset | the 47 cases of the golden corpus (§7) |
| `sparkplug-models` `tests/screen.rs` | Q-1…Q-7 | screen ≡ full head on long runs for both recipes; a screen of few candidates audited exact; sampling from candidates ≡ host sampling; overflow fallback; the audit finds and repairs a lossy screen; audit every N-th step; screened windows leave the slot the full head leaves |

The speculation tests compare every run with the same request at K = 0. The tiny fixture's drafter has
random weights and drafts the right token about 1 time in 100 `[MEASURED: a probe, since removed]`, so
most tests script the drafts through a hook that rewrites what the draft head wrote
(`tests/common/mod.rs`, `DraftScript`: `Right`, `Wrong`, `Natural`).

| Test | Claim |
|---|---|
| X-1 | K = 1 and K = 2 emit the tokens of K = 0 with the drafter's own drafts; both recipes; prompts on either side of the checkpoint grid |
| X-2 | scripted drafts — all right, all wrong, mixed — never change the tokens |
| X-3 | after every step the slot's history is the prompt plus the emitted tokens that were fed back |
| X-4 | rolled-back rows leave no trace: KV rows, indexer keys and GDP state equal a run that never drafted a wrong token |
| X-5 | the drafter's KV rows written by prefill, by the first token and by windows are the same bytes as one prefill of the whole conversation writes |
| X-6 | a window across the checkpoint grid stores the state of the grid position |
| X-7, X-8, X-9 | a stop token inside a window, the token budget, and the end of the slot's capacity end a request where K = 0 ends it |
| X-10 | a request cancelled between windows leaves a slot the conversation continues from |
| X-11 | speculation and the prefix cache compose in both directions |
| X-12 | seeded sampling gives the same tokens at every K |
| X-13, X-14 | two slots speculate side by side; beyond two the drafter only kept its KV rows, and speculation resumed when the batch shrank (since c3aec67 X-14 shows that every batch size speculates) |
| X-15 | **G-X1 as written, on the tiny fixture**: temperature 0, full head, K = 2 against K = 0 on 32 prompts × 256 tokens, once with the drafter's own drafts and once with scripted drafts of every outcome. 8,192 tokens equal in each; the scripted runs commit more than 1.5 tokens per step |
| X-16 | the launcher calls the drafter adds to a program: 21 for the first draft, 19 for each further one, 6 to keep its KV rows only, and a second K14 launch |

Screen facts on the tiny fixture. At the recipe's margin of 10.0 every one of the 512 tokens is a
candidate (Q-1 asserts 512 per step), so the default screen is trivially exact there; the tests that
mean to test a screen tighten the margin. At 2.0, between 16 and 200 candidates per step and no
disagreement in 199 audited steps, both recipes (Q-2). A probe over 200 tokens, since removed, gave
`[MEASURED]`: about 427 candidates per row at margin 4.0, 90 at 2.0, 20 at 1.0, all exact over the
run; at 0.5 and below the screen is down to its floor of 16 and loses tokens (first at token 25 with
W25, 117 with MXFP4). Q-5 uses margin 0.0 on purpose.

**What a device runs is unchanged.** The launcher calls of three K = 0 requests on both recipes
(greedy, logprobs through the host sampler, a continuation from the prefix cache; 1,436 calls with
their arguments) were dumped from this branch and from its base `2517d54` and compared line by line,
each integer of six digits or more — the addresses — replaced by its order of appearance in its line:
no line differs and the tokens are equal `[MEASURED: a probe run on both trees, not kept]`. The
comparison is per line, so it does not prove that an address means the same buffer in two different
calls; the equal tokens cover that. With `Drafter::Off` and the full head the program is M1's.

One mutation was run by hand: with the within-window penalty accounting of `HostSampler::sample`
disabled, H-4 and H-5 fail.

## 4. Deviations and decisions

Each of these is a choice made here that the documents did not make, or made differently. The ones
marked **decision wanted** change what a user or the CUDA work sees.

1. **Reference backend only** (`Runner::start`, `m2`). The switch is `DeviceCaps.is_reference` because
   adding a capability to `DeviceCaps` would have meant editing `sparkplug-cuda`, which this work did
   not touch. When the kernels of §5 exist the switch becomes two capabilities (drafter, screen).
   408e7b2 did that: `DeviceCaps::mtp_drafter` and `head_screen`.
2. **Side effects that reach a CUDA build after a merge**, although the device still runs K = 0:
   `StateGeometry.kv_layers` is `n_dsa + 1` for an artifact with a drafter (9 at model geometry, as
   ARCHITECTURE §3.2 specifies; the KV arena grows from 5,280 to 5,940 B per token); `ArchSpec.max_k`
   is 2, so `max_step_rows` is 3 and the logits scratch holds three rows (3.15 MB instead of 1.05 MB
   at model geometry); scratch gains `mtp_row`, `mtp_logits` and, with the screen tensors, `cand_ids` and
   `cand_logits`; the id buffer is one id longer.
3. **The drafter is not a transcription.** ROADMAP item 1 asks for the input pairing and the norm
   pairing "transcribed from the baseline". The baseline's source tree
   was not available to this work, so the program implements what the documents say of it:
   ARCHITECTURE §9.1, WEIGHT_FORMAT §4.1 and the study (`[STUDY §3.1, §3.4]`).

   What the study states and the program does: the block's input is `eagle` over the concatenation of
   the token embedding and the trunk's hidden vector, each RMS-normed, the embedding first; in the
   first draft pass the attention runs over all rows of the window and the FFN only on the last
   accepted row; each further draft is one more pass of the same block on one row; drafts are the
   greedy argmax over the shortlist; the experts are MXFP4, top-10, unpruned.

   What neither says, each an `[ASSUMPTION]` that only P-12 can confirm:
   - the row at position `q` pairs the hidden vector at `q` with the token at `q + 1` (the token
     sampled from that row), and the hidden vector is the trunk's final one — what the LM head reads,
     after the final norm;
   - a draft pass `j ≥ 1` pairs the previous pass's block output with the embedding of draft
     `j − 1`, and appends its own KV row before attending. As first built the output was paired
     before `mtp_norm`; the first device runs (commit 408e7b2, [M2_NOTES.md](M2_NOTES.md) §3)
     measured both on the real model and the output after `mtp_norm` — what the draft head read —
     is accepted more often at the second position on every one of 18 prompts, so that is what the
     program pairs now;
   - `attention_norm`, `ffn_norm` and `shortcut_moe_pre_norm` are the baseline's `input_layernorm`,
     `post_attention_layernorm` (on attention + block input) and `shortcut_norm` (on the block input),
     as WEIGHT_FORMAT §4.1 infers from the names;
   - the block's output is `r1 + routed + shared`, summed as `(r1 + routed) + shared`: the other
     association differs in the last bit of BF16.

   The drafter always proposes as many drafts as the next step can verify. ARCHITECTURE §9.3 speaks of
   a draft "cut when its probability falls under the threshold"; no threshold is specified anywhere,
   the study knows none, and none is implemented. (Since ba361fc `--k-policy auto` weighs the probability of
   each draft when it picks K. There is still no threshold.)
4. **Order of a step.** ARCHITECTURE §9.1 had K14 sample and verify, then the drafter. As built the
   drafter's pass over the window runs between K14 SAMPLE and K14 VERIFY, because K11 addresses its
   rows from `ctl->position` and verification moves it. The documented order needs K11 to read
   `prev_position` instead; nothing else. Consequence: a host-sampled step with a drafter is verified
   by the K14 launch inside `DraftOnly`, not on the CPU as §9.3 had it; without a drafter the host
   verifies, as in M1.
5. **The commit row is gathered, not selected.** The documents planned `row_sel = SPK_ROWS_COMMIT` for
   the drafter's kernels. K02 and K06–K08 have no `row_sel`, and the passes for drafts 1… are one-row
   passes anyway, so the commit row's two vectors are gathered once (K01 with a scratch table and
   `ids` pointing at `ctl->commit_row`) and every draft pass is the same one-row program.
   `next_drafts` is unused: the draft head writes into `window_ids`.
6. **`top_p` is measured over what `min_p` and `top_k` keep — a change of the sampler's definition.**
   CUDA_KERNELS K14 reads "softmax over the candidates, then `min_p`, `top_k`, `top_p`, renormalise",
   and the sampler of the base commit took that literally: probabilities normalised over all the
   candidates, and `top_p` cutting where their running sum reached it. Then the cut-off of `top_p`
   depends on the candidate list, and the screen's exactness argument (ARCHITECTURE §9.3) does not hold
   for `top_p < 1`. With the definition of §2.5 a candidate list that holds every token `min_p` keeps
   samples bit for bit what the full vocabulary samples (Q-3).
   **What changes for a user, on every backend** (the host sampler is the same code): a request with
   `top_p < 1` together with `min_p > 0` or `top_k > 0` can sample other tokens than before, because
   `top_p` now cuts within the tokens those two keep. With `top_p` alone, or without it, the two
   definitions are the same function (computed in a different order of floating-point operations).
   **Decision wanted** if the baseline's sampler orders these differently `[ASSUMPTION: it applies
   `min_p`, then `top_k`, then `top_p`, each on the distribution the previous one left]`.
7. **The audit repairs.** The documents describe `--head-audit` as recording whether the emitted token
   would have changed. As built a disagreeing step is also finished from the full logits, so an audited
   step never emits a token the full head would not have (Q-5). The baseline, too, "falls back to the
   full head if an audit records a miss" `[STUDY §3.4]`; whether for that step or for good, the study
   does not say. **Decision wanted**: recording only is a one-line change in `Runner::graph_sampled`.
8. **K14 does not draw from full logits** (CUDA_KERNELS K14). Hence the first token of a non-greedy
   request, which comes from the prefill's full head, is sampled on the host, and so is every fallback
   step. On the reference backend without the screen, a non-greedy request is now host-sampled
   throughout; before this branch the reference K14 drew from the full logits. The site moved, not the
   function: both call `sample_candidates` with the same seed and positions. (Since 5b86c77 K14 draws from the
   full logits too, and since c4dafdd the first token is the first decode step's.)
9. **Penalties** `[ASSUMPTION]`: the order of §2.5, repetition penalty over prompt and emitted tokens,
   frequency and presence over emitted tokens only. Not checked against the baseline's sampler.
10. **The audit counter is the engine's**, not a request's: `audit_every = N` audits every N-th
    screened step whatever request it belongs to (Q-6). An audit step that overflows is not counted as
    audited; the next screened step is audited instead. (Since c3aec67 it counts: the next audit comes N
    screened steps later.)
11. **A reference run screens by default.** `EngineConfig.head.screen` defaults to on, so
    `--backend reference` now uses the screen when the artifact has one. The reference K13 decodes the
    whole Q2 matrix per launch (3.2 GB of f32 at model geometry `[ESTIMATE: 262,144 × 3,072 × 4 B]`):
    pass `--no-head-screen` for a reference run of the real artifact. (On `main` the decode looks
    each code up in its row's four values instead of converting every code, [M2_NOTES.md](M2_NOTES.md) §8.)
12. **Test rig defaults**: `default_k: 0` and `head.screen: false` (`tests/common/mod.rs`), so the
    suites that existed keep testing what they tested; the new suites opt in.
13. `HybridArch` gained two public fields, `mtp` and `screen`; `Sampler::sample` takes a `History`
    (prompt and emitted tokens) instead of a token slice; `testing::InterposedBackend` has an `after`
    hook, which is what scripts the drafts.

## 5. What a CUDA device needs

Read from the kernel sources of `sparkplug-cuda` as they are on this branch's base; nothing was run
`[UNVERIFIED]`.

| Where | What | State of the M1 kernel |
|---|---|---|
| `sparkplug_cuda.h`, `build.rs` | `SPK_RN_PAIR = 16`, `SPK_DSA_PACKED_NORMS = 4` | absent |
| K02 | `PLAIN` with `PAIR` | **the bit is ignored silently**: the launcher reduces any `PLAIN` call to the single norm |
| K11 | `start_position` as an offset when `from_ctl != 0`; `SPK_DSA_PACKED_NORMS` | **both ignored silently** (`dsa_base`; the bias is read `d_model` after the weight) |
| K13 | `SCREEN`, `RESCORE`; `SCREEN_OVERFLOW` assigned per step, `cand_count[r]`; `FULL`, `SCREEN` and `RESCORE` in one call for the audit | returns `SPK_E_UNSUPPORTED` (M2 work already listed) |
| K13 | the draft head: `FULL` with `ARGMAX` through a shortlist, one row, no control block, `argmax_out` inside the control block | runs as it is, by reading |
| K14 | verification keeps `SCREEN_OVERFLOW` | keeps `NUMERIC_FAULT` only |
| K14 | SAMPLE and VERIFY as separate launches; `sampled` written by the host in between for host-sampled steps; the first token sampled into the id buffer | the two operations are already separate |
| K14 | draws at temperature > 0 from the candidates, by `sampler::sample_candidates` | greedy only (`in_graph_stochastic = false`) |
| K01 | a scratch table of M rows as `table`, `ids` inside the control block | runs as it is, by reading |
| K05 | no control block (the drafter's routes are not counted) | guarded |
| `shadow.rs` | the output range of a PAIR launch; the K11 base with an offset | to add |
| engine | `Runner::start`: replace `is_reference` by capabilities | — |

Because K02 and K11 ignore the new bits instead of refusing them, the engine must not let a device
run the drafter's program before those kernels change: that is what the switch of §4 item 1 guaranteed
until 408e7b2 changed them.

The step graph (items 3, 3a, 3b) is untouched. What it will capture is what `emit_step` emits for
`Whole`, `TargetOnly`, `DraftOnly` and `HeadOnly`; a host-sampled step needs the host to write
`outputs.sampled` between its two graphs.

## 6. Not done

On this branch. On `main` G-X1 has passed since, the CLI passes `--mtp-k` (2 by default) and `--head-audit` to
the engine (`--head-margin` and `--head-cap` do not exist), and the server renders conversations with
`sparkplug-server::template`. The drafter is still not confirmed against the baseline (ROADMAP §8).

- P-12, P-13 and G-X1 on the real model; any CUDA kernel; any timing.
- Confirmation of the drafter against the baseline (§4 item 3).
- Roadmap items 3, 3a, 3b, 6–10 and 12–14.
- The CLI still builds the engine with `default_k: 0` and sets only `head.screen`
  (`sparkplug-cli/src/model.rs`): `run` and `serve` do not speculate, and `--head-margin`, `--head-cap`
  and `--head-audit` do not reach the engine, until their owner wires them. A request that carries its
  own K does speculate on the reference backend.
- Item 12: the server does not render yet (`/v1/chat/completions` still answers that generation over
  HTTP arrives later); mapping the request's fields onto `chat::Conversation` is its job (§7).
- Tools: tool rendering and the rest of the golden corpus are M3 item 2.
- Known limits of what was built:
  - only a request that speculates writes the MTP block's KV rows. So a speculating request reuses nothing
    that only K = 0 requests have written: it computes that part of its prompt again;
  - the tiny fixture cannot say anything about acceptance rates;
  - `read_logits` checks every logit it hands to the host sampler for finiteness on the host.

## 7. Prompt rendering without tools (item 11)

**What exists.** `sparkplug_core::chat`: `ChatDialect::render(tokenizer, &Conversation)` with
`Conversation { messages, reasoning_effort }` and `ChatMessage { role, content, reasoning, prefix }`
(roles system, user, assistant; text parts already concatenated). It ports the three stages
`MistralTokenizer.encode_chat_completion` runs — normalisation, validation, encoding — as the module's
header lists them; `RenderError` names each refusal. `run` and `bench` render through it
(`sparkplug-cli/src/chat.rs`); the server does not render yet (item 12). On `main` all three use
`sparkplug-server::template`.

**The corpus.** `tools/tok_golden.py` renders 47 requests with `mistral_common` 2.0.0rc1 and the
checkpoint's `tekken.json` (read only), and writes their token ids or refusals to
`crates/sparkplug-format/tests/data/tok_golden_v15.json`: settings absent, each accepted and two
refused values; one and two system messages, a system message between turns, one alone, empty, in
parts; multi-turn; consecutive messages of one role; text parts; reasoning in every position; prefix
messages; every structural refusal; markup typed as text; whitespace, Unicode, code and a long
message. `mistral_common` was installed for this in a virtual environment under `/tmp`, not in the
repository. `tests/tok_golden.rs` (T-TOK, the subset without tools) reproduces all 47
`[MEASURED: cargo test -p sparkplug-format --test tok_golden]`. Without `tekken.json` it checks only
the corpus's shape, like the other tests of the real tokenizer. Two mutations were run by hand: joining
merged user messages with `"\n"`, and stripping a prefix that holds reasoning. They fail 3 and 1 cases.

**What the corpus decided**, against or beyond API_AND_CLI §6.4:

1. **The default reasoning effort is applied.** A request without `reasoning_effort` gets
   `[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]` (the `model_settings_builder` of
   `tekken.json`). The settings go before the first user message's `[INST]`, and nowhere if no message
   is a user's.
2. **`"none"` is refused.** The tokenizer accepts `low`, `high` and `max` only; `none` and `medium`
   raise `InvalidRequestException`. API_AND_CLI lists `none` for `reasoning_effort`,
   `--reasoning-effort` and `--default-reasoning-effort`. As built, `sparkplug run --reasoning-effort none`
   exits with a usage error (before this branch it omitted the settings block, a prompt
   `mistral_common` never produces). **Decision wanted**: drop `none` from the API and the CLI, or
   define it as something `mistral_common` does not render. (On `main` it stays and means no settings block.)
3. **Merging.** Consecutive user messages, and consecutive assistant messages, become one: texts joined
   with `"\n\n"`, empty ones skipped. Consecutive system messages stay separate blocks. An assistant's
   reasoning is `[THINK] … [/THINK]` before its text, with no separator after it.
4. **Prefix.** Only trailing spaces are stripped (not tabs or newlines), and only when the merged
   message is plain text: a prefix that carries reasoning keeps its spaces. A prefix that is not the
   last message is refused. OpenAI's format has no `prefix`; the corpus sets it on the message.
5. **Structure.** Refused: no message; one assistant message alone (also after merging); an assistant
   message last unless it is a prefix; a system message right after an assistant message; an assistant
   message with neither content nor reasoning. Accepted: an assistant message first (rendered
   `<s> text </s>` with no `[INST]` before it), an empty user message, and a system message last.

**What changes for `run` and `bench`.** Their prompts now carry the settings block whenever the
tokenizer has `[MODEL_SETTINGS]`. On the real artifact a `bench` prompt grows by the block
(`[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]`, 12 tokens `[MEASURED: mistral_common]`). That is what `mistral_common` renders for a request
without `reasoning_effort`, and so what the baseline's server renders `[ASSUMPTION: it renders through
`encode_chat_completion`]`. Prefill and TTFT figures measured
before this branch used the shorter prompt. The tiny fixture's tokenizer has no `[MODEL_SETTINGS]`, so
its prompts do not change.

