# Offline quality scoreboard fixtures

The scoreboard checks normalized data for the Pilot 22 CPU screen. Every scoring entry point
returns conditional fixture arithmetic and marks its results ineligible for live claims. Run the
fixtures from the repository root.

```sh
python3 -EsB tools/sparkplug-eval/tests/test_quality_scoreboard.py -v
```

The Python module accepts JSON-shaped dictionaries. The fixture builders in the test file give
complete examples for the decode, cold prefill, task, and legacy lanes. The fixtures use synthetic
requests, scores and grades. The installed shortlist digest comes from the existing artifact
attestation. The public prefix digest is recomputed from 44,800 little-endian u32 IDs.

## Freeze before capture

Use schema 2. Freeze the manifest and record the SHA-256 from `digest(manifest)` independently before
capture. It hashes sorted-key, compact JSON with Python's default ASCII escaping. An arm repeats the
pin, executable and source tree plus the observed common settings and unique process namespace.
Common settings name the artifact payload and index, shortlist size and ordered-ID digest, tokenizer,
client, grader, environment, clock, sampler, draft source, head, context and concurrency limits.
Supply the installed artifact attestation separately from the manifest and the observed arms. It binds
the payload and index digests, shortlist length, and ordered-ID digest even if both arms agree with
a bad manifest. The attestation must come from the verified artifact. The settings identity covers
the remaining effective parameters. A/A uses the same verified executable and tree. Source A/B
requires a different verified tree and executable plus the named change. Manifest metadata cannot
change the label. Use a new pin when controls or the workload change.

## Evidence joins

| Lane | Frozen plan | Normalized observations |
| --- | --- | --- |
| Decode | The canonical wave key is `epoch/cWIDTH/half/seed` and must match its typed fields. Matched mode requires both disjoint c8 halves to reconstruct the c16 roster for the same epoch and seed. Isolated mode is for fixture diagnostics. Streams name the case, prompt and rendered ID hashes, seed, expected cache counts and top-score count. | Each arm supplies every planned wave, every stream and its solo reference. Client and engine records carry case, wave, prompt identities, process, attempt, trace span and request. The engine terminal repeats the matching identity. Usage cache counts must agree with the restored position and fit within the shared prefix. Frozen and observed rendered input lengths must agree. Each wave fits the declared concurrency limit, and each input plus 256 output IDs fits the declared context limit. Client deliveries carry u32 IDs with client-clock timestamps. Engine steps give output position, K and the exact IDs for each emission count. Score records give position, chosen bits and ordered top IDs and score bits. Matched mode reports checked ID/score equality across comparable cohorts independently from the per-wave result. Missing comparable cohorts leave this check unknown. |
| Cold | Each case freezes input size, intended committed chunk lengths and its headline, tail or synthetic accounting lane. | Client, engine and terminal evidence use the same request join. Record usage and independent restore evidence, including shared and restored tokens. Give each case and arm a fresh cache namespace. The request service total and committed chunk durations include work before the final commit. Prefill parts give request-bound, unique span IDs and non-overlapping intervals relative to the engine request start. The process-clock request bounds establish normalized solo exclusivity. The joined terminal reconciles canonical totals and chunk ranges and durations. The tail lane requires an observed 8,192 row cap and the corresponding [8192] or [8192, 1] shape. A part before a cut consumes time and contributes zero committed rows. |
| Tasks | Predeclare each case, sandbox snapshot, family, variant and stratum. The sampling frame must establish family independence before capture. | Grade joins cover observed arm, case, family, variant, snapshot, attempt, input and tool set identities, resulting sandbox state and grader. The same input and snapshot cannot create multiple families. The statistical arithmetic is conditional on the declared frame. The ordered attempt history retains retries. Times use the arm's one clock from assignment after reset through the first correct grade or the terminal failure. Charge an explicit timeout, late grade, or incorrect case 300 s. Count explicit timeouts separately from late grades. |
| Historical G-Q1 | Identify the suite and optionally the control explicitly. | Require exactly one eligible legacy control and complete item joins by case and gold. Report only the historical numeric verdict here. The serving tool still owns legacy report validation. |

The full decode fixture uses five seeds and both c8 halves of the c16 set. Its clocks yield 1,275,000 µs
per wave. Coalescing two IDs into one delivery preserves the numerator. Each arithmetic comparison
uses one wave. A delivery window alone leaves cohort concurrency and the submission barrier
unverified. Changed-output arithmetic counts losses by declared family across four strata and
overall. A zero-loss endpoint below the strict bound meets its arithmetic threshold even when another
endpoint remains inconclusive. An observed loss yields a conditional failure regardless of the
historical p-value.

## Pilot 22 fixture decision table

| Case | Expected verdict | Fixture test |
| --- | --- | --- |
| Independently attested installed shortlist, 44,800 IDs | Matching payload, index and installed shortlist hashes pass. | `test_consistent_but_unattested_identity_and_missing_attestation` |
| One observed public prefix, both arms and manifest using that prefix, or missing attested shortlist digest | Reject before scoring. Report the missing field by name. Reject mutable manifests against the fixed external pin. | `test_same_size_public_prefix_cannot_replace_installed_shortlist`, `test_consistent_but_unattested_identity_and_missing_attestation`, `test_freeze_is_external_and_must_precede_capture` |
| Five seeds, c1 and both c8 halves plus c16, 1,275,000 µs per wave | Point target passes at 255, 2,040 and 4,080 numerator IDs. The first chunk can contain two copies of the same ID at two positions. | `test_exact_boundary_all_waves_and_both_halves`, `test_first_delivery_counts_all_ids_and_slowest_stream_sets_window` |
| Slow stream extends the window to 1,275,001 µs | Point target misses. Use the earliest first and latest last delivery on the client clock. | `test_first_delivery_counts_all_ids_and_slowest_stream_sets_window`, `test_one_microsecond_misses_and_one_solo_score_bit_fails_exactness` |
| Missing stream or terminal, wrong usage, emission count, finish, chunk-derived count, duplicate prompt or stale join | Invalidate the affected wave and withhold its rate. | `test_missing_request_and_duplicate_rendered_prompt`, `test_missing_completion_invalidates_whole_wave`, `test_terminal_usage_emission_and_finish_contradictions`, `test_wrong_chunk_derived_numerator_and_missing_cache`, `test_stale_terminal_and_swapped_engine_at_equal_counts` |
| Valid ledger reordered, or equal-count prompt, seed, wave or c8/c16 roster substitution | Permutation preserves results. Substitutions invalidate the pairing. | `test_keyed_permutation_and_observed_seed_or_prompt_substitution`, `test_same_prompt_and_seed_cannot_reuse_another_waves_attempt`, `test_matched_cohorts_require_same_roster_even_with_unique_prompts` |
| 5,959 rows in 595,900 µs and 8,138 in 813,800 µs, then 1 µs slower | Both row thresholds pass at equality and miss at +1 µs. The input-token threshold still passes at +1 µs. | `test_headline_row_thresholds_at_equality_and_one_microsecond_late` |
| 400,000 µs before commit, 27,000 µs queued, then 300,000 µs through commit | Charge 700,000 µs once for 5,959 rows. Row rate is about 8,512.857/s and input rate about 8,514.286/s. Both miss. Reject duplicate span identity and conflicting summary. | `test_700ms_includes_earlier_cut_once` |
| One-row hole or overlap at the same total, missing cache evidence or a positive shared or restored count against zero | Invalidate the cold verdict. | `test_row_hole_overlap_and_insufficient_tail_context`, `test_reported_zero_does_not_override_shared_prefix_or_missing_restore` |
| 8,193 and 8,194 input IDs | Commit 8,192 rows and 8,193 rows respectively. Only the second proves the observed 8,192+1 split and requires context of at least 8,195. | `test_8193_is_full_chunk_8194_is_full_chunk_and_tail`, `test_row_hole_overlap_and_insufficient_tail_context`, `test_headline_lengths_count_actual_rows` |
| Fast wrong, explicit timeout, late confirmation, recovery by 90 s | Keep four assignments. Charge the first three 300 s each. Count one timeout and one late grade. Recovery passes at 90 s with one retry. | `test_grade_denominator_timeout_late_confirmation_and_recovery`, `test_fast_incorrect_grade_charged_at_cap` |
| Changed grader, gold, attempt, or invalid control evidence | Invalidate the pairing with its field name. | `test_changed_gold_or_grader_invalidates_same_case_ids_and_grades`, `test_equal_count_grade_swaps_fail_the_attempt_join`, `test_failed_controls_and_unverified_grades_cannot_count_as_no_loss` |
| Two historical controls in either order and a saved legacy pass | Ambiguous with no new paired p-value. An explicitly pinned unique historical control can be evaluated arithmetically. | `test_ambiguous_baselines_in_either_order` |
| 289 to 285 correct, four losses and zero wins | Valid historical numerical pass with p=0.125. The changed-output verdict fails. | `test_four_losses_pass_legacy_numbers_but_fail_new_quality` |
| 458 zero-loss independent families in one stratum, 459 in the other three, then 459 throughout | Overall can pass while the 458 stratum remains inconclusive at 1.0004574665%. With 459 per stratum, every endpoint passes and each stratum bounds loss to 0.9982887366%. Variants count once per family. | `test_passing_overall_does_not_override_458_stratum_or_observed_loss`, `test_zero_loss_boundary_and_repeated_variants` |
| Positive net accuracy with one observed loss | Changed-output verdict fails even with two gains in another stratum. | `test_passing_overall_does_not_override_458_stratum_or_observed_loss` |
| Identical A/A and a signed-zero score mutation, or both arms missing scores | Intact A/A passes parity. A raw score-bit difference fails parity even when the point target passes. Missing scores make the evidence invalid. | `test_exact_boundary_all_waves_and_both_halves`, `test_aa_signed_zero_and_missing_evidence` |

## Bench HOLD witness regressions

| Witness | Fixture verdict | Test |
| --- | --- | --- |
| Serialized c16 delivery windows in one declared seed block | 4,080 IDs over 1,275,000 µs survives as arithmetic. Live eligibility stays false without barrier, occupancy and schedule evidence. | `test_serial_c16_arithmetic_cannot_qualify_a_barrier_wave` |
| Warm usage claims 12 cached tokens with zero restored and shared tokens | Reject contradictory or missing restore evidence. | `test_warm_decode_cannot_claim_unrestored_tokens` |
| Emission counts [1,255], a delivered ID of 2³², or disagreement between engine and delivery IDs | Reject each even when totals agree. | `test_fixed_total_cannot_hide_impossible_emissions_or_non_u32_id` |
| A token differs across cohorts despite identical arms and local solos | Checked cross-cohort ID/score equality fails. The separate within-wave arithmetic can still agree. | `test_identical_local_solos_cannot_hide_cross_cohort_divergence` |
| Two resident cold requests overlap on the same process clock | Reject even with valid per-request terminal totals. | `test_simultaneous_cold_solo_records_fail_with_correct_terminal_summaries` |
| Cold terminal total or chunks disagree, or a claimed 8,192-cap tail lacks the observed split and cap | Reject the conflicting authority, cap or shape. | `test_authoritative_cold_terminal_and_8192_cap_disagree_with_wrapper` |
| One observed task input differs from its plan or grade across otherwise distinct families | Invalidate the affected pairing. | `test_distinct_families_do_not_excuse_wrong_observed_task_input` |
| 1,836 declared labels alias four actual input/snapshot pairs | Reject aliases. Distinct labels and unique inputs alone leave family independence unverified. | `test_family_aliases_cannot_turn_four_inputs_into_1836` |

## Follow-up control regressions

| Witness | Fixture verdict | Test |
| --- | --- | --- |
| Matched decode roster exceeds declared concurrency or the prompt and output exceed context | Reject the impossible declared control before reporting arithmetic. Actual concurrency still needs independent evidence. | `test_matched_decode_must_fit_frozen_concurrency_and_context` |
| An extra manifest note is the sole difference between arms labeled A/B | Identical tree and executable identify A/A. Reject the conflicting A/B label. | `test_extra_build_metadata_cannot_disguise_a_a_as_source_a_b` |
| The wave key says c16, another epoch and another seed while typed fields say c1, epoch 1 and seed 42 | Reject even when both observations use the same contradictory key. | `test_wave_key_must_match_frozen_typed_identity` |
| Matched c16 with 512 input IDs and context 768 claims a 513-token shared prefix, or claims to restore all 512 input tokens | Require restored tokens ≤ shared prefix ≤ joined input length. Restore stops before the last prompt token because it supplies logits. A 512-token prefix is valid with 511 or 12 restored tokens. Its arithmetic remains ineligible for a live claim. | `test_matched_decode_cache_prefix_fits_joined_input` |
| A one-token input has a one-token shared prefix | Allow zero restored tokens. Reject one restored token. | `test_one_token_decode_input_cannot_restore_any_tokens` |

## Evidence still needed for a live comparison

A signed-off manifest and an adapter still need to join the actual build, artifact and client
identities to full wave and per-attempt captures. The adapter must supply raw delivery IDs and
endpoints, engine emissions and terminal records, independent restore evidence, matched solo scores
and applicable state parity. It also must supply committed cold traces, validated timing attribution,
and sandbox state and grader evidence against the independent family frame. The synthetic 700 ms
cut is an accounting check. The resident solo headline needs its own real committed-chunk evidence.

A live verifier still requires independently authenticated barrier submissions, actual lane occupancy
and the complete planned seed and phase schedule. It also needs authenticated artifact data,
process clocks and cache isolation, canonical accumulated cold service, full applicable parity and
the independent family frame. The normalized input cannot establish those facts. The fixture API
has no live eligibility override.
