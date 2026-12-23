"""The K-step rollout that the HASS trainer learns from is the engine's draft chain (ADR-013 §2.1, §2.3).

Runs with both pytest and python3 -m unittest, on the CPU. Without PyTorch every test here is skipped.
Verifies:
  1. draft_rollout drafts what sparkplug_eagle3::forward::draft drafts, token for token (GOLDEN).
  2. A chain uses nothing that the engine does not have when it drafts, and its loss reaches back through it.
  3. The loss, val_alpha and E[L] are what a count chain by chain gives, whatever the padding.
  4. The loss over a shortlist head leaves out the teacher's tokens that have no row there.
  5. train(), from shards to the exported file, learns a trunk that only the engine's pairing gives away.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

TOOL_DIR = Path(__file__).resolve().parent
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))
os.environ.setdefault("OMP_NUM_THREADS", "1")  # Before torch loads: for such small models more threads only cost time.

from dataset import ShardWriter  # noqa: E402
from model import HAS_TORCH, Eagle3Arch, read_safetensors_header, round_bf16_np, unit_rms_bf16_np  # noqa: E402

if HAS_TORCH:
    import torch
    from model import Eagle3ThreeTapDrafter, FrozenTrunkHooks
    from train_hass import (
        HassConfig,
        draft_rollout,
        evaluate_hass,
        hass_unroll_step,
        judged,
        make_synthetic_batch,
        shares_of_step,
        topk_kl_and_ce_loss,
        train,
    )

K = 5

# What golden_rollout.rs prints with the crate at b2eba66bc: the drafts of forward.rs::draft on golden_case(). Line t is
# the chain that starts at row t of the trunk, each draft with its logit. In each of the 35 passes the best logit is at
# least 0.03 above the second.
GOLDEN = (
    ((43, 2.7513), (79, 1.5934), (16, 2.2703), (79, 2.1195), (61, 1.4419)),
    ((70, 2.0216), (31, 1.4398), (19, 1.9884), (76, 1.9272), (67, 1.9350)),
    ((94, 1.4589), (58, 1.4909), (16, 2.6952), (43, 1.6257), (55, 2.3270)),
    ((61, 2.0286), (67, 1.4916), (58, 1.9407), (1, 2.7074), (61, 1.8321)),
    ((1, 1.5857), (31, 2.6561), (58, 1.8549), (37, 1.5915), (1, 1.4771)),
    ((7, 1.7457), (67, 1.0773), (22, 1.8839), (37, 2.1507), (52, 2.1751)),
    ((58, 2.8553), (52, 2.4706), (46, 2.4042), (70, 1.5661), (67, 1.7225)),
)


def _draws(seed: int) -> Callable[..., "torch.Tensor"]:
    """BF16 values uniform in centre ± scale: SplitMix64 of the seed, the number of the call, and the index."""
    call = 0

    def draw(shape: Tuple[int, ...], centre: float, scale: float) -> "torch.Tensor":
        nonlocal call
        z = np.arange(math.prod(shape), dtype=np.uint64) + np.uint64((seed << 48 | call << 32) + 1)
        call += 1
        z = z * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        unit = (z >> np.uint64(40)).astype(np.float32) / np.float32(1 << 23) - np.float32(1)
        return torch.from_numpy(round_bf16_np(np.float32(centre) + np.float32(scale) * unit).reshape(shape))

    return draw


def golden_case() -> Tuple["Eagle3ThreeTapDrafter", "FrozenTrunkHooks", "torch.Tensor", "torch.Tensor"]:
    """A drafter, a trunk with a shortlist head, 12 tokens and their taps, drawn in the order of golden_rollout.rs."""
    a = Eagle3Arch.tiny()
    d, block = a.d_model, "mtp_layers.0."
    draw = _draws(268)

    def matrix(n: int, k: int, gain: float = 1.0) -> "torch.Tensor":
        return draw((n, k), 0.0, np.float32(gain) * np.sqrt(np.float32(3) / np.float32(k)))

    weights = {
        "mtp_fc_3tap.weight": matrix(d, 3 * d),
        "mtp_linear.weight": matrix(d, 2 * d),
        block + "attention.wq.weight": matrix(a.dsa_q, d),
        block + "attention.wk.weight": matrix(a.head_dim, d),
        block + "attention.wv.weight": matrix(a.head_dim, d),
        block + "attention.wo.weight": matrix(d, a.dsa_q),
        block + "gate.weight": matrix(a.experts, d),
        block + "routed_expert_down_proj.weight": matrix(a.k_lat, d),
        block + "routed_expert_up_proj.weight": matrix(d, a.k_lat, 0.25),
        block + "shared_experts.w1.weight": matrix(a.shared_hidden, d),
        block + "shared_experts.w2.weight": matrix(d, a.shared_hidden, 0.25),
    }
    for name, n in (
        ("mtp_norm_e", d),
        ("mtp_norm_h", d),
        (block + "attention_norm", d),
        (block + "ffn_norm", d),
        (block + "shortcut_moe_pre_norm", d),
        (block + "routed_expert_norm", a.k_lat),
        ("mtp_norm", d),
    ):
        weights[name] = draw((n,), 1.0, 0.25)
    model = Eagle3ThreeTapDrafter(a)
    model.load_state_dict(weights)

    router_bias = draw((a.experts,), 0.0, 0.25)
    expert_w1 = matrix(a.experts * a.n_mid, a.k_lat).reshape(a.experts, a.n_mid, a.k_lat)
    expert_w2 = matrix(a.experts * a.k_lat, a.n_mid).reshape(a.experts, a.k_lat, a.n_mid)
    hooks = FrozenTrunkHooks(
        embed=draw((a.vocab, d), 0.0, 1.75).to(torch.bfloat16),
        lm_head=matrix(a.shortlist, d),
        router_bias=router_bias,
        expert_w1=expert_w1,
        expert_w2=expert_w2,
        head_ids=3 * torch.arange(a.shortlist) + 1,
    )
    taps = draw((1, 12, 3, d), 0.0, 1.75).to(torch.bfloat16)
    tokens = (draw((1, 12), 0.5, 0.5) * (a.vocab - 1)).long()
    return model, hooks, tokens, taps


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestRolloutIsTheEnginesDraftChain(unittest.TestCase):
    def test_it_drafts_what_forward_rs_drafts(self) -> None:
        model, hooks, tokens, taps = golden_case()
        for bf16 in (False, True):
            with self.subTest(autocast=bf16):
                with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    passes = list(draft_rollout(model, hooks, tokens, taps, K, ss_prob=1.0))
                got = [[int(p.drafts[0, t]) for p in passes] for t in range(len(GOLDEN))]
                self.assertEqual(got, [[token for token, _ in chain] for chain in GOLDEN])
                # An FP32 sum added up in another order gives another BF16 value once in many thousand times. Apart from
                # that these are the engine's logits. One step rounded elsewhere, or not at all, is off by 0.02 and more.
                logits = [[float(p.logits[0, t].max()) for p in passes] for t in range(len(GOLDEN))]
                np.testing.assert_allclose(logits, [[logit for _, logit in chain] for chain in GOLDEN], rtol=0, atol=0.005)
                self.assertEqual({p.logits.dtype for p in passes}, {torch.float32})  # as the engine's are

    def test_a_chain_uses_only_what_the_engine_has_when_it_drafts(self) -> None:
        model, hooks, tokens, taps = golden_case()
        start = 3

        def chain(tokens: "torch.Tensor", taps: "torch.Tensor", ss_prob: float) -> List["torch.Tensor"]:
            with torch.no_grad():
                return [p.logits[0, start] for p in draft_rollout(model, hooks, tokens, taps, K, ss_prob)]

        later = taps.clone()
        later[:, start + 1 :] += 1.0  # the rows that the trunk computes after this chain
        others = tokens.clone()
        others[:, start + 2 :] = (others[:, start + 2 :] + 1) % model.arch.vocab  # the tokens after the one row `start` gave
        with self.subTest("a chain of its own drafts"):
            for a, b in zip(chain(tokens, taps, 1.0), chain(others, later, 1.0)):
                self.assertTrue(torch.equal(a, b))
        with self.subTest("the recorded tokens, but never the trunk's hidden state for them"):
            for a, b in zip(chain(tokens, taps, 0.0), chain(tokens, later, 0.0)):
                self.assertTrue(torch.equal(a, b))
        with self.subTest("everything before it: the last pass still sees the first row"):
            earlier = taps.clone()
            earlier[:, 0] += 1.0
            for a, b in zip(chain(tokens, taps, 1.0), chain(tokens, earlier, 1.0)):
                self.assertFalse(torch.equal(a, b))

    def test_the_loss_of_the_last_pass_reaches_the_first(self) -> None:
        model, hooks, tokens, taps = golden_case()
        for ss_prob in (0.0, 1.0):
            with self.subTest(ss_prob=ss_prob):
                passes = list(draft_rollout(model, hooks, tokens, taps, K, ss_prob))
                passes[0].normed.retain_grad()
                passes[-1].logits.logsumexp(dim=-1).sum().backward()
                self.assertGreater(float(passes[0].normed.grad.abs().sum()), 0.0)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestHassStep(unittest.TestCase):
    def test_the_loss_is_what_a_count_chain_by_chain_gives(self) -> None:
        """Pass j of the chain from row t is held against row t + 1 + j, in each of the four terms."""
        model, hooks, _, _ = golden_case()
        head, lengths = hooks.head_ids.tolist(), (9, 7)
        batch = make_synthetic_batch(model.arch, batch_size=2, seq_len=max(lengths))
        batch["mask"][1, lengths[1] :] = False
        cfg = HassConfig(arch="tiny", device="cpu", l1_weight=0.1)
        want = 0.0
        with torch.no_grad():
            for j, out in enumerate(draft_rollout(model, hooks, batch["tokens"], batch["taps"], K, ss_prob=0.0)):
                terms: Dict[str, List[float]] = {"kl": [], "ce": [], "cos": [], "l1": []}
                for i, length in enumerate(lengths):
                    for t in range(length - 1 - j):
                        ids = batch["teacher_topk_ids"][i, t + 1 + j].tolist()
                        teacher = batch["teacher_topk_logits"][i, t + 1 + j]
                        readout = batch["taps"][i, t + 1 + j, 2].float()
                        logq, normed = out.logits[i, t].log_softmax(dim=0), out.normed[i, t].float()
                        held = [n for n, token in enumerate(ids) if token in head]
                        if held:
                            logp = teacher[held].log_softmax(dim=0)
                            terms["kl"].append(float((logp.exp() * (logp - logq[[head.index(ids[n]) for n in held]])).sum()))
                        if ids[0] in head:
                            terms["ce"].append(-float(logq[head.index(ids[0])]))
                        terms["cos"].append(1 - float(torch.cosine_similarity(normed, readout, dim=0)))
                        terms["l1"].append(float((normed - readout).abs().mean()))
                weight = cfg.step_weights[j] / sum(cfg.step_weights)
                want += weight * sum(getattr(cfg, f"{name}_weight") * float(np.mean(v)) for name, v in terms.items())
            loss, _ = hass_unroll_step(model, hooks, batch, cfg, ss_prob=0.0)
        self.assertAlmostEqual(loss.item(), want, places=5)

    def test_a_chain_that_starts_within_a_prompt_counts_in_no_term_and_no_metric(self) -> None:
        """The engine drafts from the last row of a prompt, and from every row behind it. Against a count chain by chain:
        a sequence without a prompt, one with a prompt, one whose prompt is nearly all of it, and one that is all prompt."""
        model, hooks, _, _ = golden_case()
        head, lengths, prompts = hooks.head_ids.tolist(), (11, 9, 10, 8), (0, 4, 8, 8)
        batch = make_synthetic_batch(model.arch, batch_size=4, seq_len=max(lengths))
        for i, length in enumerate(lengths):
            batch["mask"][i, length:] = False
        batch["prompt_len"] = torch.tensor(prompts)
        cfg = HassConfig(arch="tiny", device="cpu", l1_weight=0.1)
        want, chains, hits, kept = 0.0, 0, [0] * K, [0] * K
        with torch.no_grad():
            passes = list(draft_rollout(model, hooks, batch["tokens"], batch["taps"], K, ss_prob=0.0))
            for j, out in enumerate(passes):
                terms: Dict[str, List[float]] = {"kl": [], "ce": [], "cos": [], "l1": []}
                for i, (length, prompt) in enumerate(zip(lengths, prompts)):
                    for t in range(max(prompt - 1, 0), length - 1 - j):
                        ids = batch["teacher_topk_ids"][i, t + 1 + j].tolist()
                        teacher = batch["teacher_topk_logits"][i, t + 1 + j]
                        readout = batch["taps"][i, t + 1 + j, 2].float()
                        logq, normed = out.logits[i, t].log_softmax(dim=0), out.normed[i, t].float()
                        held = [n for n, token in enumerate(ids) if token in head]
                        if held:
                            logp = teacher[held].log_softmax(dim=0)
                            terms["kl"].append(float((logp.exp() * (logp - logq[[head.index(ids[n]) for n in held]])).sum()))
                        if ids[0] in head:
                            terms["ce"].append(-float(logq[head.index(ids[0])]))
                        terms["cos"].append(1 - float(torch.cosine_similarity(normed, readout, dim=0)))
                        terms["l1"].append(float((normed - readout).abs().mean()))
                weight = cfg.step_weights[j] / sum(cfg.step_weights)
                want += weight * sum(getattr(cfg, f"{name}_weight") * float(np.mean(v)) for name, v in terms.items())
            for i, (length, prompt) in enumerate(zip(lengths, prompts)):
                for t in range(max(prompt - 1, 0), length - K):
                    agree = [bool(passes[j].drafts[i, t] == batch["teacher_topk_ids"][i, t + 1 + j, 0]) for j in range(K)]
                    chains += 1
                    for j in range(K):
                        hits[j] += agree[j]
                        kept[j] += all(agree[: j + 1])
            loss, m = hass_unroll_step(model, hooks, batch, cfg, ss_prob=0.0)
            counted_all = hass_unroll_step(model, hooks, {k: v for k, v in batch.items() if k != "prompt_len"}, cfg, ss_prob=0.0)
        self.assertAlmostEqual(loss.item(), want, places=5)
        self.assertEqual(chains, (11 - K) + (9 - K - 3) + 0 + 0)
        self.assertEqual(m["chains"], chains)
        for j in range(K):
            self.assertAlmostEqual(m[f"alpha_k{j + 1}"], hits[j] / chains, places=12)
            self.assertAlmostEqual(m[f"accepted_k{j + 1}"], kept[j] / chains, places=12)
        # Without the lengths every row counts, which is another loss over other chains.
        self.assertEqual(counted_all[1]["chains"], sum(length - K for length in lengths))
        self.assertGreater(abs(counted_all[0].item() - want), 1e-3)

    def test_a_prompt_of_no_tokens_is_no_prompt_and_a_sequence_that_is_all_prompt_adds_nothing(self) -> None:
        model, hooks, _, _ = golden_case()
        cfg = HassConfig(arch="tiny", device="cpu", l1_weight=0.1)
        batch = make_synthetic_batch(model.arch, batch_size=2, seq_len=10)
        with torch.no_grad():
            plain = hass_unroll_step(model, hooks, batch, cfg, ss_prob=0.0)
            for prompts in ((0, 0), (1, 1), (1, 0)):  # The engine drafts from the one row of a prompt of one token, too.
                same = hass_unroll_step(model, hooks, {**batch, "prompt_len": torch.tensor(prompts)}, cfg, ss_prob=0.0)
                self.assertEqual((same[0].item(), same[1]), (plain[0].item(), plain[1]), prompts)
            alone = hass_unroll_step(model, hooks, {k: v[:1] for k, v in batch.items()}, cfg, ss_prob=0.0)
            with_one_all_prompt = hass_unroll_step(model, hooks, {**batch, "prompt_len": torch.tensor([0, 10])}, cfg, ss_prob=0.0)
            nothing = hass_unroll_step(model, hooks, {**batch, "prompt_len": torch.tensor([10, 10])}, cfg, ss_prob=0.0)
        self.assertAlmostEqual(with_one_all_prompt[0].item(), alone[0].item(), places=5)
        self.assertEqual(with_one_all_prompt[1]["chains"], alone[1]["chains"])
        self.assertEqual((nothing[0].item(), nothing[1]["chains"], nothing[1]["E_L_K5"]), (0.0, 0, 1.0))

    def test_which_chains_are_judged(self) -> None:
        mask = torch.ones(3, 7, dtype=torch.bool)
        mask[1, 5:] = False
        batch = {"mask": mask, "prompt_len": torch.tensor([3, 0, 7])}
        for ahead in range(1, 8):
            want = torch.zeros(3, 7 - ahead, dtype=torch.bool)
            for i, (length, prompt) in enumerate(((7, 3), (5, 0), (7, 7))):
                for t in range(7 - ahead):
                    want[i, t] = t + ahead < length and t >= prompt - 1
            self.assertEqual(judged(batch, ahead).tolist(), want.tolist(), ahead)
            self.assertEqual(judged({"mask": mask}, ahead).tolist(), mask[:, ahead:].tolist(), ahead)
        # The first chain of a sequence with a prompt of p tokens is the one from row p - 1, at every pass.
        self.assertEqual([int(judged(batch, ahead)[0].sum()) for ahead in range(1, 6)], [4, 3, 2, 1, 0])

    def test_the_shares_of_a_step_are_of_the_rows_that_count(self) -> None:
        model, hooks, _, _ = golden_case()
        batches = [make_synthetic_batch(model.arch, batch_size=2, seq_len=n, seed=n) for n in (9, 12)]
        batches[0]["prompt_len"], batches[1]["prompt_len"] = torch.tensor([9, 3]), torch.tensor([0, 11])
        shares = shares_of_step(hooks, batches, 3)
        for j in range(3):
            rows = [(9 - 1 - j - 2), (12 - 1 - j) + max(12 - 1 - j - 10, 0)]  # of the readout term: all that are judged
            self.assertEqual([round(share[j][2] * sum(rows)) for share in shares], rows)
            for term in range(3):
                self.assertAlmostEqual(shares[0][j][term] + shares[1][j][term], 1.0, places=12)

    def test_what_is_in_the_padding_changes_nothing(self) -> None:
        model, hooks, _, _ = golden_case()
        batch, other = (make_synthetic_batch(model.arch, batch_size=3, seq_len=12, seed=seed) for seed in (0, 1))
        for i, length in enumerate((12, 8, 4)):
            batch["mask"][i, length:] = False
            for key in batch:
                other[key][i, :length] = batch[key][i, :length]
        other["mask"] = batch["mask"]
        cfg = HassConfig(arch="tiny", device="cpu", l1_weight=0.1)
        metrics, with_other_padding = (hass_unroll_step(model, hooks, b, cfg, ss_prob=0.0)[1] for b in (batch, other))
        self.assertEqual(metrics["chains"], 7 + 3 + 0)
        self.assertEqual(metrics, with_other_padding)

    def test_a_batch_too_short_for_a_whole_chain_still_trains(self) -> None:
        model, hooks, _, _ = golden_case()
        batch = make_synthetic_batch(model.arch, batch_size=1, seq_len=3)
        loss, m = hass_unroll_step(model, hooks, batch, HassConfig(arch="tiny", device="cpu"), ss_prob=0.5)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertEqual((m["chains"], "kl_k2" in m, "kl_k3" in m), (0, True, False))


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestAcceptance(unittest.TestCase):
    def test_validation_counts_each_chain_of_the_set_once(self) -> None:
        """Against a count in plain Python, for sequences of different lengths in batches of different sizes."""
        model, hooks, _, _ = golden_case()
        a = model.arch
        cfg = HassConfig(arch="tiny", device="cpu", use_bf16_autocast=False)
        rng = np.random.default_rng(5)
        batches: List[Dict[str, torch.Tensor]] = []
        agreed: List[List[bool]] = []  # chain by chain, whether the teacher agrees at each pass
        accepted: List[List[int]] = []  # batch by batch, 1 + the drafts of each chain before the first refusal
        for seed, lengths in enumerate([(14, 9), (7,), (5, 5)]):  # no chain of five drafts fits in five tokens
            batch = make_synthetic_batch(a, batch_size=len(lengths), seq_len=max(lengths), seed=seed)
            for i, n in enumerate(lengths):
                batch["mask"][i, n:] = False
            with torch.no_grad():
                drafts = [p.drafts for p in draft_rollout(model, hooks, batch["tokens"], batch["taps"], min(K, max(lengths) - 1), 0.0)]
            accepted.append([])
            # Let the teacher agree with one of the passes that a row judges, mostly with the first.
            for i, n in enumerate(lengths):
                for row in range(1, n):
                    j = min(int(rng.choice([0, 0, 0, 1, 2])), row - 1)
                    batch["teacher_topk_ids"][i, row, 0] = drafts[j][i, row - 1 - j]
                for t in range(n - K):
                    hits = [bool(drafts[j][i, t] == batch["teacher_topk_ids"][i, t + 1 + j, 0]) for j in range(K)]
                    agreed.append(hits)
                    accepted[-1].append(1 + (hits + [False]).index(False))
            batches.append(batch)

        val_alpha, val_e_l = evaluate_hass(model, hooks, batches, cfg, torch.device("cpu"))
        self.assertEqual([len(chains) for chains in accepted], [9 + 4, 2, 0])
        np.testing.assert_allclose(val_alpha, np.mean(agreed, axis=0), atol=1e-12)
        self.assertAlmostEqual(val_e_l[K], np.mean(sum(accepted, [])), places=12)
        # What E[L] is not, and this case can tell: the product of the positions' rates, or the mean of the batches'.
        self.assertGreater(abs(val_e_l[K] - 1 - float(np.cumprod(val_alpha).sum())), 0.01)
        self.assertGreater(abs(val_e_l[K] - np.mean([np.mean(chains) for chains in accepted if chains])), 0.01)

    def test_it_runs_as_train_calls_it(self) -> None:
        model, hooks, _, _ = golden_case()
        batch = make_synthetic_batch(model.arch, batch_size=2, seq_len=12)
        for bf16 in (False, True):
            with self.subTest(autocast=bf16):
                cfg = HassConfig(arch="tiny", device="cpu", use_bf16_autocast=bf16)
                val_alpha, val_e_l = evaluate_hass(model, hooks, [batch], cfg, torch.device("cpu"))
                self.assertEqual((len(val_alpha), sorted(val_e_l)), (K, [1, 2, 3, 4, 5]))


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestShortlistHead(unittest.TestCase):
    def _hooks(self, ids: "torch.Tensor | None", rows: int) -> "FrozenTrunkHooks":
        return FrozenTrunkHooks(embed=torch.zeros(8, 4), lm_head=torch.zeros(rows, 4), router_bias=torch.zeros(2), head_ids=ids)

    def test_a_teachers_token_without_a_row_is_left_out_of_the_loss(self) -> None:
        hooks = self._hooks(torch.tensor([1, 4, 6]), rows=3)
        logits = torch.tensor([[0.5, -1.0, 2.0]] * 4, requires_grad=True)
        ids = torch.tensor([[4, 7, 1], [7, 6, 0], [0, 2, 7], [1, 4, 6]])  # both, only the second, none, a masked row
        teacher = torch.tensor([[3.0, 2.0, 1.0]] * 4)
        kl, ce = topk_kl_and_ce_loss(logits, ids, teacher, torch.tensor([True, True, True, False]), hooks)

        q = torch.log_softmax(torch.tensor([0.5, -1.0, 2.0]), dim=0)
        p = torch.softmax(torch.tensor([3.0, 1.0]), dim=0)  # rows 1 and 0 of the head: tokens 4 and 1
        first = float((p * (p.log() - q[[1, 0]])).sum())
        self.assertAlmostEqual(kl.item(), (first + float(-q[2])) / 2, places=5)
        self.assertAlmostEqual(ce.item(), float(-q[1]), places=5)  # only the first row's best token has a row
        (kl + ce).backward()
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))
        self.assertEqual(float(logits.grad[2:].abs().sum()), 0.0)

    def test_the_rows_of_a_head_have_to_be_named(self) -> None:
        self.assertEqual(self._hooks(None, rows=8).token_of(torch.tensor([5])).tolist(), [5])
        for ids, rows in ((None, 3), (torch.tensor([1, 4]), 3), (torch.tensor([4, 1, 6]), 3), (torch.tensor([1, 1, 6]), 3)):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self._hooks(ids, rows)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestTrainEndToEnd(unittest.TestCase):
    def _shard(self, folder: Path, hooks: "FrozenTrunkHooks", seqs: int, seed: int, change: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> None:
        """A trunk with a favourite for each token, which its readout names. It says the favourite half of the time.

        So the token after row t is a coin toss for whoever knows only row t, and with it row t + 1 is certain: a
        drafter that pairs a row with the token it read, not with the next one, stays near alpha = 0.5.
        `change` makes other taps of a sequence's, as a converter with a mistake does.
        """
        a, length = Eagle3Arch.tiny(), 16
        rng = np.random.default_rng(seed)
        rows = np.arange(a.shortlist)
        ids, favourite = hooks.head_ids.numpy(), np.roll(rows, 7)
        head = hooks.lm_head.numpy()
        writer = ShardWriter(d_model=a.d_model, top_k=4, taps=a.taps)
        for _ in range(seqs):
            said = [int(rng.choice(rows))]
            while len(said) < length:
                said.append(int(favourite[said[-1]] if rng.random() < 0.5 else rng.choice(rows)))
            best = favourite[said]
            taps = rng.standard_normal((length, 3, a.d_model)).astype(np.float32)
            readout = 8 * head[best] / np.square(head[best]).sum(axis=-1, keepdims=True)  # The head makes the teacher's 8 of it
            taps[:, 2] = readout + 0.6 * taps[:, 2]
            topk = np.stack([(best + i) % a.shortlist for i in range(4)], axis=-1)
            writer.add_sequence(ids[said], change(taps) if change else taps, ids[topk], np.tile(np.array([8, 1, 0, 0], np.float16), (length, 1)))
        writer.write(folder / "shard_0000.e3hs")

    def test_it_learns_what_the_engine_asks_and_says_so_in_the_file(self) -> None:
        hooks = FrozenTrunkHooks.random_synthetic(Eagle3Arch.tiny(), torch.device("cpu"), seed=1)
        cfg = HassConfig(arch="tiny", device="cpu", k_steps=3, batch_size=8, grad_accum=1, epochs=3, lr=1e-2, save_every=0)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            root = Path(tmp)
            self._shard(root / "train", hooks, seqs=64, seed=0)
            self._shard(root / "val", hooks, seqs=8, seed=1)
            out = train(cfg, root / "train", root / "val", root / "out", hooks=hooks)
            meta = read_safetensors_header(out)[0]["__metadata__"]
        self.assertEqual(meta["opt_step"], "24")
        val_alpha = [float(x) for x in meta["val_alpha"].strip("[]").split(",")]
        self.assertGreater(min(val_alpha), 0.9)
        self.assertGreater(float(meta["val_E_L_K3"]), 3.7)

    def test_a_head_that_did_not_make_the_teachers_logits_is_refused(self) -> None:
        """A run with one has fine metrics, and a drafter for a trunk that does not exist."""
        cfg = HassConfig(arch="tiny", device="cpu", k_steps=3, batch_size=8, grad_accum=1, epochs=1, save_every=0)
        right = FrozenTrunkHooks.random_synthetic(Eagle3Arch.tiny(), torch.device("cpu"), seed=1)
        head, ids = right.lm_head, right.head_ids
        noise = torch.randn(head.shape, generator=torch.Generator().manual_seed(0))
        for what, trunk, train_taps, val_taps, refused in (
            ("the weights before they were rounded to INT4", {"lm_head": head * (1.0 + 0.1 * noise)}, None, None, None),
            ("no row for most of the teacher's tokens", {"lm_head": head[::3], "head_ids": ids[::3].clone()}, None, None, None),
            ("rows of other tokens", {"lm_head": head.roll(1, dims=0)}, None, None, "train"),
            ("the readouts of the rows before", {}, lambda taps: np.roll(taps, 1, axis=0), None, "train"),
            ("normed readouts", {}, None, unit_rms_bf16_np, "val"),
        ):
            with self.subTest(what), tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                root = Path(tmp)
                self._shard(root / "train", right, seqs=8, seed=0, change=train_taps)
                self._shard(root / "val", right, seqs=8, seed=1, change=val_taps)
                call = (cfg, root / "train", root / "val", root / "out", None, 0, dataclasses.replace(right, **trunk))
                if refused is None:
                    train(*call)
                    continue
                with self.assertRaisesRegex(ValueError, f"{refused}: in .* rows, the head of the hooks makes another logit"):
                    train(*call)
                self.assertFalse((root / "out").exists())

    def test_shards_of_a_real_trunk_need_its_frozen_tensors(self) -> None:
        a = Eagle3Arch.nemochonk_nano()
        table = torch.zeros(1).expand  # of any size, in the memory of one value
        without_experts = FrozenTrunkHooks(
            embed=table(a.vocab, a.d_model), lm_head=table(a.shortlist, a.d_model), router_bias=table(a.experts), head_ids=torch.arange(a.shortlist)
        )
        without_experts.check(a)
        for hooks in (None, without_experts):
            with self.subTest(hooks=hooks is not None), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError, "needs hooks.* and experts"):
                    train(HassConfig(arch="nemochonk", device="cpu"), Path(tmp), None, Path(tmp) / "out", hooks=hooks)


if __name__ == "__main__":
    unittest.main()
