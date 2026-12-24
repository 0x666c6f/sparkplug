#!/usr/bin/env python3
"""HASS (Harmonized Speculative Sampling) trainer for 3-tap EAGLE-3 drafter (ADR-013).

Key features:
  - K=5 BPTT through the engine's own draft chain (draft_rollout), with configurable per-step weights
    [1.0, 0.95, 0.9, 0.65, 0.45].
  - Scheduled sampling of the token a chained pass reads: the chain's own draft instead of the recorded token,
    with a probability ramping linearly from 0.0 -> 0.35 across training.
  - Loss = kl_weight * top-K teacher KL + ce_weight * top-1 CE
           + cos_weight * (1 - cosine_sim(h_pred, h_target)) + l1_weight * L1(h_pred, h_target).
  - AdamW + cosine LR schedule with warmup, BF16 autocast, gradient accumulation & clipping.
  - Validation metrics: per-position acceptance val_alpha[0..K-1], and E[L] at K=1..5 from the chains that
    were accepted as a whole.
  - Leaves out a batch whose loss is not finite, and a step whose gradient is not.
  - Resumes an interrupted run from its last saved step, to the same file that it would have written.
  - Exports exact 25-tensor SafeTensors overlays ready for:
      sparkplug convert --base model.splug --eagle3 drafter.safetensors -o out.splug
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from dataset import LONG_SEQUENCES, MmapShardDataset, collate_trajectories_torch
from files import atomic_write
from model import (
    HAS_TORCH,
    Eagle3Arch,
    Eagle3ThreeTapDrafter,
    FrozenTrunkHooks,
    build_default_metadata,
    expected_inventory,
)

if HAS_TORCH:
    import torch
    import torch.nn.functional as F

ARCHS = {"nemochonk": Eagle3Arch.nemochonk_nano, "tiny": Eagle3Arch.tiny}
STATE_FILE = "eagle3_hass_state.pt"  # in the output directory, while a run is unfinished
# What a run did before it had a setting for it. A state without the setting is from such a run.
BEFORE_THE_SETTING = {"long_sequences": "truncate", "count_prompt_rows": True}
MAX_BAD_STEPS = 10  # in a row, before a run gives up


class StateError(ValueError):
    """The state of an unfinished run is not there, is none, or is in the way."""


def _are_weights(values: Sequence[float]) -> bool:
    return all(0.0 <= v < math.inf for v in values) and sum(values) > 0.0


@dataclass
class HassConfig:
    arch: str = "nemochonk"  # "nemochonk" or "tiny"
    base_model: str = "NemoChonk-Nano-95B-A7B-Preview"
    use_3tap: bool = True
    k_steps: int = 5
    step_weights: Tuple[float, ...] = (1.0, 0.95, 0.9, 0.65, 0.45)
    kl_weight: float = 0.65
    ce_weight: float = 0.35
    cos_weight: float = 0.05
    l1_weight: float = 0.0
    ss_start: float = 0.0
    ss_end: float = 0.35
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    grad_accum: int = 4
    batch_size: int = 4
    max_seq_len: int = 1024
    long_sequences: str = "error"  # of more than max_seq_len tokens: "error", "truncate" to their first ones, or "skip"
    count_prompt_rows: bool = False  # in the loss and the metrics, also where the shards say which rows those are
    epochs: int = 3
    warmup_ratio: float = 0.05
    seed: int = 42
    device: str = "cuda"
    use_bf16_autocast: bool = True
    log_every: int = 10
    save_every: int = 200
    extra_args: Dict[str, object] = field(default_factory=dict)

    def validate(self) -> None:
        """Raises a ValueError for the first setting that no run can have."""
        steps = self.step_weights[: max(self.k_steps, 0)]
        losses = (self.kl_weight, self.ce_weight, self.cos_weight, self.l1_weight)
        for names, ok, rule in (
            (("arch",), lambda v: v in ARCHS, f"one of {', '.join(ARCHS)}"),
            (("k_steps", "batch_size", "grad_accum", "epochs"), lambda v: v >= 1, "at least 1"),
            (("max_seq_len",), lambda v: v >= 2, "at least 2"),
            (("long_sequences",), lambda v: v in LONG_SEQUENCES, f"one of {', '.join(LONG_SEQUENCES)}"),
            (("count_prompt_rows",), lambda v: isinstance(v, (bool, np.bool_)), "True or False"),
            (("log_every", "save_every"), lambda v: v >= 0, "0 (never) or more"),
            (("ss_start", "ss_end", "min_lr_ratio", "warmup_ratio"), lambda v: 0.0 <= v <= 1.0, "from 0 to 1"),
            (("lr",), lambda v: 0.0 < v < math.inf, "positive and finite"),
            (("weight_decay",), lambda v: 0.0 <= v < math.inf, "finite and not negative"),
            (("grad_clip",), lambda v: v > 0.0, "positive"),
        ):
            for name in names:
                if not ok(getattr(self, name)):
                    raise ValueError(f"{name} must be {rule}, not {getattr(self, name)!r}")
        if len(steps) != self.k_steps or not _are_weights(steps):
            raise ValueError(f"step_weights must be a weight for each of {self.k_steps} passes, not {self.step_weights!r}")
        if not _are_weights(losses):
            raise ValueError(f"the weights of KL, CE, cosine and L1 must be finite, not negative, and not all 0: {losses}")


def scheduled_sampling_prob(step: int, total_steps: int, ss_start: float = 0.0, ss_end: float = 0.35) -> float:
    """Linear ramp from ss_start -> ss_end across training."""
    if total_steps <= 1:
        return ss_end
    frac = max(0.0, min(1.0, float(step) / float(total_steps - 1)))
    return ss_start + frac * (ss_end - ss_start)


def cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.1) -> float:
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = max(0.0, min(1.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def expected_accepted_length(chain_rates: Sequence[float]) -> Dict[int, float]:
    """E[L] at K=1..len(chain_rates): the trunk's own token, and each draft as often as it is accepted.

    chain_rates[j] is the share of the chains whose drafts 0..j were all accepted. The product of the per-position
    rates (val_alpha) is less than that: a chain that began well tends to go on well. On the published drafter's
    val_alpha the product gives 2.215 at K=3, and its file says 2.3272 (ADR-013 §2.2).
    """
    out: Dict[int, float] = {}
    acc = 1.0
    for k, rate in enumerate(chain_rates, start=1):
        acc += float(rate)
        out[k] = acc
    return out


if HAS_TORCH:

    @dataclass
    class DraftPass:
        """One pass of the chains that start at rows 0 .. span-1 of the trunk."""

        normed: torch.Tensor  # [B, span, d]: what the head reads, and the hidden input of the next pass
        logits: torch.Tensor  # [B, span, rows of the head]
        drafts: torch.Tensor  # [B, span] token ids

    def draft_rollout(
        model: Eagle3ThreeTapDrafter,
        hooks: FrozenTrunkHooks,
        tokens: torch.Tensor,  # [B, T]
        taps: torch.Tensor,  # [B, T, 3, d]
        k_steps: int,
        ss_prob: float,
    ) -> Iterator[DraftPass]:
        """The engine's draft chain (forward.rs::draft), k_steps passes from every row of the trunk at once.

        Row t of the trunk read tokens[t]. Its hidden state is paired with the token after it, so pass j of the chain
        that starts at row t
          - reads tokens[t+1+j], which is what row t+1+j of the trunk read: that row's readout and logits are the
            teacher's for this pass;
          - takes h_fused of row t for its hidden state if j == 0, and otherwise the output of pass j-1. That one is
            never the trunk's: the engine has no trunk row there yet when it drafts;
          - attends to what is in the drafter's KV cache by then: rows 0..t of the trunk, and passes 1..j of its own
            chain.
        A pass j > 0 reads the chain's own last draft instead of the recorded token with probability ss_prob. At 1 the
        rollout is forward.rs::draft from each row. That holds as long as the engine attends to the whole context: of
        more than idx_topk rows its indexer selects some, and here nothing does.
        """
        rows = tokens.shape[1] - 1
        if rows > model.arch.idx_topk:
            raise ValueError(f"a context of {rows} rows: the rollout is the engine's up to {model.arch.idx_topk}")
        t0, t1, fin = taps[:, :rows].unbind(dim=2)
        hidden = model.fuse_taps(t0, t1, fin)
        visible = torch.ones(rows, rows, dtype=torch.bool, device=tokens.device).tril()
        cache = drafts = None
        for j in range(k_steps):
            span = rows - j
            read = tokens[:, 1 + j :]
            if j > 0:
                hidden = hidden[:, :span]
                if ss_prob > 0.0:
                    own = torch.rand(read.shape, device=read.device) < ss_prob
                    read = torch.where(own, drafts[:, :span], read)
                # The cache grows by a row per chain, and each chain sees only its own.
                itself = torch.eye(span, dtype=torch.bool, device=tokens.device)
                visible = torch.cat([visible[:span], itself], dim=1)
            hidden, cache = model.forward_block(read, hidden, hooks=hooks, kv_cache=cache, attn_mask=visible)
            logits = model.project_logits(hidden, hooks=hooks)
            drafts = hooks.token_of(logits.detach().argmax(dim=-1))
            yield DraftPass(hidden, logits, drafts)

    def judged(batch: Dict[str, torch.Tensor], ahead: int) -> torch.Tensor:
        """[B, T - ahead] bool: whether the chain from each row is held against the row `ahead` rows behind it.

        That row has to be there. And the engine has to draft from the row of the chain: it does from the last row of a
        prompt, which pairs with the first token that the trunk wrote, and from every row after it. A chain from an
        earlier row of the prompt reads tokens that somebody else wrote, and no engine ever asks for its drafts.
        batch["prompt_len"] says where the prompts end. Without it, or with 0, every row is one to draft from.
        """
        mask = batch["mask"]
        if "prompt_len" in batch:
            at = torch.arange(mask.shape[1], device=mask.device)
            mask = mask & (at - ahead >= batch["prompt_len"].unsqueeze(1) - 1)
        return mask[:, ahead:]

    def topk_kl_and_ce_loss(
        pred_logits: torch.Tensor,  # [N, rows of the head]
        teacher_topk_ids: torch.Tensor,  # [N, K_top] token ids
        teacher_topk_logits: torch.Tensor,  # [N, K_top]
        valid_mask: torch.Tensor,  # [N] bool
        hooks: FrozenTrunkHooks,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Top-K teacher KL divergence and top-1 CE loss, over those of the teacher's tokens that the head has.

        A logit of -inf stands for a token that the trunk cannot say. It has no part in the loss either.
        """
        rows, held = hooks.rows_of(teacher_topk_ids)
        held = held & (teacher_topk_logits > float("-inf"))
        valid = valid_mask & held.any(dim=-1)
        if not bool(valid.any()):
            zero = pred_logits.sum() * 0.0
            return zero, zero

        rows, held = rows[valid], held[valid]  # [M, K_top]
        t_logits = teacher_topk_logits[valid].float().masked_fill(~held, float("-inf"))

        # Student log-probs gathered at the head's rows of the teacher's top-K tokens
        log_probs_full = F.log_softmax(pred_logits[valid].float(), dim=-1)
        student_topk_logp = torch.gather(log_probs_full, dim=-1, index=rows)
        teacher_topk_logp = F.log_softmax(t_logits, dim=-1)

        terms = teacher_topk_logp.exp() * (teacher_topk_logp - student_topk_logp)
        kl = terms.masked_fill(~held, 0.0).sum(dim=-1).mean()
        top1 = held[:, 0]
        ce = -(student_topk_logp[:, 0] * top1).sum() / top1.sum().clamp_min(1)
        return kl, ce

    def shares_of_step(hooks: FrozenTrunkHooks, batches: Sequence[Dict[str, torch.Tensor]], k_steps: int) -> List[List[List[float]]]:
        """What part of a step's rows each of its batches has: [batch][pass][KL, CE, readout].

        The loss of a batch is a mean over its own rows, of which some have no part in KL or CE. With these shares for
        weights the losses of the batches add up to the loss of one batch with all of their sequences. The mean of them
        does not: there a row counts more, the shorter its batch is.
        """
        counts = []
        for batch in batches:
            held = hooks.rows_of(batch["teacher_topk_ids"])[1] & (batch["teacher_topk_logits"] > float("-inf"))
            rows = torch.stack([held.any(dim=-1), held[..., 0], torch.ones_like(batch["mask"])], dim=-1)
            counts.append(torch.stack([(rows[:, 1 + j :] & judged(batch, 1 + j).unsqueeze(-1)).sum(dim=(0, 1)) for j in range(k_steps)]))
        n = torch.stack(counts).double()  # [batches, passes, terms]
        return (n / n.sum(dim=0).clamp_min(1.0)).tolist()

    def hass_unroll_step(
        model: Eagle3ThreeTapDrafter,
        hooks: FrozenTrunkHooks,
        batch: Dict[str, torch.Tensor],
        cfg: HassConfig,
        ss_prob: float,
        shares: Optional[Sequence[Sequence[float]]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """The HASS loss of a batch of on-policy trajectories, K steps of BPTT through draft_rollout.

        With the `shares` that shares_of_step has for the batch, it is what the batch adds to the loss of its step.

        Pass j of the chain from row t is held against row t+1+j of the trunk. Acceptance is counted over the chains
        that have such a row for every pass: alpha_k{j+1} is how many of them agree with it at pass j, whatever came
        before, and accepted_k{j+1} how many agree at each pass up to j, so that E_L_K{k} is 1 + the mean number of
        drafts before the first that is refused.

        Where the batch has a prompt_len, the chains that start before the last row of a prompt count neither in the
        loss nor in the metrics (`judged`). They are still run: the rows of the prompt are context for all others.
        """
        tokens = batch["tokens"]  # [B, T]
        topk_ids = batch["teacher_topk_ids"]  # [B, T, K_top]
        topk_logits = batch["teacher_topk_logits"]  # [B, T, K_top]
        fin = batch["taps"][:, :, 2, :]  # [B, T, d]

        seqlen = tokens.shape[1]
        k_steps = min(cfg.k_steps, seqlen - 1)
        if k_steps <= 0:
            raise ValueError(f"Sequence length {seqlen} too short for HASS unrolling")

        total_loss = torch.zeros((), dtype=torch.float32, device=tokens.device)
        step_weights = cfg.step_weights[:k_steps]
        if len(step_weights) < k_steps:
            raise ValueError(f"{len(step_weights)} step_weights for {k_steps} passes")
        weight_sum = sum(cfg.step_weights[: cfg.k_steps])  # of a batch too short for all passes, too: a pass weighs the same

        counted = judged(batch, cfg.k_steps)  # the chain from row t counts if row t + K is there
        chains = int(counted.sum())
        accepted = counted
        metrics: Dict[str, float] = {"chains": chains}

        for j, out in enumerate(draft_rollout(model, hooks, tokens, batch["taps"], k_steps, ss_prob)):
            valid = judged(batch, 1 + j)
            t_ids = topk_ids[:, 1 + j :]
            t_logits = topk_logits[:, 1 + j :]

            kl, ce = topk_kl_and_ce_loss(
                out.logits.reshape(-1, out.logits.shape[-1]),
                t_ids.reshape(-1, t_ids.shape[-1]),
                t_logits.reshape(-1, t_logits.shape[-1]),
                valid.reshape(-1),
                hooks,
            )

            # Hidden-state alignment losses (cosine + optional L1)
            pred_h_f = out.normed.float()[valid]
            targ_h_f = fin[:, 1 + j :].float()[valid]
            if pred_h_f.numel() > 0:
                cos_loss = (1.0 - F.cosine_similarity(pred_h_f, targ_h_f, dim=-1)).mean()
                l1_loss = F.l1_loss(pred_h_f, targ_h_f) if cfg.l1_weight > 0.0 else pred_h_f.new_zeros(())
            else:
                cos_loss = total_loss * 0.0
                l1_loss = total_loss * 0.0

            by_kl, by_ce, by_readout = (1.0, 1.0, 1.0) if shares is None else shares[j]
            step_loss = (
                cfg.kl_weight * by_kl * kl
                + cfg.ce_weight * by_ce * ce
                + cfg.cos_weight * by_readout * cos_loss
                + cfg.l1_weight * by_readout * l1_loss
            )
            w = float(step_weights[j]) / max(1e-8, float(weight_sum))
            total_loss = total_loss + w * step_loss

            agree = (out.drafts == t_ids[..., 0])[:, : counted.shape[1]] & counted
            accepted = accepted & agree
            metrics[f"kl_k{j+1}"] = float(kl.detach().item())
            metrics[f"ce_k{j+1}"] = float(ce.detach().item())
            metrics[f"alpha_k{j+1}"] = int(agree.sum()) / max(1, chains)
            metrics[f"accepted_k{j+1}"] = int(accepted.sum()) / max(1, chains)

        metrics["loss"] = float(total_loss.detach().item())
        for k, el in expected_accepted_length([metrics[f"accepted_k{j+1}"] for j in range(k_steps)]).items():
            metrics[f"E_L_K{k}"] = el
        return total_loss, metrics

    def device_of(name: str) -> torch.device:
        """The device of a run, or a ValueError if this machine does not have it.

        A run that was asked for on a GPU does not go on on the CPU: there a step of full size takes hours, and a log
        that says so once is read when the night is over.
        """
        try:
            device = torch.device(name)
        except (RuntimeError, TypeError) as exc:
            raise ValueError(f"device {name!r} is none that PyTorch knows: {exc}") from exc
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError(f"device {name!r} was asked for, and CUDA is not available here. --device cpu runs on the CPU")
            if device.index is not None and device.index >= torch.cuda.device_count():
                raise ValueError(f"device {name!r} was asked for, and this machine has {torch.cuda.device_count()} GPUs")
        return device

    def bf16_autocast(cfg: HassConfig, device: torch.device) -> torch.autocast:
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.use_bf16_autocast)

    @torch.no_grad()
    def evaluate_hass(
        model: Eagle3ThreeTapDrafter,
        hooks: FrozenTrunkHooks,
        loader: Iterable[Dict[str, torch.Tensor]],
        cfg: HassConfig,
        device: torch.device,
    ) -> Tuple[List[float], Dict[int, float]]:
        """val_alpha[0..K-1] and E[L] at K=1..K over all chains of the set, as the published files give them.

        The chains read the recorded tokens, since a row of the trunk judges a draft only after those. That changes
        nothing for a chain that is still accepted: on a greedy trajectory its drafts are the recorded tokens.
        """
        was_training = model.training
        model.eval()
        chains, agreed, accepted = 0.0, [0.0] * cfg.k_steps, [0.0] * cfg.k_steps
        try:
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                with bf16_autocast(cfg, device):
                    _, m = hass_unroll_step(model, hooks, batch, cfg, ss_prob=0.0)
                chains += m["chains"]
                for j in range(cfg.k_steps):
                    agreed[j] += m.get(f"alpha_k{j+1}", 0.0) * m["chains"]
                    accepted[j] += m.get(f"accepted_k{j+1}", 0.0) * m["chains"]
        finally:
            model.train(was_training)

        if not chains:
            raise ValueError(f"no sequence of the validation set is longer than k_steps={cfg.k_steps}: it judges no chain")
        return [n / chains for n in agreed], expected_accepted_length([n / chains for n in accepted])

    def make_synthetic_batch(
        arch: Eagle3Arch,
        batch_size: int = 2,
        seq_len: int = 12,
        top_k: int = 16,
        device: torch.device = torch.device("cpu"),
        seed: int = 0,
    ) -> Dict[str, torch.Tensor]:
        g = torch.Generator(device="cpu").manual_seed(seed)
        tokens = torch.randint(0, arch.vocab, (batch_size, seq_len), generator=g, dtype=torch.long)
        taps = (torch.randn(batch_size, seq_len, 3, arch.d_model, generator=g) * 0.5).to(torch.bfloat16)
        topk_ids = torch.randint(0, arch.vocab, (batch_size, seq_len, top_k), generator=g, dtype=torch.long)
        topk_logits = torch.randn(batch_size, seq_len, top_k, generator=g, dtype=torch.float32) * 2.0
        topk_logits, order = torch.sort(topk_logits, dim=-1, descending=True)
        topk_ids = torch.gather(topk_ids, dim=-1, index=order)
        mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
        return {
            "tokens": tokens.to(device),
            "taps": taps.to(device),
            "teacher_topk_ids": topk_ids.to(device),
            "teacher_topk_logits": topk_logits.to(device),
            "mask": mask.to(device),
        }

    def _check_head(ds: MmapShardDataset, hooks: FrozenTrunkHooks, shard_dir: Path) -> None:
        """Raises a ValueError where the head of the hooks does not make the teacher's logits of the readouts.

        The trunk's head does. A run with another one looks good, but its drafter is for a trunk that does not exist.
        """
        rows = off = 0
        for i in range(0, len(ds), max(1, len(ds) // 32)):  # A mistake of whoever made the shards or the hooks is in all rows
            item = {name: value.to(hooks.lm_head.device) for name, value in ds[i].items()}
            row, held = hooks.rows_of(item["teacher_topk_ids"][:, 0])
            made, best = (hooks.lm_head[row] * item["taps"][:, 2]).sum(dim=-1), item["teacher_topk_logits"][:, 0]
            rows += int(held.sum())
            off += int((held & ((made - best).abs() > 0.1 * best.abs())).sum())
        if off > rows // 2:
            raise ValueError(
                f"{shard_dir}: in {off} of {rows} rows, the head of the hooks makes another logit of the readout than the teacher's best. "
                "It is another trunk's, its rows are not those of head_ids, or the readouts are normed or those of other rows"
            )

    def _open_shards(shard_dir: Path, cfg: HassConfig, arch: Eagle3Arch, trunk: Optional[FrozenTrunkHooks]) -> MmapShardDataset:
        """The shards of a directory, once they are known to come from a trunk of this architecture, and from the given one."""
        try:
            ds = MmapShardDataset.from_dir(shard_dir, max_seq_len=cfg.max_seq_len, return_torch=True, long_sequences=cfg.long_sequences)
        except ValueError as exc:
            if str(shard_dir) in str(exc):
                raise
            raise ValueError(f"{shard_dir}: {exc}") from exc
        if (ds.d_model, ds.n_taps, ds.taps) != (arch.d_model, len(arch.taps), arch.taps):
            raise ValueError(
                f"{shard_dir}: {ds.n_taps} taps of layers {ds.taps} with {ds.d_model} values each, and a drafter of "
                f"{cfg.arch} reads {arch.taps} with {arch.d_model}"
            )
        ds.check_teacher(arch.vocab)
        if ds.longest - 1 > arch.idx_topk:
            raise ValueError(
                f"{shard_dir}: sequences of {ds.longest} tokens. max_seq_len can be {arch.idx_topk + 1} at most, and "
                "long_sequences says what becomes of the longer ones"
            )
        if ds.long:  # which long_sequences allows, or the set would not be open
            done = "cut to their first tokens" if cfg.long_sequences == "truncate" else "left out"
            share = ds.tokens_left_out / (ds.tokens + ds.tokens_left_out)
            print(
                f"[data] {shard_dir}: {ds.long} sequences of more than max_seq_len={cfg.max_seq_len} tokens are {done}. "
                f"That takes {ds.tokens_left_out} tokens, {share:.1%} of what the set has",
                file=sys.stderr,
            )
        if trunk is not None:
            _check_head(ds, trunk, shard_dir)
        if not ds.knows_prompts and not cfg.count_prompt_rows:
            print(
                f"[data] {shard_dir}: these shards do not say where their prompts end. The rows of the prompts count in the "
                "loss and in the metrics like those that the trunk wrote",
                file=sys.stderr,
            )
        return ds

    def _batches(ds: MmapShardDataset, order: Sequence[int], cfg: HassConfig, which: Iterable[int]) -> Iterator[Dict[str, torch.Tensor]]:
        """The batches of the given numbers, of a data set in the given order."""
        for n in which:
            batch = collate_trajectories_torch([ds[i] for i in order[n * cfg.batch_size : (n + 1) * cfg.batch_size]])
            if cfg.count_prompt_rows:
                del batch["prompt_len"]  # without which every row is one to draft from
            yield batch

    def _load_init(model: Eagle3ThreeTapDrafter, path: Path) -> None:
        """Starts from the MTP block of a base checkpoint, or from a drafter's file with its fusion."""
        try:
            from safetensors import SafetensorError, safe_open
        except ImportError as exc:
            raise ImportError("Install safetensors to load --init-from-checkpoint") from exc
        wanted = {n for s in expected_inventory(model.arch, model.use_3tap) if s.dtype == "BF16" for n in (s.name, s.name.removesuffix(".weight"))}
        try:
            with safe_open(str(path), framework="pt", device="cpu") as f:  # only what the drafter has: a base file has more
                tensors = {name: f.get_tensor(name) for name in wanted.intersection(f.keys())}
        except SafetensorError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        loaded, missing = model.load_base_mtp_weights(tensors, with_fusion="mtp_fc_3tap.weight" in tensors)
        if missing:
            raise ValueError(f"{path} lacks {len(missing)} of the drafter's {len(loaded) + len(missing)} tensors: {', '.join(missing)}")
        print(f"[init] loaded {len(loaded)} MTP tensors from {path}", flush=True)

    def _save_state(path: Path, run: Dict[str, object], opt_step: int, model: Eagle3ThreeTapDrafter, optimizer: torch.optim.Optimizer, device: torch.device) -> None:
        state = {
            "run": run,
            "opt_step": opt_step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }
        with atomic_write(path) as f:
            torch.save(state, f)

    def _load_state(path: Path, run: Dict[str, object], model: Eagle3ThreeTapDrafter, optimizer: torch.optim.Optimizer, device: torch.device) -> int:
        """Goes on where _save_state was, and returns the steps that are done."""
        try:
            with zipfile.ZipFile(path) as archive:
                damaged = archive.testzip()  # torch.load does not compare the checksums that torch.save writes
            if damaged is not None:
                raise ValueError(f"{damaged} in it is damaged")
            state = torch.load(path, map_location="cpu", weights_only=True)
            before = {**BEFORE_THE_SETTING, **state["run"]}
            state = {name: state[name] for name in ("opt_step", "model", "optimizer", "rng", "cuda_rng")}
        except Exception as exc:  # torch has no one error for a file that it cannot read
            raise StateError(f"{path} is not the state of a run: {exc!r}") from exc
        changed = [name for name in run if before.get(name) != run[name]]
        if changed:
            raise StateError(f"{path} is from a run with other {', '.join(changed)}: only the same run can go on")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        return state["opt_step"]

    def train(
        cfg: HassConfig,
        train_dir: Optional[Path],
        val_dir: Optional[Path],
        output_dir: Path,
        init_checkpoint: Optional[Path] = None,
        synthetic_steps: int = 0,
        hooks: Optional[FrozenTrunkHooks] = None,
        resume: bool = False,
    ) -> Path:
        """Trains a drafter on the shards of train_dir, or on random batches, and returns the file with its weights.

        Every save_every steps it writes a drafter and, for a run on shards, the state that `resume` goes on from.
        """
        cfg.validate()
        # A sweep has NumPy's numbers for settings. In a state they would keep torch.load from reading it.
        cfg = replace(cfg, **{name: value.item() for name, value in vars(cfg).items() if isinstance(value, np.generic)})
        device = device_of(cfg.device)
        if synthetic_steps < 0:
            raise ValueError(f"synthetic_steps must be 0 or more, not {synthetic_steps}")
        if synthetic_steps == 0 and cfg.arch != "tiny" and (hooks is None or hooks.expert_w1 is None):
            raise ValueError(
                "training on shards needs hooks: the embedding, head, router biases and experts of the trunk that made "
                "them. Random ones, or none, would train a drafter for a trunk that does not exist"
            )
        if synthetic_steps == 0 and train_dir is None:
            raise ValueError("train_dir is required unless synthetic_steps > 0")
        if synthetic_steps > 0 and resume:
            raise StateError("a synthetic run saves no state to resume from")
        output_dir = Path(output_dir)
        state_path, run = output_dir / STATE_FILE, {}
        if state_path.exists() and not resume:
            raise StateError(f"{state_path} is from an unfinished run: resume it, or delete the file to start again")
        if resume and not state_path.exists():
            raise StateError(f"nothing to resume: there is no {state_path}")

        arch = ARCHS[cfg.arch]()
        torch.manual_seed(cfg.seed)
        trunk = hooks  # None if it is a random one, which no shards are from
        if hooks is None:
            hooks = FrozenTrunkHooks.random_synthetic(arch, device=device, seed=cfg.seed)
        hooks.check(arch)

        train_ds = val_ds = None
        per_epoch, epochs, accum = synthetic_steps, 1, 1
        if synthetic_steps == 0:
            train_ds = _open_shards(train_dir, cfg, arch, trunk)
            per_epoch, epochs, accum = len(train_ds) // cfg.batch_size, cfg.epochs, cfg.grad_accum
            if len(train_ds) and train_ds.chains(1, cfg.count_prompt_rows) == 0:
                raise ValueError(
                    f"{train_dir}: no sequence has a token behind its prompt, so there is no row to learn from. "
                    "count_prompt_rows learns from the prompts too"
                )
            if val_dir is not None:
                val_ds = _open_shards(val_dir, cfg, arch, trunk)
                if val_ds.longest <= cfg.k_steps:
                    raise ValueError(f"{val_dir}: no sequence is longer than k_steps={cfg.k_steps}, so none judges a chain")
                if val_ds.chains(cfg.k_steps, cfg.count_prompt_rows) == 0:
                    raise ValueError(
                        f"{val_dir}: no sequence has k_steps={cfg.k_steps} tokens behind its prompt, so none judges a chain. "
                        "count_prompt_rows judges the chains of the prompts too"
                    )
            run = {k: v for k, v in asdict(cfg).items() if k not in ("device", "log_every", "save_every", "extra_args")}
            run["step_weights"] = [float(w) for w in cfg.step_weights[: cfg.k_steps]]
            run["shards"] = [[shard.path.name, shard.header.file_bytes] for shard in train_ds.shards]
        masked = train_ds is not None and train_ds.knows_prompts and not cfg.count_prompt_rows
        total_opt_steps = per_epoch * epochs // accum
        if total_opt_steps == 0:
            raise ValueError(
                f"{train_dir}: {len(train_ds)} sequences are {per_epoch} batches of {cfg.batch_size}, and {epochs} epochs of "
                f"them not one step of {accum}"
            )
        warmup_steps = int(total_opt_steps * cfg.warmup_ratio)

        model = Eagle3ThreeTapDrafter(arch, use_3tap=cfg.use_3tap).to(device)
        if init_checkpoint is not None and not resume:
            _load_init(model, init_checkpoint)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.lr,
            betas=(0.9, 0.95),
            weight_decay=cfg.weight_decay,
        )
        opt_step = _load_state(state_path, run, model, optimizer, device) if resume else 0
        if resume:
            print(f"[resume] {opt_step} of {total_opt_steps} steps are done", flush=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        tempfile.TemporaryFile(dir=output_dir).close()  # An error now, and not at the first save, which loses all steps before it

        def ss_prob(step: int) -> float:
            return scheduled_sampling_prob(step, total_opt_steps, cfg.ss_start, cfg.ss_end)

        def export(name: str, epoch: int, val_alpha: Optional[List[float]] = None, val_e_l: Optional[Dict[int, float]] = None) -> Path:
            meta = build_default_metadata(
                base_model=cfg.base_model,
                epoch=epoch,
                opt_step=opt_step,
                ss_prob=ss_prob(opt_step - 1),
                kl_weight=cfg.kl_weight,
                ce_weight=cfg.ce_weight,
                cos_weight=cfg.cos_weight,
                step_weights=cfg.step_weights[: cfg.k_steps],
                val_alpha=val_alpha,
                val_e_l=val_e_l,
                use_3tap=cfg.use_3tap,
                l1_weight=cfg.l1_weight,
            )
            if masked:
                meta["prompt_rows"] = "masked"  # val_alpha and val_E_L are then of the rows that the trunk wrote
            return model.export_safetensors(output_dir / name, metadata=meta)

        def batches(epoch: int, which: range) -> Iterator[Dict[str, torch.Tensor]]:
            if train_ds is not None:
                g = torch.Generator().manual_seed(cfg.seed)
                order = [torch.randperm(len(train_ds), generator=g) for _ in range(epoch)][-1].tolist()
                yield from _batches(train_ds, order, cfg, which)
                return
            for n in which:
                yield make_synthetic_batch(
                    arch, batch_size=cfg.batch_size, seq_len=min(cfg.max_seq_len, 16), top_k=min(16, arch.shortlist), device=device, seed=cfg.seed + n + 1
                )

        def batches_with_shares(done: int) -> Iterator[Tuple[Dict[str, torch.Tensor], List[List[float]]]]:
            """What is left of the run after `done` batches. Those of a step are read together, to know their shares."""
            epoch = done // per_epoch + 1
            rest = itertools.chain.from_iterable(
                batches(e, range(done % per_epoch if e == epoch else 0, per_epoch)) for e in range(epoch, epochs + 1)
            )
            for _ in range(done // accum, total_opt_steps):  # The batches after that do not fill a step.
                step = [{k: v.to(device) for k, v in batch.items()} for batch in itertools.islice(rest, accum)]
                yield from zip(step, shares_of_step(hooks, step, cfg.k_steps))

        done = opt_step * accum  # batches
        good = bad_steps = 0
        learns = False  # whether a batch of the step has a row that counts in its loss (`judged`)
        step_loss = 0.0
        val_alpha: Optional[List[float]] = None
        val_e_l: Optional[Dict[int, float]] = None
        t0 = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        left = batches_with_shares(done)
        # A run that resumes after the last batch of an epoch goes back to it, for the validation that is still to come.
        for epoch in range(max(done - 1, 0) // per_epoch + 1, epochs + 1):
            model.train()
            for batch, shares in itertools.islice(left, epoch * per_epoch - done):
                ss = ss_prob(opt_step)
                with bf16_autocast(cfg, device):
                    loss, m = hass_unroll_step(model, hooks, batch, cfg, ss_prob=ss, shares=shares)
                done += 1
                if math.isfinite(m["loss"]):
                    loss.backward()
                    step_loss += m["loss"]
                    good += 1
                    learns = learns or bool(judged(batch, 1).any())  # A row that counts in a later pass counts in the first.
                else:
                    print(f"[warn] epoch {epoch}: the loss of a batch is {m['loss']}. It is left out", file=sys.stderr)
                if done % accum != 0:
                    continue

                lr = cfg.lr * cosine_lr_multiplier(opt_step, total_opt_steps, warmup_steps, cfg.min_lr_ratio)
                opt_step += 1
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                stepped = False
                if good and not learns:
                    # Its loss is 0 and so is its gradient, and the optimizer would still move the weights: by their
                    # decay, and by what it remembers of the steps before.
                    print(
                        f"[warn] step {opt_step} has no row to learn from: every row of its batches is a row of a prompt, "
                        "or has none behind it. It is skipped, and changes nothing",
                        file=sys.stderr,
                    )
                elif good and math.isfinite(float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))):
                    optimizer.step()
                    bad_steps = 0
                    stepped = True
                else:
                    bad_steps += 1
                    print(f"[warn] step {opt_step} has no finite gradient. It changes nothing", file=sys.stderr)
                    if bad_steps == MAX_BAD_STEPS:
                        raise RuntimeError(f"{bad_steps} steps in a row had no finite gradient")
                optimizer.zero_grad(set_to_none=True)
                good, learns = 0, False

                if cfg.log_every > 0 and (opt_step % cfg.log_every == 0 or opt_step == total_opt_steps):
                    e_l = " ".join(f"E[L@K{k}]={m.get(f'E_L_K{k}', 0.0):.3f}" for k in sorted({min(3, cfg.k_steps), cfg.k_steps}))
                    print(
                        f"[ep {epoch}/{epochs} step {opt_step}/{total_opt_steps}] ss={ss:.3f} lr={lr:.2e} "
                        f"loss={f'{step_loss:.4f}' if stepped else 'none'} {e_l} ({time.monotonic() - t0:.1f}s)",
                        flush=True,  # A log file would have it after some hundred lines, and not at all if the run is killed.
                    )
                step_loss = 0.0
                if train_ds is not None and cfg.save_every > 0 and opt_step % cfg.save_every == 0:
                    export(f"eagle3_hass_step{opt_step:06d}.safetensors", epoch)
                    _save_state(state_path, run, opt_step, model, optimizer, device)

            if val_ds is not None:
                in_order = _batches(val_ds, range(len(val_ds)), cfg, range(-(-len(val_ds) // cfg.batch_size)))
                val_alpha, val_e_l = evaluate_hass(model, hooks, in_order, cfg, device)
                print(
                    f"[val ep {epoch}] alpha={[round(a, 4) for a in val_alpha]} "
                    f"E[L]={json.dumps({f'K{k}': round(v, 4) for k, v in val_e_l.items()})}",
                    flush=True,
                )

        final_path = export("eagle3_hass_final.safetensors", epochs, val_alpha, val_e_l)
        state_path.unlink(missing_ok=True)
        return final_path


def _step_weights(text: str) -> Tuple[float, ...]:
    return tuple(float(w) for w in text.split(","))


def main(argv: Optional[List[str]] = None) -> int:
    if not HAS_TORCH:
        raise SystemExit("PyTorch is not installed in this environment. Run train_hass.py on a host with torch>=2.4.")

    ap = argparse.ArgumentParser(description="Train a 3-tap EAGLE-3 drafter with HASS (ADR-013).")
    ap.add_argument("--train-dir", type=Path, default=None, help="Directory of training .e3hs shards")
    ap.add_argument("--val-dir", type=Path, default=None, help="Optional directory of validation .e3hs shards")
    ap.add_argument("--output-dir", type=Path, required=True, help="Output directory for SafeTensors checkpoints")
    ap.add_argument("--init-from-checkpoint", type=Path, default=None, help="Base HF SafeTensors with initial MTP weights")
    ap.add_argument("--arch", choices=["nemochonk", "tiny"], default="nemochonk")
    ap.add_argument("--base-model", default="NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--k-steps", type=int, default=5)
    ap.add_argument("--step-weights", type=_step_weights, default=HassConfig.step_weights, help="Loss weight of each pass, separated by commas")
    ap.add_argument("--kl-weight", type=float, default=0.65)
    ap.add_argument("--ce-weight", type=float, default=0.35)
    ap.add_argument("--cos-weight", type=float, default=0.05)
    ap.add_argument("--l1-weight", type=float, default=0.0)
    ap.add_argument("--ss-start", type=float, default=0.0)
    ap.add_argument("--ss-end", type=float, default=0.35)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument(
        "--long-sequences",
        choices=LONG_SEQUENCES,
        default="error",
        help="What becomes of a sequence of more than --max-seq-len tokens: an error, its first tokens alone, or nothing",
    )
    ap.add_argument(
        "--count-prompt-rows",
        action="store_true",
        help="Count the chains that start within a prompt in the loss and the metrics, as shards without prompt lengths make a run do",
    )
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-bf16-autocast", action="store_true")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=200, help="Steps between two saved drafters and states, 0 for none")
    ap.add_argument("--resume", action="store_true", help="Go on with the unfinished run in --output-dir")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--synthetic-steps", type=int, default=0, help="Run N synthetic smoke steps instead of reading shards")
    ap.add_argument(
        "--trunk",
        type=Path,
        default=None,
        help="The .splug artifact of the trunk that made the shards: its embedding, draft head, router biases and MTP experts are the hooks",
    )
    ap.add_argument("--trunk-unchecked", action="store_true", help="Do not compute the CRC32C of the tensors that --trunk reads")
    args = ap.parse_args(argv)

    cfg = HassConfig(
        arch=args.arch,
        base_model=args.base_model,
        k_steps=args.k_steps,
        step_weights=args.step_weights,
        kl_weight=args.kl_weight,
        ce_weight=args.ce_weight,
        cos_weight=args.cos_weight,
        l1_weight=args.l1_weight,
        ss_start=args.ss_start,
        ss_end=args.ss_end,
        lr=args.lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_seq_len=args.max_seq_len,
        long_sequences=args.long_sequences,
        count_prompt_rows=args.count_prompt_rows,
        epochs=args.epochs,
        device=args.device,
        use_bf16_autocast=not args.no_bf16_autocast,
        log_every=args.log_every,
        save_every=args.save_every,
        seed=args.seed,
    )
    try:
        cfg.validate()
        device_of(cfg.device)
    except ValueError as exc:
        ap.error(str(exc))
    if args.synthetic_steps < 0:
        ap.error(f"--synthetic-steps must be 0 or more, not {args.synthetic_steps}")
    if args.synthetic_steps == 0 and args.train_dir is None:
        ap.error("--train-dir is required unless --synthetic-steps > 0")
    hooks = None
    if args.trunk_unchecked and args.trunk is None:
        ap.error("--trunk-unchecked says how to read --trunk, and there is none")
    if args.trunk is not None:
        from trunk import load_trunk_hooks  # here, so that a run without --trunk needs nothing of it

        try:
            hooks = load_trunk_hooks(args.trunk, ARCHS[cfg.arch](), device_of(cfg.device), verify=not args.trunk_unchecked, log=print)
        except (OSError, ValueError) as exc:  # a SplugError is a ValueError
            ap.error(f"--trunk: {exc}")
    try:
        out = train(
            cfg=cfg,
            train_dir=args.train_dir,
            val_dir=args.val_dir,
            output_dir=args.output_dir,
            init_checkpoint=args.init_from_checkpoint,
            synthetic_steps=args.synthetic_steps,
            hooks=hooks,
            resume=args.resume,
        )
    except StateError as exc:
        ap.error(str(exc))
    print(f"Exported drafter overlay: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
