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
  - Exports exact 25-tensor SafeTensors overlays ready for:
      sparkplug convert --base model.splug --eagle3 drafter.safetensors -o out.splug
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from dataset import MmapShardDataset, collate_trajectories_torch
from model import (
    HAS_TORCH,
    Eagle3Arch,
    Eagle3ThreeTapDrafter,
    FrozenTrunkHooks,
    build_default_metadata,
)

if HAS_TORCH:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader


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
    epochs: int = 3
    warmup_ratio: float = 0.05
    seed: int = 42
    device: str = "cuda"
    use_bf16_autocast: bool = True
    log_every: int = 10
    save_every: int = 200
    extra_args: Dict[str, object] = field(default_factory=dict)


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
        rollout is forward.rs::draft from each row.
        """
        rows = tokens.shape[1] - 1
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

    def topk_kl_and_ce_loss(
        pred_logits: torch.Tensor,  # [N, rows of the head]
        teacher_topk_ids: torch.Tensor,  # [N, K_top] token ids
        teacher_topk_logits: torch.Tensor,  # [N, K_top]
        valid_mask: torch.Tensor,  # [N] bool
        hooks: FrozenTrunkHooks,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Top-K teacher KL divergence and top-1 CE loss, over those of the teacher's tokens that the head has."""
        rows, held = hooks.rows_of(teacher_topk_ids)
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

    def hass_unroll_step(
        model: Eagle3ThreeTapDrafter,
        hooks: FrozenTrunkHooks,
        batch: Dict[str, torch.Tensor],
        cfg: HassConfig,
        ss_prob: float,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """The HASS loss of a batch of on-policy trajectories, K steps of BPTT through draft_rollout.

        Pass j of the chain from row t is held against row t+1+j of the trunk. Acceptance is counted over the chains
        that have such a row for every pass: alpha_k{j+1} is how many of them agree with it at pass j, whatever came
        before, and accepted_k{j+1} how many agree at each pass up to j, so that E_L_K{k} is 1 + the mean number of
        drafts before the first that is refused.
        """
        tokens = batch["tokens"]  # [B, T]
        topk_ids = batch["teacher_topk_ids"]  # [B, T, K_top]
        topk_logits = batch["teacher_topk_logits"]  # [B, T, K_top]
        mask = batch["mask"]  # [B, T]
        fin = batch["taps"][:, :, 2, :]  # [B, T, d]

        seqlen = tokens.shape[1]
        k_steps = min(cfg.k_steps, seqlen - 1)
        if k_steps <= 0:
            raise ValueError(f"Sequence length {seqlen} too short for HASS unrolling")

        total_loss = torch.zeros((), dtype=torch.float32, device=tokens.device)
        step_weights = cfg.step_weights[:k_steps]
        weight_sum = sum(step_weights)

        counted = mask[:, cfg.k_steps :]  # the chain from row t counts if row t + K is there
        chains = int(counted.sum())
        accepted = counted
        metrics: Dict[str, float] = {"chains": chains}

        for j, out in enumerate(draft_rollout(model, hooks, tokens, batch["taps"], k_steps, ss_prob)):
            valid = mask[:, 1 + j :]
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

            step_loss = (
                cfg.kl_weight * kl
                + cfg.ce_weight * ce
                + cfg.cos_weight * cos_loss
                + cfg.l1_weight * l1_loss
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

    def bf16_autocast(cfg: HassConfig, device: torch.device) -> torch.autocast:
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.use_bf16_autocast)

    @torch.no_grad()
    def evaluate_hass(
        model: Eagle3ThreeTapDrafter,
        hooks: FrozenTrunkHooks,
        loader: DataLoader,
        cfg: HassConfig,
        device: torch.device,
    ) -> Tuple[List[float], Dict[int, float]]:
        """val_alpha[0..K-1] and E[L] at K=1..K over all chains of the set, as the published files give them.

        The chains read the recorded tokens, since a row of the trunk judges a draft only after those. That changes
        nothing for a chain that is still accepted: on a greedy trajectory its drafts are the recorded tokens.
        """
        model.eval()
        chains, agreed, accepted = 0.0, [0.0] * cfg.k_steps, [0.0] * cfg.k_steps

        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with bf16_autocast(cfg, device):
                _, m = hass_unroll_step(model, hooks, batch, cfg, ss_prob=0.0)
            chains += m["chains"]
            for j in range(cfg.k_steps):
                agreed[j] += m.get(f"alpha_k{j+1}", 0.0) * m["chains"]
                accepted[j] += m.get(f"accepted_k{j+1}", 0.0) * m["chains"]

        model.train()
        val_alpha = [n / max(1.0, chains) for n in agreed]
        return val_alpha, expected_accepted_length([n / max(1.0, chains) for n in accepted])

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

    def train(
        cfg: HassConfig,
        train_dir: Optional[Path],
        val_dir: Optional[Path],
        output_dir: Path,
        init_checkpoint: Optional[Path] = None,
        synthetic_steps: int = 0,
        hooks: Optional[FrozenTrunkHooks] = None,
    ) -> Path:
        if hooks is None and synthetic_steps == 0 and cfg.arch != "tiny":
            raise ValueError(
                "training on shards needs hooks: the embedding, head, router biases and experts of the trunk that made "
                "them. Random ones would train a drafter for a trunk that does not exist"
            )
        random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)

        arch = Eagle3Arch.nemochonk_nano() if cfg.arch == "nemochonk" else Eagle3Arch.tiny()
        device = torch.device(cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu")

        model = Eagle3ThreeTapDrafter(arch, use_3tap=cfg.use_3tap).to(device)
        if init_checkpoint is not None:
            try:
                from safetensors.torch import load_file
            except ImportError as exc:
                raise ImportError("Install safetensors to load --init-from-checkpoint") from exc
            sd = load_file(str(init_checkpoint), device="cpu")
            loaded, missing = model.load_base_mtp_weights(sd)
            print(f"[init] loaded {len(loaded)} base MTP tensors, missing={len(missing)}")

        if hooks is None:
            hooks = FrozenTrunkHooks.random_synthetic(arch, device=device, seed=cfg.seed)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.lr,
            betas=(0.9, 0.95),
            weight_decay=cfg.weight_decay,
        )

        output_dir.mkdir(parents=True, exist_ok=True)

        if synthetic_steps > 0:
            total_opt_steps = synthetic_steps
            warmup_steps = max(1, int(total_opt_steps * cfg.warmup_ratio))
            for opt_step in range(1, total_opt_steps + 1):
                ss = scheduled_sampling_prob(opt_step - 1, total_opt_steps, cfg.ss_start, cfg.ss_end)
                lr_mult = cosine_lr_multiplier(opt_step - 1, total_opt_steps, warmup_steps, cfg.min_lr_ratio)
                for pg in optimizer.param_groups:
                    pg["lr"] = cfg.lr * lr_mult

                batch = make_synthetic_batch(
                    arch, batch_size=cfg.batch_size, seq_len=min(cfg.max_seq_len, 16), top_k=min(16, arch.shortlist), device=device, seed=cfg.seed + opt_step
                )
                optimizer.zero_grad(set_to_none=True)
                with bf16_autocast(cfg, device):
                    loss, m = hass_unroll_step(model, hooks, batch, cfg, ss_prob=ss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
                if opt_step % max(1, cfg.log_every) == 0 or opt_step == total_opt_steps:
                    print(f"[step {opt_step}/{total_opt_steps}] ss={ss:.3f} lr={cfg.lr*lr_mult:.2e} loss={m['loss']:.4f} E[L@K5]={m.get('E_L_K5', 0.0):.3f}")

            out_file = output_dir / "eagle3_hass_final.safetensors"
            meta = build_default_metadata(
                base_model=cfg.base_model,
                epoch=1,
                opt_step=total_opt_steps,
                ss_prob=cfg.ss_end,
                kl_weight=cfg.kl_weight,
                ce_weight=cfg.ce_weight,
                cos_weight=cfg.cos_weight,
                step_weights=cfg.step_weights,
                use_3tap=cfg.use_3tap,
            )
            return model.export_safetensors(out_file, metadata=meta)

        assert train_dir is not None, "--train-dir is required unless --synthetic-steps > 0"
        train_ds = MmapShardDataset.from_dir(train_dir, max_seq_len=cfg.max_seq_len, return_torch=True)
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            collate_fn=collate_trajectories_torch,
            drop_last=True,
        )
        val_loader = None
        if val_dir is not None:
            val_ds = MmapShardDataset.from_dir(val_dir, max_seq_len=cfg.max_seq_len, return_torch=True)
            val_loader = DataLoader(
                val_ds,
                batch_size=cfg.batch_size,
                shuffle=False,
                collate_fn=collate_trajectories_torch,
            )

        steps_per_epoch = max(1, len(train_loader) // max(1, cfg.grad_accum))
        total_opt_steps = steps_per_epoch * cfg.epochs
        warmup_steps = int(total_opt_steps * cfg.warmup_ratio)

        opt_step = 0
        micro_step = 0
        last_ss = cfg.ss_start
        val_alpha: Optional[List[float]] = None
        val_e_l: Optional[Dict[int, float]] = None
        t0 = time.monotonic()

        optimizer.zero_grad(set_to_none=True)
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            for batch in train_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                ss = scheduled_sampling_prob(opt_step, total_opt_steps, cfg.ss_start, cfg.ss_end)
                last_ss = ss
                with bf16_autocast(cfg, device):
                    loss, m = hass_unroll_step(model, hooks, batch, cfg, ss_prob=ss)
                    scaled_loss = loss / float(cfg.grad_accum)
                scaled_loss.backward()
                micro_step += 1

                if micro_step % cfg.grad_accum == 0:
                    opt_step += 1
                    lr_mult = cosine_lr_multiplier(opt_step - 1, total_opt_steps, warmup_steps, cfg.min_lr_ratio)
                    for pg in optimizer.param_groups:
                        pg["lr"] = cfg.lr * lr_mult
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                    if opt_step % cfg.log_every == 0:
                        dt = time.monotonic() - t0
                        print(
                            f"[ep {epoch}/{cfg.epochs} step {opt_step}/{total_opt_steps}] "
                            f"ss={ss:.3f} lr={cfg.lr*lr_mult:.2e} loss={m['loss']:.4f} "
                            f"E[L@K3]={m.get('E_L_K3', 0.0):.3f} E[L@K5]={m.get('E_L_K5', 0.0):.3f} ({dt:.1f}s)"
                        )
                    if cfg.save_every > 0 and opt_step % cfg.save_every == 0:
                        ckpt_path = output_dir / f"eagle3_hass_step{opt_step:06d}.safetensors"
                        meta = build_default_metadata(
                            base_model=cfg.base_model,
                            epoch=epoch,
                            opt_step=opt_step,
                            ss_prob=ss,
                            kl_weight=cfg.kl_weight,
                            ce_weight=cfg.ce_weight,
                            cos_weight=cfg.cos_weight,
                            step_weights=cfg.step_weights,
                            val_alpha=val_alpha,
                            val_e_l=val_e_l,
                            use_3tap=cfg.use_3tap,
                        )
                        model.export_safetensors(ckpt_path, metadata=meta)

            if val_loader is not None:
                val_alpha, val_e_l = evaluate_hass(model, hooks, val_loader, cfg, device)
                print(
                    f"[val ep {epoch}] alpha={[round(a, 4) for a in val_alpha]} "
                    f"E[L]={json.dumps({f'K{k}': round(v, 4) for k, v in val_e_l.items()})}"
                )

        final_path = output_dir / "eagle3_hass_final.safetensors"
        meta = build_default_metadata(
            base_model=cfg.base_model,
            epoch=cfg.epochs,
            opt_step=opt_step,
            ss_prob=last_ss,
            kl_weight=cfg.kl_weight,
            ce_weight=cfg.ce_weight,
            cos_weight=cfg.cos_weight,
            step_weights=cfg.step_weights,
            val_alpha=val_alpha,
            val_e_l=val_e_l,
            use_3tap=cfg.use_3tap,
        )
        return model.export_safetensors(final_path, metadata=meta)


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
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-bf16-autocast", action="store_true")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--synthetic-steps", type=int, default=0, help="Run N synthetic smoke steps instead of reading shards")
    args = ap.parse_args(argv)

    cfg = HassConfig(
        arch=args.arch,
        base_model=args.base_model,
        k_steps=args.k_steps,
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
        epochs=args.epochs,
        device=args.device,
        use_bf16_autocast=not args.no_bf16_autocast,
        log_every=args.log_every,
        save_every=args.save_every,
        seed=args.seed,
    )
    out = train(
        cfg=cfg,
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        output_dir=args.output_dir,
        init_checkpoint=args.init_from_checkpoint,
        synthetic_steps=args.synthetic_steps,
    )
    print(f"Exported drafter overlay: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
