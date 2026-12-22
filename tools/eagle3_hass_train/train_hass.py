#!/usr/bin/env python3
"""HASS (Harmonized Speculative Sampling) trainer for 3-tap EAGLE-3 drafter (ADR-013).

Key features:
  - K=5 BPTT unrolling with configurable per-step weights [1.0, 0.95, 0.9, 0.65, 0.45].
  - Scheduled sampling probability ramping linearly from 0.0 -> 0.35 across training.
  - Loss = kl_weight * top-K teacher KL + ce_weight * top-1 CE
           + cos_weight * (1 - cosine_sim(h_pred, h_target)) + l1_weight * L1(h_pred, h_target).
  - AdamW + cosine LR schedule with warmup, BF16 autocast, gradient accumulation & clipping.
  - Validation metrics: per-position acceptance val_alpha[0..K-1] and E[L] at K=1..5.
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
from typing import Dict, List, Optional, Sequence, Tuple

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


def expected_accepted_length(alphas: Sequence[float]) -> Dict[int, float]:
    """Compute E[L] at K=1..len(alphas) from per-position acceptance probabilities.

    E[L_K] = 1 + sum_{j=1..K} prod_{i=1..j} alpha_i.
    """
    out: Dict[int, float] = {}
    prod = 1.0
    acc = 1.0
    for k, a in enumerate(alphas, start=1):
        prod *= float(a)
        acc += prod
        out[k] = acc
    return out


if HAS_TORCH:

    def topk_kl_and_ce_loss(
        pred_logits: torch.Tensor,  # [N, V]
        teacher_topk_ids: torch.Tensor,  # [N, K_top]
        teacher_topk_logits: torch.Tensor,  # [N, K_top]
        valid_mask: torch.Tensor,  # [N] bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute top-K teacher KL divergence, top-1 CE loss, and top-1 greedy agreement."""
        if not bool(valid_mask.any()):
            zero = pred_logits.sum() * 0.0
            return zero, zero, zero

        p_logits = pred_logits[valid_mask].float()  # [M, V]
        t_ids = teacher_topk_ids[valid_mask].long()  # [M, K_top]
        t_logits = teacher_topk_logits[valid_mask].float()  # [M, K_top]

        # Student log-probs gathered at teacher top-K token ids
        log_probs_full = F.log_softmax(p_logits, dim=-1)
        student_topk_logp = torch.gather(log_probs_full, dim=-1, index=t_ids)  # [M, K_top]
        teacher_topk_probs = F.softmax(t_logits, dim=-1)
        teacher_topk_logp = F.log_softmax(t_logits, dim=-1)

        kl = (teacher_topk_probs * (teacher_topk_logp - student_topk_logp)).sum(dim=-1).mean()
        top1_target = t_ids[:, 0]
        ce = F.nll_loss(log_probs_full, top1_target)
        agree = (p_logits.argmax(dim=-1) == top1_target).float().mean()
        return kl, ce, agree

    def hass_unroll_step(
        model: Eagle3ThreeTapDrafter,
        hooks: FrozenTrunkHooks,
        batch: Dict[str, torch.Tensor],
        cfg: HassConfig,
        ss_prob: float,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Run K-step HASS BPTT unrolling over a batch of on-policy trajectories.

        At unroll step j (0 <= j < K):
          - Position t predicts target token/hidden at position t + 1 + j.
          - For j == 0: input hidden is h_fused(taps[:, t]) and input token is tokens[:, t].
          - For j > 0: scheduled sampling mixes teacher-forced trunk hidden/token at t+j
            with the drafter's own predicted hidden/token from step j-1 (with prob ss_prob),
            preserving gradient flow through the drafter's predicted hidden state.
        """
        tokens = batch["tokens"]  # [B, T]
        taps = batch["taps"]  # [B, T, 3, d]
        topk_ids = batch["teacher_topk_ids"]  # [B, T, K_top]
        topk_logits = batch["teacher_topk_logits"]  # [B, T, K_top]
        mask = batch["mask"]  # [B, T]

        bsz, seqlen = tokens.shape
        k_steps = min(cfg.k_steps, seqlen - 1)
        if k_steps <= 0:
            raise ValueError(f"Sequence length {seqlen} too short for HASS unrolling")

        # Trunk fused hidden states for all positions
        t0, t1, fin = taps[:, :, 0, :], taps[:, :, 1, :], taps[:, :, 2, :]
        h_fused_all = model.fuse_taps(t0, t1, fin)  # [B, T, d]

        total_loss = h_fused_all.new_zeros((), dtype=torch.float32)
        step_weights = cfg.step_weights[:k_steps]
        weight_sum = sum(step_weights)

        prev_hidden: Optional[torch.Tensor] = None
        prev_pred_tok: Optional[torch.Tensor] = None

        metrics: Dict[str, float] = {}
        alphas: List[float] = []

        for j in range(k_steps):
            # Predict position (t + 1 + j) from state at (t + j)
            span = seqlen - 1 - j
            if span <= 0:
                break

            target_idx_start = 1 + j
            target_idx_end = 1 + j + span

            if j == 0:
                in_tokens = tokens[:, :span]
                in_hidden = h_fused_all[:, :span, :]
            else:
                assert prev_hidden is not None and prev_pred_tok is not None
                # Slice previous predictions to match current span (drop last position)
                pred_h = prev_hidden[:, :span, :]
                pred_t = prev_pred_tok[:, :span]
                teacher_h = h_fused_all[:, j : j + span, :]
                teacher_t = tokens[:, j : j + span]

                if ss_prob <= 0.0:
                    in_hidden = teacher_h
                    in_tokens = teacher_t
                elif ss_prob >= 1.0:
                    in_hidden = pred_h
                    in_tokens = pred_t
                else:
                    use_pred = torch.rand(bsz, span, device=tokens.device) < ss_prob
                    in_hidden = torch.where(use_pred.unsqueeze(-1), pred_h, teacher_h)
                    in_tokens = torch.where(use_pred, pred_t, teacher_t)

            # Causal block pass over the span
            normed, _ = model.forward_block(in_tokens, in_hidden, hooks=hooks, kv_cache=None, is_causal=True)
            logits = model.project_logits(normed, hooks=hooks)  # [B, span, V]

            valid = mask[:, target_idx_start:target_idx_end]
            t_ids = topk_ids[:, target_idx_start:target_idx_end, :]
            t_logits = topk_logits[:, target_idx_start:target_idx_end, :]
            target_h = fin[:, target_idx_start:target_idx_end, :].float()

            kl, ce, agree = topk_kl_and_ce_loss(
                logits.reshape(-1, logits.shape[-1]),
                t_ids.reshape(-1, t_ids.shape[-1]),
                t_logits.reshape(-1, t_logits.shape[-1]),
                valid.reshape(-1),
            )

            # Hidden-state alignment losses (cosine + optional L1)
            pred_h_f = normed.float()[valid]
            targ_h_f = target_h[valid]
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

            alphas.append(float(agree.detach().item()))
            metrics[f"kl_k{j+1}"] = float(kl.detach().item())
            metrics[f"ce_k{j+1}"] = float(ce.detach().item())
            metrics[f"alpha_k{j+1}"] = float(agree.detach().item())

            prev_hidden = normed
            prev_pred_tok = logits.detach().argmax(dim=-1)

        metrics["loss"] = float(total_loss.detach().item())
        for k, el in expected_accepted_length(alphas).items():
            metrics[f"E_L_K{k}"] = el
        return total_loss, metrics

    @torch.no_grad()
    def evaluate_hass(
        model: Eagle3ThreeTapDrafter,
        hooks: FrozenTrunkHooks,
        loader: DataLoader,
        cfg: HassConfig,
        device: torch.device,
    ) -> Tuple[List[float], Dict[int, float]]:
        """Evaluate per-position acceptance val_alpha[0..K-1] and E[L] at K=1..K."""
        model.eval()
        alpha_sums = [0.0] * cfg.k_steps
        n_batches = 0

        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            # Pure autoregressive evaluation (ss_prob = 1.0)
            _, m = hass_unroll_step(model, hooks, batch, cfg, ss_prob=1.0)
            for j in range(cfg.k_steps):
                alpha_sums[j] += m.get(f"alpha_k{j+1}", 0.0)
            n_batches += 1

        model.train()
        if n_batches == 0:
            val_alpha = [0.0] * cfg.k_steps
        else:
            val_alpha = [s / n_batches for s in alpha_sums]
        return val_alpha, expected_accepted_length(val_alpha)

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
        topk_ids = torch.randint(0, arch.shortlist, (batch_size, seq_len, top_k), generator=g, dtype=torch.long)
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
    ) -> Path:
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

        hooks = FrozenTrunkHooks.random_synthetic(arch, device=device, seed=cfg.seed)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.lr,
            betas=(0.9, 0.95),
            weight_decay=cfg.weight_decay,
        )

        output_dir.mkdir(parents=True, exist_ok=True)
        autocast_device = "cuda" if device.type == "cuda" else "cpu"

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
                with torch.amp.autocast(device_type=autocast_device, dtype=torch.bfloat16, enabled=cfg.use_bf16_autocast):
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
                with torch.amp.autocast(device_type=autocast_device, dtype=torch.bfloat16, enabled=cfg.use_bf16_autocast):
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
