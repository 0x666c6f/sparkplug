# EAGLE-3 3-Tap HASS Drafter Trainer (`ADR-013`)

Self-contained PyTorch training and on-policy data pipeline for the 25-tensor 3-tap EAGLE-3 drafter consumed by `crates/sparkplug-eagle3` and `sparkplug convert --base ... --eagle3 ...`.

- **100% lossless target distribution**: the 95B trunk, routed experts, router biases, embeddings, and LM head remain frozen. Only the ~110M-parameter MTP overlay (`219.6 MB`, 18 BF16 weights + 7 F32 `qscale_weight` tensors) is trained and exported.
- **Exact sparkplug parity**: tensor names, shapes, BF16/F32 dtypes, F32-then-BF16 SafeTensors payload ordering, `compute_mxfp8_qscale_f32` upward power-of-2 scales, tap indices `{2, 20, 39}`, and `__metadata__` keys match `crates/sparkplug-eagle3/src/inventory.rs` and `forward.rs`.

## 1. Collect On-Policy Trajectories

Run against a live Sparkplug OpenAI-compatible server (`c16` default concurrency, resumable JSONL):

```bash
python3 tools/eagle3_hass_train/generate_onpolicy.py \
  --prompts prompts.jsonl \
  --output trajectories.jsonl \
  --url http://127.0.0.1:8000/v1/chat/completions \
  --model nemochonk-nano \
  --concurrency 16 \
  --max-tokens 1024 \
  --temperature 0.0
```

Each input line accepts `{"id": "...", "messages": [...]}` or `{"id": "...", "prompt": "..."}`.

## 2. Binary Mmap Shard Format (`.e3hs`)

`dataset.py` provides `ShardWriter` and `MmapShardDataset` for prefill-extracted trajectories:

| Array | Dtype | Shape | Notes |
|---|---|---|---|
| `seq_offsets` | `int64` | `[num_seqs + 1]` | Prefix sums of sequence lengths |
| `tokens` | `int32` | `[total_tokens]` | On-policy token IDs |
| `taps_bf16` | `uint16` (BF16) | `[total_tokens, 3, d_model]` | `t0 = u(xa_3)`, `t1 = u(xa_21)`, `t2 = fin` (verbatim) |
| `teacher_topk_ids` | `int32` | `[total_tokens, 64]` | Top-64 target logit token IDs |
| `teacher_topk_logits` | `float16` | `[total_tokens, 64]` | Top-64 target logit values |

## 3. Train on a Single GPU (DGX Spark GB10 or H100)

The 110M-parameter drafter fits in `< 6 GB` of VRAM with BF16 autocast:

```bash
python3 tools/eagle3_hass_train/train_hass.py \
  --train-dir data/shards/train \
  --val-dir data/shards/val \
  --output-dir runs/eagle3_hass_v1 \
  --init-from-checkpoint /path/to/base_mtp_weights.safetensors \
  --k-steps 5 \
  --ss-start 0.0 --ss-end 0.35 \
  --kl-weight 0.65 --ce-weight 0.35 --cos-weight 0.05 \
  --lr 3e-4 --batch-size 4 --grad-accum 4 \
  --max-seq-len 1024 --epochs 3
```

Quick synthetic smoke check on CPU or GPU (no shards required):

```bash
python3 tools/eagle3_hass_train/train_hass.py \
  --arch tiny --device cpu --synthetic-steps 2 --output-dir /tmp/eagle3_smoke
```

## 4. Graft Into a `.splug` Artifact

```bash
sparkplug convert \
  --base nemochonk-nano.splug \
  --eagle3 runs/eagle3_hass_v1/eagle3_hass_final.safetensors \
  -o nemochonk-nano-eagle3.splug \
  --reproducible

sparkplug convert --verify nemochonk-nano-eagle3.splug
sparkplug convert --inspect nemochonk-nano-eagle3.splug --json | jq .provenance.eagle3
```

## 5. Run Unit Tests

```bash
pytest tools/eagle3_hass_train/test_eagle3_hass.py
# or
python3 -m unittest discover -s tools/eagle3_hass_train -p "test_*.py"
```
