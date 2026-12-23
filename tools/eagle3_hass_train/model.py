"""EAGLE-3 3-tap drafter model and exact SafeTensors exporter for sparkplug (ADR-013).

Matches crates/sparkplug-eagle3/src/{arch,inventory,forward}.rs:
  - 25 SafeTensors tensors: 7 F32 qscale_weight tensors + 18 BF16 weights.
  - Tap layers {2, 20, 39}: t0 = u(xa_3), t1 = u(xa_21), t2 = fin (verbatim);
    h_cat = [t0 || t1 || u(t2)] in BF16;
    h_fused = bf16(bf16(mtp_fc_3tap @ h_cat) + fin) with zero-init residual.
  - MTP block (mtp_layers.0): DSA MQA attention over K and V in FP8 (K11) +
    K05 sigmoid-bias top-k MoE routing + latent down/norm/up + shared expert
    (clamped ReLU^2, clamp=16.0). The DSA indexer is not modelled: it leaves
    nothing out of a context of up to idx_topk rows, and longer ones are refused.
  - Frozen trunk hooks: embed, lm_head (full or shortlist), router_bias, and
    routed experts W1/W2 are never updated and never exported in the overlay.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from files import atomic_write

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised when torch is absent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


BLOCK_PREFIX = "mtp_layers.0."
FC_3TAP_NAME = "mtp_fc_3tap.weight"
QSCALE_GROUP_SIZE = 32
KV_GROUP_SIZE = 128  # values of a row's K or V that share a scale in K11
SAFETENSORS_ITEMSIZE = {"F32": 4, "BF16": 2}


@dataclass(frozen=True)
class Eagle3Arch:
    """Architecture dimensions matching crates/sparkplug-eagle3/src/arch.rs."""

    d_model: int = 3072
    vocab: int = 262_144
    n_layers: int = 40
    taps: Tuple[int, int, int] = (2, 20, 39)
    eps: float = 1e-5
    heads: int = 16
    head_dim: int = 256
    idx_heads: int = 4
    idx_dim: int = 128
    experts: int = 512
    top_k: int = 10
    routed_scale: float = 3.16
    n_mid: int = 4096
    k_lat: int = 768
    shared_hidden: int = 4096
    clamp: float = 16.0
    shortlist: int = 44_800
    idx_topk: int = 2048

    @property
    def dsa_q(self) -> int:
        return self.heads * self.head_dim

    @classmethod
    def nemochonk_nano(cls) -> "Eagle3Arch":
        return cls()

    @classmethod
    def tiny(cls) -> "Eagle3Arch":
        """Small architecture for fast CPU tests (all axes multiples of 16/32)."""
        return cls(
            d_model=64,
            vocab=96,
            n_layers=6,
            taps=(1, 3, 5),
            eps=1e-5,
            heads=2,
            head_dim=32,
            idx_heads=2,
            idx_dim=16,
            experts=8,
            top_k=2,
            routed_scale=3.16,
            n_mid=128,
            k_lat=64,
            shared_hidden=128,
            clamp=16.0,
            shortlist=32,
            idx_topk=16,
        )


@dataclass(frozen=True)
class TensorSpec:
    name: str
    dtype: str  # "BF16" or "F32"
    shape: Tuple[int, ...]

    @property
    def itemsize(self) -> int:
        if self.dtype == "BF16":
            return 2
        if self.dtype == "F32":
            return 4
        raise ValueError(f"Unsupported dtype: {self.dtype}")

    @property
    def nbytes(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n * self.itemsize


def expected_inventory(arch: Eagle3Arch, include_3tap: bool = True) -> List[TensorSpec]:
    """Return the exact 25 (or 24) drafter tensors in ASCII name order.

    Matches hf_tensors_of() in crates/sparkplug-eagle3/src/inventory.rs.
    """
    d = arch.d_model
    q = arch.dsa_q
    hd = arch.head_dim
    e = arch.experts
    lat = arch.k_lat
    sh = arch.shared_hidden
    b = BLOCK_PREFIX

    specs = [
        TensorSpec("mtp_linear.weight", "BF16", (d, 2 * d)),
        TensorSpec("mtp_linear.qscale_weight", "F32", (d, (2 * d) // 32)),
        TensorSpec("mtp_norm.weight", "BF16", (d,)),
        TensorSpec("mtp_norm_e.weight", "BF16", (d,)),
        TensorSpec("mtp_norm_h.weight", "BF16", (d,)),
        TensorSpec(f"{b}attention.wq.weight", "BF16", (q, d)),
        TensorSpec(f"{b}attention.wk.weight", "BF16", (hd, d)),
        TensorSpec(f"{b}attention.wv.weight", "BF16", (hd, d)),
        TensorSpec(f"{b}attention.wo.weight", "BF16", (d, q)),
        TensorSpec(f"{b}attention.wq.qscale_weight", "F32", (q, d // 32)),
        TensorSpec(f"{b}attention.wk.qscale_weight", "F32", (hd, d // 32)),
        TensorSpec(f"{b}attention.wv.qscale_weight", "F32", (hd, d // 32)),
        TensorSpec(f"{b}attention.wo.qscale_weight", "F32", (d, q // 32)),
        TensorSpec(f"{b}attention_norm.weight", "BF16", (d,)),
        TensorSpec(f"{b}ffn_norm.weight", "BF16", (d,)),
        TensorSpec(f"{b}shortcut_moe_pre_norm.weight", "BF16", (d,)),
        TensorSpec(f"{b}gate.weight", "BF16", (e, d)),
        TensorSpec(f"{b}routed_expert_down_proj.weight", "BF16", (lat, d)),
        TensorSpec(f"{b}routed_expert_norm.weight", "BF16", (lat,)),
        TensorSpec(f"{b}routed_expert_up_proj.weight", "BF16", (d, lat)),
        TensorSpec(f"{b}shared_experts.w1.weight", "BF16", (sh, d)),
        TensorSpec(f"{b}shared_experts.w2.weight", "BF16", (d, sh)),
        TensorSpec(f"{b}shared_experts.w1.qscale_weight", "F32", (sh, d // 32)),
        TensorSpec(f"{b}shared_experts.w2.qscale_weight", "F32", (d, sh // 32)),
    ]
    if include_3tap:
        specs.append(TensorSpec(FC_3TAP_NAME, "BF16", (d, 3 * d)))
    specs.sort(key=lambda s: s.name)
    return specs


def file_layout(arch: Eagle3Arch, include_3tap: bool = True) -> List[Tuple[TensorSpec, int, int]]:
    """Exact SafeTensors payload order: F32 first, then BF16, each sorted by name.

    Matches file_layout_of() in crates/sparkplug-eagle3/src/inventory.rs.
    """
    specs = expected_inventory(arch, include_3tap=include_3tap)
    specs.sort(key=lambda s: (-s.itemsize, s.name))
    out: List[Tuple[TensorSpec, int, int]] = []
    off = 0
    for spec in specs:
        end = off + spec.nbytes
        out.append((spec, off, end))
        off = end
    return out


# ---------------------------------------------------------------------------
# Bit-exact FP32 <-> BF16 and MXFP8 power-of-2 qscale helpers (NumPy, no GPU)
# ---------------------------------------------------------------------------


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 stored as uint16."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    bits = f32.view(np.uint32)
    # Handle NaN preservation + round-to-nearest-even
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    is_nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = np.where(is_nan, bits | np.uint32(0x00400000), bits + rounding_bias)
    return (rounded >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert uint16 BF16 bit patterns back to FP32."""
    bits = np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return bits.view(np.float32)


def round_bf16_np(arr: np.ndarray) -> np.ndarray:
    """Round an FP32 NumPy array to BF16 precision and return FP32."""
    return bf16_u16_to_f32(f32_to_bf16_u16(arr))


def compute_mxfp8_qscale_f32_from_amax(amax: np.ndarray) -> np.ndarray:
    """Bit-exact equivalent of inventory.rs::reference_qscale(amax).

    Given per-group max absolute values in FP32, computes the upward power-of-2
    E8M0 scale of amax * (1 / 448), capped at exponent 254 (0.0 if E8M0 == 0).
    """
    amax_f32 = np.ascontiguousarray(amax, dtype=np.float32)
    x = np.float32(1.0 / 448.0) * amax_f32
    bits = x.view(np.uint32)
    exp = (bits >> np.uint32(23)) & np.uint32(0xFF)
    mant = bits & np.uint32(0x7FFFFF)
    round_up = (mant != np.uint32(0)) & ((exp != np.uint32(0)) | (mant > np.uint32(0x400000)))
    e8m0 = np.minimum(exp + round_up.astype(np.uint32), np.uint32(254))
    out_bits = np.where(e8m0 == np.uint32(0), np.uint32(0), e8m0 << np.uint32(23))
    return out_bits.view(np.float32)


def compute_mxfp8_qscale_f32(weight_f32: np.ndarray, group_size: int = QSCALE_GROUP_SIZE) -> np.ndarray:
    """Compute per-32-column F32 qscale_weight for a 2D weight matrix [out, in].

    Rounds weight to BF16 first (matching the stored BF16 tensor on disk).
    """
    w = round_bf16_np(weight_f32)
    if group_size < 1 or w.ndim != 2 or (w.shape[1] % group_size) != 0:
        raise ValueError(f"Expected 2D weight with columns % {group_size} == 0, got {w.shape}")
    if not np.isfinite(w).all():
        raise ValueError("a weight that is not finite in BF16 has no scale")
    rows, cols = w.shape
    grouped = np.abs(w.reshape(rows, cols // group_size, group_size))
    amax = grouped.max(axis=-1)
    return compute_mxfp8_qscale_f32_from_amax(amax)


def unit_rms_bf16_np(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """u(x) = bf16(x / sqrt(mean(x^2) + eps)), bit for bit forward.rs::unit_rms_bf16.

    The squares are added one after the other in FP32, as the engine adds them. np.mean adds them in pairs, which gives
    another sum in the last bit, and now and then another BF16 value.
    """
    xf = np.asarray(x, dtype=np.float32)
    if xf.shape[-1] == 0:
        raise ValueError("a vector without values has no RMS")
    ms = np.cumsum(xf * xf, axis=-1, dtype=np.float32)[..., -1:] / np.float32(xf.shape[-1])
    r = np.float32(1.0) / np.sqrt(ms + np.float32(eps))
    return round_bf16_np(xf * r)


def fuse_3tap_np(
    fc_3tap: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    fin: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """Reference NumPy 3-tap fusion matching forward.rs::fuse.

    t0 and t1 are already unit-RMS BF16 captures of layers {2, 20};
    fin is the verbatim final readout (layer 39), unit-normed on the fly.
    """
    u_fin = unit_rms_bf16_np(fin, eps=eps)
    h_cat = np.concatenate(
        [round_bf16_np(t0), round_bf16_np(t1), u_fin], axis=-1
    ).astype(np.float32)
    proj = round_bf16_np(h_cat @ np.asarray(fc_3tap, dtype=np.float32).T)
    return round_bf16_np(proj + np.asarray(fin, dtype=np.float32))


# ---------------------------------------------------------------------------
# Pure-Python SafeTensors writer/reader (zero external deps, exact byte layout)
# ---------------------------------------------------------------------------


def write_safetensors_raw(
    path: Path | str,
    tensors: Mapping[str, Tuple[str, Tuple[int, ...], bytes]],
    metadata: Optional[Mapping[str, str]] = None,
) -> Path:
    """Write a SafeTensors file with F32 tensors first, then BF16, each in name order.

    tensors maps name -> (dtype_str, shape, raw_little_endian_bytes). The file is the one that the `safetensors`
    serializer writes, and takes the place of an older one only when it is complete.
    """
    for name, (dtype, _, _) in tensors.items():
        if dtype not in SAFETENSORS_ITEMSIZE or name == "__metadata__":
            raise ValueError(f"{name}: {dtype} is not a tensor of a drafter ({' or '.join(SAFETENSORS_ITEMSIZE)})")
    ordered = sorted(tensors.items(), key=lambda kv: (-SAFETENSORS_ITEMSIZE[kv[1][0]], kv[0]))

    header: Dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in sorted(metadata.items())}

    offset = 0
    for name, (dtype, shape, raw) in ordered:
        expected_bytes = SAFETENSORS_ITEMSIZE[dtype]
        for dim in shape:
            expected_bytes *= int(dim)
        if len(raw) != expected_bytes:
            raise ValueError(f"{name}: expected {expected_bytes} bytes for {dtype}{shape}, got {len(raw)}")
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": [int(dim) for dim in shape],
            "data_offsets": [offset, end],
        }
        offset = end

    # UTF-8 as it is, not as escapes: a string that has none (a lone surrogate) fails here and not in the reader.
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    header_bytes += b" " * (-len(header_bytes) % 8)  # so that the payload is aligned
    out_path = Path(path)
    with atomic_write(out_path) as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for _, (_, _, raw) in ordered:
            f.write(raw)
    return out_path


def read_safetensors_header(path: Path | str) -> Tuple[Dict[str, object], int]:
    """Read the JSON header and byte offset of the payload from a SafeTensors file.

    A ValueError says what is wrong with a file that is cut off, or whose header does not describe its payload.
    """
    with Path(path).open("rb") as f:
        size = f.seek(0, 2)
        f.seek(0)
        header_len = struct.unpack("<Q", f.read(8))[0] if size >= 8 else 0
        if not 2 <= header_len <= size - 8:
            raise ValueError(f"{path}: {size} bytes with a header of {header_len} are not a SafeTensors file")
        raw = f.read(header_len)
    try:
        header = json.loads(raw.decode("utf-8"))
        ranges = sorted((*entry["data_offsets"], name) for name, entry in header.items() if name != "__metadata__")
        end = 0
        for start, stop, name in ranges:
            entry = header[name]
            want = SAFETENSORS_ITEMSIZE.get(entry["dtype"])
            for dim in entry["shape"]:
                want = want and want * dim
            if start != end or stop < start or want not in (None, stop - start):
                raise ValueError(f"{name}: bytes {start} to {stop} for {entry['dtype']} {entry['shape']}, after {end}")
            end = stop
    except (AttributeError, KeyError, RecursionError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: malformed SafeTensors header: {exc}") from exc
    if 8 + header_len + end != size:
        raise ValueError(f"{path}: {size} bytes, and its header describes {8 + header_len + end}")
    return header, 8 + header_len


def build_default_metadata(
    base_model: str = "NemoChonk-Nano-95B-A7B-Preview",
    epoch: int = 0,
    opt_step: int = 0,
    ss_prob: float = 0.0,
    kl_weight: float = 0.65,
    ce_weight: float = 0.35,
    cos_weight: float = 0.05,
    step_weights: Sequence[float] = (1.0, 0.95, 0.9, 0.65, 0.45),
    val_alpha: Optional[Sequence[float]] = None,
    val_e_l: Optional[Mapping[int, float]] = None,
    use_3tap: bool = True,
    l1_weight: float = 0.0,
) -> Dict[str, str]:
    """Build __metadata__ strings matching fixture::V7_STOCK_METADATA, and l1_weight where that loss has a part."""
    meta: Dict[str, str] = {
        "base_model": base_model,
        "ce_weight": f"{ce_weight:.4g}",
        "cos_weight": f"{cos_weight:.4g}",
        "epoch": str(int(epoch)),
        "kl_weight": f"{kl_weight:.4g}",
        "method": "eagle3_v7_3tap_hass_onpolicy" if use_3tap else "eagle3_v7_1tap_hass_onpolicy",
        "n_taps": "3" if use_3tap else "1",
        "opt_step": str(int(opt_step)),
        "ss_prob": f"{ss_prob:.4g}",
        "step_weights": json.dumps([round(float(w), 4) for w in step_weights], allow_nan=False),
        "use_3tap": "True" if use_3tap else "False",
        "version": "v7",
    }
    if l1_weight:
        meta["l1_weight"] = f"{l1_weight:.4g}"
    if val_alpha is not None:
        meta["val_alpha"] = json.dumps([round(float(a), 4) for a in val_alpha], allow_nan=False)
    if val_e_l is not None:
        for k, v in sorted(val_e_l.items()):
            meta[f"val_E_L_K{int(k)}"] = f"{float(v):.4f}"
    return meta


# ---------------------------------------------------------------------------
# PyTorch implementation (available when torch is installed)
# ---------------------------------------------------------------------------


def _require_torch() -> None:
    if not HAS_TORCH:
        raise ImportError(
            "PyTorch is required for Eagle3ThreeTapDrafter training/forward. "
            "Install torch>=2.4 on the training host (e.g. DGX Spark / H100)."
        )


if HAS_TORCH:

    def as_exported(weight: torch.Tensor) -> torch.Tensor:
        """An FP32 master weight with the values that it has in the file, which are BF16."""
        return weight.to(torch.bfloat16).float()

    def rms_norm_torch(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float) -> torch.Tensor:
        xf = x.float()
        ms = xf.pow(2).mean(dim=-1, keepdim=True)
        y = xf * torch.rsqrt(ms + eps)
        if weight is not None:
            y = y * as_exported(weight)
        return y.to(torch.bfloat16)

    def clamped_relu2_torch(x: torch.Tensor, clamp: float, bf16_intermediate: bool = True) -> torch.Tensor:
        c = clamp * torch.tanh(x.float() / clamp)
        if bf16_intermediate:
            c = c.to(torch.bfloat16).float()
        r = torch.clamp(c, min=0.0)
        sq = r * r
        return sq.to(torch.bfloat16) if bf16_intermediate else sq

    def kv_fp8_torch(x: torch.Tensor) -> torch.Tensor:
        """A row's K or V as K11 stores it (forward.rs::fp8): E4M3 with a power-of-two scale for every 128 values.

        The gradient passes through as if nothing had been rounded.
        """
        with torch.no_grad():
            parts = []
            for part in x.float().split(KV_GROUP_SIZE, dim=-1):
                amax = part.abs().amax(dim=-1, keepdim=True)
                scale = (((amax / 448.0).view(torch.int32) + 0x7FFFFF) & 0x7F800000).view(torch.float32)
                scale = torch.where((scale > 0.0) & torch.isfinite(scale), scale, 1.0)
                y = part / scale  # at most 448, the largest E4M3 value
                power = (y.view(torch.int32) & 0x7F800000).view(torch.float32)  # the largest one that y contains
                step = power.clamp_min(2.0**-6) / 8.0
                parts.append(torch.round(y / step) * step * scale)  # half to even
            stored = torch.cat(parts, dim=-1).to(x.dtype)
        return stored + (x - x.detach())

    def fp16_torch(x: torch.Tensor) -> torch.Tensor:
        """An FP32 tensor with the values that it has in FP16, as the engine stores what goes into an expert's matrices.

        The gradient passes through as if nothing had been rounded. A cast would round that to FP16 too, in steps of
        6e-8 at the least, and in a mean over the rows of a step the gradient of one row is not much more.
        """
        return x.detach().to(torch.float16).float() + (x - x.detach())

    class _Linear(nn.Linear):
        """FP32 master weights over BF16 rows. Autocast, where it is on, gives the result in BF16.

        That is where the engine rounds, too, except for the results that it adds to a residual in FP32: `wide` ones stay
        FP32 under autocast.
        """

        def __init__(self, n_in: int, n_out: int, wide: bool = False) -> None:
            super().__init__(n_in, n_out, bias=False)
            self.wide = wide

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if not self.wide:
                return F.linear(x.float(), as_exported(self.weight))
            with torch.autocast(device_type=x.device.type, enabled=False):
                return F.linear(x.float(), as_exported(self.weight))

    @dataclass
    class FrozenTrunkHooks:
        """Frozen trunk tensors read by the drafter during training (never updated/exported)."""

        embed: torch.Tensor  # [vocab, d_model]
        lm_head: torch.Tensor  # [vocab_or_shortlist, d_model], held in FP32: the engine's logits are FP32
        router_bias: torch.Tensor  # [experts]
        expert_w1: Optional[torch.Tensor] = None  # [experts, n_mid, k_lat], held in FP32 as well
        expert_w2: Optional[torch.Tensor] = None  # [experts, k_lat, n_mid], held in FP32 as well
        head_ids: Optional[torch.Tensor] = None  # [shortlist] int64: the token of each row of a shortlist head

        def __post_init__(self) -> None:
            # Parameters of a loaded model would collect a gradient that nothing uses or clears.
            for name in ("embed", "lm_head", "router_bias", "expert_w1", "expert_w2", "head_ids"):
                value = getattr(self, name)
                if value is not None and name != "head_ids" and not value.is_floating_point():
                    raise ValueError(f"{name} of the trunk is {value.dtype}: bit patterns or codes, and not the values they stand for")
                setattr(self, name, None if value is None else value.detach())
            # Once, here: the backward pass would keep an FP32 copy for each pass of the rollout.
            for name in ("lm_head", "expert_w1", "expert_w2"):
                value = getattr(self, name)
                setattr(self, name, None if value is None else value.float())
            vocab, rows, ids = self.embed.shape[0], self.lm_head.shape[0], self.head_ids
            if rows == 0:
                raise ValueError("lm_head has no rows")
            if ids is None:
                if rows != vocab:
                    raise ValueError(f"lm_head has {rows} rows for {vocab} tokens: head_ids has to name them")
            else:
                if ids.shape != (rows,) or ids.is_floating_point() or not bool((ids[1:] > ids[:-1]).all()):
                    raise ValueError(f"head_ids must be {rows} strictly increasing token ids, one for each row of lm_head")
                if not 0 <= int(ids[0]) <= int(ids[-1]) < vocab:
                    raise ValueError(f"head_ids go from {int(ids[0])} to {int(ids[-1])}, and there are {vocab} tokens")
                self.head_ids = ids.long()
            if (self.expert_w1 is None) != (self.expert_w2 is None):
                raise ValueError("expert_w1 and expert_w2 belong together: with one of them, no expert would run")

        def check(self, arch: Eagle3Arch) -> None:
            """Raises a ValueError where these are not the tensors of a trunk of this architecture."""
            want = {
                "embed": (arch.vocab, arch.d_model),
                "lm_head": (self.lm_head.shape[0], arch.d_model),
                "router_bias": (arch.experts,),
                "expert_w1": (arch.experts, arch.n_mid, arch.k_lat),
                "expert_w2": (arch.experts, arch.k_lat, arch.n_mid),
            }
            for name, shape in want.items():
                tensor = getattr(self, name)
                if tensor is not None and tuple(tensor.shape) != shape:
                    raise ValueError(f"{name} of the trunk is {tuple(tensor.shape)}, and the architecture has {shape}")

        def token_of(self, rows: torch.Tensor) -> torch.Tensor:
            """The token ids that rows of the head stand for."""
            return rows if self.head_ids is None else self.head_ids[rows]

        def rows_of(self, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            """The head's row of each token id, and whether it has one: where it has none, the row means nothing."""
            if self.head_ids is None:
                return ids, torch.ones_like(ids, dtype=torch.bool)
            rows = torch.searchsorted(self.head_ids, ids.contiguous()).clamp_(max=self.head_ids.shape[0] - 1)
            return rows, self.head_ids[rows] == ids

        @classmethod
        def random_synthetic(cls, arch: Eagle3Arch, device: torch.device, seed: int = 0) -> "FrozenTrunkHooks":
            g = torch.Generator(device="cpu").manual_seed(seed)
            scale = 0.02
            return cls(
                embed=(torch.randn(arch.vocab, arch.d_model, generator=g) * scale).to(device=device, dtype=torch.bfloat16),
                lm_head=(torch.randn(arch.shortlist, arch.d_model, generator=g) * scale).to(device=device, dtype=torch.bfloat16),
                router_bias=torch.zeros(arch.experts, device=device, dtype=torch.float32),
                expert_w1=(torch.randn(arch.experts, arch.n_mid, arch.k_lat, generator=g) * scale).to(device=device, dtype=torch.bfloat16),
                expert_w2=(torch.randn(arch.experts, arch.k_lat, arch.n_mid, generator=g) * scale).to(device=device, dtype=torch.bfloat16),
                head_ids=None
                if arch.shortlist == arch.vocab
                else torch.randperm(arch.vocab, generator=g)[: arch.shortlist].sort().values.to(device),
            )

    class _MtpAttention(nn.Module):
        def __init__(self, arch: Eagle3Arch) -> None:
            super().__init__()
            d = arch.d_model
            self.heads = arch.heads
            self.head_dim = arch.head_dim
            self.wq = _Linear(d, arch.dsa_q)
            self.wk = _Linear(d, arch.head_dim)
            self.wv = _Linear(d, arch.head_dim)
            self.wo = _Linear(arch.dsa_q, d, wide=True)

        def forward(
            self,
            xa: torch.Tensor,
            kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            is_causal: bool = True,
            attn_mask: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
            # xa: [B, T, d]; attn_mask: bool [T, rows of the cache + T], in place of the causal one
            bsz, seqlen, _ = xa.shape
            q = self.wq(xa).to(torch.bfloat16).view(bsz, seqlen, self.heads, self.head_dim).transpose(1, 2)
            k = kv_fp8_torch(self.wk(xa).to(torch.bfloat16)).view(bsz, seqlen, 1, self.head_dim).transpose(1, 2)
            v = kv_fp8_torch(self.wv(xa).to(torch.bfloat16)).view(bsz, seqlen, 1, self.head_dim).transpose(1, 2)

            if kv_cache is not None:
                k = torch.cat([kv_cache[0], k], dim=2)
                v = torch.cat([kv_cache[1], v], dim=2)
            new_kv = (k, v)

            # Broadcast single KV head across all query heads (MQA)
            k_exp = k.expand(-1, self.heads, -1, -1)
            v_exp = v.expand(-1, self.heads, -1, -1)

            if attn_mask is None and seqlen > 1 and is_causal:
                q_pos = torch.arange(k.shape[2] - seqlen, k.shape[2], device=xa.device).unsqueeze(1)
                attn_mask = torch.arange(k.shape[2], device=xa.device) <= q_pos
            # The engine's scores and their softmax are FP32. From BF16 tensors both would come out in BF16.
            with torch.autocast(device_type=xa.device.type, enabled=False):
                att = F.scaled_dot_product_attention(q.float(), k_exp.float(), v_exp.float(), attn_mask=attn_mask)

            att = att.transpose(1, 2).contiguous().view(bsz, seqlen, self.heads * self.head_dim).to(torch.bfloat16)
            return self.wo(att), new_kv

    class _SharedExperts(nn.Module):
        def __init__(self, arch: Eagle3Arch) -> None:
            super().__init__()
            self.clamp = arch.clamp
            self.w1 = _Linear(arch.d_model, arch.shared_hidden)
            self.w2 = _Linear(arch.shared_hidden, arch.d_model, wide=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = clamped_relu2_torch(self.w1(x).to(torch.bfloat16), self.clamp, bf16_intermediate=True)
            return self.w2(h)

    class _MtpLayer(nn.Module):
        def __init__(self, arch: Eagle3Arch) -> None:
            super().__init__()
            self.arch = arch
            d = arch.d_model
            self.attention_norm = nn.Parameter(torch.ones(d))
            self.attention = _MtpAttention(arch)
            self.ffn_norm = nn.Parameter(torch.ones(d))
            self.shortcut_moe_pre_norm = nn.Parameter(torch.ones(d))
            self.gate = _Linear(d, arch.experts, wide=True)
            self.routed_expert_down_proj = _Linear(d, arch.k_lat, wide=True)
            self.routed_expert_norm = nn.Parameter(torch.ones(arch.k_lat))
            self.routed_expert_up_proj = _Linear(arch.k_lat, d, wide=True)
            self.shared_experts = _SharedExperts(arch)

        def _routed_moe(
            self,
            routed_x: torch.Tensor,
            hooks: FrozenTrunkHooks,
        ) -> torch.Tensor:
            # The engine routes by FP32 logits and runs its experts in FP32. Autocast would round both to BF16, and
            # then some rows go to other experts than the engine's.
            with torch.autocast(device_type=routed_x.device.type, enabled=False):
                lat_sum = self._experts(routed_x.float(), hooks)
            lat_out = rms_norm_torch(lat_sum, self.routed_expert_norm, self.arch.eps)
            return self.routed_expert_up_proj(lat_out)

        def _experts(self, routed_x: torch.Tensor, hooks: FrozenTrunkHooks) -> torch.Tensor:
            """The weighted sum of what the experts of each row make of its latent. Runs without autocast."""
            # K05 routing: sigmoid(logits) + router_bias picks top-k, the lower expert of two alike; sigmoid(logits) weighs.
            logits = self.gate(routed_x)  # [B, T, E]
            sig = torch.sigmoid(logits)
            keys = sig + hooks.router_bias.float().view(1, 1, -1)
            topk_idx = keys.sort(dim=-1, descending=True, stable=True).indices[..., : self.arch.top_k]  # [B, T, K]
            topk_w = torch.gather(sig, dim=-1, index=topk_idx)
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12) * self.arch.routed_scale

            lat_a = fp16_torch(self.routed_expert_down_proj(routed_x))  # [B, T, k_lat]

            if hooks.expert_w1 is None or hooks.expert_w2 is None:
                # Lightweight training mode when routed expert tables are omitted: the latent goes through the norm and
                # up_proj as it is.
                return lat_a

            bsz, seqlen, k_lat = lat_a.shape
            n_tok, slots = bsz * seqlen, self.arch.top_k
            flat_w = topk_w.reshape(n_tok, slots)

            # Each expert runs once, over the rows of all routes that lead to it. The backward pass then keeps the frozen
            # matrices as they are, and no copy of two of them for each row and route.
            routes = topk_idx.reshape(n_tok, slots).T.flatten()  # [slots * N]: the best expert of each row, the second, ...
            order = routes.argsort(stable=True)
            sizes = torch.bincount(routes, minlength=self.arch.experts).tolist()

            def run(matrices: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
                return torch.cat([F.linear(rows, matrices[e]) for e, rows in enumerate(x.split(sizes)) if len(rows)])

            # A copy of the latent for each route, and not one row read by several: a GPU adds up the gradients of those in
            # an order of chance, and then a resumed run may end in another file.
            by_expert = lat_a.view(n_tok, k_lat).expand(slots, -1, -1).reshape(-1, k_lat)[order]
            h_pre = run(hooks.expert_w1, by_expert)  # [slots * N, n_mid]
            h = fp16_torch(clamped_relu2_torch(h_pre, self.arch.clamp, bf16_intermediate=False) * 0.25)
            outs = run(hooks.expert_w2, h)[order.argsort()].view(slots, n_tok, k_lat)

            lat_sum = torch.zeros(n_tok, k_lat, device=routed_x.device, dtype=torch.float32)
            for slot in range(slots):  # in the engine's order
                lat_sum = lat_sum + outs[slot] * (flat_w[:, slot].unsqueeze(-1) * 4.0)
            return lat_sum.view(bsz, seqlen, k_lat)

        def forward(
            self,
            x: torch.Tensor,
            hooks: FrozenTrunkHooks,
            kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            is_causal: bool = True,
            attn_mask: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
            xa = rms_norm_torch(x, self.attention_norm, self.arch.eps)
            att_out, new_kv = self.attention(xa, kv_cache=kv_cache, is_causal=is_causal, attn_mask=attn_mask)
            r1 = (att_out.float() + x.float()).to(torch.bfloat16)

            shared_x = rms_norm_torch(r1, self.ffn_norm, self.arch.eps)
            routed_x = rms_norm_torch(x, self.shortcut_moe_pre_norm, self.arch.eps)

            lat_up = (self._routed_moe(routed_x, hooks).float() + r1.float()).to(torch.bfloat16)
            shared_out = self.shared_experts(shared_x)
            out = (shared_out.float() + lat_up.float()).to(torch.bfloat16)
            return out, new_kv

    class Eagle3ThreeTapDrafter(nn.Module):
        """Exact 25-tensor 3-tap EAGLE-3 drafter for NemoChonk-Nano-95B-A7B."""

        def __init__(self, arch: Eagle3Arch, use_3tap: bool = True) -> None:
            super().__init__()
            self.arch = arch
            self.use_3tap = use_3tap
            d = arch.d_model

            self.mtp_fc_3tap: Optional[nn.Linear] = _Linear(3 * d, d) if use_3tap else None
            if self.mtp_fc_3tap is not None:
                nn.init.zeros_(self.mtp_fc_3tap.weight)

            self.mtp_norm_e = nn.Parameter(torch.ones(d))
            self.mtp_norm_h = nn.Parameter(torch.ones(d))
            self.mtp_linear = _Linear(2 * d, d)
            self.mtp_layers = nn.ModuleList([_MtpLayer(arch)])
            self.mtp_norm = nn.Parameter(torch.ones(d))

        def fuse_taps(self, t0: torch.Tensor, t1: torch.Tensor, fin: torch.Tensor) -> torch.Tensor:
            """Fuse three trunk taps {2, 20, 39} with zero-initialized residual."""
            if self.mtp_fc_3tap is None:
                return fin.to(torch.bfloat16)
            u_t2 = rms_norm_torch(fin, None, self.arch.eps)
            h_cat = torch.cat([t0.to(torch.bfloat16), t1.to(torch.bfloat16), u_t2], dim=-1)
            delta = self.mtp_fc_3tap(h_cat).to(torch.bfloat16)
            return (delta.float() + fin.float()).to(torch.bfloat16)

        def forward_block(
            self,
            token_ids: torch.Tensor,
            hidden: torch.Tensor,
            hooks: FrozenTrunkHooks,
            kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            is_causal: bool = True,
            attn_mask: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
            """Run one pass of the MTP block, returning (out_normed, new_kv).

            Row i pairs hidden[i] with token_ids[i]: for a row of the trunk, the token after the one the trunk read.
            """
            emb = F.embedding(token_ids, hooks.embed).to(torch.bfloat16)
            ne = rms_norm_torch(emb, self.mtp_norm_e, self.arch.eps)
            nh = rms_norm_torch(hidden, self.mtp_norm_h, self.arch.eps)
            pair = torch.cat([ne, nh], dim=-1)
            x = self.mtp_linear(pair).to(torch.bfloat16)
            out, new_kv = self.mtp_layers[0](x, hooks=hooks, kv_cache=kv_cache, is_causal=is_causal, attn_mask=attn_mask)
            normed = rms_norm_torch(out, self.mtp_norm, self.arch.eps)
            return normed, new_kv

        def project_logits(self, normed: torch.Tensor, hooks: FrozenTrunkHooks) -> torch.Tensor:
            """FP32 logits of the frozen head. Autocast's would be BF16: 0.125 apart from 16 on, so that close ones tie."""
            with torch.autocast(device_type=normed.device.type, enabled=False):
                return F.linear(normed.float(), hooks.lm_head)

        def export_tensors_raw(self) -> Dict[str, Tuple[str, Tuple[int, ...], bytes]]:
            """Collect all 25 (or 24) tensors in exact BF16 / F32 SafeTensors format."""
            layer: _MtpLayer = self.mtp_layers[0]  # type: ignore[assignment]

            bf16_params: Dict[str, torch.Tensor] = {
                "mtp_linear.weight": self.mtp_linear.weight,
                "mtp_norm.weight": self.mtp_norm,
                "mtp_norm_e.weight": self.mtp_norm_e,
                "mtp_norm_h.weight": self.mtp_norm_h,
                f"{BLOCK_PREFIX}attention.wq.weight": layer.attention.wq.weight,
                f"{BLOCK_PREFIX}attention.wk.weight": layer.attention.wk.weight,
                f"{BLOCK_PREFIX}attention.wv.weight": layer.attention.wv.weight,
                f"{BLOCK_PREFIX}attention.wo.weight": layer.attention.wo.weight,
                f"{BLOCK_PREFIX}attention_norm.weight": layer.attention_norm,
                f"{BLOCK_PREFIX}ffn_norm.weight": layer.ffn_norm,
                f"{BLOCK_PREFIX}shortcut_moe_pre_norm.weight": layer.shortcut_moe_pre_norm,
                f"{BLOCK_PREFIX}gate.weight": layer.gate.weight,
                f"{BLOCK_PREFIX}routed_expert_down_proj.weight": layer.routed_expert_down_proj.weight,
                f"{BLOCK_PREFIX}routed_expert_norm.weight": layer.routed_expert_norm,
                f"{BLOCK_PREFIX}routed_expert_up_proj.weight": layer.routed_expert_up_proj.weight,
                f"{BLOCK_PREFIX}shared_experts.w1.weight": layer.shared_experts.w1.weight,
                f"{BLOCK_PREFIX}shared_experts.w2.weight": layer.shared_experts.w2.weight,
            }
            if self.use_3tap:
                assert self.mtp_fc_3tap is not None
                bf16_params[FC_3TAP_NAME] = self.mtp_fc_3tap.weight

            qscale_targets = [
                ("mtp_linear.weight", "mtp_linear.qscale_weight"),
                (f"{BLOCK_PREFIX}attention.wq.weight", f"{BLOCK_PREFIX}attention.wq.qscale_weight"),
                (f"{BLOCK_PREFIX}attention.wk.weight", f"{BLOCK_PREFIX}attention.wk.qscale_weight"),
                (f"{BLOCK_PREFIX}attention.wv.weight", f"{BLOCK_PREFIX}attention.wv.qscale_weight"),
                (f"{BLOCK_PREFIX}attention.wo.weight", f"{BLOCK_PREFIX}attention.wo.qscale_weight"),
                (f"{BLOCK_PREFIX}shared_experts.w1.weight", f"{BLOCK_PREFIX}shared_experts.w1.qscale_weight"),
                (f"{BLOCK_PREFIX}shared_experts.w2.weight", f"{BLOCK_PREFIX}shared_experts.w2.qscale_weight"),
            ]

            out: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}
            with torch.no_grad():
                for name, param in bf16_params.items():
                    arr_f32 = param.detach().cpu().float().numpy()
                    u16 = f32_to_bf16_u16(arr_f32)
                    if not np.isfinite(bf16_u16_to_f32(u16)).all():
                        raise ValueError(f"{name} has values that are not finite in BF16: sparkplug refuses such a drafter")
                    out[name] = ("BF16", tuple(u16.shape), u16.astype("<u2").tobytes())

                for w_name, q_name in qscale_targets:
                    arr_f32 = bf16_params[w_name].detach().cpu().float().numpy()
                    qscale = compute_mxfp8_qscale_f32(arr_f32, group_size=QSCALE_GROUP_SIZE)
                    out[q_name] = ("F32", tuple(qscale.shape), qscale.astype("<f4").tobytes())

            # Validate against expected_inventory before writing
            expected = {s.name: (s.dtype, s.shape) for s in expected_inventory(self.arch, include_3tap=self.use_3tap)}
            actual = {k: (v[0], v[1]) for k, v in out.items()}
            if actual != expected:
                raise RuntimeError(f"Exported inventory mismatch: missing={set(expected)-set(actual)}, extra={set(actual)-set(expected)}")
            return out

        def export_safetensors(
            self,
            path: Path | str,
            metadata: Optional[Mapping[str, str]] = None,
        ) -> Path:
            """Write SafeTensors overlay matching sparkplug-eagle3's exact byte layout."""
            raw = self.export_tensors_raw()
            meta = dict(metadata) if metadata is not None else build_default_metadata(use_3tap=self.use_3tap)
            return write_safetensors_raw(path, raw, metadata=meta)

        def load_base_mtp_weights(
            self, state_dict: Mapping[str, torch.Tensor], with_fusion: bool = False
        ) -> Tuple[List[str], List[str]]:
            """Initialize the 17 BF16 MTP weights from a base checkpoint (keeping mtp_fc_3tap zero).

            The norms are found under their names in a checkpoint ("mtp_norm.weight") and in a state_dict ("mtp_norm").
            `with_fusion` takes mtp_fc_3tap too, from the file of a drafter. A tensor that does not fit is a ValueError,
            and then none is loaded.
            """
            loaded: List[str] = []
            missing: List[str] = []
            values: Dict[str, torch.Tensor] = {}
            own = self.state_dict()
            for key, target in own.items():
                if key == FC_3TAP_NAME and not with_fusion:
                    continue
                value = state_dict.get(key, state_dict.get(f"{key}.weight"))
                if value is None:
                    missing.append(key)
                    continue
                if value.shape != target.shape or not value.is_floating_point():
                    raise ValueError(f"{key}: {value.dtype} {tuple(value.shape)}, and the drafter has {tuple(target.shape)}")
                if not bool(torch.isfinite(value).all()):
                    raise ValueError(f"{key} has values that are not finite")
                values[key] = value
                loaded.append(key)
            with torch.no_grad():
                for key, value in values.items():
                    own[key].copy_(value)
                if self.mtp_fc_3tap is not None and FC_3TAP_NAME not in values:
                    self.mtp_fc_3tap.weight.zero_()
            return loaded, missing

else:

    class Eagle3ThreeTapDrafter:  # type: ignore[no-redef]
        def __init__(self, *args: object, **kwargs: object) -> None:
            _require_torch()

    class FrozenTrunkHooks:  # type: ignore[no-redef]
        def __init__(self, *args: object, **kwargs: object) -> None:
            _require_torch()
