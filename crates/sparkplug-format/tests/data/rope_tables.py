#!/usr/bin/env python3
"""Reference RoPE tables for the dense converter and runtime (rope_tables.json).

    python3 rope_tables.py > rope_tables.json

Written from the published formulae -- RoPE (arXiv 2104.09864), YaRN (arXiv 2309.00071), Llama 3.1's
frequency scaling -- as transformers' `modeling_rope_utils.py` (commit 0012fdd5) states them, and
independently of the Rust code it checks. Standard library only.

Two tables per case, both as f32 bit patterns:

- `inv_freq`: the formula in 60-digit decimal arithmetic, rounded once to f32. The converter and the
  runtime have to reproduce it bit for bit.
- `inv_freq_f32`: the same formula evaluated the way transformers does, every tensor operation in
  f32. It is what a PyTorch run rotates by, a few units in the last place off the exact table; the
  tests bound the distance.

The configurations are those of public models, plus the corners of the YaRN rule.
"""
import json
import math
import struct
import sys
from decimal import Decimal, getcontext

getcontext().prec = 60
PI = Decimal("3.14159265358979323846264338327950288419716939937510582097494459")


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def round_f32(d):
    """The f32 nearest to a Decimal (no double rounding: the neighbours are compared exactly)."""
    c = bits(float(d))
    return min((struct.unpack("<f", struct.pack("<I", b))[0] for b in (c - 1, c, c + 1)), key=lambda v: abs(Decimal(v) - d))


def dec(x):
    return Decimal(repr(x)) if isinstance(x, float) else Decimal(x)


def yarn_mscale(scale, mscale=Decimal(1)):
    return Decimal(1) if scale <= 1 else Decimal("0.1") * mscale * scale.ln() + 1


def yarn_attention_factor(p, factor):
    if p.get("attention_factor") is not None:
        return dec(p["attention_factor"])
    m, a = p.get("mscale"), p.get("mscale_all_dim")
    if m and a:
        return yarn_mscale(factor, dec(m)) / yarn_mscale(factor, dec(a))
    return yarn_mscale(factor)


def yarn_range(p, base, dim, orig):
    """The dimensions between which YaRN blends (`find_correction_range`)."""

    def corr(rotations):
        return dim * (orig / (rotations * 2 * PI)).ln() / (2 * base.ln())

    low, high = corr(dec(p.get("beta_fast") or 32)), corr(dec(p.get("beta_slow") or 1))
    if p.get("truncate", True):
        for x in (low, high):
            assert abs(x - x.to_integral_value()) > Decimal("1e-9"), "too close to an integer for an f64 floor"
        low, high = Decimal(math.floor(low)), Decimal(math.ceil(high))
    low, high = max(low, Decimal(0)), min(high, Decimal(dim - 1))
    return low, high + Decimal("0.001") if low == high else high


def exact(p, dim, max_position):
    """(inverse frequencies, attention factor) in decimal arithmetic."""
    base = dec(p.get("rope_theta", 10000.0))
    plain = [(-(Decimal(2 * i) / dim) * base.ln()).exp() for i in range(dim // 2)]
    kind = p.get("rope_type", "default")
    if kind == "default":
        return plain, Decimal(1)
    if kind == "linear":
        return [f / dec(p["factor"]) for f in plain], Decimal(1)
    orig = dec(p.get("original_max_position_embeddings", max_position))
    if kind == "llama3":
        factor, lo, hi = dec(p["factor"]), dec(p["low_freq_factor"]), dec(p["high_freq_factor"])
        out = []
        for f in plain:
            wavelength = 2 * PI / f
            if wavelength < orig / hi:
                out.append(f)
            elif wavelength > orig / lo:
                out.append(f / factor)
            else:
                s = (orig / wavelength - lo) / (hi - lo)
                out.append((1 - s) * f / factor + s * f)
        return out, Decimal(1)
    assert kind == "yarn"
    factor = dec(p["factor"]) if p.get("factor") is not None else dec(max_position) / orig
    low, high = yarn_range(p, base, dim, orig)
    out = []
    for i, f in enumerate(plain):
        ramp = min(max((i - low) / (high - low), Decimal(0)), Decimal(1))
        out.append(f / factor * ramp + f * (1 - ramp))
    return out, yarn_attention_factor(p, factor)


def in_f32(p, dim, max_position):
    """The inverse frequencies as transformers evaluates them: Python scalars in f64, tensors in f32
    (each operation correctly rounded, which is at most one unit in the last place from any libm)."""
    base = float(p.get("rope_theta", 10000.0))
    pos = [f32(base ** f32(f32(2 * i) / dim)) for i in range(dim // 2)]
    plain = [f32(1.0 / x) for x in pos]
    kind = p.get("rope_type", "default")
    if kind == "default":
        return plain
    if kind == "linear":
        return [f32(f / p["factor"]) for f in plain]
    orig = p.get("original_max_position_embeddings", max_position)
    if kind == "llama3":
        factor, lo, hi = p["factor"], p["low_freq_factor"], p["high_freq_factor"]
        out = []
        for f in plain:
            wavelength = f32(f32(2 * math.pi) / f)
            scaled = f32(f / factor) if wavelength > orig / lo else f
            if not wavelength < orig / hi and not wavelength > orig / lo:
                s = f32(f32(f32(orig / wavelength) - lo) / (hi - lo))
                scaled = f32(f32(f32(f32(1 - s) * scaled) / factor) + f32(s * scaled))
            out.append(scaled)
        return out
    factor = p["factor"] if p.get("factor") is not None else max_position / orig
    low, high = (float(x) for x in yarn_range(p, dec(base), dim, dec(orig)))
    out = []
    for i, x in enumerate(pos):
        keep = f32(1 - min(max(f32(f32(i - low) / (high - low)), 0.0), 1.0))
        out.append(f32(f32(f32(1.0 / f32(factor * x)) * f32(1 - keep)) + f32(f32(1.0 / x) * keep)))
    return out


CASES = [
    # name, head_dim, max_position_embeddings, rope_parameters (transformers 5 spelling)
    ("mistral-7b-v0.1", 128, 32768, {"rope_theta": 10000.0, "rope_type": "default"}),
    ("mistral-7b-v0.3", 128, 32768, {"rope_theta": 1000000.0, "rope_type": "default"}),
    ("devstral-small-2507", 128, 131072, {"rope_theta": 1000000000.0, "rope_type": "default"}),
    ("linear-4", 128, 16384, {"rope_theta": 10000.0, "rope_type": "linear", "factor": 4.0}),
    ("llama-3.1-8b", 128, 131072,
     {"rope_theta": 500000.0, "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
      "original_max_position_embeddings": 8192}),
    ("llama-3.2-1b", 64, 131072,
     {"rope_theta": 500000.0, "rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
      "original_max_position_embeddings": 8192}),
    ("devstral-2-123b", 128, 262144,
     {"rope_theta": 1000000.0, "rope_type": "yarn", "factor": 64.0, "original_max_position_embeddings": 4096, "beta_fast": 4.0,
      "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 0.0}),
    ("ministral-3-8b", 128, 262144,
     {"rope_theta": 1000000.0, "rope_type": "yarn", "factor": 16.0, "original_max_position_embeddings": 16384, "beta_fast": 32.0,
      "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0}),
    ("yarn-llama-2-7b-128k", 128, 131072,
     {"rope_theta": 10000.0, "rope_type": "yarn", "factor": 32.0, "original_max_position_embeddings": 4096}),
    ("yarn-mistral-7b-128k", 128, 32768,
     {"rope_theta": 10000.0, "rope_type": "yarn", "factor": 16.0, "original_max_position_embeddings": 8192}),
    ("yarn-untruncated", 64, 131072,
     {"rope_theta": 150000.0, "rope_type": "yarn", "factor": 32.0, "original_max_position_embeddings": 4096, "beta_fast": 32.0,
      "beta_slow": 1.0, "truncate": False}),
    ("yarn-explicit-attention-factor", 128, 131072,
     {"rope_theta": 1000000.0, "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768, "attention_factor": 1.5}),
    ("yarn-mscale-ratio", 64, 163840,
     {"rope_theta": 10000.0, "rope_type": "yarn", "factor": 40.0, "original_max_position_embeddings": 4096, "mscale": 1.0,
      "mscale_all_dim": 0.707}),
    ("yarn-implied-factor", 128, 131072,
     {"rope_theta": 1000000.0, "rope_type": "yarn", "factor": None, "original_max_position_embeddings": 32768}),
    ("yarn-implied-original", 128, 32768, {"rope_theta": 1000000.0, "rope_type": "yarn", "factor": 4.0}),
    # beta_fast = beta_slow without truncation: an empty blend, widened by 0.001 as transformers does.
    ("yarn-step", 128, 131072,
     {"rope_theta": 10000.0, "rope_type": "yarn", "factor": 8.0, "original_max_position_embeddings": 16384, "beta_fast": 8.0,
      "beta_slow": 8.0, "truncate": False}),
    # An original context shorter than one rotation of any pair: the reference's blend runs backwards
    # (from 0 to -3) and scales nothing. Not a sensible model; the table still has to be the same.
    ("yarn-backwards", 128, 4096, {"rope_theta": 10000.0, "rope_type": "yarn", "factor": 8.0, "original_max_position_embeddings": 4}),
    # sparkplug_format::fixture::dense's YaRN variant.
    ("tiny-dense-yarn", 16, 4096,
     {"rope_theta": 1000000.0, "rope_type": "yarn", "factor": 16.0, "original_max_position_embeddings": 256, "beta_fast": 4.0,
      "beta_slow": 1.0}),
]


def main():
    out = []
    for name, dim, max_position, params in CASES:
        table, attention = exact(params, dim, max_position)
        out.append({
            "name": name,
            "head_dim": dim,
            "max_position_embeddings": max_position,
            "rope_parameters": params,
            "inv_freq": [f"{bits(round_f32(f)):08x}" for f in table],
            "inv_freq_f32": [f"{bits(f):08x}" for f in in_f32(params, dim, max_position)],
            "attention_factor": f"{bits(round_f32(attention)):08x}",
        })
    print("[")
    print(",\n".join(json.dumps(c) for c in out))
    print("]")


if __name__ == "__main__":
    sys.exit(main())
