"""What ModelOpt reads in some NVFP4 codes: `nvfp4_ref.json`.

    python3 -I nvfp4_ref.py > nvfp4_ref.json    # PyTorch on the CPU, 2.16.0

The steps are those of `NVFP4QTensor.dequantize` (NVIDIA/Model-Optimizer 29d505a,
modelopt/torch/quantization/qtensor/nvfp4_tensor.py): of a byte the low half is the even column, and a
block's scale is multiplied by the matrix's in FP32 before a code is multiplied by either. PyTorch
decodes the E4M3 scales. Each of the 64 has all 16 codes; values are FP32 bits.
"""
import json

import torch

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
ROWS, COLS, BLOCK = 8, 128, 16


def dequantize(packed, scale, scale_2):
    codes = torch.empty(ROWS, COLS, dtype=torch.long)
    codes[..., 1::2] = (packed >> 4).long()
    codes[..., 0::2] = (packed & 0x0F).long()
    per_block = scale.to(torch.float32) * scale_2
    return (E2M1[codes].view(ROWS, -1, BLOCK) * per_block.unsqueeze(-1)).reshape(ROWS, COLS)


def bits(t):
    return [f"{x & 0xFFFFFFFF:08x}" for x in t.view(torch.int32).flatten().tolist()]


def main():
    g = torch.Generator().manual_seed(4)
    codes = torch.stack([torch.randperm(16, generator=g) for _ in range(ROWS * COLS // BLOCK)]).view(ROWS, COLS).to(torch.uint8)
    packed = codes[..., 1::2] << 4 | codes[..., 0::2]
    # Every exponent with four mantissas: the smallest and the largest scale there are among them.
    scale = torch.tensor([e << 3 | m for e in range(16) for m in (1, 3, 4, 6)], dtype=torch.uint8).view(ROWS, -1)
    cases = []
    for largest in (0.731, 0.0032):
        scale_2 = torch.tensor(largest) / (6.0 * 448.0)
        cases.append({"scale_2": bits(scale_2.view(1))[0], "values": "".join(bits(dequantize(packed, scale.view(torch.float8_e4m3fn), scale_2)))})
    data = {"rows": ROWS, "cols": COLS, "codes": bytes(packed.flatten().tolist()).hex(), "scales": bytes(scale.flatten().tolist()).hex(), "cases": cases}
    print(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
