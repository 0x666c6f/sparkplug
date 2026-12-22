"""The three released Qwen4-35B-A3B checkpoints without their weights: `qwen4_35b_a3b.json`.

    python3 -I qwen4_35b_a3b.py > qwen4_35b_a3b.json

Reads the configuration files and the SafeTensors headers of the repositories over HTTP, the latter by
range requests. Tensors whose names differ in numbers alone are one entry,
`[name, dtype, shape, tensors, blocks]`, where `blocks` says which blocks have it. The vision tower is
one line of totals. Lists of modules are cut to their first two: the 809 that the FP8 file leaves
unconverted, the 248 the NVFP4 file ignores, and the targets of its groups, which `quantized_layers`
has once more.
"""
import json
import re
import struct
import urllib.request
from concurrent.futures import ThreadPoolExecutor

REVISIONS = {
    "Qwen/Qwen4-35B-A3B": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
    "Qwen/Qwen4-35B-A3B-FP8": "96ea0a8503cae69ab63ba4710bce595e50d2998e",
    "nvidia/Qwen4-35B-A3B-NVFP4": "00b1f612ea8c24739c2fc38d010d92ce54349e22",
}
BLOCK = re.compile(r"language_model\.layers\.(\d+)\.")


def fetch(repo, name, first=None, last=None):
    r = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/{REVISIONS[repo]}/{name}")
    if first is not None:
        r.add_header("Range", f"bytes={first}-{last}")
    with urllib.request.urlopen(r, timeout=60) as f:
        return f.read()


def header(repo, shard):
    n = struct.unpack("<Q", fetch(repo, shard, 0, 7))[0]
    return json.loads(fetch(repo, shard, 8, 7 + n))


def ranges(blocks):
    out = []
    for b in sorted(blocks):
        if out and b == out[-1][1] + 1:
            out[-1][1] = b
        else:
            out.append([b, b])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def table(repo):
    index = json.loads(fetch(repo, "model.safetensors.index.json"))["weight_map"]
    with ThreadPoolExecutor(8) as pool:
        headers = list(pool.map(lambda s: header(repo, s), sorted(set(index.values()))))
    groups, vision = {}, [0, 0]
    for h in headers:
        for name, t in h.items():
            if name == "__metadata__":
                continue
            if name.startswith("model.visual."):
                vision = [vision[0] + 1, vision[1] + t["data_offsets"][1] - t["data_offsets"][0]]
                continue
            key = (re.sub(r"\d+(?=\.|$)", "*", name), t["dtype"], tuple(t["shape"]))
            count, blocks = groups.setdefault(key, [0, set()])
            groups[key][0] = count + 1
            blocks.update(int(b) for b in BLOCK.findall(name))
    config = json.loads(fetch(repo, "config.json"))
    quantization = config.get("quantization_config", {})
    for names in [quantization.get("modules_to_not_convert", []), quantization.get("ignore", [])]:
        del names[2:]
    for group in quantization.get("config_groups", {}).values():
        del group["targets"][2:]
    return {
        "revision": REVISIONS[repo],
        "config": config,
        "generation_config": json.loads(fetch(repo, "generation_config.json")),
        "vision": {"tensors": vision[0], "bytes": vision[1]},
        "tensors": [[n, d, list(s), c, ranges(b)] for (n, d, s), (c, b) in sorted(groups.items())],
    }


def main():
    repos = []
    for repo in REVISIONS:
        t = table(repo)
        rows = ",\n".join(f"   {json.dumps(r)}" for r in t.pop("tensors"))
        rest = ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in t.items())
        repos.append(f" {json.dumps(repo)}: {{\n{rest},\n  \"tensors\": [\n{rows}\n  ]\n }}")
    print("{\n" + ",\n".join(repos) + "\n}")


if __name__ == "__main__":
    main()
