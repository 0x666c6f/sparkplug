#!/bin/bash
# check.sh [work directory]: everything about the prototypes that needs no GPU. Exit 0 only if all of it holds:
#   1  the CPU tests: operand maps against sparkplug-core's decode, both kernels against the reference
#   2  0 spill, 0 stack, 0 local accesses, no 32-bit ULEA read as an address (tools/ptxas_spill_audit.py)
#   3  the block-scaled FP4 MMA in the machine code of every GEMM of P1, the block-scaled FP8 MMA in that of every
#      FP8 GEMM, and both in the PTX for compute_121a alone
# P1_QUIET=0: do not wait for /tmp/sparkplug-quiet (for whoever raised it).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd) work=${1:-/tmp/sparkplug-prototypes/check}
root=$(cd "$here/../../.." && pwd) cuda=${P1_CUDA:-/usr/local/cuda-13.0}
export CUDA_VISIBLE_DEVICES="" CUDA_HOME=$cuda CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-1} CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$root/target}
mkdir -p "$work"
command -v cargo > /dev/null || export PATH="$HOME/.cargo/bin:$PATH"

noquiet=()
if [ "${P1_QUIET:-1}" = 0 ]; then
  noquiet=(--no-quiet)
else
  while find /tmp/sparkplug-quiet -mmin -30 2>/dev/null | grep -q .; do sleep 3; done
fi
(cd "$here/hosttest" && nice -n 15 cargo test --offline --locked)

# -B: no __pycache__ in the tree.
python3 -B "$root/tools/ptxas_spill_audit.py" "${noquiet[@]}" --cuda "$cuda" --work "$work" --json "$work/prototypes.json" --md "$work/prototypes.md" --fail-on-spill \
  "$here/p1_mxf4/p1_experts.cu" "$here/k03_small_m/k03_small_m.cu" "$here/p1_mxf8/p1_linear.cu"

python3 -I - "$work" <<'PY'
import json, re, sys
from pathlib import Path
work = Path(sys.argv[1])
rows = [r for r in json.loads((work / "prototypes.json").read_text())["rows"] if r["kernel"].startswith("k_p1_fc")]
bare = [r["kernel"] for r in rows if not any("E2M1" in op for op in r["mma"])]
other = sorted({op for r in rows for op in r["mma"]})
ptx = lambda arch: len(re.findall(r"mma\.sync\.aligned\.kind::mxf4\.block_scale\.scale_vec::2X\.m16n8k64", (work / f"p1_experts/p1_experts.{arch}.ptx").read_text()))
print(f"{len(rows)} GEMMs of P1, tensor-core instructions {other}; mxf4 MMAs in PTX: compute_121a {ptx('compute_121a')}, compute_121 {ptx('compute_121')}")
if bare or not rows or not ptx("compute_121a") or ptx("compute_121"):
    sys.exit(f"without the FP4 MMA: {bare}")
rows8 = [r for r in json.loads((work / "prototypes.json").read_text())["rows"] if r["kernel"].startswith("k_mxf8_gemm")]
bare8 = [r["kernel"] for r in rows8 if list(r["mma"]) != ["QMMA.SF.16832.F32.E4M3.E4M3.E8"]]
ptx8 = lambda arch: len(re.findall(r"mma\.sync\.aligned\.kind::mxf8f6f4\.block_scale\.scale_vec::1X\.m16n8k32", (work / f"p1_linear/p1_linear.{arch}.ptx").read_text()))
print(f"{len(rows8)} FP8 GEMMs; mxf8f6f4 MMAs in PTX: compute_121a {ptx8('compute_121a')}, compute_121 {ptx8('compute_121')}")
sys.exit(f"an FP8 GEMM with another tensor-core instruction, or none: {bare8}" if bare8 or not rows8 or not ptx8("compute_121a") or ptx8("compute_121") else 0)
PY
echo "prototypes: all checks passed"
