#!/bin/bash
# build.sh [output directory]: compiles proto_bench (bench/bench.cu) with the flags of ../build.rs and links it
# with the production kernels it is compared with. Runs nothing: the GPU's owner does, see README.md.
#   P1_CUDA=/usr/local/cuda-13.0   the toolkit; not CUDA_HOME, whose link can move to another version
#   P1_QUIET=0                     do not wait for /tmp/sparkplug-quiet (for whoever raised it)
#   P1_REF=DIR                     kernels/, include/ and shim/ of another commit, as `git archive` leaves them
#                                  (README.md): the prototypes are then compared with that commit's kernels
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
cuda=${P1_CUDA:-/usr/local/cuda-13.0} out=${1:-/tmp/sparkplug-prototypes} ref=${P1_REF:-.}
mkdir -p "$out"

quiet() {
  [ "${P1_QUIET:-1}" = 0 ] && return
  while find /tmp/sparkplug-quiet -mmin -30 2>/dev/null | grep -q .; do sleep 3; done
}

objects=()
# k03_linear.cu calls into k04_fp8.cu (FP8 prefill), and k06_experts.cu into k07_ring.cu (the ring of a long prefill
# window), k08_prefill.cu (MXFP4 experts of a prefill pass), k08_batch.cu (their W1 in a step), k08_s2.cu (packed
# scales) and k08_columns.cu (W2 by column).
for src in prototypes/bench/bench.cu prototypes/k03_small_m/k03_small_m.cu prototypes/p1_mxf8/p1_linear.cu \
           "$ref"/kernels/{k03_linear,k03_batch,k04_fp8,k06_experts,k06_batch,k07_ring,k08_prefill,k08_batch,k08_s2,k08_columns}.cu "$ref"/shim/rt.cpp; do
  o=$out/$(basename "${src%.*}").o
  objects+=("$o")
  # An object is good while no source, header or script is newer.
  if [ -e "$o" ] && [ -z "$(find "$ref"/include "$ref"/shim "$ref"/kernels prototypes/{bench,p1_mxf4,p1_mxf8,k03_small_m,build.sh} -type f -newer "$o" -print -quit)" ]; then continue; fi
  quiet
  echo "$src"
  nice -n 15 "$cuda/bin/nvcc" -arch=sm_121a -O3 -std=c++17 -Xcompiler -fPIC -I"$ref"/include -I"$ref"/shim -I"$ref"/kernels -c "$src" -o "$o.tmp"
  mv "$o.tmp" "$o"
done
nice -n 15 "$cuda/bin/nvcc" -arch=sm_121a -o "$out/proto_bench" "${objects[@]}"
echo "$out/proto_bench"
