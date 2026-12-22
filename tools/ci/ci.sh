#!/usr/bin/env bash
# What has to pass on a machine without a GPU. Every stage runs, also after one has failed.
#
#   tools/ci/ci.sh [--no-model-files] [fmt] [clippy] [cuda] [test]      (no stage named: all four)
#
# See tools/ci/README.md.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 2
export CUDA_VISIBLE_DEVICES=""
command -v cargo >/dev/null || PATH="$HOME/.cargo/bin:$PATH"

stages=()
suite_args=()
for arg in "$@"; do
  case $arg in
    fmt | clippy | cuda | test) stages+=("$arg") ;;
    --no-model-files) suite_args+=("$arg") ;;
    *)
      echo "usage: tools/ci/ci.sh [--no-model-files] [fmt] [clippy] [cuda] [test]" >&2
      exit 2
      ;;
  esac
done
((${#stages[@]})) || stages=(fmt clippy cuda test)

stage() {
  case $1 in
    fmt) cargo fmt --all -- --check ;;
    clippy) cargo clippy --workspace --all-targets --locked -- -D warnings ;;
    # Type-checks the FFI layer and the device tests, and the code behind every other opt-in feature. build.rs
    # does not call nvcc: no toolkit is needed.
    cuda) SPARKPLUG_CUDA_CHECK_ONLY=1 cargo clippy --workspace --all-features --all-targets --locked -- -D warnings ;;
    test) python3 -IB tools/ci/test_cpu_suite.py && python3 -IB tools/ci/cpu_suite.py "${suite_args[@]}" ;;
  esac
}

failed=()
for s in "${stages[@]}"; do
  echo "== ci: $s"
  stage "$s" || failed+=("$s")
done
if ((${#failed[@]})); then
  echo "== ci: FAILED: ${failed[*]}"
  exit 1
fi
echo "== ci: passed: ${stages[*]}"
