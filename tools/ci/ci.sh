#!/usr/bin/env bash
# What has to pass on a machine without a GPU. Every stage runs, also after one has failed.
#
#   tools/ci/ci.sh [--no-model-files] [fmt] [clippy] [cuda] [test] [kernels] [sdk] [tools] [hygiene] [soak]      (no stage named: all)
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
    fmt | clippy | cuda | test | kernels | sdk | tools | hygiene | soak) stages+=("$arg") ;;
    --no-model-files) suite_args+=("$arg") ;;
    *)
      echo "usage: tools/ci/ci.sh [--no-model-files] [fmt] [clippy] [cuda] [test] [kernels] [sdk] [tools] [hygiene] [soak]" >&2
      exit 2
      ;;
  esac
done
((${#stages[@]})) || stages=(fmt clippy cuda test kernels sdk tools hygiene soak)

# The tests of one Python file: which it skipped and its last line, or all it says if one failed. A file that ran no
# test has failed too: one without `unittest.main()`, or whose process a test ended, exits with 0.
python_tests() {
  local out code=0
  out=$(python3 -IB "$1" -v 2>&1) || code=1
  if ! grep -Eq '^Ran [1-9][0-9]* tests? in ' <<<"$out"; then
    out+=$'\nno result of any test'
    code=1
  fi
  ((code)) || out=$(grep ' \.\.\. skipped ' <<<"$out"; tail -n 1 <<<"$out")
  printf -- '-- %s\n%s\n' "$1" "$out"
  return $code
}
export -f python_tests

stage() {
  case $1 in
    fmt) cargo fmt --all -- --check ;;
    clippy) cargo clippy --workspace --all-targets --locked -- -D warnings ;;
    # Type-checks the FFI layer and the device tests, and the code behind every other opt-in feature. build.rs
    # does not call nvcc: no toolkit is needed.
    cuda) SPARKPLUG_CUDA_CHECK_ONLY=1 cargo clippy --workspace --all-features --all-targets --locked -- -D warnings ;;
    test) python_tests tools/ci/test_cpu_suite.py && python3 -IB tools/ci/cpu_suite.py "${suite_args[@]}" ;;
    # Launch plans, and the registers and spills of the CUDA kernels against their budget (docs/KERNEL_LAB.md).
    # Without nvcc the tests skip what needs it, and there is nothing to hold against the budget.
    kernels)
      for t in tools/kernel_lab/test_*.py; do python_tests "$t" || return 1; done
      if command -v "${NVCC:-/usr/local/cuda/bin/nvcc}" >/dev/null; then
        python3 -IB tools/kernel_lab/report.py --check
      else
        echo "no nvcc: the kernel budget was not checked"
      fi
      ;;
    sdk) python3 -B -m unittest discover -s sdk/python/tests ;;
    # As many files at a time as cargo may run compilers.
    tools)
      printf '%s\n' tools/ci/test_ci.py tools/ci/test_analysis.py tools/step_sim/test_*.py tools/prod_bench/test_*.py |
        xargs -P "${CARGO_BUILD_JOBS:-4}" -I{} bash -c 'python_tests "$1"' _ {} && python3 -IB tools/prod_bench/ledger.py check
      ;;
    hygiene) python_tests tools/ci/test_hygiene.py && python3 -IB tools/ci/hygiene.py ;;
    # `serve` for five minutes under everything that goes wrong around it (docs/OPS_DEPLOY.md §11); `test` has the
    # same for half a minute.
    soak) SPARKPLUG_SOAK_MINUTES=5 cargo test -p sparkplug-cli --test soak --locked -- --nocapture ;;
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
