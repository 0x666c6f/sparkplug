#!/usr/bin/env bash
# What has to pass on a machine without a GPU. Every stage runs, also after one has failed, and so does every file of
# Python tests in a stage.
#
#   tools/ci/ci.sh [--no-model-files] [--shard=NAME] [fmt] [clippy] [cuda] [msrv] [test] [kernels] [sdk] [tools] [hygiene] [soak]      (no stage named: all)
#
# See tools/ci/README.md.
set -uo pipefail
# With a CDPATH, `cd` would look for a relative path there first, and could end in another checkout.
CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 2
export CUDA_VISIBLE_DEVICES=""
command -v cargo >/dev/null || PATH="${HOME-}/.cargo/bin:$PATH"
# Where build.rs and the Kernel Lab look for it.
nvcc=${NVCC:-${CUDA_HOME:-${CUDA_PATH:-/usr/local/cuda}}/bin/nvcc}
# As many files of tests at a time as cargo may run compilers. Cargo also takes `default`, and -2 for all CPUs but two.
jobs=${CARGO_BUILD_JOBS:-4}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || jobs=4

stages=()
suite_args=()
for arg in "$@"; do
  case $arg in
    fmt | clippy | cuda | msrv | test | kernels | sdk | tools | hygiene | soak) stages+=("$arg") ;;
    --no-model-files | --shard=*) suite_args+=("$arg") ;;
    *)
      echo "usage: tools/ci/ci.sh [--no-model-files] [--shard=NAME] [fmt] [clippy] [cuda] [msrv] [test] [kernels] [sdk] [tools] [hygiene] [soak]" >&2
      exit 2
      ;;
  esac
done
((${#stages[@]})) || stages=(fmt clippy cuda msrv test kernels sdk tools hygiene soak)

# The tests of one Python file, or of those in a directory: how many ran, which it skipped and the verdict, or all it says
# if one failed. The exit status is not enough: it is 0 for a file without `unittest.main()`, for one whose process a test
# ended, and with `exit=False` for one that failed. -Es is -I without its -P: the suites of tests/ import what they share
# from the directory they are in.
python_tests() {
  local run=("$1") title=$1 out ran verdict code=0
  [[ ! -d $1 ]] || run=(-m unittest discover -s "$1")
  out=$(python3 -EsB "${run[@]}" -v 2>&1) || code=1
  ran=$(grep -E '^Ran [1-9][0-9]* tests? in ' <<<"$out" | tail -n 1)
  # Not always the last line: what a test has printed may come after it.
  verdict=$(grep -E '^(OK|FAILED)( \(|$)' <<<"$out" | tail -n 1)
  [[ $verdict == OK* ]] || code=1
  if [[ -z $ran || -z $verdict ]]; then
    out+=$'\nno result of any test'
    code=1
  fi
  if ((code == 0)); then
    title+=": $ran"
    # The name of a test with a docstring stands on the line before.
    out=$(awk '/ \.\.\. skipped / { if (!/^ *[^ ]+ \([^ ]+\.[^ ]+\)/) print name; print } { name = $0 }' <<<"$out"; echo "$verdict")
  fi
  # In one piece: files that fail at the same time would write into each other's reports.
  { flock 9; printf -- '-- %s\n%s\n' "$title" "$out"; } 9<tools/ci/ci.sh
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
    # The oldest Rust that Cargo.toml promises, which rustup may have as 1.85 or as 1.85.1. Type checks only, once with
    # the default features and once with all of them: each has code that the other leaves out.
    msrv)
      local rust toolchain code=0
      rust=$(sed -n 's/^rust-version = "\([0-9.]*\)"$/\1/p' Cargo.toml)
      if [[ -z $rust ]]; then
        echo "Cargo.toml has no rust-version"
        return 1
      fi
      toolchain=$(rustup toolchain list 2>/dev/null | grep -oE "^${rust//./\\.}(\.[0-9]+)?-[^ ]+" | sort -V | tail -n 1)
      if [[ -z $toolchain ]]; then
        echo "no Rust $rust: whether the workspace builds on it was not checked (rustup toolchain install $rust --profile minimal)"
        # A hosted runner has what ci.yml installs. GitHub sets CI.
        [[ -z ${CI-} ]] || return 1
        skipped+=("$1")
        return 0
      fi
      echo "with $toolchain"
      rustup run "$toolchain" cargo check --workspace --all-targets --locked --keep-going || code=1
      SPARKPLUG_CUDA_CHECK_ONLY=1 rustup run "$toolchain" cargo check --workspace --all-features --all-targets --locked --keep-going || code=1
      return $code
      ;;
    test) python_tests tools/ci/test_cpu_suite.py && python3 -IB tools/ci/cpu_suite.py "${suite_args[@]}" ;;
    # Launch plans, the registers and spills of the CUDA kernels against their budget (docs/KERNEL_LAB.md), and what the
    # expert kernels compute, on the CPU. Without nvcc the tests skip what needs it, and there is nothing to hold against
    # the budget.
    kernels)
      local t code=0
      for t in tools/kernel_lab/test_*.py; do python_tests "$t" || code=1; done
      if command -v "$nvcc" >/dev/null; then
        python3 -IB tools/kernel_lab/report.py --check || code=1
      else
        echo "no nvcc: the kernel budget was not checked"
      fi
      # Kernels of the crate and the prototypes of P4 and P5, run on the CPU. In this smaller form the tests notice every
      # bug of `proto.py mutants`.
      P4P5_JOBS=$jobs python3 -IB tools/p4_p5_proto/proto.py test --quick || code=1
      # K03 and the prototypes of P1, run on the CPU against the reference backend. A workspace of its own.
      cargo test --manifest-path crates/sparkplug-cuda/prototypes/hosttest/Cargo.toml --locked || code=1
      return $code
      ;;
    sdk) SPARKPLUG_TEST_CURRENT_SERVER=1 python_tests sdk/python/tests ;;
    # What needs no more than the standard library of Python, the longest first: the eval harness's test_paired.py takes
    # most of a minute, the rest seconds. Of the drafter trainer only the suites without NumPy and PyTorch: CI installs neither. The Kernel Lab's suites are there without
    # nvcc and recordings, so that this stage does the same on every machine, and without the two for which that is too
    # little: test_l2_hints.py has nothing left then, and test_k06_order.py takes half a minute. `kernels` runs all of them.
    tools)
      local code=0 direct
      # Directly under tools/ there may be no suite. Only there: any other pattern that finds none is taken for the name
      # of a file, and fails.
      shopt -s nullglob
      direct=(tools/test_*.py)
      shopt -u nullglob
      printf '%s\0' tools/sparkplug-eval/tests/test_*.py tests/test_*.py tools/agent_eval/test_*.py tools/ci/test_ci.py tools/ci/test_verify_cuda.py tools/kernel_lab/test_{plan,anatomy,report,limits,exports,fake_export,lab}.py \
        "${direct[@]}" tools/p4_p5_proto/test_*.py tools/step_sim/test_*.py tools/ci/test_analysis.py tools/prod_bench/test_*.py tools/speed_bench/test_*.py tools/sprint/test_*.py harness/test_*.py \
        tools/eagle3_hass_train/test_{taps_input,build_prompts,files,generate_onpolicy,resume}.py |
        NVCC=/nvcc-is-for-the-kernels-stage KLAB_EXPORTS='' xargs -0 -n 1 -P "$jobs" bash -c 'python_tests "$1"' _ || code=1
      python3 -IB tools/prod_bench/ledger.py check || code=1
      return $code
      ;;
    hygiene) python_tests tools/ci/test_hygiene.py && python3 -IB tools/ci/hygiene.py ;;
    # `serve` for five minutes under everything that goes wrong around it (docs/OPS_DEPLOY.md §11); `test` has the
    # same for half a minute.
    soak) SPARKPLUG_SOAK_MINUTES=5 cargo test -p sparkplug-cli --test soak --locked -- --nocapture ;;
  esac
}

# In braces, and with an `exit` before the last one: bash reads a file as it goes, and has read all of this one then. It
# would go on in the middle of some other line if somebody saved the file during a stage.
{
  passed=()
  failed=()
  skipped=()
  for s in "${stages[@]}"; do
    echo "== ci: $s"
    if ! stage "$s"; then
      failed+=("$s")
    elif [[ " ${skipped[*]} " != *" $s "* ]]; then
      passed+=("$s")
    fi
  done
  ((${#skipped[@]} == 0)) || echo "== ci: skipped: ${skipped[*]}"
  if ((${#failed[@]})); then
    echo "== ci: FAILED: ${failed[*]}"
    exit 1
  fi
  echo "== ci: passed: ${passed[*]:-nothing}"
  exit 0
}
