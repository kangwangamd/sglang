#!/usr/bin/env bash
# Run the AMD nightly tests that are verified on MI45x (gfx1250).
#
#   scripts/ci/amd/amd_ci_nightly_mi45x.sh --gpus 0,1,2,3 --work-dir /path/with/space \
#       [--tests FILE] [--image rocm/sgl-dev:TAG] [--rocm-version rocm101]
#
# The suites are the ones nightly-test-amd.yml runs on MI30x and MI35x, cut down
# to the files in mi45x_nightly_tests.txt. Add a file there once it passes on
# MI45x. Each leg is one amd_ci_job_mi45x.sh job with its own container. The
# 1-GPU legs run side by side, one GPU each; the 2-GPU leg runs after them.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPUS="" WORK_DIR="" TESTS="$HERE/mi45x_nightly_tests.txt" JOB_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS="$2"; shift 2;;                  # comma-separated, at least 2
    --work-dir) WORK_DIR="$2"; shift 2;;
    --tests) TESTS="$2"; shift 2;;
    --image|--rocm-version) JOB_ARGS+=("$1" "$2"); shift 2;;
    *) echo "Unknown option $1" >&2; exit 2;;
  esac
done
IFS=, read -ra gpus <<< "$GPUS"
[[ -n "$WORK_DIR" && ${#gpus[@]} -ge 2 ]] || { echo "--work-dir and at least two --gpus are required" >&2; exit 2; }
[[ -s "$TESTS" ]] || { echo "ERROR: no tests in $TESTS" >&2; exit 2; }

JOB="${AMD_CI_JOB_SCRIPT:-$HERE/amd_ci_job_mi45x.sh}"
RUN_ID="$(date +%m%d%H%M%S)_$$"
NAME="${CI_CONTAINER_NAME:-ci_sglang_${USER:-user}_$RUN_ID}"
export AMD_CI_CACHE_HOST="${AMD_CI_CACHE_HOST:-$WORK_DIR/sglang-data}"
LOGS="$WORK_DIR/nightly-$RUN_ID"
mkdir -p "$LOGS" "$AMD_CI_CACHE_HOST" || exit 1
# The cache directory is mounted at /sgl-data in the container.
LIST="mi45x-nightly-$RUN_ID.txt"
cp "$TESTS" "$AMD_CI_CACHE_HOST/$LIST" || exit 1
trap 'rm -f "$AMD_CI_CACHE_HOST/$LIST"' EXIT

# leg NAME GPUS SUITE TIMEOUT_PER_FILE [run_suite.py flags]
leg() {
  local name="$1" on="$2" suite="$3" timeout="$4" rc=0
  shift 4
  CI_CONTAINER_NAME="${NAME}_g${on//,/-}" CI_JOB_ID="${RUN_ID}_$name" \
    bash "$JOB" --gpus "$on" --suite "$suite" --work-dir "$WORK_DIR" \
      ${JOB_ARGS[@]+"${JOB_ARGS[@]}"} -- --nightly --continue-on-error \
      --timeout-per-file "$timeout" --only-file-list "/sgl-data/$LIST" "$@" \
      > "$LOGS/$name.log" 2>&1 || rc=$?
  echo "$rc" > "$LOGS/$name.rc"
  echo "[mi45x-nightly] $name exit=$rc"
}

n=${#gpus[@]}
echo "[mi45x-nightly] $(grep -c . "$TESTS") files on GPUs $GPUS, logs in $LOGS"
for i in "${!gpus[@]}"; do
  (
    g="${gpus[$i]}"
    leg "1-gpu-$i" "$g" nightly-test-1-gpu-amd 1800 --auto-partition-id "$i" --auto-partition-size "$n"
    if (( i == 0 )); then leg 1-gpu-mi35x "$g" nightly-test-1-gpu-amd-mi35x 900; fi
    if (( i == 1 )); then leg kernel "$g" nightly-kernel-test-1-gpu-amd 1800; fi
  ) &
done
wait
leg 2-gpu "${gpus[0]},${gpus[1]}" nightly-test-amd 7200

# A leg without a result file was killed, which is a failure too.
failed=0
summary="| Leg | Result | Files |"$'\n'"| --- | --- | --- |"
for name in $(seq -f '1-gpu-%g' 0 $((n - 1))) 1-gpu-mi35x kernel 2-gpu; do
  rc="$(cat "$LOGS/$name.rc" 2>/dev/null || echo none)"
  [[ "$rc" == 0 ]] && result=pass || { result="FAIL (exit $rc)"; failed=1; }
  files="$(grep -aoE 'Test Summary: [0-9]+/[0-9]+ passed' "$LOGS/$name.log" 2>/dev/null | tail -1)"
  summary+=$'\n'"| $name | $result | ${files#Test Summary: } |"
done
echo "$summary" | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}"
exit "$failed"
