#!/usr/bin/env bash
# Run the AMD nightly or extra tests that are verified on MI45x (gfx1250).
#
#   scripts/ci/amd/amd_ci_tests_mi45x.sh --tier nightly|extra --gpus 0,1,2,3 \
#       --work-dir /path/with/space [--tests FILE] [--image rocm/sgl-dev:TAG] \
#       [--rocm-version rocm101]
#
# The suites are the ones nightly-test-amd.yml and pr-test-amd-extra.yml run on
# MI30x and MI35x, cut down to the files in mi45x_<tier>_tests.txt. Add a file
# there once it passes on MI45x. Each leg is one amd_ci_job_mi45x.sh job with its
# own container. The 1-GPU legs run side by side, one GPU each; the 2-GPU legs
# run after them.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TIER="" GPUS="" WORK_DIR="" TESTS="" JOB_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tier) TIER="$2"; shift 2;;
    --gpus) GPUS="$2"; shift 2;;                  # comma-separated, at least 2
    --work-dir) WORK_DIR="$2"; shift 2;;
    --tests) TESTS="$2"; shift 2;;
    --image|--rocm-version) JOB_ARGS+=("$1" "$2"); shift 2;;
    *) echo "Unknown option $1" >&2; exit 2;;
  esac
done

# One line per leg: GPUs, suite, timeout per file, where it runs. "all" splits
# the suite over every GPU (or pair); a number is the GPU (or pair) that takes
# the whole suite. The 2-GPU extra suite is not split: two of its HiCache tests
# each need about 800 GB of host memory.
case "$TIER" in
  nightly) FLAGS=(--nightly); LEGS="
1 nightly-test-1-gpu-amd 1800 all
1 nightly-test-1-gpu-amd-mi35x 900 0
1 nightly-kernel-test-1-gpu-amd 1800 1
2 nightly-test-amd 7200 0";;
  extra) FLAGS=(); LEGS="
1 extra-a-test-1-gpu-small-amd 1800 all
1 extra-a-test-1-gpu-large-amd 2400 all
2 extra-a-test-2-gpu-large-amd 1800 0";;
  *) echo "--tier must be nightly or extra" >&2; exit 2;;
esac

IFS=, read -ra gpus <<< "$GPUS"
[[ -n "$WORK_DIR" && ${#gpus[@]} -ge 2 ]] || { echo "--work-dir and at least two --gpus are required" >&2; exit 2; }
TESTS="${TESTS:-$HERE/mi45x_${TIER}_tests.txt}"
[[ -s "$TESTS" ]] || { echo "ERROR: no tests in $TESTS" >&2; exit 2; }

JOB="${AMD_CI_JOB_SCRIPT:-$HERE/amd_ci_job_mi45x.sh}"
RUN_ID="$(date +%m%d%H%M%S)_$$"
NAME="${CI_CONTAINER_NAME:-ci_sglang_${USER:-user}_$RUN_ID}"
export AMD_CI_CACHE_HOST="${AMD_CI_CACHE_HOST:-$WORK_DIR/sglang-data}"
LOGS="$WORK_DIR/$TIER-$RUN_ID"
mkdir -p "$LOGS" "$AMD_CI_CACHE_HOST" || exit 1
# The cache directory is mounted at /sgl-data in the container. Every run
# overwrites the same file.
LIST="mi45x_${TIER}_tests.txt"
cp "$TESTS" "$AMD_CI_CACHE_HOST/$LIST" || exit 1

# leg NAME GPUS SUITE TIMEOUT_PER_FILE [run_suite.py flags]
leg() {
  local name="$1" on="$2" suite="$3" timeout="$4" rc=0
  shift 4
  CI_CONTAINER_NAME="${NAME}_g${on//,/-}" CI_JOB_ID="${RUN_ID}_$name" \
    bash "$JOB" --gpus "$on" --suite "$suite" --work-dir "$WORK_DIR" \
      ${JOB_ARGS[@]+"${JOB_ARGS[@]}"} -- ${FLAGS[@]+"${FLAGS[@]}"} --continue-on-error \
      --timeout-per-file "$timeout" --only-file-list "/sgl-data/$LIST" "$@" \
      > "$LOGS/$name.log" 2>&1 < /dev/null || rc=$?
  echo "$rc" > "$LOGS/$name.rc"
  echo "[mi45x-$TIER] $name exit=$rc"
}

# legs_of SLOT GPUS WIDTH SLOTS: run this slot's legs one after another.
legs_of() {
  local i="$1" on="$2" width="$3" slots="$4" w suite timeout where
  while read -r w suite timeout where; do
    [[ "$w" == "$width" ]] || continue
    if [[ "$where" == all ]]; then
      leg "$suite-$i" "$on" "$suite" "$timeout" --auto-partition-id "$i" --auto-partition-size "$slots"
    elif [[ "$where" == "$i" ]]; then
      leg "$suite-$i" "$on" "$suite" "$timeout"
    fi
  done <<< "$LEGS"
}

echo "[mi45x-$TIER] $(grep -c . "$TESTS") files on GPUs $GPUS, logs in $LOGS"
names=()
for width in 1 2; do
  slots=$((${#gpus[@]} / width))
  for ((i = 0; i < slots; i++)); do
    on="$(IFS=,; echo "${gpus[*]:i*width:width}")"
    while read -r w suite _ where; do
      if [[ "$w" == "$width" && ("$where" == all || "$where" == "$i") ]]; then
        names+=("$suite-$i")
      fi
    done <<< "$LEGS"
    legs_of "$i" "$on" "$width" "$slots" &
  done
  wait
done

# A leg without a result file was killed, which is a failure too.
failed=0
summary="| Leg | Result | Files |"$'\n'"| --- | --- | --- |"
for name in "${names[@]}"; do
  rc="$(cat "$LOGS/$name.rc" 2>/dev/null || echo none)"
  [[ "$rc" == 0 ]] && result=pass || { result="FAIL (exit $rc)"; failed=1; }
  files="$(grep -aoE 'Test Summary: [0-9]+/[0-9]+ passed' "$LOGS/$name.log" 2>/dev/null | tail -1)"
  summary+=$'\n'"| $name | $result | ${files#Test Summary: } |"
done
echo "$summary" | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}"
exit "$failed"
