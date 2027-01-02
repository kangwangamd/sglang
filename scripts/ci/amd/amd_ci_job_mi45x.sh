#!/usr/bin/env bash
# Run one AMD CI suite on an MI45x (gfx1250) host, with the steps the workflows
# run: free the GPUs, start the container, install the checkout, run the suite.
#
#   scripts/ci/amd/amd_ci_job_mi45x.sh --gpus 0 --suite base-a-test-1-gpu-small-amd \
#       --work-dir /path/with/space [--image rocm/sgl-dev:TAG] [-- run_suite.py flags]
#
# The hosts are shared, so the job uses AMD_CI_SHARED_HOST=1: it has its own
# container, takes only the GPUs named in --gpus, and fails if someone else is
# using them. It stops nothing that it did not start.
#
# The checkout is copied to the work dir first, because the CI container runs as
# root and writes into its /sglang-checkout bind mount.
set -euo pipefail

EXEC_ENV=()
GPUS="" SUITE="" WORK_DIR="" ROCM_VERSION="rocm10" MIN_FREE_GB=40
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS="$2"; shift 2;;                  # comma-separated, ROCm order
    --suite) SUITE="$2"; shift 2;;
    --work-dir) WORK_DIR="$2"; shift 2;;
    --image) export AMD_CI_IMAGE="$2"; shift 2;;
    --rocm-version) ROCM_VERSION="$2"; shift 2;;
    --min-free-gb) MIN_FREE_GB="$2"; shift 2;;
    --env) EXEC_ENV+=(-e "$2"); shift 2;;         # KEY=VAL for the suite, repeatable
    --) shift; break;;
    *) echo "Unknown option $1" >&2; exit 2;;
  esac
done
[[ -n "$GPUS" && -n "$SUITE" && -n "$WORK_DIR" ]] || { echo "--gpus, --suite and --work-dir are required" >&2; exit 2; }

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
JOB_ID="${CI_JOB_ID:-$(date +%m%d%H%M%S)_$$}"
export CI_CONTAINER_NAME="${CI_CONTAINER_NAME:-ci_sglang_${USER:-user}_$JOB_ID}"
export AMD_CI_GPU_ARCH=mi45x AMD_CI_SHARED_HOST=1
export AMD_CI_CACHE_HOST="${AMD_CI_CACHE_HOST:-$WORK_DIR/sglang-data}"
WS="$WORK_DIR/ci-$JOB_ID"
export GITHUB_WORKSPACE="$WS"

# GPU indices (ROCm order) -> /dev/dri/renderD*. ROCm numbers GPUs in KFD
# topology order, skipping CPU nodes (gpu_id 0). Same as amd_ci_job_mi35x.sh.
render_devices() {
  local topo="${AMD_CI_KFD_ROOT:-/sys/class/kfd/kfd/topology/nodes}" want=",$1," idx=0 node out=()
  for node in $(ls "$topo" | sort -n); do
    [[ "$(cat "$topo/$node/gpu_id")" == 0 ]] && continue
    if [[ "$want" == *",$idx,"* ]]; then
      out+=("/dev/dri/renderD$(awk '$1 == "drm_render_minor" {print $2}' "$topo/$node/properties")")
    fi
    idx=$((idx + 1))
  done
  echo "${out[*]}"
}

AMD_CI_RENDER_DEVICES="$(render_devices "$GPUS")"
export AMD_CI_RENDER_DEVICES
read -ra devs <<< "$AMD_CI_RENDER_DEVICES"
IFS=, read -ra want <<< "$GPUS"
(( ${#devs[@]} == ${#want[@]} )) || { echo "ERROR: --gpus $GPUS -> '$AMD_CI_RENDER_DEVICES'" >&2; exit 1; }

mkdir -p "$WORK_DIR" "$AMD_CI_CACHE_HOST"
free_gb=$(df -Pk "$WORK_DIR" | awk 'NR==2 {print int($4 / 1048576)}')
(( free_gb >= MIN_FREE_GB )) || { echo "ERROR: only ${free_gb} GB free in $WORK_DIR, need $MIN_FREE_GB" >&2; exit 1; }

# One of our own jobs per GPU. The locks are released when this script exits.
fd=20
for gpu in "${want[@]}"; do
  eval "exec $fd>\"\$WORK_DIR/gpu$gpu.lock\""
  flock -n "$fd" || { echo "ERROR: another CI job of ours holds GPU $gpu" >&2; exit 1; }
  fd=$((fd + 1))
done

finish() {
  local rc=$?
  # Files the container wrote as root can only be removed from inside it.
  docker exec "$CI_CONTAINER_NAME" bash -c 'rm -rf /sglang-checkout/* /sglang-checkout/.[!.]*' >/dev/null 2>&1 || true
  docker rm -f "$CI_CONTAINER_NAME" >/dev/null 2>&1 || true
  rm -rf "$WS" 2>/dev/null || true
  echo "[mi45x-ci-job] suite=$SUITE gpus=$GPUS exit=$rc"
}

echo "[mi45x-ci-job] $(hostname) commit=$(git -C "$SRC" rev-parse HEAD) suite=$SUITE gpus=$GPUS -> $AMD_CI_RENDER_DEVICES container=$CI_CONTAINER_NAME"
bash "$SRC/scripts/ci/amd/ensure_vram_clear.sh" rocm
trap finish EXIT
# Without these, a killed job reports the exit code of its last command, often 0.
trap 'exit 129' HUP; trap 'exit 130' INT; trap 'exit 143' TERM
git clone -q --local "$SRC" "$WS"
# amd_ci_start_container.sh lists the release tags of origin to pick an image.
git -C "$WS" remote set-url origin "$(git -C "$SRC" remote get-url origin)"
cd "$WS"
bash scripts/ci/amd/amd_ci_start_container.sh --rocm-version "$ROCM_VERSION"
bash scripts/ci/amd/amd_ci_install_dependency.sh

# Keep the modules AITER compiles on first use, which take minutes, for the next
# job. AITER does not check what a cached module was built from, so the path
# names the AITER commit and the image. Each GPU set has its own directory: AITER
# waits forever on a build lock (build/lock_<module> or build/<module>/build/lock)
# left by a killed job in another container, and as the only job on these GPUs we
# can remove such locks here.
aiter_rev=$(docker exec "$CI_CONTAINER_NAME" git -c safe.directory='*' -C /sgl-workspace/aiter rev-parse --short=12 HEAD 2>/dev/null || true)
image_id=$(docker inspect --format '{{.Image}}' "$CI_CONTAINER_NAME")
image_id="${image_id#sha256:}"
if [[ -n "$aiter_rev" ]]; then
  jit_dir="/sgl-data/aiter-jit/$aiter_rev-${image_id:0:12}/gpu${GPUS//,/-}"
  docker exec "$CI_CONTAINER_NAME" bash -c "mkdir -p $jit_dir/build && find $jit_dir/build -maxdepth 3 \( -name 'lock_*' -o -name lock \) -delete"
  EXEC_ENV=(-e "AITER_JIT_DIR=$jit_dir" ${EXEC_ENV[@]+"${EXEC_ENV[@]}"})
  echo "[mi45x-ci-job] AITER modules are kept in $jit_dir"
fi

# Build the Rust radix tree, about a minute, before the tests. Otherwise the first
# test builds it while its server starts and can pass the 300 s start limit.
bash scripts/ci/amd/amd_ci_exec.sh -w /sglang-checkout/test python3 -c '
import logging
logging.basicConfig(level=logging.INFO)
from sglang.srt.mem_cache.rust_tree_core.extension import load_tree_core_extension
load_tree_core_extension()
load_tree_core_extension(inspection=True)
' || echo "::warning::Could not build the Rust radix tree; the tests will try again"

bash scripts/ci/amd/amd_ci_exec.sh -w /sglang-checkout/test ${EXEC_ENV[@]+"${EXEC_ENV[@]}"} \
  python3 run_suite.py --hw amd --suite "$SUITE" "$@"
