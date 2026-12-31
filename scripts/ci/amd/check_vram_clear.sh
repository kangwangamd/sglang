#!/bin/bash

# MI45x hosts ship rocm-smi in /opt/rocm/bin without putting it on PATH. Without
# this, check_vram_clear below would skip its check and report success.
if ! command -v rocm-smi >/dev/null 2>&1 && [ -x /opt/rocm/bin/rocm-smi ]; then
    PATH="$PATH:/opt/rocm/bin"
fi

# Shared hosts (AMD_CI_SHARED_HOST=1): fail unless every GPU this job uses is
# under the 5% VRAM allowed below. AMD_CI_RENDER_DEVICES lists those GPUs; unset,
# all of them are checked. Reads sysfs, so it needs no rocm-smi and sees memory
# held from any container. AMD_CI_DRM_ROOT exists for tests.
check_job_gpus_free() {
    local root="${AMD_CI_DRM_ROOT:-/sys/class/drm}"
    local devs="${AMD_CI_RENDER_DEVICES:-}" dev node used total checked=0 busy=""
    if [ -z "$devs" ]; then
        for node in "$root"/renderD*; do
            [ -r "$node/device/mem_info_vram_total" ] && devs+=" /dev/dri/${node##*/}"
        done
    fi
    for dev in $devs; do
        node="$root/${dev##*/}/device"
        if ! used=$(cat "$node/mem_info_vram_used" 2>/dev/null) ||
           ! total=$(cat "$node/mem_info_vram_total" 2>/dev/null); then
            echo "ERROR: cannot read the VRAM usage of $dev" >&2
            return 1
        fi
        checked=$((checked + 1))
        if (( used * 100 > total * 5 )); then
            busy+=" ${dev##*/}:$((used >> 30))GiB"
        fi
    done
    if (( checked == 0 )); then
        echo "ERROR: found no GPU to check under $root" >&2
        return 1
    fi
    if [ -n "$busy" ]; then
        echo "GPUs in use:$busy"
        return 1
    fi
    echo "✓ VRAM is clear on this job's $checked GPU(s)"
}

check_vram_clear() {
    local vram_threshold_percent=5  # Allow up to 5% VRAM usage
    local memory_threshold_mb=500   # Allow up to 500MB memory usage

    if command -v rocm-smi >/dev/null 2>&1; then
        echo "Checking ROCm GPU VRAM usage..."
        # Check if any GPU has more than threshold VRAM allocated
        local high_usage=$(rocm-smi --showmemuse | grep -E "GPU Memory Allocated \(VRAM%\): ([6-9]|[1-9][0-9]|100)")
        if [ -n "$high_usage" ]; then
            echo "ERROR: VRAM usage exceeds threshold (${vram_threshold_percent}%) on some GPUs:"
            echo "$high_usage"
            rocm-smi --showmemuse
            return 1
        else
            echo "✓ VRAM usage is within acceptable limits on all GPUs"
            return 0
        fi
   fi
}

# If this script is run directly (not sourced), run the check
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    set -e
    check_vram_clear
fi
