"""CPU tests for the MI45x and shared-host paths of the AMD CI scripts.

A stub ``docker`` records every call, so the tests can prove that shared-host
cleanup touches nothing but the job's own container.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUB = """#!/bin/bash
echo "$(basename "$0") $*" >> "$CALLS"
case "$(basename "$0") $1" in
  "docker ps") echo "aaaa1111" ;;
  "docker inspect") echo '"PathOnHost":"/dev/kfd"' ;;
  "docker images") echo "sha" ;;
esac
exit 0
"""


class MI45xScriptsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.calls = self.root / "calls"
        for name in ("docker", "fuser", "lsof", "pgrep", "sleep", "sudo"):
            self.stub(name, STUB)

    def stub(self, name, text):
        path = self.bin / name
        path.write_text(text, newline="\n")
        path.chmod(0o755)

    def gpu(self, minor, used_pct):
        dev = self.root / "drm" / f"renderD{minor}" / "device"
        dev.mkdir(parents=True)
        (dev / "mem_info_vram_total").write_text("1000000\n")
        (dev / "mem_info_vram_used").write_text(f"{used_pct * 10000}\n")

    def run_script(self, script, *args, **env):
        full = {k: v for k, v in os.environ.items() if not k.startswith("AMD_CI")}
        full.pop("CI_CONTAINER_NAME", None)
        full.update(
            CALLS=self.calls.as_posix(),
            AMD_CI_DRM_ROOT=(self.root / "drm").as_posix(),
            STUB_BIN=self.bin.as_posix(),
            **env,
        )
        # Prepend inside bash, so the stubs also win under Git Bash.
        cmd = 'PATH="$(cd "$STUB_BIN" && pwd):$PATH"; s="$1"; shift; bash "$s" "$@"'
        out = subprocess.run(
            [shutil.which("bash"), "-c", cmd, "_", (HERE / script).as_posix(), *args],
            env=full,
            cwd=HERE.parents[2],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        calls = self.calls.read_text().splitlines() if self.calls.exists() else []
        return out.returncode, out.stdout + out.stderr, calls

    def test_shared_host_removes_only_its_own_container(self):
        self.gpu(128, 0)
        rc, out, calls = self.run_script(
            "ensure_vram_clear.sh", AMD_CI_SHARED_HOST="1", CI_CONTAINER_NAME="mine"
        )
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls, ["docker rm -f mine"])

    def test_shared_host_fails_without_killing_when_gpu_is_busy(self):
        self.gpu(128, 40)
        rc, out, calls = self.run_script(
            "ensure_vram_clear.sh", AMD_CI_SHARED_HOST="1", CI_CONTAINER_NAME="mine"
        )
        self.assertNotEqual(rc, 0, out)
        self.assertIn("renderD128", out)
        changing = [
            c for c in calls if not c.startswith(("sleep", "docker ps --format"))
        ]
        self.assertEqual(changing, ["docker rm -f mine"])

    def test_shared_host_checks_only_the_jobs_gpus(self):
        self.gpu(128, 40)
        self.gpu(136, 0)
        rc, out, _ = self.run_script(
            "ensure_vram_clear.sh",
            AMD_CI_SHARED_HOST="1",
            CI_CONTAINER_NAME="mine",
            AMD_CI_RENDER_DEVICES="/dev/dri/renderD136",
        )
        self.assertEqual(rc, 0, out)

    def test_shared_host_refuses_default_name_and_missing_gpus(self):
        self.gpu(128, 0)
        rc, out, calls = self.run_script("ensure_vram_clear.sh", AMD_CI_SHARED_HOST="1")
        self.assertNotEqual(rc, 0, out)
        self.assertEqual(calls, [])
        rc, out, _ = self.run_script(
            "ensure_vram_clear.sh",
            AMD_CI_SHARED_HOST="1",
            CI_CONTAINER_NAME="mine",
            AMD_CI_RENDER_DEVICES="/dev/dri/renderD999",
        )
        self.assertNotEqual(rc, 0, out)

    def test_dedicated_runner_cleanup_is_unchanged(self):
        # First check: busy. After cleanup: clear.
        self.stub(
            "rocm-smi",
            '#!/bin/bash\n[ "$1" = --showmemuse ] || exit 0\n'
            'if grep -q "docker rm -f aaaa1111" "$CALLS"; then p=0; else p=50; fi\n'
            'echo "GPU[0] : GPU Memory Allocated (VRAM%): $p"\n',
        )
        rc, out, calls = self.run_script("ensure_vram_clear.sh", "rocm")
        self.assertEqual(rc, 0, out)
        self.assertIn("docker rm -f ci_sglang", calls)
        self.assertIn("docker rm -f aaaa1111", calls)

    def exec_calls(self, arch):
        self.calls.unlink(missing_ok=True)
        rc, out, calls = self.run_script(
            "amd_ci_exec.sh", "true", AMD_CI_GPU_ARCH=arch, CI_CONTAINER_NAME="mine"
        )
        self.assertEqual(rc, 0, out)
        return " ".join(calls)

    def test_exec_sets_gpu_archs(self):
        self.assertIn("GPU_ARCHS=gfx1250", self.exec_calls("mi45x"))
        self.assertIn("GPU_ARCHS=gfx950", self.exec_calls("mi35x"))
        self.assertNotIn("GPU_ARCHS", self.exec_calls("mi30x"))

    def test_start_container_picks_the_image_of_the_arch(self):
        self.stub("python3", "#!/bin/bash\necho v9.9.9\n")
        for arch, tag in (("mi45x", "mi45x"), ("mi35x", "mi35x"), ("mi325", "mi30x")):
            self.calls.unlink(missing_ok=True)
            rc, out, calls = self.run_script(
                "amd_ci_start_container.sh",
                "--rocm-version",
                "rocm101",
                AMD_CI_GPU_ARCH=arch,
                CI_CONTAINER_NAME="mine",
                AMD_CI_RENDER_DEVICES="/dev/dri/renderD136",
            )
            self.assertEqual(rc, 0, out)
            pull = next(c for c in calls if c.startswith("docker pull"))
            self.assertRegex(pull, rf"rocm/sgl-dev:v9\.9\.9-rocm101-{tag}-\d{{8}}$")
            run = next(c for c in calls if c.startswith("docker run"))
            self.assertIn("--device /dev/dri/renderD136 ", run)
            self.assertIn("--name mine ", run)


if __name__ == "__main__":
    unittest.main()
