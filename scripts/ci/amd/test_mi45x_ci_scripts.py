"""CPU tests for the MI45x and shared-host paths of the AMD CI scripts.

A stub ``docker`` records every call, so the tests can prove that shared-host
cleanup touches nothing but the job's own container.
"""

import ast
import os
import re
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

    def nightly(self, fail_suite=""):
        """Run the nightly script with a stub job that logs its arguments."""
        job = self.root / "job.sh"
        job.write_text(
            '#!/bin/bash\necho "job $CI_CONTAINER_NAME $*" >> "$CALLS"\n'
            'echo "Test Summary: 1/1 passed"\n'
            '[[ -z "$FAIL_SUITE" || " $* " != *" --suite $FAIL_SUITE "* ]]\n',
            newline="\n",
        )
        return self.run_script(
            "amd_ci_nightly_mi45x.sh",
            "--gpus",
            "0,1,2,3",
            "--work-dir",
            (self.root / "work").as_posix(),
            AMD_CI_JOB_SCRIPT=job.as_posix(),
            CI_CONTAINER_NAME="mine",
            FAIL_SUITE=fail_suite,
        )

    def test_nightly_runs_every_suite_once_and_reports_failures(self):
        rc, out, calls = self.nightly()
        self.assertEqual(rc, 0, out)
        jobs = [c for c in calls if c.startswith("job ")]
        self.assertEqual(len(jobs), 7, jobs)
        parts = [c for c in jobs if "--suite nightly-test-1-gpu-amd " in c]
        ids = {re.search(r"--auto-partition-id (\d)", c)[1] for c in parts}
        self.assertEqual((len(parts), ids), (4, {"0", "1", "2", "3"}))
        # The 2-GPU leg takes GPUs the others used, so it has to come last.
        self.assertIn("job mine_g0-1 --gpus 0,1 --suite nightly-test-amd ", jobs[-1])

        rc, out, _ = self.nightly(fail_suite="nightly-kernel-test-1-gpu-amd")
        self.assertEqual(rc, 1, out)
        self.assertIn("| kernel | FAIL (exit 1) |", out)
        self.assertIn("| 2-gpu | pass | 1/1 passed |", out)

    def test_nightly_list_only_names_files_a_leg_runs(self):
        repo = HERE.parents[2]
        script = (HERE / "amd_ci_nightly_mi45x.sh").read_text(encoding="utf-8")
        suites = set(re.findall(r"\b(nightly-[a-z0-9-]*amd[a-z0-9-]*) \d+", script))
        self.assertEqual(len(suites), 4)
        files = (HERE / "mi45x_nightly_tests.txt").read_text().split()
        self.assertEqual(files, sorted(set(files)))
        for name in files:
            tree = ast.parse((repo / name).read_text(encoding="utf-8"))
            found = set()
            for call in ast.walk(tree):
                if (
                    isinstance(call, ast.Call)
                    and getattr(call.func, "id", "") == "register_amd_ci"
                ):
                    kwargs = {
                        k.arg: getattr(k.value, "value", None) for k in call.keywords
                    }
                    if kwargs.get("nightly"):
                        found.add(kwargs["suite"])
            self.assertTrue(found & suites, f"{name}: {found}")


if __name__ == "__main__":
    unittest.main()
