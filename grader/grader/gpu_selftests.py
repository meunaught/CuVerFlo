"""GPU tier: the binding self-tests, which check the device bindings the model axiomatises on real hardware.

    bench gpu-selftests [--tools DIR] [--out DIR]

Runs the copied tests (unedited) in a fresh workspace:
  test_exp.py                     the pinned software exponential, device against host, every f32 input
  test_ftz_binding.py             every subnormal encoding survives device arithmetic (no flush-to-zero)
  test_tf32_binding.py            the TF32 rounding binding used by the three cuDNN-default convolutions
  test_numeric_bindings.py        the IEEE operator bindings, device against host
  test_pinned.py                  pinned-host transfer paths
  test_block_reduce.py            the barrier/shared-memory template (no reference kernel uses barriers)
  test_convolution_formula_cuda.py, test_managed_storage.py
A skipped test counts as a failure here: the copied tests skip themselves when no GPU is found.
tests/gpu/test_entries.py is not run: it needs the reference kernels, which this benchmark does not ship.
With --out, the pytest output and JUnit XML are written there.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grader import workspace as W

FILES = ["test_exp.py", "test_ftz_binding.py", "test_tf32_binding.py", "test_numeric_bindings.py",
         "test_pinned.py", "test_block_reduce.py", "test_convolution_formula_cuda.py", "test_managed_storage.py"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bench gpu-selftests")
    p.add_argument("--tools")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    scratch = Path(tempfile.mkdtemp(prefix="kbv-gpu-selftests-"))
    try:
        root = scratch / "repo"
        W.build(None, root, W.tools_dir(a.tools), extra=("tests",))
        # The tests skip themselves when the erased libraries are missing; build them first, as
        # `kbv toolchain devlibs` and `kbv toolchain hostlibs` do in the harness.
        W.import_harness()
        from kbv.config import Config
        from kbv.toolchain import build_devlibs, build_hostlibs
        cfg = Config(root)
        build_devlibs(cfg, log=lambda *_: None)
        build_hostlibs(cfg, log=lambda *_: None)
        junit = scratch / "junit.xml"
        env = dict(os.environ, PYTHONPATH=str(root / "harness"))
        r = subprocess.run([sys.executable, "-m", "pytest", "-v", "-rs", "-p", "no:cacheprovider",
                            f"--junitxml={junit}", *[f"tests/gpu/{f}" for f in FILES]],
                           cwd=root, env=env, capture_output=True, text=True)
        print(r.stdout[-8000:], r.stderr[-2000:], sep="\n")
        s = ET.parse(junit).getroot()
        s = s if s.tag == "testsuite" else s.find("testsuite")
        tests, fail, err, skip = (int(s.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out / "gpu-selftests.txt").write_text(r.stdout + r.stderr)
            shutil.copy2(junit, a.out / "gpu-selftests.junit.xml")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    ok = r.returncode == 0 and fail == err == skip == 0 and tests > 0
    print(f"gpu-selftests {'PASSED' if ok else 'FAILED'}: {tests} tests, {fail} failed, {err} errors, {skip} skipped")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
