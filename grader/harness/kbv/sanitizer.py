"""compute-sanitizer corroboration of the executed binary (docs/03 §5, docs/07 §3): memcheck, racecheck, synccheck
and initcheck on the small stress cases of each canonical kernel. Tested, not proved: "no report" is corroboration.

`kbv test` runs each tool as `compute-sanitizer --tool T --error-exitcode 99 python -m kbv _sanitize-run ...`.
The child re-runs the entry's stress cases whose inputs are small (at most SMALL elements in total) and prints
a sentinel. A tool's run PASSes only if the sanitizer's own banner and error summary are in the output with zero
errors, the child's sentinel is there, and the exit status is 0; anything else is FAIL, and a missing sanitizer
is INFRA-BLOCKED. Checking the banner is what detects "the sanitizer was not attached" (docs/07 §4).
"""
from __future__ import annotations

import os
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path
from .config import ConfigError

TOOLS = ("memcheck", "racecheck", "synccheck", "initcheck")
SMALL = 1 << 16
SENTINEL = "KBV-SANITIZE-RUN-COMPLETE"
_BANNER = re.compile(r"^=+ COMPUTE-SANITIZER\s*$", re.M)
_SUMMARY = re.compile(r"^=+ (?:ERROR|RACECHECK) SUMMARY: (\d+) (?:errors?|hazards? displayed)", re.M)


def locate(cfg=None) -> str | None:
    """Explicit override, pinned installation, PATH, or CUDA_HOME."""
    env = os.environ.get("KBV_COMPUTE_SANITIZER")
    if env:
        return env if Path(env).is_file() else None
    if cfg is not None:
        from .toolchain import sanitizer_path
        pinned = sanitizer_path(cfg)
        if pinned is not None and pinned.is_file():
            return str(pinned)
    found = shutil.which("compute-sanitizer")
    if found:
        return found
    for home in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")):
        if home:
            for cand in (Path(home) / "compute-sanitizer" / "compute-sanitizer", Path(home) / "bin" / "compute-sanitizer"):
                for c in (cand, cand.with_suffix(".exe"), cand.with_suffix(".bat")):
                    if c.is_file():
                        return str(c)
    return None


def judge(tool: str, returncode: int, output: str) -> tuple[str, str]:
    """(PASS | FAIL, detail) for one tool's run."""
    if not _BANNER.search(output):
        return "FAIL", "compute-sanitizer banner missing: the sanitizer was not attached"
    if SENTINEL not in output:
        return "FAIL", "the stress run did not complete under the sanitizer"
    m = _SUMMARY.findall(output)
    if not m:
        return "FAIL", "no sanitizer error summary"
    errors = sum(int(v) for v in m)
    if errors or returncode != 0:
        return "FAIL", f"{errors} report(s), exit status {returncode}"
    return "PASS", "0 errors"


def run(cfg, e, ptx: Path, log=print) -> dict:
    """All four tools on the kernel's small stress cases; the dict goes into gpu_test evidence."""
    exe = locate(cfg)
    if exe is None:
        return {"result": "INFRA-BLOCKED",
                "reason": "compute-sanitizer not found (CUDA toolkit >= 11; set KBV_COMPUTE_SANITIZER or CUDA_HOME)"}
    tools = {}
    digest = hashlib.sha256(ptx.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    for tool in TOOLS:
        cmd = [exe, "--tool", tool, "--error-exitcode", "99"]
        if tool == "racecheck":
            cmd += ["--racecheck-report", "all"]
        cmd += [sys.executable, "-m", "kbv", "_sanitize-run", str(e.id),
                "--ptx", str(ptx), "--sha256", digest]
        try:
            r = subprocess.run(cmd, cwd=cfg.root, capture_output=True, text=True, timeout=3600)
            out = r.stdout + r.stderr
            res, detail = judge(tool, r.returncode, out)
        except (OSError, subprocess.TimeoutExpired) as err:
            res, detail = "FAIL", f"could not run the sanitizer: {err}"
        tools[tool] = {"result": res, "detail": detail}
        log(f"  compute-sanitizer {tool}: {res} ({detail})")
    ok = all(t["result"] == "PASS" for t in tools.values())
    return {"result": "PASS" if ok else "FAIL", "executable": Path(exe).name, "tools": tools, "small": SMALL}


def checked_ptx(cfg, ptx: Path, digest: str) -> Path:
    path = ptx.resolve()
    if not path.is_relative_to(cfg.build.resolve()) or path.suffix != ".ptx":
        raise ConfigError("sanitizer PTX must be a device build under build/")
    if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
        raise ConfigError("sanitizer PTX differs from the verified device build")
    return path


def sanitize_run(cfg, e, ptx: Path, digest: str) -> int:
    """The child process: run the small stress cases (no comparison: the sanitizer judges the memory behaviour)."""
    from . import adapters as A, cuda
    ptx = checked_ptx(cfg, ptx, digest)
    ad = A.load_adapter(e.dir)
    n = 0
    with cuda.Gpu() as g:
        fn = g.function(g.load_ptx(ptx), ad.KERNEL)
        if g.loaded_ptx != [digest]:
            raise ConfigError("sanitizer loaded a different PTX module")
        for c in ad.cases("stress"):
            if sum(int(x.size) for x in c.inputs) <= SMALL:
                ad.run_gpu(g, fn, c)
                n += 1
    print(f"{SENTINEL} {n} cases")
    return 0
