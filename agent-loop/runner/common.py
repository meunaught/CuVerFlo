"""Shared paths, and the import of the grader.

The agent loop grades nothing. The verifier's feedback during a run is computed by the grader's stage
functions (grader/ beside this directory, or named by --bench / $A4_BENCH), on the tasks in benchmark/
and with the proof base in proof-base/, both beside the grader.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import sys
import tomllib
from pathlib import Path

A4 = Path(__file__).resolve().parents[1]
CPU_STAGES = ("intake", "lint", "contract", "reconstruction", "order", "proof", "build", "ptx")
GPU_STAGES = ("gpu", "sanitizer", "kernelbench")
PASSING = {"PASS", "PROVED"}


def bench_dir(explicit: str | None = None) -> Path:
    path = Path(explicit or os.environ.get("A4_BENCH") or A4.parent / "grader").resolve()
    if not (path / "bench").is_file():
        raise SystemExit(f"grader not found at {path} (pass --bench DIR or set A4_BENCH)")
    return path


def benchmark_dir(bench: Path) -> Path:
    """The tasks (L1-*/): benchmark/, beside the grader."""
    return bench.parent / "benchmark"


def proof_base_dir(bench: Path) -> Path:
    """gpu_model/ and lib/: proof-base/, beside the grader."""
    return bench.parent / "proof-base"


def load_bench(bench: Path):
    """Import the benchmark's grader modules: (grade, workspace). They import its copied harness as `kbv`."""
    if str(bench) not in sys.path:
        sys.path.insert(0, str(bench))
    from grader import grade as G, workspace as W  # noqa: PLC0415
    return G, W


def tools_dir(bench: Path, explicit: str | None = None) -> Path:
    path = Path(explicit or os.environ.get("KBV_TOOLS") or bench / ".tools").resolve()
    if not path.is_dir():
        raise SystemExit(f"tool directory not found: {path} (pass --tools or set KBV_TOOLS)")
    return path


def task_dir(bench: Path, task: str) -> Path:
    tasks = benchmark_dir(bench)
    found = sorted(tasks.glob(f"L1-{int(task):03d}-*")) if task.isdigit() else [tasks / task]
    if len(found) != 1 or not found[0].is_dir():
        raise SystemExit(f"unknown task: {task}")
    return found[0]


def task_names(bench: Path) -> list[str]:
    return sorted(p.name for p in benchmark_dir(bench).iterdir() if p.is_dir())


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def sha_big(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


_TREES: dict[tuple, str] = {}


def tree_sha(root: Path, parts: tuple[str, ...]) -> str:
    """One hash over the files under `root`/`parts` (paths and contents), so a record can say which
    version of the code and of the benchmark a run was made with. Build output is left out."""
    key = (str(root), parts)
    if key not in _TREES:
        rows = []
        for part in parts:
            top = root / part
            files = [top] if top.is_file() else sorted(p for p in top.rglob("*") if p.is_file()) if top.is_dir() else []
            rows += [(p.relative_to(root).as_posix(), sha_file(p)) for p in files
                     if not {"__pycache__", "target", ".git"} & set(p.relative_to(root).parts)]
        _TREES[key] = sha_bytes(json.dumps(rows).encode())
    return _TREES[key]


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def machine() -> dict:
    """The machine a run is made on. No host name: a record must not say whose machine it was."""
    import platform  # noqa: PLC0415
    cpu = memory = None
    try:
        cpu = next((x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                    if x.startswith("model name")), None)
        memory = next((int(x.split()[1]) * 1024 for x in Path("/proc/meminfo").read_text().splitlines()
                       if x.startswith("MemTotal")), None)
    except OSError:  # not Linux: the fields stay empty
        pass
    return {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
            "cpu": cpu or platform.processor() or None, "cores": os.cpu_count(), "memory_bytes": memory}


def stop_cleanly() -> None:
    """Make a request to stop this process (SIGTERM, SIGHUP) unwind like Ctrl-C does, so the run in
    progress stops its agent and leaves its directory readable as interrupted. Call from the main thread."""
    import signal  # noqa: PLC0415

    def stop(signum, _frame):
        raise SystemExit(f"stopped by signal {signum}")
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)


def load_protocol(path: Path) -> tuple[dict, str]:
    data = path.read_bytes()
    return tomllib.loads(data.decode("utf-8")), sha_bytes(data)


def flat(record: dict) -> dict:
    """A grader record's stage outcomes as one flat map: the four gates beside the other stages."""
    S = record.get("stages", {})
    out = {k: S[k]["outcome"] for k in ("intake", "proof", "build", "ptx", *GPU_STAGES) if k in S}
    out.update({k: v["outcome"] for k, v in S.get("gates", {}).items()})
    return out


def first_cpu_failure(record: dict) -> str | None:
    """The first of stages 1 to 4 that did not pass (gates named one by one); None when all passed."""
    f = flat(record)
    for k in CPU_STAGES:
        if f.get(k) not in PASSING:
            return k
    return None
