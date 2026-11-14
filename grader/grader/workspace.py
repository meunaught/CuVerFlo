"""Assemble a fresh harness-layout workspace for one task.

The copied harness modules (harness/kbv/) are unedited, so they expect the harness's own layout:
kbv.toml and AGENTS.md at the root, entries/<entry>/, lib/<name>/src/, gpu_model/src/, lint/, build/
and .tools/. This module copies the artifact's sources into that layout in a new directory, so that
grading never writes into the artifact itself. The task's kernel/kernel.rs in the workspace is the
task's published scaffold (kernel.scaffold.rs), never a reference answer: reconstruction takes the
fixed imports and device glue from it, exactly as the harness takes them from its answer key.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ARTIFACT = Path(__file__).resolve().parents[1]          # grader/
RELEASE = ARTIFACT.parent
BENCHMARK = RELEASE / "benchmark"                       # the tasks, L1-*/
PROOF_BASE = RELEASE / "proof-base"                     # gpu_model/ and lib/
HARNESS = ARTIFACT / "harness"
SHARED = ["kbv.toml", "TCB.toml", "gpu_model", "lib", "lint", "toolchain", "templates", "harness"]
# where each shared part lives in the release; the workspace puts it at the harness's own path
SOURCE = {name: ARTIFACT / name for name in SHARED} | {"gpu_model": PROOF_BASE / "gpu_model",
                                                      "lib": PROOF_BASE / "lib"}
TASK_SKIP = {"kernel.scaffold.rs"}


def import_harness() -> None:
    """Make the copied harness package importable as `kbv` (here and in child processes)."""
    path = str(HARNESS)
    if path not in sys.path:
        sys.path.insert(0, path)
    parts = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if path not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([path, *parts])


def task_dir(task: str) -> Path:
    """`task` is an entry name (L1-019-relu) or a task number (19)."""
    tasks = BENCHMARK
    if task.isdigit():
        found = sorted(tasks.glob(f"L1-{int(task):03d}-*"))
    else:
        found = [tasks / task] if (tasks / task).is_dir() else []
    if len(found) != 1:
        raise SystemExit(f"unknown task: {task} (see benchmark/)")
    return found[0]


def tools_dir(explicit: str | None) -> Path:
    path = Path(explicit or os.environ.get("KBV_TOOLS") or ARTIFACT / ".tools").resolve()
    if not path.is_dir():
        raise SystemExit(f"tool directory not found: {path} (pass --tools or set KBV_TOOLS; see README)")
    return path


def build(task: Path | None, root: Path, tools: Path, extra: tuple[str, ...] = ()) -> Path | None:
    """Create the workspace at `root` (which must not exist) and return its entry directory (None without a
    task). `extra` names further artifact directories to copy at the same relative path (e.g. controls)."""
    root.mkdir(parents=True)
    for name in SHARED:
        src = SOURCE[name]
        if src.is_dir():
            shutil.copytree(src, root / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(src, root / name)
    # The harness locates its root by kbv.toml + AGENTS.md; the contract ships as harness/AGENTS.md.
    shutil.copy2(HARNESS / "AGENTS.md", root / "AGENTS.md")
    for name in extra:
        shutil.copytree(ARTIFACT / name, root / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (root / ".tools").symlink_to(tools, target_is_directory=True)
    return None if task is None else add_task(root, task)


def add_task(root: Path, task: Path) -> Path:
    """Put `task` into the workspace at `root` and return its entry directory. An entry that is already
    there is replaced, so the task's files are again what a new workspace holds (the build stage writes
    the answer over the entry's kernel.rs)."""
    entry = root / "entries" / task.name
    if entry.exists():
        shutil.rmtree(entry)
    for p in task.rglob("*"):
        rel = p.relative_to(task)
        if p.is_file() and rel.as_posix() not in TASK_SKIP and "__pycache__" not in rel.parts:
            (entry / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, entry / rel)
    (entry / "kernel").mkdir(exist_ok=True)
    shutil.copy2(task / "kernel.scaffold.rs", entry / "kernel" / "kernel.rs")
    return entry
