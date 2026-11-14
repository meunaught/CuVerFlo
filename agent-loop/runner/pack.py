"""Write the task pack: everything an agent is given for one task, and nothing else.

    kernel.rs                 the file the agent edits; starts as the task's scaffold
    INSTRUCTIONS.md           the assignment (pack/INSTRUCTIONS.md of this artifact)
    verify                    the verifier client: sends kernel.rs, prints the feedback
    task/spec.rs              the frozen specification
    task/kernel.scaffold.rs   the scaffold again, to compare against
    task/interface.json       the harness's public task metadata (ABI, state, allowed orders)
    task/smoke.json           the public smoke cases
    api/gpu_model/*.rs        the GPU model's sources
    api/<library>/lib.rs      the proof libraries' sources
    api/vstd/                 the sources of Verus's standard library, from the pinned Verus release
                              the verifier runs (the study is closed-book: an agent has no web, so
                              the library its proof calls is in the pack)

The task files are the ones the harness exports for its supplied-specification condition, taken from
the benchmark artifact; the standard library comes from the benchmark's pinned tools. Never included: the hidden cases, the CPU oracle, the launch adapter, the evidence, the
semantics notes, any reference kernel. `write` refuses to produce a pack that holds one of them.
"""
from __future__ import annotations

import json
import shutil
import tomllib
from pathlib import Path

from .common import A4, proof_base_dir, sha_bytes, sha_file

HIDDEN = ("eval-hidden.json", "spec/ref_exec.rs", "adapter.py", "semantics.md")


def vstd_dir(tools: Path) -> Path:
    found = sorted(tools.glob("verus-*/verus-*/vstd"))
    if not found or not (found[0] / "vstd.rs").is_file():
        raise RuntimeError(f"Verus's standard library sources not found under {tools} (run the benchmark's `bench setup`)")
    return found[0]


def write(bench: Path, task: Path, dest: Path, tools: Path) -> dict:
    """Create `dest` (must not exist) and return the manifest {relative path: sha256}."""
    dest.mkdir(parents=True)
    (dest / "task").mkdir()
    scaffold = task / "kernel.scaffold.rs"
    shutil.copyfile(scaffold, dest / "kernel.rs")
    shutil.copyfile(scaffold, dest / "task" / "kernel.scaffold.rs")
    shutil.copyfile(task / "spec" / "spec.rs", dest / "task" / "spec.rs")
    doc = tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))
    audit = doc.pop("audit")  # where the hidden cases live: not the agent's business
    (dest / "task" / "interface.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.copyfile(task / audit["smoke"], dest / "task" / "smoke.json")
    for src in sorted((proof_base_dir(bench) / "gpu_model" / "src").glob("*.rs")):
        (dest / "api" / "gpu_model").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest / "api" / "gpu_model" / src.name)
    for lib in sorted(p for p in (proof_base_dir(bench) / "lib").iterdir() if (p / "src" / "lib.rs").is_file()):
        (dest / "api" / lib.name).mkdir(parents=True)
        shutil.copyfile(lib / "src" / "lib.rs", dest / "api" / lib.name / "lib.rs")
    shutil.copytree(vstd_dir(tools), dest / "api" / "vstd")
    shutil.copyfile(A4 / "pack" / "INSTRUCTIONS.md", dest / "INSTRUCTIONS.md")
    shutil.copyfile(A4 / "pack" / "verify", dest / "verify")
    (dest / "verify").chmod(0o755)
    found = manifest(dest)
    leaked = hidden_in(bench, task, found)
    if leaked:
        raise RuntimeError(f"task pack would contain hidden material: {leaked}")
    return found


def main(argv=None) -> int:
    import argparse  # noqa: PLC0415
    from .common import bench_dir, task_dir, tools_dir  # noqa: PLC0415
    p = argparse.ArgumentParser(prog="study pack", description="Write one task pack.")
    p.add_argument("task")
    p.add_argument("dest", type=Path)
    p.add_argument("--bench")
    p.add_argument("--tools")
    a = p.parse_args(argv)
    bench = bench_dir(a.bench)
    found = write(bench, task_dir(bench, a.task), a.dest, tools_dir(bench, a.tools))
    print(f"{len(found)} files, pack sha256 {manifest_sha(found)}")
    return 0


def manifest(dest: Path) -> dict:
    return {p.relative_to(dest).as_posix(): _sha(p) for p in sorted(dest.rglob("*"))
            if p.is_file() and not p.is_symlink() and p.name != ".verify-url"}


def _sha(p: Path) -> str:
    try:
        return sha_file(p)
    except OSError:  # an agent may leave a file nobody can read: that is recorded, and stops nothing
        return "unreadable"


def manifest_sha(found: dict) -> str:
    return sha_bytes(json.dumps(found, sort_keys=True).encode())


def hidden_in(bench: Path, task: Path, found: dict) -> list[str]:
    """Pack files whose content equals a file the agent must not see (by hash, so a rename does not hide it)."""
    secret = {}
    for rel in HIDDEN:
        if (task / rel).is_file():
            secret[sha_file(task / rel)] = rel
    for sub in ("evidence", "provenance"):
        for p in (task / sub).rglob("*") if (task / sub).is_dir() else ():
            if p.is_file():
                secret[sha_file(p)] = p.relative_to(task).as_posix()
    for p in (bench / "controls").rglob("kernel.rs"):
        secret[sha_file(p)] = p.relative_to(bench).as_posix()
    return sorted(f"{rel} == {secret[h]}" for rel, h in found.items() if h in secret)

if __name__ == "__main__":
    import sys
    sys.exit(main())
