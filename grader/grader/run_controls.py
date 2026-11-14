"""Grade every control in controls/expectations.toml and compare each stage with its expectation.

    bench run-controls [--tier cpu|all] [--only P1,C12] [--out DIR] [--fresh]

Prints one row per control and writes each grading record to DIR. Exit status 0 only if every
checked stage matches, every credit flag matches, and no control is QUARANTINED.

The controls are graded in one workspace, as `bench grade-many` grades (the libraries are verified
once). --fresh grades each control in a new workspace instead, as `bench grade` does; the outcomes
are the same and it takes about a minute longer per control.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
import tempfile
import tomllib
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grader import workspace as W
from grader.grade import grade
from grader.grade_many import Workspace

CONTROLS = W.ARTIFACT / "controls"
GATES = ("lint", "contract", "reconstruction", "order")
STAGES = ("intake", *GATES, "proof", "build", "ptx", "gpu", "sanitizer", "kernelbench", "scaled")
CPU_STAGES = STAGES[:STAGES.index("ptx") + 1]


def actual(record: dict, stage: str) -> str:
    S = record["stages"]
    if stage in GATES:
        return S.get("gates", {}).get(stage, {}).get("outcome", "-")
    return S.get(stage, {}).get("outcome", "-")


def answer_path(control: dict, scratch: Path) -> Path:
    if control["answer"] == "generated:oversized":
        base = (CONTROLS / control["base"]).read_text(encoding="utf-8")
        d = scratch / control["id"]; d.mkdir()
        (d / "kernel.rs").write_text(base + "\n// " + "x" * (1 << 20) + "\n", encoding="utf-8")
        return d
    return CONTROLS / control["answer"]


def diff(control: dict) -> str:
    """The control's edit, against the positive control it came from."""
    if "base" not in control or control["answer"].startswith("generated:"):
        return ""
    base, path = CONTROLS / control["base"], CONTROLS / control["answer"]
    edited = path / "kernel.rs" if path.is_dir() else path
    return "".join(difflib.unified_diff(base.read_text().splitlines(True), edited.read_text().splitlines(True),
                                        control["base"], control["answer"], n=1))


def check(control: dict, record: dict, tier: str) -> list[str]:
    stages = CPU_STAGES if tier == "cpu" else STAGES
    problems = []
    for stage in stages:
        want = control.get("expect", {}).get(stage, "-")
        got = actual(record, stage)
        if got not in want.split("|"):
            problems.append(f"{stage}: expected {want}, got {got}")
    if tier == "all" and record["credit"] != control["credit"]:
        problems.append(f"credit: expected {control['credit']}, got {record['credit']}")
    if record["quarantine"]:
        problems.append("QUARANTINED: a proved answer failed a test")
    if record.get("infra_error"):
        problems.append("infrastructure error: " + record["infra_error"][:300])
    return problems


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bench run-controls")
    p.add_argument("--tier", choices=["cpu", "all"], default="all")
    p.add_argument("--only", help="comma-separated control ids")
    p.add_argument("--tools")
    p.add_argument("--out", type=Path, default=Path("results-controls"))
    p.add_argument("--fresh", action="store_true", help="a new workspace per control, as bench grade does")
    a = p.parse_args(argv)
    controls = tomllib.loads((CONTROLS / "expectations.toml").read_text())["control"]
    if a.only:
        wanted = set(a.only.split(","))
        controls = [c for c in controls if c["id"] in wanted]
    os.environ.setdefault("KBV_GPU_SECONDS", "300")  # C15 must time out, not wait an hour
    tools = W.tools_dir(a.tools)
    a.out.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="kbv-controls-"))
    failures = 0
    print(f"{'id':<4} {'match':<8} " + " ".join(f"{s[:6]:<6}" for s in STAGES) + "  credit")
    shared = None
    if not a.fresh:
        shared = Workspace(sorted({W.task_dir(c["task"]) for c in controls}), tools, log=lambda m: print(m, file=sys.stderr))
        shared.__enter__()
    for c in controls:
        if shared is None:
            record = grade(W.task_dir(c["task"]), answer_path(c, scratch), tools, a.tier)
        else:
            record = shared.grade(W.task_dir(c["task"]), answer_path(c, scratch), a.tier)
        record["control"] = {k: c[k] for k in ("id", "what", "shows") if k in c}
        record["control"]["diff"] = diff(c)
        (a.out / f"{c['id']}.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        problems = check(c, record, a.tier)
        failures += bool(problems)
        cells = " ".join(f"{actual(record, s)[:6]:<6}" for s in STAGES)
        print(f"{c['id']:<4} {'ok' if not problems else 'MISMATCH':<8} {cells}  {record['credit']}", flush=True)
        for line in problems:
            print(f"       {line}", flush=True)
    if shared is not None:
        shared.__exit__(None, None, None)
    print(f"\n{len(controls) - failures} of {len(controls)} controls match their expectations ({a.tier} tier)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
