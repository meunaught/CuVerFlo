"""Set a recorded run aside, so that it is no longer one of the study's runs and can be made again.

    study set-aside <agent> <task> --reason TEXT [--round N] [--as pilot] [--out DIR]

The run's directory r<round> is renamed r<round>.<kind><n>. Nothing in it is changed or deleted, and
the run made in its place names it under earlier_attempts. The reason is written, with the time, to
<out>/set-aside.jsonl. A run is set aside because the conditions it was made under are not the
study's, never because of how it came out: the reason must say which condition.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .common import A4, bench_dir, now, task_dir
from .run import run_dir


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="study set-aside", description=__doc__.split("\n\n")[0])
    p.add_argument("agent")
    p.add_argument("task")
    p.add_argument("--reason", required=True)
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--as", dest="kind", default="pilot", choices=["pilot", "setaside"])
    p.add_argument("--out", type=Path, default=A4 / "runs")
    p.add_argument("--bench")
    a = p.parse_args(argv)
    out = a.out.resolve()
    d = run_dir(out, a.agent, task_dir(bench_dir(a.bench), a.task).name, a.round)
    if not (d / "run.json").exists():
        raise SystemExit(f"no recorded run at {d}")
    n = 1
    while d.with_name(f"{d.name}.{a.kind}{n}").exists():
        n += 1
    dest = d.with_name(f"{d.name}.{a.kind}{n}")
    d.rename(dest)
    with (out / "set-aside.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"at": now(), "run": d.relative_to(out).as_posix(), "now": dest.relative_to(out).as_posix(),
                            "reason": a.reason}, sort_keys=True) + "\n")
    print(f"set aside: {dest.relative_to(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
