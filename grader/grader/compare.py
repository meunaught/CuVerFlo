"""Compare your grading or validation records with the recorded ones in expected/.

    bench compare <your-dir> [--expected expected/controls]

For every <id>.json in both directories it compares outcomes only, not times, logs or byte-level output:
for a grading record, every stage's outcome, credit and quarantine; for a validation record, the
spec_check result and each allowed order's result. When either
record is from the CPU tier, only the CPU stages (intake to PTX scan) are compared. Records that exist on only one side are listed.
Recorded outputs were made on one GPU and one driver (named in each record); a GPU stage that differs
on other hardware is reported as a difference, never hidden.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ARTIFACT = Path(__file__).resolve().parents[1]
GATES = ("lint", "contract", "reconstruction", "order")
CPU = {"intake", *GATES, "proof", "build", "ptx"}


def outcomes(r: dict) -> dict:
    if "stages" in r:
        S = r["stages"]
        out = {k: v.get("outcome", "-") for k, v in S.items() if isinstance(v, dict) and k != "gates"}
        out.update({g: S.get("gates", {}).get(g, {}).get("outcome", "-") for g in GATES})
        out.update(credit=r.get("credit"), quarantine=r.get("quarantine"))
        return out
    out = {"spec_check": r.get("spec_check", {}).get("result"), "all_orders": r.get("all_orders", {}).get("result")}
    out.update({f"order {k}": v.get("result") for k, v in r.get("all_orders", {}).get("orders", {}).items()})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bench compare")
    p.add_argument("mine", type=Path)
    p.add_argument("--expected", type=Path, default=ARTIFACT / "expected" / "controls")
    a = p.parse_args(argv)
    mine = {f.stem: f for f in a.mine.glob("*.json")}
    want = {f.stem: f for f in a.expected.glob("*.json")}
    diffs = 0
    for k in sorted(mine.keys() & want.keys()):
        mr, wr = json.loads(mine[k].read_text()), json.loads(want[k].read_text())
        m, w = outcomes(mr), outcomes(wr)
        keys = set(m) | set(w)
        if "cpu" in (mr.get("tiers"), wr.get("tiers")):  # a CPU-tier record has no GPU stages and no credit
            keys &= CPU
        d = [f"{s}: recorded {w.get(s)}, yours {m.get(s)}" for s in sorted(keys) if m.get(s) != w.get(s)]
        diffs += bool(d)
        print(f"{k:<28} {'same' if not d else 'DIFFERENT'}")
        for line in d:
            print(f"    {line}")
    for k in sorted(want.keys() - mine.keys()):
        print(f"{k:<28} not in {a.mine}")
    for k in sorted(mine.keys() - want.keys()):
        print(f"{k:<28} no recorded output")
    n = len(mine.keys() & want.keys())
    print(f"\n{n - diffs} of {n} records have the same outcomes as recorded")
    if n == 0:
        print("nothing compared: no record names match")
    return 1 if diffs or n == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
