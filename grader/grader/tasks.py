"""List the tasks, read from their own files (task.toml, adapter.py, the shipped spec_check evidence).

    bench tasks [--markdown]

Columns: task, numeric claim (G2E bit-exact, G2 exact up to the declared order), the orders an answer may
declare, the reference kernel's order, the V2b tolerance (rtol, atol) where one applies, the shipped
spec_check result, and the number of cases in each suite the grader's GPU stage runs (stress/v2a/v2c/v2b;
v2b only where a tolerance applies). Some adapters build their cases with PyTorch; without it their counts
show as "needs PyTorch". Nothing is written.
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grader import workspace as W

W.import_harness()
from kbv import adapters as A  # noqa: E402


def rows() -> list[dict]:
    out = []
    for t in sorted(W.BENCHMARK.glob("L1-*")):
        toml = tomllib.loads((t / "task.toml").read_text())
        ad = A.load_adapter(t)
        orders = toml.get("orders", {})
        tol = getattr(ad, "V2B_TOL", None)
        try:
            counts = "/".join(str(len(ad.cases(s))) if (s != "v2b" or tol) else "-" for s in ("stress", "v2a", "v2c", "v2b"))
        except ImportError:
            counts = "needs PyTorch"
        out.append({
            "task": t.name,
            "claim": toml.get("interface", {}).get("numeric_claim", "-"),
            "allowed": ", ".join(orders.get("allowed", [])) or "fixed graph",
            "reference": orders.get("reference", "-"),
            "tolerance": f"{tol[0]:g}, {tol[1]:g}" if tol else "-",
            "spec_check": json.loads((t / "evidence/spec_check.json").read_text()).get("result", "-"),
            "cases": counts,
        })
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bench tasks")
    p.add_argument("--markdown", action="store_true")
    a = p.parse_args(argv)
    r = rows()
    cols = ["task", "claim", "allowed", "reference", "tolerance", "spec_check", "cases"]
    if a.markdown:
        print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
        for x in r:
            print("| " + " | ".join(str(x[c]) for c in cols) + " |")
    else:
        for x in r:
            print("  ".join(f"{str(x[c]):<{w}}" for c, w in zip(cols, (44, 4, 60, 30, 12, 6, 14))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
