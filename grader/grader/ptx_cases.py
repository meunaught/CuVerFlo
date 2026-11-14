"""Run the PTX-scan controls in controls/ptx/cases.toml through the copied scanner (kbv.device.scan_ptx).

    bench ptx-cases

Exit status 0 only if every case behaves as written.
"""
from __future__ import annotations

import sys
import tomllib
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grader import workspace as W

W.import_harness()
from kbv.device import scan_ptx  # noqa: E402

CASES = W.ARTIFACT / "controls" / "ptx" / "cases.toml"


def run(log=print) -> tuple[int, int]:
    cases = tomllib.loads(CASES.read_text())["case"]
    good = 0
    for c in cases:
        viol, _ = scan_ptx(c["ptx"], c.get("barriers", False))
        if c["expect"] == "accept":
            ok = not viol
        else:
            ok = any(c["reason"] in v for v in viol)
        good += ok
        log(f"  {'PASS' if ok else 'FAIL'}  {c['id']} {c['expect']}: {'; '.join(viol) if viol else 'no violation'}")
    return good, len(cases)


def main() -> int:
    good, n = run()
    print(f"\n{good} of {n} PTX cases behave as written")
    return 0 if good == n else 1


if __name__ == "__main__":
    sys.exit(main())
