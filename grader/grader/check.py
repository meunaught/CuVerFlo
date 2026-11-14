"""CPU-tier checks of the trusted base and the tasks. No GPU is needed.

    bench check [--quick] [--tools DIR]

  1 trusted files    every file TCB.toml lists is present and byte-identical to its recorded hash
                     (the harness's own `kbv tcb-check`)
  2 unit tests       the lint self-tests, the PTX-scan tests and the harness's own tests of its
                     Verus-output parsing, label table and pins (pytest, unedited test files)
  2b PTX cases     the PTX scan rejects .ftz, .approx, div.full, unmodelled FMA, transcendentals, external
                     functions and barrier mismatches, and accepts the modelled operations (grader/ptx_cases.py)
  3 model cases      gpu_model and the 8 libraries verify; every positive model case verifies; every
                     negative case is rejected at its labelled clause: the harness's suite and the cases
                     written for this artifact (grader/model_cases.py)
  3b kfloat axioms   each trusted rounding axiom, as written, is proved at boundary inputs with the axiom
                     not in use; each mutant of the library is rejected and refuted at the inputs named
                     for it (grader/kfloat_cases.py)
  4 task oracles     every task's frozen specification and verified CPU oracle (ref_exec.rs) verify
                     (skipped with --quick)
Exit status 0 only if every step passes.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grader import workspace as W

W.import_harness()
from kbv.config import Config  # noqa: E402
from kbv import entrybuild as EB, model, tcb, verus as V  # noqa: E402
from grader import kfloat_cases, model_cases, ptx_cases  # noqa: E402

PYTESTS = ["tests/lint", "tests/harness/test_eval_ptx.py", "tests/harness/test_harness.py"]


def step(name: str, ok: bool, detail: str, results: list) -> None:
    results.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bench check")
    p.add_argument("--quick", action="store_true", help="skip verifying every task's specification and oracle")
    p.add_argument("--tools")
    a = p.parse_args(argv)
    t0 = time.monotonic()
    scratch = Path(tempfile.mkdtemp(prefix="kbv-check-"))
    results: list[tuple[str, bool]] = []
    try:
        root = scratch / "repo"
        W.build(None, root, W.tools_dir(a.tools), extra=("controls", "tests"))
        tasks = sorted(W.BENCHMARK.glob("L1-*"))
        for t in tasks:  # spec and oracle only; no answer is involved
            dst = root / "entries" / t.name
            for rel in ("spec/spec.rs", "spec/ref_exec.rs"):
                (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(t / rel, dst / rel)
        cfg = Config(root)

        problems = tcb.check(cfg)
        n = len(tcb.load(cfg)["files"])
        step("1 trusted files", not problems, f"{n} files match TCB.toml" if not problems else "; ".join(problems[:10]), results)

        env = dict(os.environ, PYTHONPATH=str(root / "harness"))
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *PYTESTS],
                           cwd=root, env=env, capture_output=True, text=True)
        tail = (r.stdout.strip().splitlines() or ["no output"])[-1]
        step("2 unit tests", r.returncode == 0, tail if r.returncode == 0 else r.stdout[-3000:] + r.stderr[-2000:], results)

        good, n = ptx_cases.run()
        step("2b PTX cases", good == n, f"{good} of {n} behave as written", results)

        base = V.build_base(cfg, log=lambda m: print(m, flush=True))
        table = model.labels(cfg)
        cases = []
        for rel in model_cases.DEFAULT:
            print(rel, flush=True)
            cases += model_cases.run_file(cfg, rel, base, table, print)
        bad = [c for c in cases if not c[1]]
        step("3 model cases", not bad, f"{len(cases) - len(bad)} of {len(cases)} behave as labelled", results)

        checks = kfloat_cases.run(cfg, log=lambda m: print(m, flush=True), model_built=True)
        bad = [c for c in checks if not c[1]]
        step("3b kfloat axioms", not bad, f"{len(checks) - len(bad)} of {len(checks)} behave as written", results)

        if a.quick:
            print("[SKIP] 4 task oracles: --quick", flush=True)
        else:
            failed = []
            for t in tasks:
                e = EB.Entry(root / "entries" / t.name)
                rs = V.run(cfg, e.spec, base)
                rr = V.run(cfg, e.ref, base + [e.spec]) if rs.ok else None
                ok = rs.ok and rr is not None and rr.ok
                print(f"  {'PASS' if ok else 'FAIL'}  {t.name}: spec {rs.verified}/{rs.errors} errors"
                      + (f", oracle {rr.verified}/{rr.errors} errors" if rr else ""), flush=True)
                if not ok:
                    failed.append(t.name)
            step("4 task oracles", not failed, f"{len(tasks) - len(failed)} of {len(tasks)} specifications and oracles verify", results)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    passed = all(ok for _, ok in results)
    print(f"\ncheck {'PASSED' if passed else 'FAILED'} in {time.monotonic() - t0:.0f} s")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
