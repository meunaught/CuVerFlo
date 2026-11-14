"""Validate one task's specification against PyTorch on the GPU. No answer is involved.

    bench validate <task> [--tools DIR] [--out record.json]

Two parts:
  1 spec_check   the harness's own stage, unedited: the verified CPU oracle against PyTorch CUDA on the
                 task's V2a (exact), V2c (rule confirmation) and V2b (tolerance) cases, the float64 twin
                 (V2b-f64), output mutants against the executable postcondition (V3), and the SPECDIFF
                 self-check. It checks the oracle in ONE order: the reference kernel's.
  2 all orders   new in this artifact: the same V2a/V2c/V2b comparison for EVERY order the task allows an
                 answer to declare. The harness checks only the reference's order, so an answer that
                 declares another allowed order would otherwise be graded against an oracle that was never
                 compared with PyTorch. An order that fails here is reported, and results for answers that
                 declare it are reported separately.
The record also says whether part 1 agrees with the spec_check evidence shipped in tasks/<task>/evidence/.
"""
from __future__ import annotations

import argparse
import ctypes
import inspect
import json
import shutil
import sys
import tempfile
import time
import tomllib
from dataclasses import replace
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grader import declared as declared_order, workspace as W

W.import_harness()
from kbv.config import Config, ConfigError  # noqa: E402
from kbv import adapters as A, entrybuild as EB, stages  # noqa: E402


def all_orders(cfg: Config, e: EB.Entry, log) -> dict:
    allowed = tomllib.loads((e.dir / "task.toml").read_text()).get("orders", {}).get("allowed", [])
    ad = A.load_adapter(e.dir)
    if not hasattr(ad, "ORDER"):
        return {"result": "NOT_APPLICABLE", "reason": "the task has a fixed arithmetic graph (no declared order)"}
    import torch
    from kbv.framework_memory import allocation_scope, full_precision_semantics, settings
    from kbv.toolchain import build_hostlibs
    build_hostlibs(cfg, log=lambda *_: None)
    lib = ctypes.CDLL(str(EB.build_host_ref(cfg, e)))
    tol = getattr(ad, "V2B_TOL", None)
    suites = ("v2a", "v2c", "v2b") if tol is not None else ("v2a", "v2c")
    takes_order = "order" in inspect.signature(ad.run_ref).parameters
    out = {"reference_order": ad.ORDER, "allowed": allowed, "orders": {}}
    mode, _, _ = settings(cfg)

    def run():
        with full_precision_semantics(torch):
            cases = [(s, c, A.run_torch(e.dir, c)) for s in suites for c in ad.cases(s)]
            for order in allowed:
                declared_order.apply(ad, order)  # grader/declared.py: the outer order only
                ref = (lambda c: ad.run_ref(lib, c, order=order)) if takes_order else (lambda c: ad.run_ref(lib, c))
                failed, rows = [], []
                for suite, c, want in cases:
                    kind = "tol" if suite == "v2b" else "bits" if ad.CLAIM == "G2E" or suite == "v2a" else "feq"
                    ok, msg = A.compare(kind, ref(c), want, tol)
                    if not ok and c.cudnn_tf32:  # the same TF32 permission spec_check applies
                        ok, msg2 = A.compare(kind, ref(replace(c, cudnn_tf32=False)), want, tol)
                        msg += f"; ieee: {msg2}"
                    if not ok and callable(getattr(ad, "run_task_variants", None)):
                        for name, outputs in ad.run_task_variants(lib, c):
                            if A.compare(kind, outputs, want, tol)[0]:
                                ok, msg = True, f"matches task graph {name}"
                                break
                    rows.append({"suite": suite, "case": c.name, "result": "PASS" if ok else "FAIL", "detail": msg})
                    if not ok:
                        failed.append(f"{suite}/{c.name}")
                out["orders"][order] = {"result": "FAIL" if failed else "PASS", "failed": failed, "rows": rows}
                log(f"  order {order}: {'FAIL ' + str(failed) if failed else 'PASS'} ({len(rows)} cases)")

    if mode == "managed":
        with allocation_scope(cfg, torch) as memory:
            run()
        out["cuda_memory"] = {k: v for k, v in dict(memory).items() if isinstance(v, (int, float, str, bool))}
    else:
        run()
    out["result"] = "PASS" if all(o["result"] == "PASS" for o in out["orders"].values()) else "FAIL"
    return out


def validate(task: Path, tools: Path, log=print) -> dict:
    t0 = time.monotonic()
    scratch = Path(tempfile.mkdtemp(prefix="kbv-validate-"))
    record = {"schema": 1, "task": task.name}
    try:
        entry = W.build(task, scratch / "repo", tools)
        cfg, e = Config(scratch / "repo"), EB.Entry(entry)
        from kbv.toolchain import build_hostlibs
        build_hostlibs(cfg, log=lambda *_: None)  # spec_check needs them built, as `kbv toolchain hostlibs` does
        shipped = json.loads((task / "evidence/spec_check.json").read_text())
        (entry / "evidence/spec_check.json").unlink()
        log("spec_check (harness stage):")
        result = stages.spec_check(cfg, e, log=lambda m: log(m))
        fresh = json.loads((entry / "evidence/spec_check.json").read_text())
        record["spec_check"] = {"result": result, "details": fresh.get("details"),
                                "shipped_result": shipped.get("result"),
                                "agrees_with_shipped": result == shipped.get("result")}
        log("all allowed orders (artifact check):")
        try:
            record["all_orders"] = all_orders(cfg, e, log)
        except ConfigError as err:
            record["all_orders"] = {"result": "INFRA_BLOCKED", "reason": str(err)}
    except (ConfigError, RuntimeError, OSError) as err:
        record["infra_error"] = f"{type(err).__name__}: {err}"[-6000:]
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    record["seconds"] = round(time.monotonic() - t0, 1)
    return record


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bench validate", description=__doc__.split("\n\n")[0])
    p.add_argument("task")
    p.add_argument("--tools")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    r = validate(W.task_dir(a.task), W.tools_dir(a.tools))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(r, indent=2, sort_keys=True) + "\n")
    sc, ao = r.get("spec_check", {}), r.get("all_orders", {})
    print(f"{r['task']}: spec_check={sc.get('result', '-')} (shipped {sc.get('shipped_result', '-')}) "
          f"all_orders={ao.get('result', '-')}" + (f" infra: {r['infra_error'][:200]}" if r.get("infra_error") else ""))
    for order, o in ao.get("orders", {}).items():
        print(f"  {order}: {o['result']}" + (f" failed {o['failed']}" if o["failed"] else ""))
    ok = sc.get("result") == "PASS" and ao.get("result") in ("PASS", "NOT_APPLICABLE")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
