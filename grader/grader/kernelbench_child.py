"""Stage 7 child process: KernelBench's own evaluator on the original workload.

Uses the harness's V1 pieces unedited: the pinned, patched KernelBench evaluator
(kbv.kernelbench_runtime), the ModelNew wrapper that launches the PTX through the task's adapter
(kbv.stages.model_new_source), the verdict rule (kbv.stages.v1_verdict), and the managed-memory
allocation scope from kbv.toml [validation]. The record is informational: it is not part of credit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--entry", type=Path, required=True)
    p.add_argument("--ptx", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=5)
    a = p.parse_args()
    from kbv.config import Config
    from kbv import adapters as A, entrybuild as EB, stages
    from kbv.framework_memory import allocation_scope, settings
    from kbv.kernelbench_runtime import evaluator
    import torch
    cfg, e = Config(a.root), EB.Entry(a.entry)
    ad = A.load_adapter(e.dir)
    run, protocol = evaluator(cfg)
    original = (e.dir / "provenance" / "reference.py").read_text(encoding="utf-8")
    custom = stages.model_new_source(e, a.ptx, ad)

    def evaluate():
        try:
            return run(original, custom, seed_num=42, num_correct_trials=a.seeds,
                       measure_performance=False, verbose=False)
        except Exception as err:  # noqa: BLE001 -- the harness's rule: any evaluator failure is a failed run
            return err

    mode, _, _ = settings(cfg)
    memory, cleanup = {"mode": mode}, None
    if mode == "managed":
        # The harness's rule (kbv.stages._framework_stage): once the scope is entered, an exception
        # on leaving it is a FAIL, not infrastructure. A kernel that faults leaves a sticky CUDA
        # error, and the scope's final synchronize raises it.
        entered, result = False, None
        try:
            with allocation_scope(cfg, torch) as memory:
                entered = True
                result = evaluate()
        except Exception as err:  # noqa: BLE001
            if not entered:
                raise
            cleanup = f"CUDA allocation scope {type(err).__name__}: {str(err)[:1000]}"
    else:
        result = evaluate()
    try:
        gpu = torch.cuda.get_device_name(0)
    except Exception as err:  # noqa: BLE001 -- after a sticky error
        gpu = f"unavailable ({type(err).__name__})"
    ok, why = stages.v1_verdict(result)
    if cleanup:
        ok, why = False, f"{cleanup} (KernelBench before cleanup: {why})"
    record = {"outcome": "PASS" if ok else "FAIL", "verdict": why, "seeds": a.seeds, "result": str(result)[:4000],
              "gpu": gpu, "pytorch": torch.__version__, "kernelbench_protocol": protocol,
              "tf32": {"cuda.matmul.allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                       "cudnn.allow_tf32": bool(torch.backends.cudnn.allow_tf32)},
              "cuda_memory": {k: v for k, v in dict(memory).items() if isinstance(v, (int, float, str, bool))}}
    print("KERNELBENCH-RECORD:" + json.dumps(record), flush=True)
    if cleanup:
        # The CUDA context is poisoned and the pool was not destroyed; skip interpreter-shutdown
        # destructors, which could crash after the record is out.
        os._exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
