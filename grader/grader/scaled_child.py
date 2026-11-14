"""Stage 8 child process: the four hidden input distributions of KernelBench-Verified.

KernelBench-Verified (github.com/facebookresearch/kernel_bench_verified, commit 3fdf6fe, MIT) accepts
a kernel only if it matches the PyTorch program on four inputs per problem: the inputs of the
problem's own `get_inputs()` as they are, and the same call scaled by 3, by 0.01 and by -1. Only
floating-point tensors are scaled; shapes, integer tensors and scalars are left alone. Outputs are
compared with `torch.allclose` at atol = rtol = 1e-3 (their fp32 tolerance; KernelBench's is 1e-4).
A kernel passes only if all four inputs pass. This is their `hidden_tests/level1/<n>_hidden.py`
(`get_hidden_inputs`) and `src/eval.py` (`run_hidden_correctness_check`,
`run_correctness_on_fixed_inputs`), written out here because their files load each problem by a path
into their own tree. The problem is the task's `provenance/reference.py`.

The models are built as stage 7 builds them, with the pinned KernelBench evaluator's own functions
(`set_seed`, `load_original_model_and_inputs`, `load_custom_model`, `_process_input_tensor`) and the
same `ModelNew` wrapper (kbv.stages.model_new_source), under the same managed-memory allocation scope.
The seed is set once before the four `get_inputs()` calls, so the four inputs are four draws, as in
their file, and the same four on every run. Integer inputs keep their type, as in stage 7 (the one-line
correction in toolchain/patches/); their evaluator casts them to fp32, as unpatched KernelBench does.

Their test leaves out an input on which the PyTorch program gives nothing to compare with. Their
generator (`scripts/generate_hidden_inputs.py`, `check_config`) runs the PyTorch program on each of the
four inputs and drops the input from a problem's hidden file if the program raises or if a floating-point
output contains NaN or infinity; at level 1 it dropped the input scaled by 3 of problem 90 and the input
scaled by -1 of problem 98. The same rule is applied here, on the output computed in this run: such an
input is recorded as REFERENCE_FAILED or REFERENCE_NOT_FINITE, the kernel is not run on it, and it does
not fail the stage. Without the rule no kernel could pass such an input: `torch.allclose` never holds
between NaN and NaN. The record is informational: it is not part of credit.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

FACTORS = (("D1", "as generated", 1.0), ("D2", "scaled by 3", 3.0),
           ("D3", "scaled by 0.01", 0.01), ("D4", "scaled by -1", -1.0))
TOLERANCE = 1e-3
SEED = 42
SOURCE = {"repo": "https://github.com/facebookresearch/kernel_bench_verified", "commit": "3fdf6fe"}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--entry", type=Path, required=True)
    p.add_argument("--ptx", type=Path, required=True)
    a = p.parse_args()
    from kbv.config import Config
    from kbv import adapters as A, entrybuild as EB, stages
    from kbv.framework_memory import allocation_scope, settings
    from kbv.kernelbench_runtime import evaluator
    import torch
    cfg, e = Config(a.root), EB.Entry(a.entry)
    ad = A.load_adapter(e.dir)
    _, protocol = evaluator(cfg)
    KB = sys.modules["kernelbench.eval"]  # the pinned, patched evaluator that stage 7 runs
    original = (e.dir / "provenance" / "reference.py").read_text(encoding="utf-8")
    custom = stages.model_new_source(e, a.ptx, ad)
    precision = torch.float32

    def scale(inputs, factor):
        return [t * factor if isinstance(t, torch.Tensor) and t.is_floating_point() else t for t in inputs]

    def one(model, model_new, raw, device) -> dict:
        inputs = [KB._process_input_tensor(x, device, "cuda", precision) for x in raw]
        try:
            expected = model(*inputs)
            torch.cuda.synchronize(device=device)
        except Exception as err:  # noqa: BLE001 -- their rule: not the kernel's failure
            return {"outcome": "REFERENCE_FAILED", "detail": f"{type(err).__name__}: {str(err)[:300]}"}
        outputs = [expected] if torch.is_tensor(expected) else list(expected) if isinstance(expected, (tuple, list)) else []
        if any(torch.is_tensor(o) and o.is_floating_point() and not bool(torch.isfinite(o).all().item()) for o in outputs):
            # their rule (check_config): an input whose reference output is not finite is not in the test
            return {"outcome": "REFERENCE_NOT_FINITE",
                    "detail": "the PyTorch program's output contains NaN or infinity; the kernel was not run"}
        try:
            got = model_new(*inputs)
            torch.cuda.synchronize(device=device)
        except Exception as err:  # noqa: BLE001
            return {"outcome": "FAIL", "detail": f"the kernel raised {type(err).__name__}: {str(err)[:300]}"}
        if expected.shape != got.shape:
            return {"outcome": "FAIL", "detail": f"shape {tuple(got.shape)}, expected {tuple(expected.shape)}"}
        close = bool(torch.allclose(expected, got, atol=TOLERANCE, rtol=TOLERANCE))
        row = {"outcome": "PASS" if close else "FAIL", "shape": list(expected.shape)}
        if expected.numel():
            # Kept small: the original workloads are large, and each temporary is another copy of the output
            # (a count would sum a boolean tensor, which PyTorch widens to 64-bit integers).
            row["reference_all_finite"] = bool(torch.isfinite(expected).all().item())
            row["kernel_all_finite"] = bool(torch.isfinite(got).all().item())
            diff = torch.sub(expected, got).abs_()
            row["max_abs_difference"] = float(torch.nan_to_num_(diff, nan=0.0, posinf=float("inf")).max().item())
        return row

    def evaluate() -> list[dict]:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        context = {}
        Model, get_init_inputs, get_inputs = KB.load_original_model_and_inputs(original, context)
        KB.set_seed(SEED)
        init = [KB._process_input_tensor(x, device, "cuda", precision) for x in get_init_inputs()]
        with torch.no_grad():
            KB.set_seed(SEED)
            model = Model(*init)
            ModelNew = KB.load_custom_model(custom, context, None)
            if ModelNew is None:
                raise RuntimeError("the ModelNew wrapper did not load")
            KB.set_seed(SEED)
            model_new = ModelNew(*init)
            model = model.to(device=device, dtype=precision)
            model_new = model_new.to(device=device, dtype=precision)
            torch.cuda.synchronize(device=device)
            KB.set_seed(SEED)
            rows = []
            for name, what, factor in FACTORS:
                if rows and rows[-1].get("detail", "").startswith("the kernel raised"):
                    # A kernel that faults leaves a sticky CUDA error; what runs after it says nothing.
                    rows.append({"input": name, "what": what, "factor": factor, "outcome": "NOT_RUN",
                                 "detail": "the kernel raised on an earlier input"})
                    continue
                raw = scale(get_inputs(), factor)
                rows.append({"input": name, "what": what, "factor": factor, **one(model, model_new, raw, device)})
                del raw
                gc.collect()
                torch.cuda.empty_cache()  # one input's tensors are released before the next is made
            return rows

    def guarded():
        try:
            return evaluate()
        except Exception as err:  # noqa: BLE001 -- as stage 7: any failure of the run is a failed run
            return err

    mode, _, _ = settings(cfg)
    memory, cleanup = {"mode": mode}, None
    if mode == "managed":
        # As stage 7: once the scope is entered, an exception on leaving it is a FAIL, not infrastructure.
        entered, result = False, None
        try:
            with allocation_scope(cfg, torch) as memory:
                entered = True
                result = guarded()
        except Exception as err:  # noqa: BLE001
            if not entered:
                raise
            cleanup = f"CUDA allocation scope {type(err).__name__}: {str(err)[:1000]}"
    else:
        result = guarded()
    try:
        gpu = torch.cuda.get_device_name(0)
    except Exception as err:  # noqa: BLE001 -- after a sticky error
        gpu = f"unavailable ({type(err).__name__})"
    if isinstance(result, BaseException):
        rows, failed = [], ["run"]
        verdict = f"the run raised {type(result).__name__}: {str(result)[:1000]}"
    else:
        rows = result
        failed = [r["input"] for r in rows if r["outcome"] == "FAIL"]
        dropped = [r["input"] for r in rows if r["outcome"] in ("REFERENCE_FAILED", "REFERENCE_NOT_FINITE")]
        if failed:
            verdict = "differs on " + ", ".join(failed)
        elif not dropped:
            verdict = "all four inputs match"
        else:
            verdict = (f"all {len(rows) - len(dropped)} inputs with a reference output match; "
                       f"dropped, as their test drops them: {', '.join(dropped)}")
    if cleanup:
        failed, verdict = failed or ["cleanup"], f"{cleanup} (before cleanup: {verdict})"
    record = {"outcome": "FAIL" if failed else "PASS", "verdict": verdict, "failed": failed, "rows": rows,
              "tolerance": {"atol": TOLERANCE, "rtol": TOLERANCE}, "seed": SEED, "source": SOURCE,
              "gpu": gpu, "pytorch": torch.__version__, "kernelbench_protocol": protocol,
              "tf32": {"cuda.matmul.allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                       "cudnn.allow_tf32": bool(torch.backends.cudnn.allow_tf32)},
              "cuda_memory": {k: v for k, v in dict(memory).items() if isinstance(v, (int, float, str, bool))}}
    print("SCALED-RECORD:" + json.dumps(record), flush=True)
    if cleanup:
        os._exit(0)  # as stage 7: the CUDA context is poisoned; skip interpreter-shutdown destructors
    return 0


if __name__ == "__main__":
    sys.exit(main())
