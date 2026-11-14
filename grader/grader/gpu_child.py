"""Stage 5 child process: run one PTX module on every case of the task's suites, and save the outputs.

It loads the task's frozen adapter (the same launcher the harness uses for its own GPU tests) and the
PTX built from the answer. It computes no expected values and compares nothing: the parent process
does that against the verified CPU oracle. Running here keeps a crashing or hanging kernel away
from the grader.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--entry", type=Path, required=True)
    p.add_argument("--ptx", type=Path, required=True)
    p.add_argument("--suites", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    from kbv import adapters as A, cuda
    ad = A.load_adapter(a.entry)
    digest = hashlib.sha256(a.ptx.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    arrays, cases = {}, []
    with cuda.Gpu() as g:
        info = g.info()
        fn = g.function(g.load_ptx(a.ptx), ad.KERNEL)
        if list(g.loaded_ptx) != [digest]:
            raise SystemExit("loaded PTX differs from the built PTX")
        for suite in a.suites.split(","):
            for i, c in enumerate(ad.cases(suite)):
                before = g.launches
                try:
                    out = ad.run_gpu(g, fn, c)
                    err = None
                except Exception as exc:  # noqa: BLE001 -- a failed launch is a result, recorded per case
                    out, err = [], f"{type(exc).__name__}: {exc}"
                launched = g.launches > before
                for j, o in enumerate(out):
                    # asarray keeps the shape; ascontiguousarray would make a scalar (0-d) output 1-d, and the
                    # parent compares shapes with the oracle's
                    arrays[f"{suite}/{i}/{j}"] = np.asarray(o)
                cases.append({"suite": suite, "index": i, "name": c.name, "outputs": len(out),
                              "launched": launched, "error": err})
    np.savez(a.out, **arrays)
    summary = {"gpu": info.name, "sm": info.sm, "driver": info.driver_version, "ptx_sha256": digest, "cases": cases}
    a.out.with_suffix(".json").write_text(json.dumps(summary))
    print("GPU-CHILD-COMPLETE", len(cases))
    return 0


if __name__ == "__main__":
    sys.exit(main())
