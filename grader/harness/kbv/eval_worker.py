"""Candidate grading using the construction harness. No construction evidence is written."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from .config import Config, ConfigError
from . import contracts, device, entrybuild as EB, eval_audit, eval_source, evaluate, specdiff, verus as V


def verification(result, source):
    return {"outcome": "PROVED" if result.ok and result.verified >= V.min_verified(source) and result.root_sha256 == V._sha(source) else "UNESTABLISHED",
            "verified": result.verified, "errors": result.errors, "returncode": result.returncode, "seconds": result.seconds,
            "source_sha256": result.root_sha256}


def grade(pack, submission, workspace):
    doc = evaluate.read_pack(pack)
    installed = Path(__file__).resolve().parent
    for name, digest in doc["files"].items():
        prefix = "runtime/harness/kbv/"
        if name.startswith(prefix) and name.endswith(".py"):
            module = installed / name[len(prefix):]
            packed = pack / name
            if not module.is_file() or V._sha(module) != V._sha(packed):
                raise ConfigError("grader does not match the packed checker sources")
    eval_source.check_files(submission, doc["condition"])
    shutil.copytree(pack / "runtime", workspace)
    cfg = Config(workspace); e = EB.Entry(workspace / "entries" / doc["entry"])
    gold = e.spec.root.read_text()
    libraries = [(workspace / "lib" / n / "src/lib.rs").read_text() for n in cfg.data.get("libs", {}).get("order", []) if n in ("kbv_conv", "kbv_pool")]
    required = eval_source.CONDITIONS[doc["condition"]][1]
    result = {"schema": 1, "condition": doc["condition"], "task_id": doc["task_id"], "purpose": doc["purpose"], "axes": {},
              "pack_sha256": evaluate.sha(pack / "pack.json"), "submission_sha256": {p.name: evaluate.sha(p) for p in submission.iterdir()},
              "formal_joint_success": False, "empirical_joint_success": False, "study_credit": False}
    base = V.build_base(cfg, log=lambda *_: None)
    reference = V.run(cfg, e.spec, base)
    if not reference.ok: raise ConfigError("reference specification failed replay")
    candidate_spec = None
    if "spec.rs" in required:
        candidate_spec = eval_source.assemble_spec(cfg, gold, (submission / "spec.rs").read_text())
        cp = cfg.build / "eval/candidate_spec.rs"; cp.parent.mkdir(parents=True); cp.write_text(candidate_spec)
        r = V.run(cfg, V.Crate("submitted_spec", cp, "lib"), base)
        result["axes"]["spec_elaboration"] = verification(r, cp)
        corpus = json.loads((e.dir / doc["metadata"]["audit"]["hidden"]).read_text())
        result["axes"]["spec_empirical"] = eval_audit.audit(gold, candidate_spec, corpus, libraries=libraries)
        if r.ok:
            result["axes"]["spec_formal"] = specdiff.compare(cfg, gold, candidate_spec, cfg.build / "eval/relations").as_dict()
            # SPECDIFF rebuilds the shared libraries. Re-export the reference
            # against those artifacts before checking the submitted kernel.
            if not V.run(cfg,e.spec,base).ok: raise ConfigError('reference re-export after SPECDIFF failed')
        else: result["axes"]["spec_formal"] = {"verdict": "NOT_ELABORABLE", "obligations": {k: "UNKNOWN" for k in specdiff.OBLIGATIONS}}
    else:
        for axis in ("spec_elaboration", "spec_empirical", "spec_formal"): result["axes"][axis] = {"outcome": "NOT_APPLICABLE"}
    if "kernel.rs" not in required:
        for axis in ("kernel_submitted_spec", "kernel_reference", "public_domain", "build", "ptx", "gpu", "sanitizer"):
            result["axes"][axis] = {"outcome": "NOT_APPLICABLE"}
        return result
    kernel = eval_source.assemble_kernel(cfg, e, (submission / "kernel.rs").read_text())
    from .eval_order import declared, reference_orders, text as order_text
    declared_order = declared(cfg, e, kernel)
    result["declared_order"] = eval_audit.encode(declared_order) if declared_order else None
    path = cfg.build / "eval/kernel.rs"; path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contracts.render(cfg, e, kernel))
    # First establish the independent reference target. A failed candidate
    # proof never authorizes compilation or GPU execution.
    kr = V.run(cfg, V.Crate("submitted_kernel", path, "kernel"), base + [e.spec])
    result["axes"]["kernel_reference"] = verification(kr, path)
    result["axes"]["public_domain"] = dict(result["axes"]["kernel_reference"])
    if candidate_spec is not None:
        submitted = cfg.build / "eval/submitted_target.rs"; submitted.write_text(candidate_spec)
        sr = V.run(cfg, V.Crate(e.spec.name, submitted, "lib"), base)
        if sr.ok:
            cr = V.run(cfg, V.Crate("kernel_submitted_target", path, "kernel"), base + [e.spec])
            result["axes"]["kernel_submitted_spec"] = verification(cr, path)
        else: result["axes"]["kernel_submitted_spec"] = {"outcome": "SKIP", "reason": "submitted spec did not elaborate"}
        # Restore the reference dependency for the only permitted device build.
        if not V.run(cfg, e.spec, base).ok: raise ConfigError("reference re-export failed")
    else: result["axes"]["kernel_submitted_spec"] = {"outcome": "NOT_APPLICABLE"}
    if result["axes"]["kernel_reference"]["outcome"] != "PROVED":
        for axis in ("build", "ptx", "gpu", "sanitizer"): result["axes"][axis] = {"outcome": "SKIP", "reason": "required reference/public-domain obligations unestablished"}
        return result
    # Regenerate GPU expectations from the independently verified CPU oracle
    # in the order named by the final theorem. A Linear gold is never used to
    # reject a valid non-Linear candidate.
    import ctypes
    import numpy as np
    from . import adapters as A
    # A fresh evaluation workspace has no prebuilt erased vstd libraries.
    # Construction prepares these through the same pinned toolchain commands.
    from .toolchain import build_hostlibs, build_devlibs
    build_hostlibs(cfg, log=lambda *_: None)
    from .eval_gpu_worker import validate
    lib = ctypes.CDLL(str(EB.build_host_ref(cfg, e)))
    corpus = json.loads((e.dir / doc["metadata"]["audit"]["hidden"]).read_text())
    expected_cases = []
    abi = doc["metadata"]["abi"]
    for case in corpus.get("gpu_cases", []):
        public_case = {k: v for k, v in case.items() if k != "expected"}
        sizes, _, _, _ = validate(abi, public_case)
        arrays = {name: np.array(bits or [0], dtype=np.uint32).view(np.float32) for name, bits in case["inputs"].items()}
        for tensor in abi["outputs"]: arrays[tensor["name"]] = np.empty(max(sizes[tensor["name"]], 1), dtype=np.float32)
        codes = [A.order_code(order_text(order)) for order in reference_orders(cfg, e, kernel, case['scalars'], declared_order)]
        if A.call_reference(lib, e.ref.root.read_text(), abi['arguments'], arrays, case['scalars'], codes) != 0:
            raise ConfigError("declared order is invalid on a hidden case")
        expected_cases.append({"id": case["id"], "expected": {t["name"]: arrays[t["name"]][:sizes[t["name"]]].view(np.uint32).tolist() for t in abi["outputs"]}})
    result["gpu_expectations"] = expected_cases
    # Same assembled candidate file and immutable trusted glue, never the
    # reference kernel. The executable source is bound to the proof result.
    e.kernel.root.write_text(kernel)
    before = evaluate.sha(e.kernel.root)
    try:
        build_devlibs(cfg, log=lambda *_: None)
        report = EB.build_device(cfg, e)
        if before != evaluate.sha(e.kernel.root): raise ConfigError("kernel changed between proof and build")
        ptx = report.ptx
        result["axes"]["build"] = {"outcome": "PASS", "source_sha256": before}
        result["axes"]["ptx"] = {"outcome": "PASS" if report.ok else "FAIL", "sha256": evaluate.sha(ptx)}
        # PTX is returned only to the trusted controller, never public feedback.
        if report.ok: result["device_artifact"] = {"sha256": evaluate.sha(ptx), "base64": base64.b64encode(ptx.read_bytes()).decode()}
    except (ConfigError, RuntimeError, OSError) as err:
        result["axes"]["build"] = {"outcome": "INFRA_BLOCKED" if isinstance(err, (ConfigError, OSError)) else "FAIL", "detail": str(err)}
        result["axes"]["ptx"] = {"outcome": "SKIP"}
    for axis in ("gpu", "sanitizer"): result["axes"][axis] = {"outcome": "SKIP", "reason": "separate GPU worker required"}
    return result


def main():
    p = argparse.ArgumentParser(); p.add_argument("--pack", type=Path, required=True); p.add_argument("--submission", type=Path, required=True); p.add_argument("--nonce", default="")
    p.add_argument("--workspace", type=Path, required=True)
    args = p.parse_args()
    try:
        result = grade(args.pack, args.submission, args.workspace)
    except subprocess.TimeoutExpired:
        result = {"schema": 1, "outcome": "TIMEOUT", "study_credit": False}
    except (ConfigError, RuntimeError, OSError, ValueError) as err:
        result = {"schema": 1, "outcome": "INFRA_BLOCKED", "detail": str(err), "study_credit": False}
    print("KBV_EVAL_RESULT:" + args.nonce + ":" + json.dumps(result, separators=(",", ":")))
    return 0


if __name__ == "__main__": raise SystemExit(main())
