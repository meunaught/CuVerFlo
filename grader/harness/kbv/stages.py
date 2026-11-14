"""Entry stages S2-S5: spec-check, freeze, test, mutate, v1, accept (docs/06 §2-§3, docs/07).

Every stage writes harness-owned evidence/<stage>.json for the canonical kernel.
Evidence binds source/dependency/TCB hashes; acceptance refuses stale records.
"""
from __future__ import annotations

import ctypes
import datetime as _dt
import hashlib
import json
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from . import __version__, cuda, device, entries as ENT, entrybuild as EB, reviews as R, tcb
from . import verus as V
from .config import Config, ConfigError
from .toolchain import host_available, require_verus

PASS, FAIL, SKIP, BLOCKED = "PASS", "FAIL", "SKIP", "INFRA-BLOCKED"

# evidence file -> the entry files whose hashes it records (plus TCB.toml, always)
DEPENDS = {
    "resource_limits": ["provenance/reference.py", "semantics.md"],
    "verify": ["spec/spec.rs", "spec/ref_exec.rs", "kernel/kernel.rs"],
    "spec_check": ["semantics.md", "provenance/reference.py", "spec/spec.rs", "spec/ref_exec.rs", "adapter.py"],
    "gpu_test": ["spec/spec.rs", "spec/ref_exec.rs", "kernel/kernel.rs", "adapter.py"],
    "mutation": ["spec/spec.rs", "kernel/kernel.rs"],
    "v1_original": ["provenance/reference.py", "kernel/kernel.rs", "adapter.py"],
}
FROZEN_FILES = ["semantics.md", "spec/spec.rs", "spec/ref_exec.rs", "adapter.py"]
# Kernel-dependent stages; spec_check is about the specification.
KERNEL_STAGES = ["verify", "gpu_test", "mutation", "v1_original"]



def depends(stage: str) -> list[str]:
    return list(DEPENDS[stage]) + (["kernel/contract.json"] if stage in KERNEL_STAGES else [])


def evidence_file(e: EB.Entry, stage: str) -> Path:
    return e.dir / "evidence" / f"{stage}.json"


def stages_of(e: EB.Entry) -> list[str]:
    return ["spec_check", *KERNEL_STAGES]


def _sha(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if p.is_file() else None


def source_hashes(cfg: Config, e: EB.Entry, stage: str) -> dict:
    h = {f: _sha(e.dir / f) for f in depends(stage)}
    h["TCB.toml"] = _sha(cfg.root / "TCB.toml")
    h["kbv.toml"] = _sha(cfg.root / "kbv.toml")
    # verified libraries every entry crate links (not trusted, so not covered by TCB.toml)
    for n in cfg.data.get("libs", {}).get("order", []):
        for p in sorted((cfg.root / "lib" / n / "src").glob("*.rs")):
            h[p.relative_to(cfg.root).as_posix()] = _sha(p)
    return h


def write_evidence(cfg: Config, e: EB.Entry, stage: str, result: str, details: dict) -> Path:
    verus = require_verus(cfg)
    doc = {
        "stage": stage,
        "result": result,
        "entry": e.dir.name,
        "generated_by": f"kbv {__version__}",
        "date": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d"),
        "toolchain": {"verus": verus.version, "rustc": verus.rust_toolchain},
        "tcb_version": tcb.load(cfg)["version"],
        "sources": source_hashes(cfg, e, stage),
        "details": details,
    }
    out = evidence_file(e, stage)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return out


def read_evidence(e: EB.Entry, stage: str) -> dict | None:
    p = evidence_file(e, stage)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def stale(cfg: Config, e: EB.Entry, stage: str) -> bool:
    doc = read_evidence(e, stage)
    return doc is not None and doc["sources"] != source_hashes(cfg, e, stage)


def resource_park(e: EB.Entry):
    record = read_evidence(e, "resource_limits")
    return record if record and record["result"] == BLOCKED else None


def park(cfg: Config, e: EB.Entry, required: int, available: int, reason: str, log=print):
    """Record a declared necessary-memory bound; this is not a passing check."""
    if not reason.strip() or not 0 < available < required:
        raise ConfigError("resource park needs a reason and required_bytes > available_bytes > 0")
    details = {"required_bytes": required, "available_bytes": available, "reason": reason,
               "assessment": "declared necessary-memory lower bound; no workload executed",
               "checks": "unfinished checks remain required; no acceptance claim"}
    write_evidence(cfg, e, "resource_limits", BLOCKED, details)
    # Retain stale measurements as explicitly historical data, never as a
    # current check. This also lets a parked draft survive a TCB rollover
    # without pretending that its unexecuted workload was rerun.
    for stage in stages_of(e):
        previous = read_evidence(e, stage)
        if previous is not None and stale(cfg, e, stage):
            historical = previous.get("details", {}).get("previous_evidence", previous)
            write_evidence(cfg, e, stage, SKIP, {
                "reason": "not rerun: explicit original-workload resource park",
                "previous_evidence": historical,
                "resource_assessment": details})
    man = tomllib.loads((e.dir / "manifest.toml").read_text(encoding="utf-8"))
    status = man["status"]
    status.update({"value": "IN-PROGRESS", "claims": [], "resource_parked": True})
    status["open"] = [x for x in status.get("open", []) if not x.startswith("resource park:")]
    status["open"].append(f"resource park: {reason} (requires {required} bytes; available {available})")
    ENT.write_manifest(e.dir, man)
    ENT.ledger(cfg)
    log(f"  {e.dir.name}: INFRA-BLOCKED resource-parked; no acceptance claim")
    return BLOCKED


def unpark(cfg: Config, e: EB.Entry, reason: str, log=print):
    if not reason.strip():
        raise ConfigError("unpark needs a reason; all normal acceptance checks remain required")
    write_evidence(cfg, e, "resource_limits", SKIP, {"reason": reason, "assessment": "resource park cleared"})
    man = tomllib.loads((e.dir / "manifest.toml").read_text(encoding="utf-8"))
    man["status"].update({"value": "IN-PROGRESS", "claims": [], "resource_parked": False})
    man["status"]["open"] = [x for x in man["status"].get("open", []) if not x.startswith("resource park:")]
    ENT.write_manifest(e.dir, man)
    ENT.ledger(cfg)
    log(f"  {e.dir.name}: resource park cleared; acceptance not granted")
    return PASS


# ---------------- verify (S4 evidence) ----------------

def run_verify(cfg: Config, e: EB.Entry, log=print) -> str:
    from .commands import load_lint
    base = V.build_base(cfg, log=lambda *_: None)
    res = EB.verify(cfg, e, base)
    lint = load_lint(cfg)
    lint_viol = {k: [str(v) for v in lint.lint_file(p, kind=k)] for k, p in lint_targets(e)}
    crates = {"spec": e.spec, "ref": e.ref, "kernel": e.kernel}
    crates["contract"] = V.Crate(f"contract_{e.tag}", cfg.build / "contracts" / e.tag / "kernel.rs", "kernel")
    short = {k: r.verified is not None and r.verified < V.min_verified(crates[k].root) for k, r in res}
    from . import contracts
    contract_errors = contracts.check(cfg, e)
    ok = (all(r.ok for _, r in res) and len(res) == 4 and not contract_errors and not any(lint_viol.values()) and not any(short.values())
          and all(r.root_sha256 == _sha(crates[k].root) for k, r in res))
    details = {"crates": {k: {"verified": r.verified, "errors": r.errors, "seconds": round(r.seconds, 1),
                              "sha256": r.root_sha256, "min_verified": V.min_verified(crates[k].root)}
                          for k, r in res},
               "lint": lint_viol, "contract": contract_errors}
    write_evidence(cfg, e, "verify", PASS if ok else FAIL, details)
    for k, r in res:
        log(f"  {k:<6} {'OK' if r.ok else 'FAIL'} ({r.verified} verified, {r.errors} errors)")
        if not r.ok:  # Verus's own diagnostics (the evidence keeps only the counts)
            for line in V.diagnostics(r.output):
                log(f"    {line}")
    for k, v in lint_viol.items():
        log(f"  lint {k}: {'clean' if not v else v}")
    for problem in contract_errors:
        log(f"  contract: {problem}")
    return PASS if ok else FAIL


def lint_targets(e: EB.Entry) -> list[tuple[str, Path]]:
    t = [("spec", e.spec.root), ("ref", e.ref.root), ("entry-kernel", e.kernel.root)]
    return [(k, p) for k, p in t if p.is_file()]


# ---------------- spec-check (S2): V2 against PyTorch, V3 formal relations ----------------

def _cuda_torch(cfg: Config):
    from . import adapters as A
    torch = A.require_cuda()
    pin = cfg.data["pytorch"]
    expected = f"{pin['version']}+{pin['cuda']}"
    if torch.__version__ != expected:
        raise ConfigError(f"CUDA PyTorch pin requires {expected}, found {torch.__version__}")
    return torch


def _framework_stage(cfg, e, stage, run, log):
    """Record allocator configuration only after successful scope cleanup."""
    from .framework_memory import allocation_scope, settings
    try:
        mode, _, _ = settings(cfg)
    except ConfigError as exc:
        return _blocked(cfg, e, stage, str(exc), log)
    if mode == 'device':
        return run(write_evidence)
    try:
        torch = _cuda_torch(cfg)
    except ConfigError as exc:
        return _blocked(cfg, e, stage, str(exc), log)
    entered, memory, record = False, {'mode': mode}, None
    # No PASS reaches disk before pool destruction, even if native cleanup
    # crashes the process. An interrupted run leaves an unfinished record.
    write_evidence(cfg, e, stage, BLOCKED, {'reason': 'CUDA validation in progress; allocator cleanup pending', 'cuda_memory': memory, 'stage_complete': False})
    def capture(cfg_arg, entry_arg, stage_arg, result_arg, details_arg):
        nonlocal record
        if cfg_arg is not cfg or entry_arg is not e or stage_arg != stage:
            raise ConfigError('framework result recorded for a different stage')
        record = {'result': result_arg, 'details': details_arg}
    try:
        with allocation_scope(cfg, torch) as memory:
            entered = True
            result = run(capture)
        if record is None or record['result'] != result:
            raise ConfigError('framework stage did not produce its result record')
        write_evidence(cfg, e, stage, result, {**record['details'], 'cuda_memory': memory, 'stage_complete': True})
        return result
    except Exception as exc:
        result = FAIL if entered else BLOCKED
        reason = f'CUDA allocation scope {type(exc).__name__}: {exc}'
        details = {'reason': reason, 'cuda_memory': memory, 'stage_complete': True}
        if record is not None:
            details['stage_result_before_cleanup'] = record['result']
            details['stage_details_before_cleanup'] = record['details']
        write_evidence(cfg, e, stage, result, details)
        log(f'  {reason}: {result}')
        return result


def spec_check(cfg: Config, e: EB.Entry, log=print) -> str:
    return _framework_stage(cfg, e, 'spec_check', lambda record: _spec_check(cfg, e, log, record=record), log)


def _spec_check(cfg: Config, e: EB.Entry, log=print, *, record=None) -> str:
    record = record or write_evidence
    from .framework_memory import full_precision_semantics
    try:
        torch = _cuda_torch(cfg)
    except ConfigError as exc:
        record(cfg, e, "spec_check", BLOCKED, {"reason": str(exc), "device": "cuda"})
        log(f"  {exc}: INFRA-BLOCKED")
        return BLOCKED
    with full_precision_semantics(torch):
        return _spec_check_ieee(cfg, e, torch, log, record)


def _spec_check_ieee(cfg, e, torch, log, record):
    from . import adapters as A
    ok, why = host_available(cfg)
    if not ok:
        record(cfg, e, "spec_check", BLOCKED, {"reason": why})
        log(f"  {why}: INFRA-BLOCKED")
        return BLOCKED
    base = V.build_base(cfg, log=lambda *_: None)
    vres = dict(EB.verify(cfg, e, base))
    if not (vres.get("spec") and vres["spec"].ok and vres.get("ref") and vres["ref"].ok):
        record(cfg, e, "spec_check", FAIL, {"reason": "spec or ref_exec does not verify"})
        log("  spec/ref_exec do not verify")
        return FAIL
    lib = ctypes.CDLL(str(EB.build_host_ref(cfg, e)))
    ad = A.load_adapter(e.dir)
    v2, v3, all_ok = [], [], True
    tol = getattr(ad, "V2B_TOL", None)
    for suite in ("v2a", "v2c", "v2b") if tol is not None else ("v2a", "v2c"):
        for c in ad.cases(suite):
            want = A.run_torch(e.dir, c)
            got = ad.run_ref(lib, c)
            kind = "tol" if suite == "v2b" else "bits" if ad.CLAIM == "G2E" or suite == "v2a" else "feq"
            ok_c, msg = A.compare(kind, got, want, tol)
            if c.cudnn_tf32:
                from dataclasses import replace
                if ad.CLAIM != 'G2' or kind not in ('bits', 'feq'):
                    raise ConfigError('TF32 permission requires G2 and exact whole-output graph membership')
                ieee = ad.run_ref(lib, replace(c, cudnn_tf32=False))
                ok_ieee, msg_ieee = A.compare(kind, ieee, want, tol)
                matched = ('both' if ok_c and ok_ieee else 'tf32-rna' if ok_c else 'ieee' if ok_ieee else 'neither')
                ok_c = ok_c or ok_ieee
                msg = f'uniform precision graph membership: {matched}; tf32: {msg}; ieee: {msg_ieee}'
            extra_fn = getattr(ad, 'run_task_variants', None)
            task_graphs = []
            if extra_fn is not None:
                if ad.CLAIM != 'G2' or kind not in ('bits', 'feq') or not callable(getattr(ad, 'task_post_check', None)):
                    raise ConfigError('task graph alternatives require G2, exact comparison and an executable task postcondition')
                alternatives = extra_fn(lib, c)
                if not isinstance(alternatives, (list, tuple)) or len(alternatives) > 16:
                    raise ConfigError('invalid or unbounded task graph alternatives')
                seen = set()
                for name, outputs in alternatives:
                    if not isinstance(name, str) or not name or name in seen:
                        raise ConfigError('task graph names must be nonempty and unique')
                    seen.add(name)
                    matches, detail = A.compare(kind, outputs, want, tol)
                    task_graphs.append({'graph': name, 'matches': matches, 'detail': detail})
                    ok_c |= matches
                msg += f'; exact whole-output task graphs: {task_graphs}'
            v2.append({"task_graphs": task_graphs, "suite": suite, "case": c.name, "cudnn_tf32": c.cudnn_tf32, "cudnn_deterministic": getattr(c, "cudnn_deterministic", False), "note": c.note, "result": PASS if ok_c else FAIL, "detail": msg})
            all_ok &= ok_c
            # V3: the reference output satisfies the executable postcondition (non-vacuity witness) ...
            witness = bool(ad.post_check(lib, c, got))
            muts = getattr(ad, "output_mutants", None)
            mutants = muts(c, got) if muts else A.generic_output_mutants(got)
            if ad.CLAIM == "G2":
                # under G2 an output equal modulo NaN payload is not wrong (e.g. a flipped NaN payload bit)
                mutants = [(n, m) for n, m in mutants if not A.compare("feq", m, got)[0]]
            rejected = [n for n, m in mutants if not ad.post_check(lib, c, m)]
            survivors = [n for n, m in mutants if n not in rejected]
            framework_witness = bool(ad.task_post_check(lib, c, want)) if c.cudnn_tf32 or extra_fn is not None else True
            gate = witness and framework_witness and (not survivors if ad.CLAIM == "G2E" else True)
            v3.append({"case": c.name, "cudnn_tf32": c.cudnn_tf32, "cudnn_deterministic": getattr(c, "cudnn_deterministic", False), "witness_satisfies_post": witness, "framework_witness_satisfies_post": framework_witness, "output_mutants": len(mutants),
                       "rejected": rejected, "survivors": survivors, "result": PASS if gate else FAIL})
            all_ok &= gate
    v64 = v2b64_check(cfg, e, ad)
    all_ok &= v64["result"] != FAIL
    sd = specdiff_report(cfg, e)
    # A changed-spec comparison is decided by freeze --change-request. The
    # self-comparison must already establish that SPECDIFF can express the spec.
    all_ok &= sd["self_check"]["verdict"] == "EQUIVALENT"
    res = PASS if all_ok else FAIL
    record(cfg, e, "spec_check", res, {"pytorch": torch.__version__, "device": "cuda",
                                               "math_protocol": "cuda-fp32-backend-states-v4",
                                               "cudnn_deterministic": bool(getattr(torch.backends.cudnn, "deterministic", False)),
                                               "cudnn_benchmark": bool(getattr(torch.backends.cudnn, "benchmark", False)),
                                               "gpu": torch.cuda.get_device_name(0), "claim": ad.CLAIM, "v2b_tol": tol,
                                               "tf32": {"cuda.matmul.allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                                                        "cudnn.allow_tf32": bool(torch.backends.cudnn.allow_tf32)},
                                               "order": getattr(ad, "ORDER", None), "v2": v2, "v3": v3,
                                               "v2b64": v64, "specdiff": sd})
    for r in v2:
        log(f"  V2 {r['suite']} {r['case']}: {r['result']} ({r['detail']})")
    for r in v64.get("cases", []):
        log(f"  V2b-f64 {r['suite']} {r['case']}: {r['result']} (max rel err {r['max_rel_err']:.3g}, "
            f"abs {r['max_abs_err']:.3g}; {r['detail']})")
    if not v64.get("cases"):
        log(f"  V2b-f64: {v64['result']} ({v64['reason']})")
    log(f"  SPECDIFF self-check: {sd['self_check']['verdict']}" + (
        "" if sd.get("against_frozen") is None else f"; against the frozen spec: {sd['against_frozen'].get('verdict')}"))
    kill = sum(len(r["rejected"]) for r in v3), sum(r["output_mutants"] for r in v3)
    log(f"  V3 witnesses {'all satisfy post' if all(r['witness_satisfies_post'] for r in v3) else 'FAIL'}; "
        f"output mutants rejected {kill[0]}/{kill[1]}")
    return res


def v2b64_check(cfg: Config, e: EB.Entry, ad) -> dict:
    """V2b-f64 (docs/07 §2): the float64 twin of the reference (harness/kbv/v2b64.py) against PyTorch float64
    (`.double()`) on the V2 suites, at the adapter's V2B64_TOL. A diagnostic of the spec's formula beyond float32
    rounding; nothing is proved about the twin. An adapter that declares V2B64_NA records why it does not apply."""
    import numpy as np
    from collections import deque
    from . import adapters as A
    from . import v2b64 as V64
    tol, na = getattr(ad, "V2B64_TOL", None), getattr(ad, "V2B64_NA", None)
    if tol is None:
        return ({"result": "N/A", "reason": na} if na else
                {"result": FAIL, "reason": "the adapter declares neither V2B64_TOL nor V2B64_NA"})
    try:
        lib = ctypes.CDLL(str(V64.build_host_ref64(cfg, e)))
    except ConfigError as x:
        return {"result": FAIL, "reason": f"float64 twin does not build: {str(x)[-2000:]}"}
    # the exact probes, then the rounding cases (v2b, stress): at float64 these test the formula, not the order
    suites = ("v2a", "v2c", "v2b", "stress")
    rows, not_applicable, ok = [], [], True
    for suite in suites:
        try:
            cases = deque(ad.cases(suite))
        except KeyError as x:
            if suite == "v2b" and x.args == (suite,) and getattr(ad, "V2B_TOL", None) is None:
                not_applicable.append("v2b: adapter declares no suite and no float32 tolerance")
                continue
            raise
        while cases:
            # Consume our queue without mutating the adapter's suite. The
            # promoted case retains all metadata; the f32 storage is no longer
            # needed by either diagnostic and can be released immediately.
            c64 = A.to_dtype(cases.popleft(), np.float64)
            formula = getattr(ad, 'V2B64_FORMULA', None)
            kwargs = {'formula': formula} if formula is not None else {}
            # Finish the host reference's input copies and term buffers before
            # the CUDA oracle populates its private managed-memory cache.
            got = ad.run_ref(lib, c64)
            want = A.run_torch64_formula(e.id, e.dir, c64, **kwargs)
            ok_c, msg = A.compare("tol", got, want, tol)
            rows.append({"suite": suite, "case": c64.name, "cudnn_tf32": c64.cudnn_tf32, "cudnn_deterministic": getattr(c64, "cudnn_deterministic", False),
                         "oracle": "CUDA double explicit +0 contraction seed and bias after contraction" if formula == "zero-seeded-convolution" else
                                   "CUDA double convolution after explicit TF32 operand conversion" if c64.cudnn_tf32 else
                                   "CUDA SDPA formula composition" if e.id == 97 else "CUDA PyTorch double forward",
                         "result": PASS if ok_c else FAIL, "detail": msg,
                         **A.err_stats(got, want)})
            ok &= ok_c
            del c64, got, want
    return {"result": PASS if ok else FAIL, "tol": list(tol), "exp": V64.EXP_NAME,
            "oracle": "CUDA SDPA formula composition" if e.id == 97 else
                      "CUDA float64 oracles recorded per case; TF32 permission cases compose the selected TF32 operand formula",
            "cases": rows, "not_applicable": not_applicable}


def specdiff_report(cfg: Config, e: EB.Entry) -> dict:
    """SPECDIFF for spec-check (docs/07 §2 V3): the self-check (the spec against itself must be EQUIVALENT, or
    the tool cannot express this spec), and, when the entry is frozen and spec.rs changed since, the comparison
    with the frozen spec (re-freezing needs it proved not weaker, or a change request with a human's
    `Weaker-accepted:` line, docs/06 §3)."""
    from . import specdiff as SD
    new = e.spec.root.read_text(encoding="utf-8")
    work = cfg.build / "specdiff" / e.dir.name
    out = {"self_check": SD.compare(cfg, new, new, work / "self").as_dict(), "against_frozen": None}
    f = e.dir / "spec" / "FROZEN.sha256"
    if f.is_file():
        want = json.loads(f.read_text(encoding="utf-8"))["files"]["spec/spec.rs"]
        if want != _sha(e.spec.root):
            old = SD.frozen_text(cfg, e.spec.root.relative_to(cfg.root).as_posix(), want)
            out["against_frozen"] = ({"verdict": "UNKNOWN", "not_weaker": False,
                                      "detail": "the frozen spec.rs is not in git history"} if old is None
                                     else SD.compare(cfg, old, new, work / "frozen").as_dict())
    return out


# ---------------- test (S3/S5): device build, PTX scan, GPU vs verified reference ----------------

def run_gpu_case(ad, g, fn, lib, c, kind: str) -> tuple[bool, str]:
    """One stress case on the GPU: the kernel ran (a non-empty output needs a launch), its outputs equal the
    verified reference, and the verified postcondition holds on them."""
    from . import adapters as A
    before = g.launches
    out = ad.run_gpu(g, fn, c)
    if any(o.size for o in out) and g.launches == before:
        return False, "no kernel launch for a non-empty output"
    ok, msg = A.compare(kind, out, ad.run_ref(lib, c))
    # the claim itself, on the executed kernel's outputs: the verified postcondition (in ORDER) holds
    post = bool(ad.post_check(lib, c, out))
    return ok and post, msg + ("" if post else "; postcondition check FAILS on the GPU output")


def gpu_test(cfg: Config, e: EB.Entry, exhaustive: bool = False, log=print) -> str:
    from . import adapters as A
    gok, gwhy = cuda.available()
    dok, dwhy = device.available(cfg)
    hok, hwhy = host_available(cfg)
    if not (gok and dok and hok):
        why = "; ".join(w for ok_, w in ((gok, gwhy), (dok, dwhy), (hok, hwhy)) if not ok_)
        write_evidence(cfg, e, "gpu_test", BLOCKED, {"reason": why})
        log(f"  {why}: INFRA-BLOCKED")
        return BLOCKED
    rep = EB.build_device(cfg, e)
    if not rep.ok:  # never run PTX that fails the scan
        write_evidence(cfg, e, "gpu_test", FAIL, {"ptx_target": cfg.default_sm, "ptx_sha256": _sha(rep.ptx),
                                                  "ptx_scan": rep.violations})
        log(f"  PTX scan: {rep.violations}")
        return FAIL
    lib = ctypes.CDLL(str(EB.build_host_ref(cfg, e)))
    ad = A.load_adapter(e.dir)
    kind = "bits" if ad.CLAIM == "G2E" else "feq"
    results, ok = [], rep.ok
    with cuda.Gpu() as g:
        info = g.info()
        try:
            fn = g.function(g.load_ptx(rep.ptx), ad.KERNEL)
        except cuda.CudaError as err:
            write_evidence(cfg, e, "gpu_test", FAIL, {"gpu": info.name, "sm": info.sm, "driver": info.driver_version,
                                                      "ptx_target": cfg.default_sm, "ptx_sha256": _sha(rep.ptx),
                                                      "ptx_scan": rep.violations, "load_error": str(err)})
            log(f"  {err}")
            return FAIL
        loaded = list(g.loaded_ptx)
        if loaded != [_sha(rep.ptx)]:  # the module on the GPU must be the PTX just built from the verified sources
            ok = False
            results.append({"case": "(module)", "result": FAIL,
                            "detail": f"loaded PTX {loaded} is not the built PTX {_sha(rep.ptx)}"})
        for c in ad.cases("stress"):
            ok_c, detail = run_gpu_case(ad, g, fn, lib, c, kind)
            results.append({"case": c.name, "result": PASS if ok_c else FAIL, "detail": detail})
            ok &= ok_c
        ex = None
        if exhaustive and getattr(ad, "EXHAUSTIVE_UNARY", False):
            t0, chunk, bad = time.monotonic(), 1 << 26, 0
            for start in range(0, 1 << 32, chunk):
                c = ad.exhaustive_case(start, chunk)
                ok_c, msg = A.compare(kind, ad.run_gpu(g, fn, c), ad.run_ref(lib, c))
                if not ok_c:
                    bad += 1
                    results.append({"case": c.name, "result": FAIL, "detail": msg})
            ex = {"inputs": 1 << 32, "failing_chunks": bad, "seconds": round(time.monotonic() - t0, 1)}
            ok &= bad == 0
    # compute-sanitizer on the small stress cases (tested, not proved); without the sanitizer it is INFRA-BLOCKED,
    # which accept lists as open (docs/07 §3)
    from . import sanitizer as SAN
    san = SAN.run(cfg, e, rep.ptx, log=log) if ok else {"result": "SKIPPED", "reason": "the GPU test failed"}
    if san["result"] in (BLOCKED, "SKIPPED"):
        log(f"  compute-sanitizer: {san['result']} ({san['reason']})")
    ok &= san["result"] != FAIL
    details = {"gpu": info.name, "sm": info.sm, "driver": info.driver_version, "ptx_target": cfg.default_sm,
               "ptx_sha256": _sha(rep.ptx), "ptx_scan": rep.violations, "bar_sync_sites": rep.bar_sync_sites,
               "compare": kind, "order": getattr(ad, "ORDER", None), "cases": results, "exhaustive": ex,
               "sanitizer": san}
    write_evidence(cfg, e, "gpu_test", PASS if ok else FAIL, details)
    log(f"  {info.name} ({info.sm}); PTX scan {'clean' if rep.ok else rep.violations}")
    for r in results:
        log(f"  {r['case']}: {r['result']} ({r['detail']})")
    if ex:
        log(f"  exhaustive: {ex['inputs']} inputs, failing chunks {ex['failing_chunks']}, {ex['seconds']}s")
    return PASS if ok else FAIL


# ---------------- mutate (S5): program mutants must be rejected by Verus or the lint ----------------

MUTATION_OPERATORS = [
    ("cmp-lt-to-le", r"\bf_lt\(", "f_le("),
    ("cmp-le-to-lt", r"\bf_le\(", "f_lt("),
    ("add-to-sub", r"\bf_add\(", "f_sub("),
    ("mul-to-add", r"\bf_mul\(", "f_add("),
    # The same on plain operators. The text cannot tell a float `+` from an integer one, so both are mutated:
    # an integer mutant is an equally valid test of the proof, and no type heuristic enters the trusted harness.
    ("plain-add-to-sub", r"(?<=[\w)\]]) \+ (?=[\w(])", " - "),
    ("plain-sub-to-add", r"(?<=[\w)\]]) - (?=[\w(])", " + "),
    ("plain-mul-to-add", r"(?<=[\w)\]]) \* (?=[\w(])", " + "),
    ("plain-div-to-mul", r"(?<=[\w)\]]) / (?=[\w(])", " * "),
    # a comparison kept in a variable (one in an `if` is the rel-* operators' below)
    ("let-lt-to-le", r"(\blet\s+[^=;]*=\s*[^;{]*?) < ", r"\1 <= "),
    ("let-le-to-lt", r"(\blet\s+[^=;]*=\s*[^;{]*?) <= ", r"\1 < "),
    ("rel-lt-to-le", r"(\bif\s+[^{]*?) < ", r"\1 <= "),
    ("rel-le-to-lt", r"(\bif\s+[^{]*?) <= ", r"\1 < "),
    ("rel-ge-to-gt", r"(\bif\s+[^{]*?) >= ", r"\1 > "),
    # index expressions with up to two levels of nested parentheses
    # (the first argument only: a shared-memory read also passes its phase and token)
    ("index-plus-one", r"\.read\(((?:[^(),]|\((?:[^()]|\([^()]*\))*\))+)([,)])", r".read(\1 + 1\2"),
    ("acc-init-neg-zero", r"(=\s*)0\.0f32\b", r"\g<1>-0.0f32"),
    ("loop-skip-last", r"\bwhile\s+(\w+)\s*<\s*(\w+)", r"while \1 + 1 < \2"),
    ("swap-select", r"\bif\s+(.+?)\s*\{\s*(\w+)\s*\}\s*else\s*\{\s*(\w+)\s*\}", r"if \1 { \3 } else { \2 }"),
    ("drop-write", r"^(\s*)(\w+)\.write\(", r"\1// \2.write("),
    # a barrier removed: the phase and tokens are passed on unchanged instead of through `sync_threads`
    ("drop-barrier", r"\bsync_threads\((Tracked\([^()]*\)),\s*(Tracked\([^()]*\))\)", r"(\1, \2)"),
]
# A racy plan: every phase gains a write of shared cell 0 by thread 1 (races with thread 0's use of cell 0, or
# leaves the bounds of a plan without cells). Applied to the `l.bplan() == PLAN` requirement of every *_body.
# (Binder names are unusual so that they collide with no local of the kernel: lint L3 must not see a thread-varying
# value in the plan; the mutant has to reach Verus.)
RACY_PLAN = ("({ let racy_pl = %s; BlockPlan { nthreads: racy_pl.nthreads, ncells: racy_pl.ncells, "
             "nphases: racy_pl.nphases, w: |racy_p: nat, racy_t: int, racy_c: int| (racy_pl.w)(racy_p, racy_t, racy_c) "
             "|| (racy_t == 1 && racy_c == 0), r: racy_pl.r, v: racy_pl.v } })")


def _body_line_ranges(src: str, names: str | None = None) -> list[range]:
    """Executable function bodies inside verus!, including generic helpers and impl methods.

    Keep line-based exclusion conservative: a mixed ghost/executable line is not
    mutated. The trusted lexer masks comments and literals before locating items.
    Explicit names are used only by the structural nphases operator.
    """
    from .commands import load_lint
    lint = load_lint(Config(Path(__file__).resolve().parents[2]))
    clean = lint.strip_comments_and_strings(src)
    vb = lint.find_verus_block(clean)
    if vb is None:
        return []
    block = clean[vb[1]:vb[2]]
    out = []
    declarations = list(re.finditer(r"\b(?:(spec|proof)\s+)?fn\s+(\w+)", block))
    for f in lint.functions(block):
        declarations_before = [m for m in declarations if m.end() <= f.body_offset]
        if not declarations_before:
            continue
        decl = declarations_before[-1]
        if decl.group(1) or (names is not None and not re.fullmatch(names, f.name)):
            continue
        begin = vb[1] + f.body_offset
        end = begin + len(f.body)
        out.append(range(src.count("\n",0,begin)+1, src.count("\n",0,end)+2))
    return out


def _ghost_line_ranges(src: str) -> list[range]:
    """Line ranges of ghost code: `proof { }` and `... by { }` blocks, and loop `invariant ... decreases` clauses."""
    out = []
    for m in re.finditer(r"\b(?:proof|by)\s*\{", src):
        d = 0
        for k in range(m.end() - 1, len(src)):
            if src[k] == "{":
                d += 1
            elif src[k] == "}":
                d -= 1
                if d == 0:
                    break
        out.append(range(src.count("\n", 0, m.start()) + 1, src.count("\n", 0, k) + 2))
    for m in re.finditer(r"\binvariant\b", src):
        end = src.find("{", m.end())
        out.append(range(src.count("\n", 0, m.start()) + 1, src.count("\n", 0, end) + 1))
    return out


def generate_mutants(src: str) -> list[tuple[str, int, str]]:
    """Operator matches in executable bodies, including helpers; ghost/mixed lines are excluded."""
    from .commands import load_lint
    lint = load_lint(Config(Path(__file__).resolve().parents[2]))
    clean = lint.strip_comments_and_strings(src)
    lines = src.split("\n")
    code_lines = clean.split("\n")
    ranges = _body_line_ranges(src)
    ghost = _ghost_line_ranges(src)
    muts = []
    for i, line in enumerate(lines, start=1):
        if not any(i in r for r in ranges) or any(i in r for r in ghost):
            continue
        code = code_lines[i - 1]
        s = code.strip()
        if s.startswith("//") or any(w in s for w in ("assert", "proof", "invariant", "ensures", "requires", "lemma_", "let ghost")):
            continue
        for name, pat, rep in MUTATION_OPERATORS:
            for occ, mm in enumerate(re.finditer(pat, code), start=1):
                new = line[:mm.start()] + mm.expand(rep) + line[mm.end():]
                if new != line:
                    m = lines.copy()
                    m[i - 1] = new
                    muts.append((name if occ == 1 else f"{name}#{occ}", i, "\n".join(m)))
    return muts + _structural_mutants(src, lines)


def _clause_end(src: str, start: int) -> int:
    """End of the expression starting at `start`: the next `,` (or closing bracket) at bracket depth 0."""
    depth = 0
    for j in range(start, len(src)):
        ch = src[j]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                return j
            depth -= 1
        elif ch == "," and depth == 0:
            return j
    return len(src)


def _structural_mutants(src: str, lines: list[str]) -> list[tuple[str, int, str]]:
    """Mutants of the barrier structure and the plan (docs/07 §3), beyond the line operators:
    drop-last-phase  a phase-skeleton kernel runs one phase fewer (`nphases` minus one: its last barrier and phase
                     are dropped);
    racy-plan        the block plan of every *_body that uses shared memory gains a racing write (RACY_PLAN)."""
    out = []
    ghost = _ghost_line_ranges(src)
    for r in _body_line_ranges(src, "nphases"):
        for i in r:
            if any(i in g for g in ghost):
                continue
            line = lines[i - 1]
            st = line.strip()
            if st and not st.startswith(("//", "}")) and not st.endswith("{") and "fn " not in st:
                m = lines.copy()
                indent = line[:len(line) - len(line.lstrip())]
                m[i - 1] = f"{indent}({st}) - 1"
                out.append(("drop-last-phase", i, "\n".join(m)))
    for m in re.finditer(r"\bl\.bplan\(\)\s*==\s*", src):
        end = _clause_end(src, m.end())
        expr = src[m.end():end].strip()
        if not expr or expr.startswith("no_shared("):
            continue  # a kernel without shared memory has no cell to race on
        text = src[:m.end()] + RACY_PLAN % expr + src[end:]
        out.append(("racy-plan", src.count("\n", 0, m.start()) + 1, text))
    return out


def judge_mutant(cfg: Config, lint, base: list, e: EB.Entry, kc: V.Crate, f: Path) -> str:
    """The verdict on one kernel mutant `f`: killed by the lint, invalid, killed by Verus, or SURVIVED."""
    if lint.lint_file(f, kind="entry-kernel"):
        return "killed-by-lint"
    from . import contracts
    src = f.read_text(encoding="utf-8")
    if contracts.check(cfg, e, src):
        return "killed-by-contract"
    generated = f.with_name(f.stem + "_contract.rs")
    generated.write_text(contracts.render(cfg, e, src), encoding="utf-8", newline="\n")
    r = V.run(cfg, V.Crate(kc.name, generated, "kernel"), base + [e.spec])
    if r.verified is None:
        return "invalid (does not compile)"
    return "killed-by-verus" if not r.ok else "SURVIVED"


def mutate(cfg: Config, e: EB.Entry, log=print) -> str:
    from .commands import load_lint
    lint = load_lint(cfg)
    base = V.build_base(cfg, log=lambda *_: None)
    V.run(cfg, e.spec, base)  # export the spec crate for the kernel mutants
    kc = e.kernel
    src = kc.root.read_text(encoding="utf-8")
    work = cfg.build / "mutants" / e.dir.name
    work.mkdir(parents=True, exist_ok=True)
    rows, survivors = [], []
    for idx, (name, line, text) in enumerate(generate_mutants(src)):
        f = work / f"m{idx:03d}_{name}.rs"
        f.write_text(text, encoding="utf-8", newline="\n")
        verdict = judge_mutant(cfg, lint, base, e, kc, f)
        if verdict == "SURVIVED":
            survivors.append(f"{name}@{line}")
        rows.append({"operator": name, "line": line, "verdict": verdict})
        log(f"  {name}@{line}: {verdict}")
    killed = sum(r["verdict"].startswith("killed") for r in rows)
    res = PASS if killed > 0 and not survivors else FAIL
    write_evidence(cfg, e, "mutation", res, {"mutants": rows, "survivors": survivors,
                                             "held_out": "release job only (kbv heldout; results not committed)"})
    killed = sum(r["verdict"].startswith("killed") for r in rows)
    log(f"  program mutants: {len(rows)} generated, {killed} killed, {len(survivors)} survived")
    return res


# ---------------- v1 (S5): original workload with the recorded KernelBench protocol ----------------

def v1(cfg: Config, e: EB.Entry, seeds: int = 5, log=print) -> str:
    return _framework_stage(cfg, e, 'v1_original', lambda record: _v1(cfg, e, seeds, log, record=record), log)


def _v1(cfg: Config, e: EB.Entry, seeds: int = 5, log=print, *, record=None) -> str:
    record = record or write_evidence
    try:
        torch = _cuda_torch(cfg)
    except ConfigError as exc:
        return _blocked(cfg, e, "v1_original", str(exc), log, record=record)
    from .kernelbench_runtime import evaluator
    try:
        eval_kernel_against_ref, protocol = evaluator(cfg)
    except ImportError as err:
        return _blocked(cfg, e, "v1_original", f"KernelBench runtime dependency missing: {err}", log, record=record)
    from . import adapters as A
    ad = A.load_adapter(e.dir)
    rep = EB.build_device(cfg, e)
    original_src = (e.dir / "provenance" / "reference.py").read_text(encoding="utf-8")
    custom_src = model_new_source(e, rep.ptx, ad)
    # TF32 changes what PyTorch CUDA computes for matmul and convolution; record the settings the run used
    tf32 = {"cuda.matmul.allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn.allow_tf32": bool(torch.backends.cudnn.allow_tf32)}
    try:
        result = eval_kernel_against_ref(original_src, custom_src, seed_num=42, num_correct_trials=seeds,
                                         measure_performance=False, verbose=False)
    except Exception as err:  # noqa: BLE001 -- any failure of the KernelBench harness is a failed V1
        result = err
    ok, why = v1_verdict(result)
    details = {"gpu": torch.cuda.get_device_name(0), "seeds": seeds, "pytorch": torch.__version__,
               "kernelbench_commit": cfg.kernelbench_commit, "kernelbench_protocol": protocol,
               "kernel_precision_policy": getattr(ad, "V1_KERNEL_PRECISION", "adapter-defined"),
               "tf32": tf32, "cudnn_deterministic": bool(torch.backends.cudnn.deterministic), "cudnn_benchmark": bool(torch.backends.cudnn.benchmark), "verdict": why, "result": str(result)}
    log(f"  V1: {'PASS' if ok else 'FAIL'} ({seeds} seeds; {why})")
    record(cfg, e, "v1_original", PASS if ok else FAIL, details)
    return PASS if ok else FAIL


def v1_verdict(result) -> tuple[bool, str]:
    """KernelBench's result for V1: PASS only for a compiled, correct result without a recorded error. `None`
    (KernelBench's retry signal), an exception, or any error in the metadata is a failure."""
    if isinstance(result, BaseException):
        return False, f"KernelBench raised {type(result).__name__}: {result}"
    if result is None:
        return False, "KernelBench returned no result"
    meta = getattr(result, "metadata", {}) or {}
    errors = [k for k in meta if "error" in k or k == "correctness_issue"]
    if not getattr(result, "compiled", False):
        return False, "not compiled"
    if not getattr(result, "correctness", False):
        return False, "incorrect" + (f" ({', '.join(errors)})" if errors else "")
    if errors:
        return False, f"correctness reported with errors in the metadata: {', '.join(errors)}"
    return True, "correct"


def model_new_source(e: EB.Entry, ptx: Path, ad) -> str:
    """Source of a KernelBench `ModelNew` that runs the verified PTX on the torch tensors' device memory."""
    return f'''import torch
import torch.nn as nn
from kbv import cuda
from kbv.adapters import load_adapter
from pathlib import Path

_AD = load_adapter(Path({str(e.dir)!r}))
_PTX = Path({str(ptx)!r})


class ModelNew(nn.Module):
    def __init__(self, *init):
        super().__init__()
        self.init = init
        if hasattr(_AD, "init_module"):  # parameters first: same RNG consumption as the reference Model
            _AD.init_module(self, init)
        self._gpu = cuda.Gpu(torch.cuda.current_device()).__enter__()
        self._fn = self._gpu.function(self._gpu.load_ptx(_PTX), _AD.KERNEL)

    def forward(self, *args):
        return _AD.run_torch_cuda(self._gpu, self._fn, args, self.init, self)
'''


def _blocked(cfg, e, stage, reason, log, *, record=None):
    (record or write_evidence)(cfg, e, stage, BLOCKED, {"reason": reason})
    log(f"  {reason}: INFRA-BLOCKED")
    return BLOCKED


# ---------------- rederive (CI): reproduce platform-independent evidence ----------------

def _verdicts(doc: dict | None) -> dict | None:
    """The parts of an evidence file that must reproduce (not timings or dates)."""
    if doc is None:
        return None
    d = doc["details"]
    out = {"result": doc["result"]}
    if doc["stage"] == "spec_check" and doc["result"] != BLOCKED:
        out["v2"] = [(r["suite"], r["case"], r["result"]) for r in d.get("v2", [])]
        out["v3"] = [(r["case"], r["witness_satisfies_post"], sorted(r["rejected"]), sorted(r["survivors"])) for r in d.get("v3", [])]
        sd = d.get("specdiff") or {}
        out["specdiff"] = (sd.get("self_check", {}).get("verdict"), (sd.get("against_frozen") or {}).get("verdict"))
    if doc["stage"] == "mutation":
        out["mutants"] = [(r["operator"], r["line"], r["verdict"]) for r in d.get("mutants", [])]
    if doc["stage"] == "verify":
        out["crates"] = {k: (v["verified"], v["errors"]) for k, v in d.get("crates", {}).items()}
    return out


def rederive(cfg: Config, log=print, *, proof_only: bool = False) -> bool:
    with V.base_session(cfg):
        return _rederive(cfg, log, proof_only=proof_only)


def _rederive(cfg: Config, log=print, *, proof_only: bool = False) -> bool:
    """Reproduce every current passing claim, including claims on unfinished entries.

    Drafts with no passing claim remain explicitly unfinished. Acceptance still requires every stage,
    and the repository gate separately verifies every available implementation. Historical SKIP records
    from resource parks are not claims that a missing kernel verified or survived mutation validation.
    """
    ok = True
    quiet = lambda *_: None
    for e in EB.entries(cfg):
        if not e.has_code():
            continue
        status = tomllib.loads((e.dir / "manifest.toml").read_text(encoding="utf-8"))["status"]
        runs = [] if proof_only else [("spec_check", lambda: spec_check(cfg, e, log=quiet))]
        runs.append(("verify", lambda: run_verify(cfg, e, log=quiet)))
        runs.append(("mutation", lambda: mutate(cfg, e, log=quiet)))
        for stage, fn in runs:
            path = evidence_file(e, stage)
            saved = path.read_bytes() if path.is_file() else None
            record = read_evidence(e, stage)
            if record is not None and stale(cfg, e, stage):
                log(f"  {e.dir.name} {stage}: FAIL (committed evidence is stale)")
                ok = False
                continue
            if record is None or record["result"] != PASS:
                result = record["result"] if record else "missing"
                if status["value"] == "ACCEPTED" or status.get("claims"):
                    log(f"  {e.dir.name} {stage}: FAIL (claimed entry has {result} evidence)")
                    ok = False
                else:
                    log(f"  {e.dir.name} {stage}: {result}; no passing claim to reproduce")
                continue
            before = _verdicts(record)
            try:
                fn()
                after = _verdicts(read_evidence(e, stage))
            except (ConfigError, RuntimeError, OSError, ValueError) as exc:
                log(f"  {e.dir.name} {stage}: FAIL ({exc})")
                ok = False
                continue
            finally:
                # Reproduction is read-only even if a stage aborts after writing.
                path.write_bytes(saved)
            same = before == after
            ok &= same and after["result"] == PASS
            tag = stage
            log(f"  {e.dir.name} {tag}: {after['result']}" + ("" if same else f"  (DIFFERS from committed: {before})"))
    return ok


# ---------------- freeze and accept ----------------

def frozen_hashes(e: EB.Entry) -> dict:
    files = list(FROZEN_FILES)
    # Introducing the evaluation contract into an already-frozen entry is a
    # frozen-interface change too, even when the old spec is byte-identical.
    if (e.dir / "task.toml").is_file():
        from .evaluate import task
        metadata = task(e)
        files += ["task.toml", "kernel/contract.json", metadata["audit"]["hidden"], metadata["audit"]["smoke"]]
    return {f: _sha(e.dir / f) for f in files}


def _change_request(p: Path) -> dict:
    """A change request must state a reason and a named human approver (docs/06 §3). SPECDIFF is computed by the
    harness; a `Weaker-accepted:` line records the approver's decision on a change not proved not weaker."""
    text = p.read_text(encoding="utf-8")
    fields = dict(re.findall(r"^(Reason|Approved-by|Date|Weaker-accepted):\s*(.+?)\s*$", text, flags=re.M))
    missing = [k for k in ("Reason", "Approved-by", "Date") if not fields.get(k)]
    if missing:
        raise ConfigError(f"change request {p} lacks: {', '.join(missing)}")
    if fields["Approved-by"].strip().lower() in ("agent", "claude", "ai", "todo"):
        raise ConfigError("a change request must be approved by a named human")
    return fields


def _write_frozen(e: EB.Entry, files: dict, history: list) -> None:
    """Write the source snapshot; validation/authorization belongs to the caller."""
    f = e.dir / "spec/FROZEN.sha256"
    f.write_text(json.dumps({"files": files, "date": _dt.date.today().isoformat(), "history": history},
                            indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def freeze(cfg: Config, e: EB.Entry, change_request: Path | None = None, log=print) -> None:
    problems = ENT.sem_check(cfg, e.dir)
    if problems:
        raise ConfigError("cannot freeze before the semantics gate passes (kbv sem-check): " + "; ".join(problems))
    sc = read_evidence(e, "spec_check")
    if not sc or sc["result"] != PASS or stale(cfg, e, "spec_check"):
        raise ConfigError("cannot freeze: spec-check evidence missing, failing or stale (run kbv spec-check)")
    f = e.dir / "spec" / "FROZEN.sha256"
    now = frozen_hashes(e)
    history = []
    if f.is_file():
        doc = json.loads(f.read_text(encoding="utf-8"))
        if doc["files"] == now:
            log("  already frozen; unchanged")
            return
        if change_request is None:
            raise ConfigError("frozen files changed: a change request is required "
                              "(kbv freeze <id> --change-request FILE; docs/06 §3, AGENTS.md §2 rule 5)")
        cr = _change_request(change_request)
        sd = (sc["details"].get("specdiff") or {}).get("against_frozen")
        if sd is None and doc["files"]["spec/spec.rs"] != now["spec/spec.rs"]:
            raise ConfigError("spec.rs changed but spec-check recorded no SPECDIFF against the frozen spec")
        if sd is not None and not sd["not_weaker"] and not cr.get("Weaker-accepted"):
            raise ConfigError(f"SPECDIFF did not prove the new spec not weaker ({sd['verdict']}): the change request "
                              "needs a `Weaker-accepted: <reason>` line from its human approver (docs/06 §3)")
        history = doc.get("history", []) + [{"previous": doc["files"], "date": cr["Date"], "reason": cr["Reason"],
                                             "approved_by": cr["Approved-by"],
                                             "specdiff": sd["verdict"] if sd else "spec.rs unchanged",
                                             "weaker_accepted": cr.get("Weaker-accepted")}]
    _write_frozen(e, now, history)
    if not history:
        ENT.set_stage(e.dir, "S3")
    log(f"  frozen: {', '.join(FROZEN_FILES)}" + (" (change request recorded)" if history else ""))


def status(cfg: Config, e: EB.Entry, log=print) -> None:
    man = tomllib.loads((e.dir / "manifest.toml").read_text(encoding="utf-8"))
    st = man["status"]
    stage = st.get("stage", "")
    log(f"  status: {st['value']}  stage: {stage}  claims: {st.get('claims') or '-'}")
    may_edit = {"S1": ["semantics.md"], "S2": ["spec/spec.rs", "spec/ref_exec.rs", "adapter.py", "task.toml", "audit corpora", "kernel interface scaffold (signatures/domain/imports/glue only)"],
                "S3": ["kernel/kernel.rs"],
                "S4": ["kernel/*.rs (ghost/proof code only)"], "S5": []}
    log(f"  you may edit: {', '.join(may_edit.get(stage, [])) or 'nothing (harness-owned stage)'}")
    for s in stages_of(e):
        doc = read_evidence(e, s)
        tag = "missing" if doc is None else ("STALE" if stale(cfg, e, s) else doc["result"])
        name = s
        log(f"  evidence {name:<18} {tag}")
    ok, why = frozen_ok(e)
    log(f"  freeze: {why}")
    log(f"  semantics review: {ENT.review_record(cfg, e.dir)['semantics']['detail']}")
    review = (R.read(e.dir) or {}).get("review") or {}
    for finding in review.get("findings", []):
        log(f"    reported finding {finding['id']}: {finding['claim']}")
    for item in st.get("open", []):
        log(f"  open: {item}")


def frozen_ok(e: EB.Entry) -> tuple[bool, str]:
    f = e.dir / "spec" / "FROZEN.sha256"
    if not f.is_file():
        return False, "not frozen"
    if json.loads(f.read_text(encoding="utf-8"))["files"] != frozen_hashes(e):
        return False, "frozen files changed without a change request"
    return True, "frozen"


def _entry_gates(cfg: Config, e: EB.Entry) -> list[str]:
    """The approval, freeze and TCB conditions of acceptance."""
    reasons = []
    sem = ENT.sem_check(cfg, e.dir)
    if sem:
        reasons.append(f"semantics gate: {'; '.join(sem)}")
    ok, why = frozen_ok(e)
    if not ok:
        reasons.append(why)
    if tcb.check(cfg):
        reasons.append("TCB changed")
    return reasons


def accept(cfg: Config, e: EB.Entry, log=print) -> str:
    parked = resource_park(e)
    if parked:
        log(f"  {e.dir.name}: IN-PROGRESS (resource park active; unpark/reassess before acceptance)")
        return "IN-PROGRESS"
    reasons = _entry_gates(cfg, e)
    blocked = []
    for s in ["verify", "spec_check", "gpu_test", "mutation", "v1_original"]:
        _check_evidence(cfg, e, s, reasons, blocked)
    _check_reproducible(cfg, e, reasons, blocked)
    man = tomllib.loads((e.dir / "manifest.toml").read_text(encoding="utf-8"))
    if reasons:
        man["status"].update({"value": "IN-PROGRESS", "claims": [], "open": reasons + blocked})
        verdict = "IN-PROGRESS"
    elif blocked:
        man["status"].update({"value": "INFRA-BLOCKED", "claims": [], "open": blocked})
        verdict = "INFRA-BLOCKED"
    else:
        from .adapters import load_adapter
        claim = load_adapter(e.dir).CLAIM
        man["status"].update({"value": "ACCEPTED", "stage": "S5", "claims": ["G0", "G1", claim],
                              "open": []})
        man["tcb"] = {"version": tcb.load(cfg)["version"], "toml_sha256": _sha(cfg.root / "TCB.toml")}
        verdict = "ACCEPTED"
    man["review"] = ENT.review_record(cfg, e.dir)
    ENT.write_manifest(e.dir, man)
    ENT.ledger(cfg)
    log(f"  {e.dir.name}: {verdict}")
    for r in reasons + blocked:
        log(f"    - {r}")
    return verdict


def _check_reproducible(cfg: Config, e: EB.Entry, reasons: list, blocked: list) -> None:
    """Evidence is necessary, not sufficient (docs/07 §4): accept re-runs Verus and compares its verdicts with
    verify.json (a fabricated or edited verify.json is caught), and rebuilds the PTX and compares its hash with
    the one gpu_test ran (a GPU run on other PTX is caught)."""
    name = ""
    base = None
    doc = read_evidence(e, "verify")
    if doc is not None and doc["result"] == PASS:
        base = V.build_base(cfg, log=lambda *_: None)
        now = {k: (r.ok, r.verified) for k, r in EB.verify(cfg, e, base)}
        rec = {k: (v["errors"] == 0, v["verified"]) for k, v in doc["details"]["crates"].items()}
        if now != rec:
            reasons.append(f"{name}verify.json does not reproduce: Verus now gives {now}, the evidence says {rec}")
    gt = read_evidence(e, "gpu_test")
    if gt is not None and gt["result"] == PASS:
        ok, why = device.available(cfg)
        if not ok:
            blocked.append(f"{name}gpu_test: cannot rebuild the PTX to check it ({why})")
        else:
            try:
                built = _sha(EB.build_device(cfg, e, base=base).ptx)
            except (ConfigError, OSError, RuntimeError) as err:
                # A stale/changed public contract is itself a concrete reason
                # to refuse acceptance. Preserve that finding as a failed
                # acceptance result instead of aborting the harness command.
                reasons.append(f"{name}gpu_test: cannot reproduce the recorded build ({err})")
                return
            if built != gt["details"].get("ptx_sha256"):
                reasons.append(f"{name}gpu_test ran PTX {gt['details'].get('ptx_sha256')}, the sources build {built}")


def _check_evidence(cfg: Config, e: EB.Entry, stage: str, reasons: list, blocked: list) -> None:
    doc = read_evidence(e, stage)
    name = stage
    if doc is None:
        reasons.append(f"{name}: missing")
    elif stale(cfg, e, stage):
        reasons.append(f"{name}: stale")
    elif doc["result"] == BLOCKED:
        blocked.append(f"{name}: {doc['details'].get('reason', '')}")
    elif doc["result"] != PASS:
        reasons.append(f"{name}: {doc['result']}")
    elif stage == "gpu_test" and (doc["details"].get("sanitizer") or {}).get("result") != PASS:
        san = doc["details"].get("sanitizer") or {"result": "not run", "reason": "no sanitizer record"}
        (blocked if san["result"] in (BLOCKED, "not run") else reasons).append(
            f"{name}: compute-sanitizer {san['result']} ({san.get('reason', '')})")


def _isolated_evidence_stage(cfg, e, stage, *, exhaustive=False):
    """Use a fresh CUDA/Python process, keeping allocator caches between stages out of the result."""
    command = {"spec_check":"spec-check", "verify":"verify-entry", "gpu_test":"test",
               "mutation":"mutate", "v1_original":"v1"}[stage]
    args = [sys.executable, "-m", "kbv", command, str(e.id)]
    if stage == "gpu_test" and exhaustive:
        args.append("--exhaustive")
    path = evidence_file(e, stage)
    before = path.read_bytes() if path.is_file() else None
    before_time = path.stat().st_mtime_ns if path.is_file() else None
    child = subprocess.run(args, cwd=cfg.root, capture_output=True, text=True)
    doc = read_evidence(e, stage)
    unchanged = (before == (path.read_bytes() if path.is_file() else None)
                 and before_time == (path.stat().st_mtime_ns if path.is_file() else None))
    if (doc is None or stale(cfg, e, stage)
            or child.returncode not in (0, 1, 2)
            or doc.get("details", {}).get("stage_complete") is False
            or (child.returncode != 0 and (unchanged or doc["result"] == PASS))
            or (child.returncode == 0 and doc["result"] != PASS)):
        write_evidence(cfg, e, stage, FAIL, {
            "reason":"isolated stage failed to produce a consistent current result",
            "exit_code":child.returncode, "output":(child.stdout + child.stderr)[-8000:],
            "previous_evidence":doc})
        return FAIL
    return doc["result"]


def regenerate(cfg: Config, log=print, *, checks_only=False, isolated=False) -> bool:
    """Run every evidence stage for every entry (after a TCB change, evidence of all entries is stale)."""
    with V.base_session(cfg):
        return _regenerate(cfg, log, checks_only=checks_only, isolated=isolated)


def _regenerate(cfg: Config, log=print, *, checks_only=False, isolated=False) -> bool:
    from . import adapters as A
    ok = True
    quiet = lambda *_: None
    for e in EB.entries(cfg):
        parked = resource_park(e)
        if parked:
            if parked["sources"].get("provenance/reference.py") != _sha(e.dir / "provenance/reference.py"):
                log(f"{e.dir.name}: resource assessment stale; explicit reassessment required")
                ok = False
                continue
            p = parked["details"]
            park(cfg, e, p["required_bytes"], p["available_bytes"], p["reason"], log=quiet)
            log(f"{e.dir.name}: resource-parked; checks not rerun, no acceptance claim")
            continue
        if not e.has_code():
            continue
        log(f"{e.dir.name}:")
        for name, fn in (("spec_check", lambda: spec_check(cfg, e, log=quiet)),
                         ("verify", lambda: run_verify(cfg, e, log=quiet)),
                         ("gpu_test", lambda: gpu_test(cfg, e, exhaustive=bool(
                             getattr(A.load_adapter(e.dir), "EXHAUSTIVE_UNARY", False)), log=quiet)),
                         ("mutation", lambda: mutate(cfg, e, log=quiet)),
                         ("v1_original", lambda: v1(cfg, e, log=quiet))):
            try:
                res = (_isolated_evidence_stage(cfg, e, name, exhaustive=bool(
                    getattr(A.load_adapter(e.dir), "EXHAUSTIVE_UNARY", False))) if isolated else fn())
            except (ConfigError, RuntimeError, OSError) as exc:
                # A broken draft must stay visible without hiding later entries.
                res = FAIL
                write_evidence(cfg, e, name, res, {"reason": str(exc)})
            log(f"  {name}: {res}")
            ok &= res in (PASS, BLOCKED)
        if checks_only:
            log("  acceptance not requested; run kbv accept with the local review records")
            continue
        verdict = accept(cfg, e, log=quiet)
        log(f"  accept: {verdict}")
        ok &= verdict in ("ACCEPTED", BLOCKED)
    return ok
