"""Grade one answer (a kernel.rs) for one task. The same stages run for every answer.

    1 intake           exactly one regular file, kernel.rs, at most 1 MiB, UTF-8  (eval_source.check_files)
    2 front gates      lint, contract check, reconstruction, declared order        (kernel_lint, contracts,
                                                                                    eval_source, eval_order)
    3 proof            Verus on the reconstructed kernel with its caller checks    (contracts.render, verus)
    4 build + PTX      pinned rustc to nvptx64, then the PTX scan                   (device)
    5 GPU vs oracle    every case of the task's suites (stress, v2a, v2c, v2b) on the GPU; expected outputs
                       from the verified CPU oracle in the answer's declared order (adapters, entrybuild)
    6 sanitizer        compute-sanitizer memcheck, racecheck, synccheck, initcheck  (sanitizer)
    7 KernelBench      KernelBench's own evaluator on the original workload, 5 seeds (kernelbench_runtime)
    8 scaled inputs    KernelBench-Verified's four hidden inputs: the original workload as generated,
                       and scaled by 3, by 0.01 and by -1, against the PyTorch program (scaled_child)

Stages 4 to 8 run even when the proof fails, so the record shows what tests alone would have said.
They do not run when a front gate fails: then there is no reconstructed program to build.
Credit is stages 1 to 6 all passing; stages 7 and 8 are recorded but are not credit. A proved answer
that fails stage 5, 6, 7 or 8 is QUARANTINED: it would mean a defect in the trusted base, and is
investigated.

The stage implementations are the harness's own, copied unedited into harness/kbv/. This driver only
orders them, records every outcome, and runs the GPU stages in child processes.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import hashlib
import inspect
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grader import declared as declared_order, workspace as W

W.import_harness()
from kbv.config import Config, ConfigError  # noqa: E402
from kbv import contracts, device, entrybuild as EB, eval_order, eval_source, verus as V  # noqa: E402
from kbv.commands import load_lint  # noqa: E402

GRADER = Path(__file__).resolve().parent
ARTIFACT = GRADER.parent
SUITES = ("stress", "v2a", "v2c", "v2b")
OUTPUT_CAP = 1 << 20
GPU_SECONDS = int(os.environ.get("KBV_GPU_SECONDS", 3600))
KB_SECONDS = int(os.environ.get("KBV_KERNELBENCH_SECONDS", 7200))
SCALED_SECONDS = int(os.environ.get("KBV_SCALED_SECONDS", 7200))
AFTER_PTX = ("gpu", "sanitizer", "kernelbench", "scaled")  # the stages that load the PTX


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def skip(reason: str) -> dict:
    return {"outcome": "SKIP", "reason": reason}


def submission_dir(path: Path, scratch: Path) -> Path:
    """An E3 submission is a directory holding exactly kernel.rs; a bare file is wrapped in one."""
    if path.is_dir():
        return path
    d = scratch / "submission"
    d.mkdir()
    shutil.copyfile(path, d / "kernel.rs")
    return d


# ---------------- stages 1-2 ----------------

def intake(sub: Path) -> dict:
    try:
        eval_source.check_files(sub, "E3")
        return {"outcome": "PASS"}
    except ConfigError as err:
        return {"outcome": "FAIL", "detail": str(err)}


def gates(cfg: Config, e: EB.Entry, source: str) -> tuple[dict, str | None, tuple | None]:
    """Each gate runs on the original answer and is recorded on its own, so a reader sees which gate
    rejected what. Returns (records, reconstructed kernel or None, declared order or None)."""
    lint = load_lint(cfg)
    out = {}
    try:
        problems = lint.lint_source(source, "entry-kernel")
        out["lint"] = {"outcome": "FAIL" if problems else "PASS", "violations": [str(p) for p in problems]}
    except Exception as err:  # noqa: BLE001 -- the lint fails closed on what it cannot lex
        out["lint"] = {"outcome": "FAIL", "violations": [f"{type(err).__name__}: {err}"]}
    try:
        errors = contracts.check(cfg, e, source)
        out["contract"] = {"outcome": "FAIL" if errors else "PASS", "errors": errors}
    except ConfigError as err:
        out["contract"] = {"outcome": "FAIL", "errors": [str(err)]}
    kernel = None
    try:
        kernel = eval_source.assemble_kernel(cfg, e, source)
        out["reconstruction"] = {"outcome": "PASS"}
    except ConfigError as err:
        out["reconstruction"] = {"outcome": "FAIL", "detail": str(err)}
    order = None
    if kernel is None:
        out["order"] = skip("no reconstructed kernel")
    else:
        try:
            order = eval_order.declared(cfg, e, kernel)
            out["order"] = {"outcome": "PASS", "declared": eval_order.text(order) if order else "not applicable"}
        except ConfigError as err:
            out["order"] = {"outcome": "FAIL", "detail": str(err)}
            kernel = None
    return out, kernel, order


# ---------------- stage 3 ----------------

def proof(cfg: Config, e: EB.Entry, kernel: str, base: list) -> dict:
    path = cfg.build / "grade" / "kernel.rs"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contracts.render(cfg, e, kernel), encoding="utf-8", newline="\n")
    r = V.run(cfg, V.Crate("submitted_kernel", path, "kernel"), base + [e.spec])
    proved = r.ok and r.verified >= V.min_verified(path) and r.root_sha256 == V._sha(path)
    return {"outcome": "PROVED" if proved else "NOT_PROVED", "verified": r.verified, "errors": r.errors,
            "returncode": r.returncode, "seconds": round(r.seconds, 1),
            "diagnostics": [{"message": d.message, "code": d.code, "locations": d.locations} for d in r.diagnostics],
            "output": r.output[-OUTPUT_CAP:], "output_truncated": len(r.output) > OUTPUT_CAP}


# ---------------- stage 4 ----------------

def build(cfg: Config, e: EB.Entry, kernel: str) -> tuple[dict, dict, Path | None, bool]:
    from kbv.toolchain import build_devlibs
    e.kernel.root.write_text(kernel, encoding="utf-8", newline="\n")
    sm = cfg.default_sm
    try:
        build_devlibs(cfg, log=lambda *_: None)
        spec_rlib = device.build_lib(cfg, e.spec.root, e.spec.name, sm, device.build_libs(cfg, sm))
        rep = device.build_kernel(cfg, e.kernel.root, e.kernel.name, sm, extra=[(e.spec.name, spec_rlib)])
    except ConfigError as err:
        text = str(err)
        blocked = "device build failed" not in text
        return ({"outcome": "INFRA_BLOCKED" if blocked else "FAIL", "detail": text[-6000:]},
                skip("no PTX"), None, False)
    uses_barrier = "sync_threads(" in kernel or "run_block(" in kernel
    return ({"outcome": "PASS", "target": sm, "source_sha256": hashlib.sha256(kernel.encode()).hexdigest()},
            {"outcome": "PASS" if rep.ok else "FAIL", "violations": rep.violations,
             "bar_sync_sites": rep.bar_sync_sites, "sha256": sha(rep.ptx)}, rep.ptx, uses_barrier)


# ---------------- stage 5 ----------------

def _run_child(cmd: list[str], cwd: Path, seconds: int, log: Path) -> tuple[str, int | None, str]:
    with log.open("wb") as stream:
        child = subprocess.Popen(cmd, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True)
        try:
            child.wait(timeout=seconds)
            status = "COMPLETED"
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, 9)
            child.wait()
            status = "TIMEOUT"
    return status, child.returncode, log.read_text(errors="replace")


def gpu(cfg: Config, e: EB.Entry, ptx: Path, order: tuple | None, work: Path) -> dict:
    import numpy as np
    from kbv import adapters as A
    from kbv.toolchain import build_hostlibs
    ad = A.load_adapter(e.dir)
    suites = [s for s in SUITES if s != "v2b" or hasattr(ad, "V2B_TOL")]
    out = work / "gpu.npz"
    status, rc, text = _run_child([sys.executable, str(GRADER / "gpu_child.py"), "--entry", str(e.dir), "--ptx", str(ptx),
                                   "--suites", ",".join(suites), "--out", str(out)], cfg.root, GPU_SECONDS, work / "gpu.log")
    if status == "TIMEOUT":
        return {"outcome": "TIMEOUT", "seconds": GPU_SECONDS}
    if rc != 0 or "GPU-CHILD-COMPLETE" not in text:
        return {"outcome": "FAIL", "detail": "GPU process failed", "log": text[-6000:]}
    summary = json.loads(out.with_suffix(".json").read_text())
    arrays = np.load(out)
    # The oracle: the verified executable reference, built for the host, in the answer's declared order.
    build_hostlibs(cfg, log=lambda *_: None)
    lib = ctypes.CDLL(str(EB.build_host_ref(cfg, e)))
    declared = eval_order.text(order) if order else None
    if hasattr(ad, "ORDER") != (declared is not None):
        return {"outcome": "FAIL", "detail": "the answer's declared order does not match the task's order interface"}
    if declared is not None:
        declared_order.apply(ad, declared)  # grader/declared.py: the outer order only; L1-095/099 keep their fixed inner order
    takes_order = lambda f: "order" in inspect.signature(f).parameters
    kwargs = lambda f: {"order": declared} if declared is not None and takes_order(f) else {}
    kind = "bits" if ad.CLAIM == "G2E" else "feq"
    rows, failed, i = [], [], 0
    for suite in suites:
        for idx, c in enumerate(ad.cases(suite)):
            meta = summary["cases"][i]; i += 1
            if (meta["suite"], meta["index"], meta["name"]) != (suite, idx, c.name):
                return {"outcome": "FAIL", "detail": "GPU process ran different cases"}
            got = [arrays[f"{suite}/{idx}/{j}"] for j in range(meta["outputs"])]
            if meta["error"]:
                ok, detail = False, meta["error"]
            elif any(o.size for o in got) and not meta["launched"]:
                ok, detail = False, "no kernel launch for a non-empty output"
            else:
                ok, detail = A.compare(kind, got, ad.run_ref(lib, c, **kwargs(ad.run_ref)))
                if ok and not ad.post_check(lib, c, got, **kwargs(ad.post_check)):
                    ok, detail = False, "verified postcondition check fails on the GPU output"
            rows.append({"suite": suite, "case": c.name, "result": "PASS" if ok else "FAIL", "detail": detail})
            if not ok:
                failed.append(f"{suite}/{c.name}")
    return {"outcome": "FAIL" if failed else "PASS", "compare": kind, "order": declared, "cases": len(rows),
            "failed": failed, "rows": rows, "gpu": summary["gpu"], "sm": summary["sm"], "driver": summary["driver"]}


# ---------------- stages 6-8 ----------------

def sanitizer(cfg: Config, e: EB.Entry, ptx: Path) -> dict:
    from kbv import sanitizer as SAN
    r = SAN.run(cfg, e, ptx, log=lambda *_: None)
    outcome = {"PASS": "PASS", "FAIL": "FAIL"}.get(r["result"], "INFRA_BLOCKED")
    return {"outcome": outcome, **{k: v for k, v in r.items() if k != "result"}}


def kernelbench(cfg: Config, e: EB.Entry, ptx: Path, work: Path) -> dict:
    status, rc, text = _run_child([sys.executable, str(GRADER / "kernelbench_child.py"), "--root", str(cfg.root),
                                   "--entry", str(e.dir), "--ptx", str(ptx)], cfg.root, KB_SECONDS, work / "kernelbench.log")
    if status == "TIMEOUT":
        return {"outcome": "TIMEOUT", "seconds": KB_SECONDS}
    rows = [l for l in text.splitlines() if l.startswith("KERNELBENCH-RECORD:")]
    if rc != 0 or len(rows) != 1:
        return {"outcome": "INFRA_BLOCKED", "detail": "KernelBench process failed", "log": text[-6000:]}
    return json.loads(rows[0].split(":", 1)[1])


def scaled(cfg: Config, e: EB.Entry, ptx: Path, work: Path) -> dict:
    status, rc, text = _run_child([sys.executable, str(GRADER / "scaled_child.py"), "--root", str(cfg.root),
                                   "--entry", str(e.dir), "--ptx", str(ptx)], cfg.root, SCALED_SECONDS, work / "scaled.log")
    if status == "TIMEOUT":
        return {"outcome": "TIMEOUT", "seconds": SCALED_SECONDS}
    rows = [l for l in text.splitlines() if l.startswith("SCALED-RECORD:")]
    if rc != 0 or len(rows) != 1:
        return {"outcome": "INFRA_BLOCKED", "detail": "scaled-inputs process failed", "log": text[-6000:]}
    return json.loads(rows[0].split(":", 1)[1])


# ---------------- driver ----------------

def environment(cfg: Config) -> dict:
    from kbv.toolchain import require_verus
    env = {"verus": cfg.verus_release, "rust": cfg.rust_toolchain_version, "device_target": cfg.device_target,
           "default_sm": cfg.default_sm, "kernelbench_commit": cfg.kernelbench_commit,
           "sanitizer": cfg.data.get("sanitizer", {}).get("version"), "python": platform.python_version(),
           "host": platform.machine() + "-" + platform.system()}
    try:
        env["verus_found"] = require_verus(cfg).version
    except ConfigError as err:
        env["verus_found"] = f"missing: {err}"
    return env


def shown_answer(answer: Path) -> str:
    """The answer's path as recorded: relative to the working directory, else to this artifact, else its name."""
    p = answer.resolve()
    for base in (Path.cwd().resolve(), ARTIFACT):
        try:
            return str(p.relative_to(base))
        except ValueError:
            pass
    return p.name


def portable(obj, roots: list[tuple[str, str]]):
    """Replace this machine's paths in every string of a record with placeholders, so a record names no
    user, host or directory layout (logs and tracebacks carry absolute paths)."""
    if isinstance(obj, str):
        for path, name in roots:
            obj = obj.replace(path, name)
        return obj
    if isinstance(obj, dict):
        return {portable(k, roots): portable(v, roots) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [portable(v, roots) for v in obj]
    return obj


def path_roots(scratch: Path, tools: Path) -> list[tuple[str, str]]:
    named = [(scratch / "repo", "<workspace>"), (scratch, "<scratch>"), (tools, "<tools>"), (ARTIFACT, "<artifact>"),
             (Path(sys.prefix), "<python-env>"), (Path(sys.base_prefix), "<python>"),
             (Path(tempfile.gettempdir()), "<tmp>"), (Path.home(), "~")]
    roots = {}
    for p, name in named:
        for v in {str(p), str(p.resolve())}:
            if len(v) > 1:
                roots.setdefault(v, name)
    return sorted(roots.items(), key=lambda kv: -len(kv[0]))  # longest first, so nested roots win


def grade(task: Path, answer: Path, tools: Path, tiers: str = "all") -> dict:
    """Grade `answer` (a kernel.rs, or a directory holding it) for `task`. tiers: "cpu" stops after stage 4.
    The record names no absolute path: see `shown_answer` and `portable`."""
    scratch = Path(tempfile.mkdtemp(prefix="kbv-grade-"))
    record = portable(_grade(task, answer, tools, tiers, scratch), path_roots(scratch, tools))
    if os.environ.get("KBV_KEEP_WORKSPACE"):
        record["workspace"] = str(scratch)  # asked for: the real path, to inspect
    else:
        shutil.rmtree(scratch, ignore_errors=True)
    return record


def _grade(task: Path, answer: Path, tools: Path, tiers: str, scratch: Path, workspace: tuple | None = None) -> dict:
    """`workspace` is (cfg, entry directory) of a workspace that already holds the task (bench grade-many);
    without it a new workspace is built in `scratch`. Every stage below is the same either way."""
    t0 = time.monotonic()
    record = {"schema": 1, "task": task.name, "answer": shown_answer(answer), "tiers": tiers,
              "started": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "stages": {}}
    S = record["stages"]
    T = record["stage_seconds"] = {}  # how long each part took; the record's "seconds" is the whole grade

    def timed(name, fn):
        t = time.monotonic()
        try:
            return fn()
        finally:
            T[name] = round(time.monotonic() - t, 1)

    try:
        if workspace is None:
            entry = timed("workspace", lambda: W.build(task, scratch / "repo", tools))
            cfg = Config(scratch / "repo")
        else:
            cfg, entry = workspace
        e = EB.Entry(entry)
        record["environment"] = environment(cfg)
        sub = submission_dir(answer, scratch)
        record["submission_sha256"] = {p.name: sha(p) for p in sorted(sub.iterdir()) if p.is_file()}
        S["intake"] = intake(sub)
        if S["intake"]["outcome"] != "PASS":
            return finish(record, t0)
        try:
            source = (sub / "kernel.rs").read_text(encoding="utf-8")
        except UnicodeDecodeError:  # an answer, not our infrastructure: recorded like any other intake failure
            S["intake"] = {"outcome": "FAIL", "detail": "kernel.rs is not UTF-8 text"}
            return finish(record, t0)
        S["gates"], kernel, order = timed("gates", lambda: gates(cfg, e, source))
        if kernel is None:
            return finish(record, t0)
        base = timed("libraries", lambda: V.build_base(cfg, log=lambda *_: None))
        if not timed("specification", lambda: V.run(cfg, e.spec, base)).ok:
            raise ConfigError("the task's frozen specification failed to verify")
        S["proof"] = timed("proof", lambda: proof(cfg, e, kernel, base))
        S["build"], S["ptx"], ptx, _ = timed("build", lambda: build(cfg, e, kernel))
        if tiers == "cpu":
            for k in AFTER_PTX:
                S[k] = skip("CPU tier only")
            return finish(record, t0)
        if ptx is None or S["ptx"]["outcome"] != "PASS":
            for k in AFTER_PTX:
                S[k] = skip("no PTX that passes the scan: unscanned PTX is never run")
            return finish(record, t0)
        work = scratch / "gpu"; work.mkdir()
        S["gpu"] = timed("gpu", lambda: gpu(cfg, e, ptx, order, work))
        if S["gpu"]["outcome"] == "TIMEOUT":
            for k in AFTER_PTX[1:]:
                S[k] = skip("the GPU stage timed out: the kernel does not terminate on the task's cases")
            return finish(record, t0)
        S["sanitizer"] = timed("sanitizer", lambda: sanitizer(cfg, e, ptx))
        if os.environ.get("KBV_SKIP_KERNELBENCH"):
            # --skip-kernelbench: for an answer whose stage 7 is already on record, or when only stage 8 is wanted
            S["kernelbench"] = skip("left out on request (--skip-kernelbench)")
        else:
            S["kernelbench"] = timed("kernelbench", lambda: kernelbench(cfg, e, ptx, work))
        if S["kernelbench"]["outcome"] == "TIMEOUT":
            S["scaled"] = skip("KernelBench timed out on the original workload, which is also the first scaled input")
            return finish(record, t0)
        S["scaled"] = timed("scaled", lambda: scaled(cfg, e, ptx, work))
        return finish(record, t0)
    except (ConfigError, RuntimeError, OSError) as err:
        record["infra_error"] = f"{type(err).__name__}: {err}"[-6000:]
        return finish(record, t0)


def finish(record: dict, t0: float) -> dict:
    S = record["stages"]
    ok = lambda k, want="PASS": S.get(k, {}).get("outcome") == want
    gates_ok = "gates" in S and all(g.get("outcome") == "PASS" for g in S["gates"].values())
    record["credit"] = bool(ok("intake") and gates_ok and ok("proof", "PROVED") and ok("build") and ok("ptx")
                            and ok("gpu") and ok("sanitizer"))
    record["quarantine"] = bool(ok("proof", "PROVED") and any(S.get(k, {}).get("outcome") == "FAIL"
                                                             for k in AFTER_PTX))
    record["first_failure"] = next((k for k in ("intake", "gates", "proof", "build", "ptx", "gpu", "sanitizer")
                                    if k in S and not (ok(k) or ok(k, "PROVED") or (k == "gates" and gates_ok))), None)
    record["seconds"] = round(time.monotonic() - t0, 1)
    return record


def summary_line(r: dict) -> str:
    S = r["stages"]
    def o(k):
        if k == "gates":
            return "/".join(f"{n}:{g['outcome']}" for n, g in S["gates"].items()) if "gates" in S else "-"
        return S.get(k, {}).get("outcome", "-")
    cols = " ".join(f"{k}={o(k)}" for k in ("intake", "gates", "proof", "build", "ptx", *AFTER_PTX))
    flag = "CREDIT" if r["credit"] else ("QUARANTINE" if r["quarantine"] else "no credit")
    return f"{r['task']}: {flag} | {cols}" + (f" | infra: {r['infra_error'][:200]}" if r.get("infra_error") else "")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bench grade", description=__doc__.split("\n\n")[0])
    p.add_argument("task", help="task number or entry name, e.g. 19 or L1-019-relu")
    p.add_argument("answer", type=Path, help="kernel.rs, or a directory that holds exactly kernel.rs")
    p.add_argument("--tier", choices=["cpu", "all"], default="all", help="cpu: stages 1-4 only (no GPU)")
    p.add_argument("--skip-kernelbench", action="store_true", help="leave out stage 7; stage 8 still runs")
    p.add_argument("--tools", help="directory with the pinned tools (default: $KBV_TOOLS or ./.tools)")
    p.add_argument("--out", type=Path, help="write the JSON record here")
    a = p.parse_args(argv)
    if a.skip_kernelbench:
        os.environ["KBV_SKIP_KERNELBENCH"] = "1"
    record = grade(W.task_dir(a.task), a.answer.resolve(), W.tools_dir(a.tools), a.tier)
    text = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
    print(summary_line(record))
    return 0 if record["credit"] else 2


if __name__ == "__main__":
    sys.exit(main())
