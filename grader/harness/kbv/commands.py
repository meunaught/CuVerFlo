"""Subcommands: check, model-test, verify, lint, build, tcb-check, tcb-update, import, ledger, kb-index."""
from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from . import cuda, device, entries, model, tcb
from . import entrybuild as EB
from . import stages as S
from . import verus as V
from .config import Config, ConfigError
from .toolchain import locate_verus


def kernel_files(cfg: Config) -> list[Path]:
    """Template kernel crate roots (entries are handled through kbv.entrybuild)."""
    return sorted((cfg.root / "templates" / "kernels").glob("*.rs"))


def code_entries(cfg: Config):
    return [e for e in EB.entries(cfg) if e.has_code()]


def crate_name(cfg: Config, f: Path) -> str:
    rel = f.resolve().relative_to(cfg.root).parts
    return (rel[1] if rel[0] == "entries" else f.stem).replace("-", "_").lower()


def load_lint(cfg: Config):
    spec = importlib.util.spec_from_file_location("kernel_lint", cfg.root / "lint" / "kernel_lint.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["kernel_lint"] = mod
    # Read the trusted source directly. SourceFileLoader.exec_module writes a
    # __pycache__ beside the source, mutating immutable evaluation packs, and
    # may read bytecode that is not part of their hashed source inventory.
    source = cfg.root / "lint" / "kernel_lint.py"
    exec(compile(source.read_bytes(), str(source), "exec"), mod.__dict__)
    return mod


# ---- steps: each returns (status, detail); status is PASS, FAIL or SKIP ----

def step_pytest(cfg: Config, path: str):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", path], cwd=cfg.root, capture_output=True, text=True)
    tail = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
    return ("PASS", tail) if r.returncode == 0 else ("FAIL", tail + "\n" + r.stdout[-3000:])


def step_tcb(cfg: Config):
    problems = tcb.check(cfg)
    return ("PASS", "trusted files match TCB.toml") if not problems else ("FAIL", "; ".join(problems))


def lint_files(cfg: Config) -> list[Path]:
    files = kernel_files(cfg)
    files += [cfg.root / "lib" / n / "src" / "lib.rs" for n in cfg.data.get("libs", {}).get("order", [])]
    for e in code_entries(cfg):
        files += [p for p in (e.spec.root, e.ref.root) if p.is_file()]
        files += [p for p in (e.kernel.root,) if p.is_file()]
    return files


def step_lint(cfg: Config):
    lint = load_lint(cfg)
    files = lint_files(cfg)
    bad = [f"{f.relative_to(cfg.root).as_posix()}: {v}" for f in files for v in lint.lint_file(f)]
    return ("PASS", f"{len(files)} file(s) clean") if not bad else ("FAIL", "\n".join(bad))


def step_model(cfg: Config):
    if locate_verus(cfg) is None:
        return "SKIP", "Verus not available (kbv toolchain fetch)"
    res = model.run_suite(cfg, log=lambda *_: None)
    bad = [f"{c.file}: {c.detail}" for c in res if not c.passed]
    return ("PASS", f"{len(res)} cases as expected") if not bad else ("FAIL", "\n".join(bad))


def step_verify(cfg: Config):
    if locate_verus(cfg) is None:
        return "SKIP", "Verus not available (kbv toolchain fetch)"
    base = V.build_base(cfg, log=lambda *_: None)
    bad, n = [], 0
    for f in kernel_files(cfg):
        r = V.run(cfg, V.Crate(crate_name(cfg, f), f, "kernel"), base)
        n += 1
        if not r.ok:
            bad.append(f"{f.relative_to(cfg.root).as_posix()}: {r.verified} verified, {r.errors} errors\n{r.output[-3000:]}")
    for e in code_entries(cfg):
        res = EB.verify(cfg, e, base)
        n += len(res)
        for kind, r in res:
            if not r.ok:
                bad.append(f"{e.dir.name} {kind}: {r.verified} verified, {r.errors} errors\n{r.output[-3000:]}")
    return ("PASS", f"{n} crate(s) verified") if not bad else ("FAIL", "\n".join(bad))


def step_device(cfg: Config):
    ok, why = device.available(cfg)
    if not ok:
        return "SKIP", why
    base = None
    bad, info = [], []
    reps = [(f.relative_to(cfg.root).as_posix(), device.build_kernel(cfg, f, crate_name(cfg, f))) for f in kernel_files(cfg)]
    for e in code_entries(cfg):
        missing = [str(p.relative_to(e.dir)) for p in (e.ref.root, e.kernel.root) if not p.is_file()]
        if missing:
            import tomllib
            status = tomllib.loads((e.dir / "manifest.toml").read_text(encoding="utf-8"))["status"]
            if status["value"] == "ACCEPTED":
                raise ConfigError(f"{e.dir.name}: accepted entry missing device-build sources: {missing}")
            info.append(f"{e.dir.name}: draft, device build not run (missing {', '.join(missing)})")
            continue
        if base is None:
            base = V.build_base(cfg, log=lambda *_: None)
        reps.append((e.dir.name, EB.build_device(cfg, e, base=base)))
    for name, rep in reps:
        info.append(f"{rep.ptx.name}: {rep.bar_sync_sites} bar.sync")
        if not rep.ok:
            bad.append(f"{name}:\n  " + "\n  ".join(rep.violations))
    return ("PASS", "; ".join(info)) if not bad else ("FAIL", "\n".join(bad))


STAGE_CMD = {"verify": "verify-entry", "spec_check": "spec-check", "gpu_test": "test", "mutation": "mutate",
             "v1_original": "v1"}


def step_evidence(cfg: Config):
    """Committed evidence must match the committed sources (otherwise it describes other code)."""
    problems, n = [], 0
    for e in EB.entries(cfg):
        if not e.has_code():
            continue
        for stage in S.stages_of(e):
            doc = S.read_evidence(e, stage)
            if doc is None:
                continue
            n += 1
            if S.stale(cfg, e, stage):
                rel = S.evidence_file(e, stage).relative_to(cfg.root).as_posix()
                problems.append(f"{rel} is stale: re-run `kbv {STAGE_CMD[stage]} {e.id}`")
        ok, why = S.frozen_ok(e)
        if (e.dir / "spec" / "FROZEN.sha256").is_file() and not ok:
            problems.append(f"{e.dir.name}: {why}")
    return ("PASS", f"{n} evidence file(s) current") if not problems else ("FAIL", "\n".join(problems))


def step_entries(cfg: Config):
    problems = entries.check_provenance(cfg)
    ledger_path = cfg.root / "ledger.csv"
    before = ledger_path.read_text(encoding="utf-8") if ledger_path.is_file() else None
    entries.ledger(cfg)
    after = ledger_path.read_text(encoding="utf-8")
    if before != after:
        if before is None:
            ledger_path.unlink()
        else:
            ledger_path.write_text(before, encoding="utf-8", newline="\n")
        problems.append("ledger.csv is out of date: run `kbv ledger` and commit it")
    n = len(list((cfg.root / "entries").glob("L1-*")))
    if problems:
        return "FAIL", "\n".join(problems)
    return "PASS", f"{n} entr{'y' if n == 1 else 'ies'}; provenance intact; ledger current"


def step_gpu(cfg: Config):
    ok, why = cuda.available()
    if not ok:
        return "SKIP", why
    ok, why = device.available(cfg)
    if not ok:
        return "SKIP", why
    with cuda.Gpu() as g:
        info = g.info()
    status, detail = step_pytest(cfg, "tests/gpu")
    return status, f"{info.name} ({info.sm}, driver {info.driver_version}): {detail}"


# (name, function, needs_gpu). `--require-all` fails on any SKIP except GPU steps; `--require-gpu` adds those.
STEPS = [
    ("harness unit tests", lambda c: step_pytest(c, "tests/harness"), False),
    ("lint self-tests", lambda c: step_pytest(c, "tests/lint"), False),
    ("TCB hashes", step_tcb, False),
    ("entries + ledger", step_entries, False),
    ("kernel lint", step_lint, False),
    ("model regression", step_model, False),
    ("verify kernels", step_verify, False),
    ("entry evidence current", step_evidence, False),
    ("device build + PTX scan", step_device, False),
    ("GPU tests", step_gpu, True),
]


def cmd_check(args, cfg):
    require_all = args.require_all or os.environ.get("KBV_REQUIRE_ALL") == "1"
    require_gpu = args.require_gpu or os.environ.get("KBV_REQUIRE_GPU") == "1"
    failed = 0
    for name, fn, needs_gpu in STEPS:
        try:
            status, detail = fn(cfg)
        except (ConfigError, RuntimeError) as e:
            status, detail = "FAIL", str(e)
        if status == "SKIP" and (require_gpu if needs_gpu else require_all):
            status, detail = "FAIL", f"skipped but required: {detail}"
        failed += status == "FAIL"
        first, *rest = detail.splitlines() or [""]
        print(f"[{status}] {name}: {first}", flush=True)
        for line in rest:
            print(f"        {line}")
    print("kbv check:", "FAILED" if failed else "OK")
    return 1 if failed else 0


def cmd_model_test(args, cfg):
    return 0 if all(c.passed for c in model.run_suite(cfg)) else 1


def cmd_lint(args, cfg):
    lint = load_lint(cfg)
    files = [Path(p) for p in args.files] or kernel_files(cfg)
    return lint.main([str(f) for f in files])


def cmd_verify(args, cfg):
    base = V.build_base(cfg)
    rc = 0
    for f in [Path(p).resolve() for p in args.files] or kernel_files(cfg):
        r = V.run(cfg, V.Crate(crate_name(cfg, f), f, "kernel"), base)
        print(f"{f.relative_to(cfg.root).as_posix()}: {'OK' if r.ok else 'FAIL'} "
              f"({r.verified} verified, {r.errors} errors, {r.seconds:.1f}s)")
        if not r.ok:
            print(r.output[-4000:])
            rc = 1
    return rc


def cmd_build(args, cfg):
    rc = 0
    for f in [Path(p).resolve() for p in args.files] or kernel_files(cfg):
        rep = device.build_kernel(cfg, f, crate_name(cfg, f), args.sm)
        print(f"{rep.ptx.relative_to(cfg.root).as_posix()}: {'OK' if rep.ok else 'FAIL'} ({rep.bar_sync_sites} bar.sync)")
        for v in rep.violations:
            print(f"    {v}")
        rc |= not rep.ok
    return rc


def cmd_tcb_check(args, cfg):
    problems = tcb.check(cfg)
    for p in problems:
        print(p)
    print("TCB intact" if not problems else "TCB CHANGED: follow AGENTS.md §5, then `kbv tcb-update`")
    return 1 if problems else 0


def cmd_tcb_update(args, cfg):
    files = tcb.update(cfg)
    print(f"TCB.toml updated ({len(files)} files). This is a TCB change: follow AGENTS.md §5.")
    return 0


def cmd_import(args, cfg):
    for tid in args.ids:
        entries.import_task(cfg, tid)
    entries.ledger(cfg)
    return 0


def cmd_sem_check(args, cfg):
    d = entries.entry_dir(cfg, args.id)
    if d is None:
        raise ConfigError(f"task {args.id} is not imported (kbv import {args.id})")
    problems = entries.sem_check(cfg, d, draft=args.draft)
    for p in problems:
        print(f"  - {p}")
    if problems:
        print(f"{d.name}: stage S1 NOT complete" + (" (draft)" if args.draft else ""))
        return 1
    if args.draft:
        print(f"{d.name}: semantics record complete; request its review (kbv review request {args.id} --by WHO)")
        return 0
    man_stage = entries.tomllib.loads((d / "manifest.toml").read_text(encoding="utf-8"))["status"].get("stage")
    if man_stage == "S1":
        entries.set_stage(d, "S2")
        entries.ledger(cfg)
    print(f"{d.name}: semantics record complete and reviewed; stage S2")
    return 0


def cmd_review(args, cfg):
    """Request or record the entry's single independent semantics review."""
    from . import reviews as R
    d = entries.entry_dir(cfg, args.id)
    if d is None:
        raise ConfigError(f"task {args.id} is not imported (kbv import {args.id})")
    if args.action == "request":
        problems = entries.sem_check(cfg, d, draft=True)
        if problems:
            raise ConfigError("semantics record incomplete:\n  - " + "\n  - ".join(problems))
        r = R.request(cfg, d, args.by)
        print(f"{d.name}: semantics review requested ({len(r['requested']['digest'])} files)")
        print(f"  next: an independent reviewer follows .claude/skills/review-kb-verus-entry/SKILL.md "
              f"and runs kbv review record {args.id} --report FILE")
    else:
        r = R.record(cfg, d, Path(args.report))
        rv = r["review"]
        print(f"{d.name}: semantics review recorded ({rv['reviewer']['kind']}: {rv['reviewer']['name']})")
        print(f"review verdict: {rv['verdict'].upper()}")
        for finding in rv["findings"]:
            print(f"  finding {finding['id']}: {finding['claim']}")
        if rv["findings"]:
            print("  next: constructor fixes valid findings before construction; no rereview")
    entries.write_review_record(cfg, d)
    entries.ledger(cfg)
    return 0 if args.action == "request" or r["review"]["verdict"] == "approved" else 1


def cmd_ledger(args, cfg):
    print(entries.ledger(cfg).relative_to(cfg.root).as_posix(), "rebuilt")
    return 0


def cmd_kb_index(args, cfg):
    print(entries.refresh_index(cfg).relative_to(cfg.root).as_posix(), "regenerated")
    return 0


def _entry(cfg: Config, tid: int, *, require_code=True) -> EB.Entry:
    d = entries.entry_dir(cfg, tid)
    if d is None:
        raise ConfigError(f"task {tid} is not imported (kbv import {tid})")
    e = EB.Entry(d)
    if require_code and not e.has_code():
        raise ConfigError(f"{d.name} has no spec/spec.rs yet")
    return e


def _stage(fn, *, require_code=True):
    def run(args, cfg):
        if getattr(args, "all", False):  # `kbv v1 --all`: every entry with code (docs/runbooks/v1-cuda.md)
            if args.id is not None:
                raise ConfigError("give a task id or --all, not both")
            results = {}
            for e in code_entries(cfg):
                print(f"{e.dir.name}:")
                results[e.dir.name] = fn(cfg, e, args)
            print("summary: " + ", ".join(f"{k.split('-', 2)[0]}-{k.split('-', 2)[1]} {v}" for k, v in results.items()))
            return 0 if all(r == S.PASS for r in results.values()) else 1
        if args.id is None:
            raise ConfigError("a task id is required")
        e = _entry(cfg, args.id, require_code=require_code)
        print(f"{e.dir.name}:")
        res = fn(cfg, e, args)
        return 0 if res in (S.PASS, "ACCEPTED", None) else 1
    return run


class _Tee:
    """Writes to the console and keeps a copy (the attempt's diagnostic)."""

    def __init__(self, out):
        self.out, self.buf = out, io.StringIO()

    def write(self, s):
        self.buf.write(s)
        return self.out.write(s)

    def flush(self):
        self.out.flush()

    def __getattr__(self, name):
        return getattr(self.out, name)


def _entry_of_args(args, cfg):
    return entries.entry_dir(cfg, args.id) if getattr(args, "id", None) is not None else None


def _entry_of_files(args, cfg):
    """The one entry whose files a `lint`/`verify`/`build` invocation names (None if none, or several)."""
    base = (cfg.root / "entries").resolve()
    dirs = set()
    for f in getattr(args, "files", None) or []:
        try:
            dirs.add(Path(f).resolve().relative_to(base).parts[0])
        except (ValueError, IndexError):
            continue
    return cfg.root / "entries" / dirs.pop() if len(dirs) == 1 else None


def _recorded(name: str, fn, locate=_entry_of_args):
    """A command on an entry inside an open construction trial (harness/kbv/trials.py, docs/06 §3): the budget is
    checked first (a refused command exits 3: stop and report), and every attempt is appended to the trial's log
    with its output (stdout, stderr and any error)."""
    def run(args, cfg):
        from . import trials as T
        d = locate(args, cfg)
        if d is None or not d.is_dir() or T.active(d) is None:
            return fn(args, cfg)
        why = T.check_budget(cfg, d, name)
        if why:
            T.exhausted(cfg, d, name, why)
            print(f"{d.name}: stage {name} refused: {why}. Stop and report.")
            return 3
        out_tee, err_tee, t0, rc, error = _Tee(sys.stdout), _Tee(sys.stderr), time.monotonic(), 1, ""
        old_out, old_err, sys.stdout, sys.stderr = sys.stdout, sys.stderr, out_tee, err_tee
        try:
            rc = fn(args, cfg)
            return rc
        except BaseException as exc:
            error = f"error: {exc}"
            raise
        finally:
            sys.stdout, sys.stderr = old_out, old_err
            out = "\n".join([out_tee.buf.getvalue(), err_tee.buf.getvalue(), error])
            verdict = re.search(r"^review verdict: (\S+)$", out, flags=re.M)  # a review's result is its verdict
            result = verdict.group(1) if verdict else                 "PASS" if rc == 0 else "INFRA-BLOCKED" if "INFRA-BLOCKED" in out else "FAIL"
            T.record(cfg, d, name, result, out, time.monotonic() - t0)
    return run


def cmd_trial(args, cfg):
    """kbv trial start|end|report (docs/06 §3)."""
    from . import trials as T
    if args.action == "report":
        rows = T.all_summaries(cfg)
        if args.json:
            print(json.dumps(rows, indent=1))
            return 0
        for r in rows:
            print(f"{r['entry']} trial {r['trial']} ({r['agent']}, {r['model']}): "
                  f"{'open' if r['open'] else 'closed'}, {r['attempts']} attempts, wall {r['wall_minutes']} min, "
                  f"tokens {r['tokens']}, human {r['human_minutes']} min, interventions {r['interventions']}"
                  + (f", budget exhausted at {', '.join(r['budget_exhausted'])}" if r["budget_exhausted"] else ""))
            for s, v in r["per_stage"].items():
                print(f"    {s}: {v['attempts']} attempt(s), {v['seconds']} s, {'passed' if v['passed'] else 'not passed'}")
        if not rows:
            print("no trials recorded")
        return 0
    if args.id is None:
        raise ConfigError(f"kbv trial {args.action} needs a task id")
    d = entries.entry_dir(cfg, args.id)
    if d is None:
        raise ConfigError(f"task {args.id} is not imported (kbv import {args.id})")
    if args.action == "start":
        if not (args.trial and args.model):
            raise ConfigError("kbv trial start needs --trial and --model")
        T.start(cfg, d, args.trial, args.model, args.agent)
    else:
        T.end(cfg, d, args.tokens, args.human_minutes, args.interventions, args.notes)
    return 0


def register_stages(sub):
    p = sub.add_parser("park", help="record a necessary-memory assessment without an acceptance claim")
    p.add_argument("id", type=int)
    p.add_argument("--required-bytes", type=int, required=True)
    p.add_argument("--available-bytes", type=int, required=True)
    p.add_argument("--reason", required=True)
    p.set_defaults(fn=_recorded("park", _stage(lambda cfg,e,a: S.park(cfg,e,a.required_bytes,a.available_bytes,a.reason), require_code=False)))
    p = sub.add_parser("unpark", help="clear a resource park; normal acceptance gates remain required")
    p.add_argument("id", type=int)
    p.add_argument("--reason", required=True)
    p.set_defaults(fn=_recorded("unpark", _stage(lambda cfg,e,a: S.unpark(cfg,e,a.reason), require_code=False)))
    stages = [
        ("verify-entry", "verify the entry's spec, reference and kernel crates + lint (evidence/verify.json)",
         lambda cfg, e, a: S.run_verify(cfg, e)),
        ("spec-check", "stage S2: V2 against PyTorch and V3 formal relations (evidence/spec_check.json)",
         lambda cfg, e, a: S.spec_check(cfg, e)),
        ("test", "device build, PTX scan, GPU vs verified reference (evidence/gpu_test.json)",
         lambda cfg, e, a: S.gpu_test(cfg, e, exhaustive=a.exhaustive)),
        ("mutate", "program mutants must be rejected by Verus or the lint (evidence/mutation.json)",
         lambda cfg, e, a: S.mutate(cfg, e)),
        ("v1", "original workload with the recorded pinned KernelBench evaluator (evidence/v1_original.json)",
         lambda cfg, e, a: S.v1(cfg, e)),
        ("freeze", "freeze spec, reference and adapter after S1 approval and a passing spec-check",
         lambda cfg, e, a: S.freeze(cfg, e, Path(a.change_request) if a.change_request else None)),
        ("accept", "check every requirement and set the entry status", lambda cfg, e, a: S.accept(cfg, e)),
    ]
    for name, help_, fn in stages:
        p = sub.add_parser(name, help=help_)
        if name == "v1":
            p.add_argument("id", type=int, nargs="?", default=None)
            p.add_argument("--all", action="store_true", help="every entry with code")
        else:
            p.add_argument("id", type=int)
        if name == "test":
            p.add_argument("--exhaustive", action="store_true", help="also test all 2^32 inputs (unary kernels)")
        if name == "freeze":
            p.add_argument("--change-request", default=None,
                           help="file with Reason/Approved-by/Date (and Weaker-accepted if SPECDIFF is not not-weaker)")
        p.set_defaults(fn=_recorded(name, _stage(fn)))
    p = sub.add_parser("_sanitize-run", help="(internal) the process compute-sanitizer runs for `kbv test`")
    p.add_argument("id", type=int)
    p.add_argument("--ptx", type=Path, required=True)
    p.add_argument("--sha256", required=True)

    def _sanitize_run(args, cfg):
        from . import sanitizer as SAN
        return SAN.sanitize_run(cfg, _entry(cfg, args.id), args.ptx, args.sha256)
    p.set_defaults(fn=_sanitize_run)
    p = sub.add_parser("trial", help="construction trials: start, end, report (attempts and costs, docs/06 §3)")
    p.add_argument("action", choices=["start", "end", "report"])
    p.add_argument("id", type=int, nargs="?", default=None)
    p.add_argument("--trial", default=None, help="trial id (start)")
    p.add_argument("--model", default=None, help="model or person constructing the entry (start)")
    p.add_argument("--agent", default="agent", help="agent, human, or agent+human (start)")
    p.add_argument("--tokens", type=int, default=None, help="tokens used, if known (end)")
    p.add_argument("--human-minutes", type=int, default=0, help="human minutes spent (end)")
    p.add_argument("--interventions", type=int, default=0, help="human interventions (end)")
    p.add_argument("--notes", default="", help="free text: interventions, V2 defects found (end)")
    p.add_argument("--json", action="store_true", help="machine-readable report")
    p.set_defaults(fn=cmd_trial)
    p = sub.add_parser("status", help="stage, status, evidence and editable files of an entry")
    p.add_argument("id", type=int)

    def _status(args, cfg):
        d = entries.entry_dir(cfg, args.id)
        if d is None:
            raise ConfigError(f"task {args.id} is not imported (kbv import {args.id})")
        print(f"{d.name}:")
        S.status(cfg, EB.Entry(d))
        return 0
    p.set_defaults(fn=_status)


def cmd_specdiff(args, cfg):
    """Compare two task specs (docs/07 §2): prints the verdict and the obligations as JSON."""
    import json
    from . import specdiff as SD
    r = SD.compare(cfg, Path(args.old).read_text(encoding="utf-8"), Path(args.new).read_text(encoding="utf-8"),
                   cfg.build / "specdiff" / "cli")
    print(json.dumps(r.as_dict(), indent=1))
    return 0 if r.not_weaker else 1


def cmd_heldout(args, cfg):
    """Held-out program mutants (release job only; docs/07 §3). Needs the secret seed in KBV_HELDOUT_SEED."""
    from . import heldout as H
    secret = H.secret_from_env()
    if secret is None:
        print(f"kbv: held-out mutants run only in the release job: {H.SEED_ENV} (a repository secret) is not set")
        return 2
    bad = 0
    for e in code_entries(cfg):
        if args.id is not None and e.id != args.id:
            continue
        print(f"{e.dir.name}:")
        rep = H.run(cfg, e, secret, args.count)
        print(f"  held-out: {rep['count']} generated, {rep['killed']} killed, {len(rep['survived'])} survived")
        bad += len(rep["survived"])
    return 1 if bad else 0


def cmd_g0a(args, cfg):
    """Gate G0a (docs/10): run the candidate toolchain ([verus.candidate]) through the checks this machine can run,
    and record the result in build/candidate/g0a.json. It never changes the pin (docs/01 §4 D8). The candidate
    Verus is downloaded only with --fetch."""
    import datetime as _dt
    import json
    from . import toolchain as TC
    os.environ["KBV_TOOLCHAIN"] = "candidate"
    cand = Config(cfg.root)
    rows: list[tuple[str, str, str]] = []

    def done() -> int:
        cand.build.mkdir(parents=True, exist_ok=True)
        rep = {"date": _dt.date.today().isoformat(), "candidate": cand.verus_release,
               "rust_toolchain": cand.rust_toolchain_version, "sm": cand.default_sm,
               "pinned": cfg.data["verus"]["release"],
               "steps": [{"step": n, "status": s, "detail": d} for n, s, d in rows]}
        (cand.build / "g0a.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
        for n, s, d in rows:
            print(f"[{s}] {n}: {d.splitlines()[0] if d else ''}")
        failed = any(s == "FAIL" for _, s, _ in rows)
        blocked = any(s in ("SKIP", "INFRA-BLOCKED") for _, s, _ in rows)
        print(f"G0a on the candidate {cand.verus_release} (rustc {cand.rust_toolchain_version}, {cand.default_sm}): "
              + ("FAILED" if failed else "INCOMPLETE (INFRA-BLOCKED steps)" if blocked else "PASSED")
              + f"; the pin stays {cfg.data['verus']['release']} until the gate passes (docs/01 §4 D8)")
        return 1 if failed else 2 if blocked else 0

    if TC.locate_verus(cand) is None:
        if not args.fetch:
            rows.append(("candidate Verus", "INFRA-BLOCKED",
                         f"{cand.verus_release} not in .tools/: `kbv g0a --fetch` downloads it (SHA-256 checked)"))
            return done()
        TC.fetch_verus(cand)
    v = TC.require_verus(cand)
    rows.append(("candidate Verus", "PASS", f"{v.version} (rustc {v.rust_toolchain})"))
    ok, why = TC.rust_available(v.rust_toolchain, cand.device_target)
    if not ok:
        rows.append(("rust toolchain", "INFRA-BLOCKED", why))
        return done()
    for name, fn in (("device libraries", lambda: TC.build_devlibs(cand, log=lambda *_: None)),
                     ("host libraries", lambda: TC.build_hostlibs(cand, log=lambda *_: None))):
        try:
            fn()
            rows.append((name, "PASS", "built"))
        except (ConfigError, RuntimeError, OSError) as err:
            rows.append((name, "FAIL", str(err)))
    for name, fn, needs_gpu in STEPS:
        if name in ("harness unit tests", "lint self-tests", "TCB hashes", "entries + ledger", "entry evidence current"):
            continue  # independent of the toolchain (the evidence is the pinned toolchain's)
        if needs_gpu:
            gok, gwhy = cuda.available()
            if gok:
                with cuda.Gpu() as g:
                    sm = g.info().sm
                if int(sm.split("_")[1]) < int(cand.default_sm.split("_")[1]):
                    rows.append((name, "INFRA-BLOCKED", f"needs an {cand.default_sm}+ GPU; this machine has {sm}"))
                    continue
            else:
                rows.append((name, "INFRA-BLOCKED", gwhy))
                continue
        try:
            status, detail = fn(cand)
        except (ConfigError, RuntimeError, OSError) as err:
            status, detail = "FAIL", str(err)
        rows.append((name, status, detail))
    from . import sanitizer as SAN
    exe = SAN.locate(cand)
    rows.append(("compute-sanitizer", "PASS" if exe else "INFRA-BLOCKED",
                 exe or "not found (CUDA toolkit; run on the sm_80 machine with `kbv test`)"))
    return done()


def cmd_rederive(args, cfg):
    stages = "verify, mutate" if args.proof_only else "verify, CUDA spec-check, mutate"
    print(f"re-deriving recorded results ({stages}):")
    return 0 if S.rederive(cfg, proof_only=args.proof_only) else 1


def register(sub):
    from . import evaluate
    evaluate.register(sub)
    register_stages(sub)
    p = sub.add_parser("contract", help="capture/check the public launch/domain scaffold")
    p.add_argument("action", choices=["capture", "check", "bind-literals"])
    p.add_argument("id", type=int)
    def contract_command(args, cfg):
        from . import contracts
        e = _entry(cfg, args.id)
        if args.action == "bind-literals":
            contracts.bind_literals(cfg, e)
            print("Literal-bearing scaffold updated; validate and freeze the interface before acceptance.")
            return 0
        if args.action == "capture":
            contracts.capture(cfg, e)
            print("Scaffold captured; validate and freeze the interface before acceptance.")
            return 0
        errors = contracts.check(cfg, e)
        print("\n".join(errors) if errors else "Public scaffold matches")
        return 1 if errors else 0
    p.set_defaults(fn=_recorded("contract", contract_command))
    regen = sub.add_parser("regenerate", help="run every evidence stage for every entry (needed after a TCB change)")
    regen.add_argument("--checks-only", action="store_true", help="generate check records without accepting entries; acceptance still requires every gate")
    regen.add_argument("--isolated-stages", action="store_true", help="run each evidence stage in a fresh process to release CUDA allocations and caches between stages")
    regen.set_defaults(fn=lambda a, c: 0 if S.regenerate(c, checks_only=a.checks_only, isolated=a.isolated_stages) else 1)
    p = sub.add_parser("rederive", help="re-run verify/spec-check/mutate; fail if committed results differ")
    p.add_argument("--proof-only", action="store_true", help="reproduce verify/mutate only (CI without CUDA)")
    p.set_defaults(fn=cmd_rederive)
    p = sub.add_parser("heldout", help="held-out program mutants with the secret seed (release job only)")
    p.add_argument("--id", type=int, default=None)
    p.add_argument("--count", type=int, default=12, help="mutants per kernel")
    p.set_defaults(fn=cmd_heldout)
    p = sub.add_parser("g0a", help="gate G0a: the candidate toolchain ([verus.candidate]) on this machine")
    p.add_argument("--fetch", action="store_true", help="download the candidate Verus release first")
    p.set_defaults(fn=cmd_g0a)
    p = sub.add_parser("specdiff", help="compare a spec with its predecessor (A1/A2/B1/B2); exit 0 iff not weaker")
    p.add_argument("old")
    p.add_argument("new")
    p.set_defaults(fn=cmd_specdiff)
    p = sub.add_parser("check", help="run every quality gate this machine can run")
    p.add_argument("--require-all", action="store_true", help="treat skipped non-GPU steps as failures (CI)")
    p.add_argument("--require-gpu", action="store_true", help="treat a skipped GPU step as a failure")
    p.set_defaults(fn=cmd_check)
    sub.add_parser("model-test", help="run the model regression suite").set_defaults(fn=cmd_model_test)
    # direct runs on an entry's files are recorded in an open trial like the stage commands (docs/06 §3)
    p = sub.add_parser("lint", help="run the kernel lint")
    p.add_argument("files", nargs="*")
    p.set_defaults(fn=_recorded("lint", cmd_lint, _entry_of_files))
    p = sub.add_parser("verify", help="verify kernel crates with Verus")
    p.add_argument("files", nargs="*")
    p.set_defaults(fn=_recorded("verify", cmd_verify, _entry_of_files))
    p = sub.add_parser("build", help="device build (PTX) and PTX scan")
    p.add_argument("files", nargs="*")
    p.add_argument("--sm", default=None)
    p.set_defaults(fn=_recorded("build", cmd_build, _entry_of_files))
    sub.add_parser("tcb-check", help="compare trusted files with TCB.toml").set_defaults(fn=cmd_tcb_check)
    sub.add_parser("tcb-update", help="rewrite TCB.toml hashes (a TCB change)").set_defaults(fn=cmd_tcb_update)
    p = sub.add_parser("import", help="stage S0: import KernelBench Level-1 task(s) by id")
    p.add_argument("ids", nargs="+", type=int)
    p.set_defaults(fn=cmd_import)
    p = sub.add_parser("sem-check", help="stage S1 gate: semantics record complete and reviewed")
    p.add_argument("id", type=int)
    p.add_argument("--draft", action="store_true", help="structure only; no review needed, no stage change")
    p.set_defaults(fn=_recorded("sem-check", cmd_sem_check))
    p = sub.add_parser("review", help="single semantics review: request or record the independent report")
    rs = p.add_subparsers(dest="action", required=True)
    q = rs.add_parser("request", help="request the single semantics review")
    q.add_argument("id", type=int)
    q.add_argument("--by", required=True, help="who requests: the constructor (model and session, or a name)")
    q.set_defaults(fn=_recorded("review-request", cmd_review))
    q = rs.add_parser("record", help="validate and record the reviewer's JSON report for the requested draft")
    q.add_argument("id", type=int)
    q.add_argument("--report", required=True, help="the reviewer's report (JSON; docs/06 §2)")
    q.set_defaults(fn=_recorded("review-record", cmd_review))
    sub.add_parser("ledger", help="rebuild ledger.csv (all 100 tasks)").set_defaults(fn=cmd_ledger)
    sub.add_parser("kb-index", help="regenerate toolchain/kernelbench-level1.tsv (network)").set_defaults(fn=cmd_kb_index)
