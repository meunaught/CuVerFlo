"""Immutable answer-key packs, condition-specific exports and grading records.

Construction files are inputs only. All evaluation writes are under build/eval.
Scored packs require accepted, independently reviewed, current frozen keys.
Development packs remain visibly unscored and cannot produce study credit.
"""
from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import tomllib
import uuid

from .config import Config, ConfigError
from . import contracts, entrybuild as EB, eval_source, stages, tcb


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2, sort_keys=True); f.write("\n")


def below(cfg, path):
    root = (cfg.build / "eval").resolve()
    target = Path(path).resolve()
    if target == root or root not in target.parents: raise ConfigError("evaluation outputs must be under build/eval/")
    return target


def task(e):
    p = e.dir / "task.toml"
    if not p.is_file(): raise ConfigError("missing task.toml interface")
    doc = tomllib.loads(p.read_text(encoding="utf-8"))
    required = {"schema", "task_id", "interface", "abi", "state", "orders", "checks", "audit"}
    if not required <= doc.keys() or doc["schema"] != 1 or doc["task_id"] != e.id:
        raise ConfigError("incomplete or unsupported task schema")
    if doc["interface"].get("conditions") != list(eval_source.CONDITIONS): raise ConfigError("all seven conditions must be declared")
    if doc["checks"].get("required") != ["contract", "proof", "build", "ptx", "gpu", "sanitizer"]:
        raise ConfigError("required kernel checks changed")
    if not isinstance(doc["state"].get("description"), str) or not doc["state"]["description"]:
        raise ConfigError("state must be explicitly described, including stateless tasks")
    for key in ("hidden", "smoke"):
        rel = Path(doc["audit"].get(key, ""))
        if rel.is_absolute() or ".." in rel.parts or not rel.parts or not (e.dir / rel).resolve().is_relative_to(e.dir.resolve()) or not (e.dir / rel).is_file() or (e.dir / rel).is_symlink():
            raise ConfigError(f"invalid {key} audit corpus path")
    return doc


def eligible(cfg, e):
    man = tomllib.loads((e.dir / "manifest.toml").read_text())
    reasons = []
    if man.get("status", {}).get("value") != "ACCEPTED": reasons.append("answer key is not ACCEPTED")
    reasons.extend(stages._entry_gates(cfg, e))
    for stage in stages.stages_of(e):
        record = stages.read_evidence(e, stage)
        if record is None or record["result"] != stages.PASS or stages.stale(cfg, e, stage):
            reasons.append(f"missing, failing or stale {stage}")
    frozen = json.loads((e.dir / "spec/FROZEN.sha256").read_text()) if (e.dir / "spec/FROZEN.sha256").is_file() else {}
    if not {"task.toml", "kernel/contract.json"} <= frozen.get("files", {}).keys():
        reasons.append("evaluation interface is not frozen through the change-request process")
    return reasons


def pack(cfg, e, condition, development=False):
    if condition not in eval_source.CONDITIONS: raise ConfigError("unknown evaluation condition")
    metadata = task(e)
    errors = contracts.check(cfg, e)
    if errors: raise ConfigError("; ".join(errors))
    reasons = eligible(cfg, e)
    if reasons and not development: raise ConfigError("cannot create scored pack: " + "; ".join(reasons))
    # Development packs are explicitly unscored; they never override eligibility.
    out = cfg.build / "eval/packs" / f"{e.tag}-{condition}-{uuid.uuid4().hex}"
    out.mkdir(parents=True)
    runtime = out / "runtime"
    runtime.mkdir()
    sources = [cfg.root / "kbv.toml", cfg.root / "AGENTS.md", cfg.root / "TCB.toml"]
    sources += tcb.expand(cfg, tcb.load(cfg)["include"])
    for directory in ("harness/kbv", "lint", "gpu_model/src", "toolchain/patches"):
        sources += [p for p in (cfg.root / directory).glob("*") if p.is_file() and p.suffix in (".py", ".rs", ".patch")]
    for name in cfg.data.get("libs", {}).get("order", []): sources += list((cfg.root / "lib" / name / "src").glob("*.rs"))
    sources += [p for p in (cfg.root / "docs/eval").rglob("*") if p.is_file() and p.suffix in (".md", ".txt")]
    # Selected key only; no .git, environment, tool downloads, sibling keys or
    # transcripts. It is private pack material and never copied to exports.
    sources += [p for p in e.dir.rglob("*") if p.is_file() and not {"attempts", "__pycache__"}.intersection(p.relative_to(e.dir).parts) and p.suffix != ".pyc"]
    for p in sources:
        if p.is_symlink(): raise ConfigError("symlinks are not permitted in packs")
        dest = runtime / p.relative_to(cfg.root)
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, dest)
    files = {p.relative_to(out).as_posix(): sha(p) for p in sorted(runtime.rglob("*")) if p.is_file()}
    doc = {"schema": 1, "condition": condition, "entry": e.dir.name, "task_id": e.id,
           "purpose": "development" if development else "scored", "eligibility": reasons,
           "created": datetime.datetime.now(datetime.timezone.utc).isoformat(), "files": files,
           "metadata": metadata, "feedback": "static-and-public-smoke-only-v1"}
    write_json(out / "pack.json", doc)
    return out


def read_pack(path):
    path = Path(path)
    doc = json.loads((path / "pack.json").read_text(encoding="utf-8"))
    if doc.get("schema") != 1 or doc.get("condition") not in eval_source.CONDITIONS: raise ConfigError("invalid evaluation pack")
    actual = {p.relative_to(path).as_posix(): sha(p) for p in sorted((path / "runtime").rglob("*")) if p.is_file()}
    if actual != doc["files"] or any(p.is_symlink() for p in path.rglob("*")):
        raise ConfigError("pack integrity mismatch")
    if doc.get("purpose") not in ("development", "scored"): raise ConfigError("unknown pack purpose")
    # Controller metadata selects the oracle and ABI. Bind it to
    # the hashed runtime too; a file hash map alone does not protect these fields.
    entry = doc.get("entry")
    if not isinstance(entry, str) or not re.fullmatch(r"L1-[0-9]{3}-[a-z0-9-]+", entry):
        raise ConfigError("invalid pack entry path")
    cfg = Config(path / "runtime"); e = EB.Entry(cfg.root / "entries" / entry)
    if doc.get("task_id") != e.id or doc.get("metadata") != task(e):
        raise ConfigError("pack task metadata differs from the hashed runtime")
    if doc["purpose"] == "scored":
        gaps = eligible(cfg, e)
        if gaps: raise ConfigError("scored pack lost eligibility: " + "; ".join(gaps))
    return doc


def export(cfg, pack_path, destination):
    doc = read_pack(pack_path)
    destination = below(cfg, destination)
    destination.mkdir(parents=True, exist_ok=False)
    runtime = Path(pack_path) / "runtime"
    c = Config(runtime); e = EB.Entry(runtime / "entries" / doc["entry"])
    mode, slots = eval_source.CONDITIONS[doc["condition"]]
    if mode == "pytorch": shutil.copyfile(e.dir / "provenance/reference.py", destination / "reference.py")
    if mode == "semantics": shutil.copyfile(e.dir / "semantics.md", destination / "semantics.md")
    if mode == "specification": shutil.copyfile(e.spec.root, destination / "supplied_spec.rs")
    # ABI/domain/state/order metadata is public; corpus locations are private.
    public = {k: v for k, v in doc["metadata"].items() if k != "audit"}
    public.update({"condition": doc["condition"], "required_artifacts": list(slots), "purpose": doc["purpose"]})
    write_json(destination / "interface.json", public)
    shutil.copyfile(e.dir / doc["metadata"]["audit"]["smoke"], destination / "smoke.json")
    if "kernel.rs" in slots:
        (destination / "kernel.scaffold.rs").write_text(eval_source.kernel_scaffold(c, e), encoding="utf-8", newline="\n")
    if "spec.rs" in slots:
        _, b = __import__("kbv.specdiff", fromlist=["split_spec"]).split_spec(e.spec.root.read_text())
        from .specdiff import spec_fns
        signatures = {n: {"params": spec_fns(b)[n].params, "return": "bool"} for n in ("pre", "post")}
        write_json(destination / "spec.signatures.json", signatures)
        (destination / "spec.scaffold.rs").write_text(eval_source.spec_scaffold(c, e.spec.root.read_text()), encoding="utf-8", newline="\n")
    for name in c.data.get("libs", {}).get("order", []):
        target = destination / "api" / name; target.mkdir(parents=True)
        shutil.copyfile(runtime / "lib" / name / "src/lib.rs", target / "lib.rs")
    target = destination / "api/gpu_model"; target.mkdir(parents=True)
    for p in (runtime / "gpu_model/src").glob("*.rs"): shutil.copyfile(p, target / p.name)
    for filename in ("api.md", "protocol.md", "predicate-fragment.md"):
        p = runtime / "docs/eval" / filename
        if not p.is_file(): raise ConfigError("missing frozen evaluation documentation: " + filename)
        shutil.copyfile(p, destination / filename)
    prompt = runtime / "docs/eval/prompts" / (doc["condition"] + ".txt")
    shutil.copyfile(prompt, destination / "prompt.txt")
    hashes = {p.relative_to(destination).as_posix(): sha(p) for p in sorted(destination.rglob("*")) if p.is_file()}
    write_json(destination / "export.json", {"schema": 1, "pack_sha256": sha(Path(pack_path) / "pack.json"), "files": hashes})
    return destination


def check(cfg, pack_path, submission):
    doc = read_pack(pack_path); submission = Path(submission)
    eval_source.check_files(submission, doc["condition"])
    runtime = Path(pack_path) / "runtime"; c = Config(runtime); e = EB.Entry(runtime / "entries" / doc["entry"])
    for name in eval_source.CONDITIONS[doc["condition"]][1]:
        source = (submission / name).read_text(encoding="utf-8")
        if name == "spec.rs": eval_source.assemble_spec(c, e.spec.root.read_text(), source)
        else: eval_source.assemble_kernel(c, e, source)
    return {"outcome": "PASS", "scope": "static interface only", "condition": doc["condition"]}


def grade(cfg, pack_path, submission):
    from . import eval_native
    doc = read_pack(pack_path); submission = Path(submission)
    run = cfg.build / "eval/results" / uuid.uuid4().hex
    run.mkdir(parents=True)
    sources = run / "submission"; sources.mkdir()
    eval_source.check_files(submission, doc["condition"])
    for p in submission.iterdir(): shutil.copyfile(p, sources / p.name)
    hashes = {p.name: sha(p) for p in sources.iterdir()}
    try:
        check(cfg, pack_path, sources)
        execution = eval_native.run(cfg, Path(pack_path), sources, run / "execution")
    except ConfigError as err: execution = {"outcome": "INTERFACE", "detail": str(err)}
    record = execution.pop("record", None)
    if record is not None:
        if record.get("outcome") in ("INFRA_BLOCKED", "TIMEOUT"):
            execution = {"outcome": record["outcome"], "detail": record.get("detail", "worker resource limit")}; record = None
        elif record.get("pack_sha256") != sha(Path(pack_path) / "pack.json") or record.get("submission_sha256") != hashes:
            execution = {"outcome": "WORKER_FAILURE", "detail": "worker record provenance mismatch"}
            record = None
    result = {"schema": 1, "condition": doc["condition"], "purpose": doc["purpose"], "task_id": doc["task_id"],
              "pack_sha256": sha(Path(pack_path) / "pack.json"), "submission_sha256": hashes, "execution": execution,
              "scored": doc["purpose"] == "scored", "study_credit": False}
    if record is not None:
        if record.get("device_artifact"):
            from . import eval_gpu_worker, gpu_lock
            import base64
            artifact = record.pop("device_artifact")
            request = run / "gpu-request"; request.mkdir()
            empty = run / "empty"; empty.mkdir()
            ptx = base64.b64decode(artifact["base64"], validate=True)
            if hashlib.sha256(ptx).hexdigest() != artifact["sha256"]: raise ConfigError("worker PTX provenance mismatch")
            (request / "kernel.ptx").write_bytes(ptx)
            runtime = Path(pack_path) / "runtime"
            corpus = json.loads((runtime / "entries" / doc["entry"] / doc["metadata"]["audit"]["hidden"]).read_text())
            cases = corpus.get("gpu_cases", [])
            expectations = record.pop("gpu_expectations", [])
            if [c["id"] for c in expectations] != [c["id"] for c in cases]: raise ConfigError("declared-order oracle cases do not match the frozen corpus")
            cases = [case | {"expected": expected["expected"]} for case, expected in zip(cases, expectations)]
            public_cases = [{k: v for k, v in case.items() if k != "expected"} for case in cases]
            for case in public_cases: eval_gpu_worker.validate(doc["metadata"]["abi"], case)
            write_json(request / "request.json", {"abi": doc["metadata"]["abi"], "cases": public_cases, "ptx_sha256": artifact["sha256"]})
            with gpu_lock.acquire():
                for axis, sanitizer in (("gpu", False), ("sanitizer", True)):
                    raw = eval_native.run(cfg, request, empty, run / axis, gpu=True, sanitizer=sanitizer)
                    tested = raw.get("record")
                    if raw["outcome"] != "PASS" or not tested:
                        record["axes"][axis] = {"outcome": "INFRA_BLOCKED", "execution": raw}
                        continue
                    if tested.get("ptx_sha256") != artifact["sha256"] or tested.get("outcome") != "PASS":
                        record["axes"][axis] = {"outcome": "FAIL", "detail": "GPU worker record mismatch"}; continue
                    from .eval_f32 import F32
                    claim = doc["metadata"]["interface"].get("numeric_claim", "G2E")
                    mismatch = []
                    for actual in tested.get("case_runs", [tested.get("cases", [])]):
                        if len(actual) != len(cases) or [c["id"] for c in actual] != [c["id"] for c in cases]: raise ConfigError("GPU worker omitted/reordered cases")
                        for gold, tested_case in zip(cases, actual):
                            expected, outputs = gold["expected"], tested_case["outputs"]
                            ok = expected.keys() == outputs.keys()
                            for name, bits in expected.items():
                                values = outputs.get(name, [])
                                ok = ok and len(values) == len(bits) and all(F32(a).feq(F32(b)) if claim == "G2" else a == b for a, b in zip(bits, values))
                            if not ok: mismatch.append(gold["id"])
                    record["axes"][axis] = {"outcome": "MISMATCH" if mismatch else "PASS", "mismatches": mismatch,
                                             "ptx_sha256": artifact["sha256"], "hardware": tested.get("hardware"), "seconds": raw["seconds"]}
        from .eval_results import finalize
        if "axes" in record: finalize(record)
        result["grading"] = record
        result["study_credit"] = record.get("study_credit", False)
    write_json(run / "result.json", result)
    seal(run)
    return run


def report(path):
    path = Path(path)
    verify_seal(path)
    result = json.loads((path / "result.json").read_text())
    if {p.name: sha(p) for p in (path / "submission").iterdir()} != result["submission_sha256"]:
        raise ConfigError("submission/result provenance mismatch")
    return result


def seal(path):
    import hmac
    import os
    root = path.parent.parent
    keyfile = root / ".controller-key"
    if not keyfile.exists():
        try:
            fd = os.open(keyfile, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "wb") as stream: stream.write(os.urandom(32))
        except FileExistsError: pass
    key = keyfile.read_bytes()
    if len(key) != 32: raise ConfigError("invalid private grading controller key")
    write_json(path / "seal.json", {"schema": 1, "hmac_sha256": hmac.new(key, (path / "result.json").read_bytes(), "sha256").hexdigest()})


def verify_seal(path):
    import hmac
    keyfile = path.parent.parent / ".controller-key"
    if not keyfile.is_file() or not (path / "seal.json").is_file(): raise ConfigError("unsealed grading record")
    sealed = json.loads((path / "seal.json").read_text())
    expected = hmac.new(keyfile.read_bytes(), (path / "result.json").read_bytes(), "sha256").hexdigest()
    if not hmac.compare_digest(expected, sealed.get("hmac_sha256", "")): raise ConfigError("grading record was modified after sealing")


def register(sub):
    p = sub.add_parser("eval", help="evaluation packs/workspaces; never changes construction evidence")
    actions = p.add_subparsers(dest="action", required=True)
    p = actions.add_parser("prepare"); p.add_argument("id", type=int)
    def do_prepare(a, c):
        from .eval_prepare import prepare
        es = [e for e in EB.entries(c) if e.id == a.id]
        if len(es) != 1: raise ConfigError("entry not imported")
        print(json.dumps(prepare(c, es[0]), indent=2)); return 0
    from .commands import _recorded
    p.set_defaults(fn=_recorded("eval-prepare", do_prepare))
    p = actions.add_parser("pack"); p.add_argument("id", type=int); p.add_argument("--condition", choices=list(eval_source.CONDITIONS), required=True)
    p.add_argument("--development", action="store_true")
    def do_pack(a, c):
        es = [e for e in EB.entries(c) if e.id == a.id]
        if len(es) != 1: raise ConfigError("entry not imported")
        print(pack(c, es[0], a.condition, a.development)); return 0
    p.set_defaults(fn=do_pack)
    p = actions.add_parser("export"); p.add_argument("pack"); p.add_argument("destination")
    p.set_defaults(fn=lambda a, c: print(export(c, a.pack, a.destination)) or 0)
    p = actions.add_parser("check"); p.add_argument("pack"); p.add_argument("submission")
    p.set_defaults(fn=lambda a, c: print(json.dumps(check(c, a.pack, a.submission), indent=2)) or 0)
    p = actions.add_parser("grade"); p.add_argument("pack"); p.add_argument("submission")
    def do_grade(a, c):
        path = grade(c, a.pack, a.submission); print(path)
        return 0 if report(path)["execution"]["outcome"] == "PASS" else 2
    p.set_defaults(fn=do_grade)
    p = actions.add_parser("report"); p.add_argument("result")
    p.set_defaults(fn=lambda a, c: print(json.dumps(report(a.result), indent=2)) or 0)
