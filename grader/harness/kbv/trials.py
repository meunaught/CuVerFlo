"""Construction trials and their costs (R11, docs/06 §3, docs/09 RQ4): every attempt is kept.

A trial is one construction run of one entry (an agent or a human, one model, one budget). While a trial is open,
every stage command on the entry appends an attempt to `entries/<entry>/attempts/<trial>.jsonl`:
the stage, its result, the hash of the files the stage lets the constructor edit (the candidate), and a digest
of the diagnostic. The harness enforces the budgets of `kbv.toml` [budgets] (docs/06 §3):

    at most `repair_attempts_per_stage` attempts per stage, and a stop after `identical_failure_limit`
    failing attempts with an unchanged (candidate, diagnostic) pair;

a stage that exceeds its budget is refused and the trial is marked BUDGET-EXHAUSTED. `kbv trial end` records the
costs the harness cannot see (tokens, human minutes, interventions). The files are written only by the harness.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import tomllib
from pathlib import Path

from .config import Config, ConfigError

# the files a constructor may edit at each stage (docs/06 §3); the attempt's candidate is their hash
EDITABLE = {
    "sem-check": ["semantics.md"],
    "spec-check": ["spec/spec.rs", "spec/ref_exec.rs", "adapter.py"],
    "verify-entry": ["spec/spec.rs", "spec/ref_exec.rs", "kernel"],
    "test": ["kernel"],
    "mutate": ["kernel"],
    "freeze": ["spec/spec.rs", "spec/ref_exec.rs", "adapter.py"],
    "v1": ["kernel"],
    "accept": [],
    # semantics review (docs/06 §2): a request's candidate is the semantics record; a verdict is not a failed repair
    "review-request": ["semantics.md"],
    "review-record": [],
    # direct checks on an entry's files (kbv lint / verify / build FILE)
    "lint": ["spec/spec.rs", "spec/ref_exec.rs", "kernel"],
    "verify": ["spec/spec.rs", "spec/ref_exec.rs", "kernel"],
    "build": ["kernel"],
    "contract": ["kernel", "spec/spec.rs"],
    "eval-prepare": ["spec/spec.rs", "spec/ref_exec.rs", "adapter.py", "task.toml", "kernel/contract.json"],
}


VERDICTS = ("APPROVED", "CHANGES-REQUESTED", "BLOCKED")  # results of `kbv review record`


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _dir(entry_dir: Path) -> Path:
    return entry_dir / "attempts"


def active(entry_dir: Path) -> str | None:
    p = _dir(entry_dir) / "ACTIVE"
    return p.read_text(encoding="utf-8").strip() or None if p.is_file() else None


def _log(entry_dir: Path, trial: str) -> Path:
    return _dir(entry_dir) / f"{trial}.jsonl"


def records(entry_dir: Path, trial: str) -> list[dict]:
    p = _log(entry_dir, trial)
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()] if p.is_file() else []


def _append(entry_dir: Path, trial: str, rec: dict) -> None:
    with open(_log(entry_dir, trial), "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


def candidate_hash(entry_dir: Path, stage: str) -> str:
    h = hashlib.sha256()
    files = list(EDITABLE.get(stage, []))
    if stage in ("freeze", "eval-prepare"):
        files += ["task.toml", "kernel/contract.json"]
        metadata = entry_dir / "task.toml"
        if metadata.is_file():
            # Candidate hashing records failed preparation too. Do not run the
            # schema gate here: malformed metadata must still get an attempt.
            try:
                audit = tomllib.loads(metadata.read_text(encoding="utf-8")).get("audit", {})
                if isinstance(audit, dict):
                    for name in (audit.get("hidden"), audit.get("smoke")):
                        if isinstance(name, str):
                            rel = Path(name)
                            if not rel.is_absolute() and ".." not in rel.parts and (entry_dir / rel).resolve().is_relative_to(entry_dir.resolve()):
                                files.append(name)
            except (ValueError, OSError):
                pass
        files = sorted(set(files))
    for rel in files:
        p = entry_dir / rel
        files = sorted(p.rglob("*")) if p.is_dir() else [p]
        for f in files:
            if f.is_file() and "__pycache__" not in f.parts:
                h.update(f.relative_to(entry_dir).as_posix().encode())
                h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def diagnostic_digest(text: str) -> str:
    """Hash of the diagnostic lines (errors and FAIL lines, or every line if none is one), timings and paths
    removed."""
    lines = [ln for ln in text.splitlines() if re.search(r"error|FAIL|SURVIVED|mismatch|stale", ln, re.I)]
    lines = lines or [ln for ln in text.splitlines() if ln.strip()]
    norm = [re.sub(r"\d+(\.\d+)?s\b|[A-Za-z]:\\\S+|/\S+", "", ln).strip() for ln in lines]
    return hashlib.sha256("\n".join(norm).encode()).hexdigest()[:16]


def start(cfg: Config, entry_dir: Path, trial: str, model: str, agent: str, log=print) -> None:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", trial):
        raise ConfigError("trial ids are letters, digits, '.', '_' and '-'")
    if active(entry_dir):
        raise ConfigError(f"trial {active(entry_dir)} is still open on {entry_dir.name} (kbv trial end)")
    if _log(entry_dir, trial).is_file():
        raise ConfigError(f"trial {trial} already exists on {entry_dir.name}")
    _dir(entry_dir).mkdir(exist_ok=True)
    _append(entry_dir, trial, {"event": "start", "time": _now(), "model": model, "agent": agent,
                               "budgets": cfg.budgets})
    (_dir(entry_dir) / "ACTIVE").write_text(trial + "\n", encoding="utf-8", newline="\n")
    log(f"trial {trial} started on {entry_dir.name}")


def check_budget(cfg: Config, entry_dir: Path, stage: str) -> str | None:
    """None if the stage may run in the open trial (or no trial is open); else the reason it may not."""
    trial = active(entry_dir)
    if trial is None:
        return None
    recs = [r for r in records(entry_dir, trial) if r.get("event") == "attempt" and r["stage"] == stage]
    b = cfg.budgets
    if len(recs) >= b["repair_attempts_per_stage"]:
        return f"budget exhausted: {len(recs)} attempts at stage {stage} (limit {b['repair_attempts_per_stage']})"
    cand = candidate_hash(entry_dir, stage)
    last = [r for r in recs if r["result"] not in ("PASS", "INFRA-BLOCKED") + VERDICTS][-b["identical_failure_limit"]:]
    if len(last) >= b["identical_failure_limit"] and all(r["candidate"] == cand for r in last) \
            and len({r["diagnostic"] for r in last}) == 1:
        return f"budget exhausted: {len(last)} identical failures at stage {stage} (unchanged candidate and diagnostic)"
    return None


def record(cfg: Config, entry_dir: Path, stage: str, result: str, output: str, seconds: float) -> None:
    trial = active(entry_dir)
    if trial is None:
        return
    _append(entry_dir, trial, {"event": "attempt", "time": _now(), "stage": stage, "result": result,
                               "candidate": candidate_hash(entry_dir, stage), "diagnostic": diagnostic_digest(output),
                               "seconds": round(seconds, 1)})


def exhausted(cfg: Config, entry_dir: Path, stage: str, reason: str) -> None:
    trial = active(entry_dir)
    if trial is not None:
        _append(entry_dir, trial, {"event": "budget-exhausted", "time": _now(), "stage": stage, "reason": reason})


def end(cfg: Config, entry_dir: Path, tokens: int | None, human_minutes: int, interventions: int, notes: str,
        log=print) -> None:
    trial = active(entry_dir)
    if trial is None:
        raise ConfigError(f"no open trial on {entry_dir.name}")
    _append(entry_dir, trial, {"event": "end", "time": _now(), "tokens": tokens, "human_minutes": human_minutes,
                               "interventions": interventions, "notes": notes})
    (_dir(entry_dir) / "ACTIVE").unlink()
    log(f"trial {trial} ended on {entry_dir.name}")


def summary(entry_dir: Path, trial: str) -> dict:
    recs = records(entry_dir, trial)
    start_ = next((r for r in recs if r["event"] == "start"), {})
    end_ = next((r for r in recs if r["event"] == "end"), {})
    att = [r for r in recs if r["event"] == "attempt"]
    per_stage: dict[str, dict] = {}
    for r in att:
        s = per_stage.setdefault(r["stage"], {"attempts": 0, "passed": False, "seconds": 0.0})
        s["attempts"] += 1
        s["seconds"] = round(s["seconds"] + r["seconds"], 1)
        s["passed"] |= r["result"] in ("PASS", "APPROVED")
    wall = None
    if start_ and end_:
        t = lambda x: _dt.datetime.strptime(x, "%Y-%m-%dT%H:%M:%SZ")
        wall = round((t(end_["time"]) - t(start_["time"])).total_seconds() / 60, 1)
    return {"trial": trial, "entry": entry_dir.name, "model": start_.get("model"), "agent": start_.get("agent"),
            "open": not end_, "attempts": len(att), "per_stage": per_stage, "wall_minutes": wall,
            "tokens": end_.get("tokens"), "human_minutes": end_.get("human_minutes"),
            "interventions": end_.get("interventions"),
            "budget_exhausted": [r["stage"] for r in recs if r["event"] == "budget-exhausted"],
            "notes": end_.get("notes")}


def all_summaries(cfg: Config) -> list[dict]:
    out = []
    for d in sorted((cfg.root / "entries").glob("L1-*")):
        for p in sorted(_dir(d).glob("*.jsonl")) if _dir(d).is_dir() else []:
            out.append(summary(d, p.stem))
    return out
