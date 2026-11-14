"""One independent semantics review; constructor corrections need no rereview.

The request binds the draft during review. A recorded report is scrutiny of that
draft, not independent approval of subsequent corrections (docs/06 §2.1).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import shutil
from pathlib import Path

from .config import Config, ConfigError

VERDICTS = ("approved", "changes-requested", "blocked")
KINDS = ("agent", "human")
STATUSES = ("ok", "n/a", "finding")
CRITERIA = ("operator-defaults", "dtypes-layout", "preconditions", "parameters-state",
            "special-values", "reduction-order", "domains", "blind-spots", "sources")
SEM_FILES = ("semantics.md", "provenance/reference.py", "provenance/PROVENANCE.toml")
RECORD = "reviews/semantics.json"
ATTACH_MAX = 1 << 20
ATTACH_TOTAL = 5 << 20


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def digest(d: Path) -> dict[str, str]:
    return {f: _sha(d / f) for f in SEM_FILES if (d / f).is_file()}


def read(d: Path) -> dict | None:
    p = d / RECORD
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _write(d: Path, doc: dict) -> None:
    p = d / RECORD
    p.parent.mkdir(exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(p)


def request(cfg: Config, d: Path, by: str) -> dict:
    if not by.strip():
        raise ConfigError("--by is required: the constructor's name and session")
    if read(d) is not None:
        raise ConfigError("semantics review already requested; only one review is allowed")
    from .entries import sem_check
    if not sem_check(cfg, d):
        raise ConfigError("semantics already reviewed by a human; only one review is allowed")
    hashes = digest(d)
    if set(hashes) != set(SEM_FILES):
        raise ConfigError("semantics review requires semantics.md and pinned provenance")
    doc = {"requested": {"date": _dt.date.today().isoformat(), "by": by.strip(), "digest": hashes},
           "review": None}
    _write(d, doc)
    return doc


def validate(report: dict, requested_by: str) -> list[str]:
    if not isinstance(report, dict):
        return ["report must be an object"]
    problems = []
    allowed = {"reviewer", "verdict", "summary", "criteria", "findings", "attachments"}
    if set(report) - allowed:
        problems.append("unknown report fields: " + ", ".join(sorted(set(report) - allowed)))
    reviewer = report.get("reviewer")
    if not isinstance(reviewer, dict) or reviewer.get("kind") not in KINDS:
        problems.append("reviewer.kind must be agent or human")
    name = reviewer.get("name", "") if isinstance(reviewer, dict) else ""
    if not isinstance(name, str) or not name.strip():
        problems.append("reviewer.name is required")
    elif name.strip().casefold() == requested_by.strip().casefold():
        problems.append("the reviewer must not be the requester")
    verdict = report.get("verdict")
    if verdict not in VERDICTS:
        problems.append("verdict must be approved, changes-requested or blocked")
    criteria = report.get("criteria")
    if not isinstance(criteria, dict):
        criteria = {}
    for criterion in CRITERIA:
        row = criteria.get(criterion)
        if (not isinstance(row, dict) or row.get("status") not in STATUSES
                or not isinstance(row.get("note"), str) or not row["note"].strip()):
            problems.append(f"criterion {criterion}: needs a status and note")
    if set(criteria) - set(CRITERIA):
        problems.append("unknown semantics criteria")
    findings = report.get("findings", [])
    if not isinstance(findings, list):
        problems.append("findings must be a list")
        findings = []
    ids, blockers = set(), False
    for finding in findings:
        if not isinstance(finding, dict):
            problems.append("finding must be an object")
            continue
        fid = finding.get("id")
        if not isinstance(fid, str) or not fid.strip() or fid in ids:
            problems.append("finding id missing or duplicated")
        else:
            ids.add(fid)
        if not isinstance(finding.get("blocking"), bool):
            problems.append(f"finding {fid}: blocking must be true or false")
        blockers |= finding.get("blocking") is True
        for key in ("location", "claim", "evidence", "required"):
            if not isinstance(finding.get(key), str) or not finding[key].strip():
                problems.append(f"finding {fid}: {key} is required")
    if verdict == "approved" and blockers:
        problems.append("approved with blocking findings")
    if verdict == "changes-requested" and not blockers:
        problems.append("changes-requested needs a blocking finding")
    if not isinstance(report.get("summary"), str) or not report["summary"].strip():
        problems.append("summary is required")
    if not isinstance(report.get("attachments", []), list):
        problems.append("attachments must be a list")
    return problems


def record(cfg: Config, d: Path, report_path: Path) -> dict:
    doc = read(d)
    if doc is None or doc.get("review") is not None:
        raise ConfigError("no pending semantics review")
    if doc["requested"]["digest"] != digest(d):
        raise ConfigError("files changed since the review request; restore the requested draft before recording")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot read review report: {exc}") from exc
    problems = validate(report, doc["requested"]["by"])
    attachments, names, total = [], set(), 0
    paths = report.get("attachments", []) if isinstance(report, dict) else []
    for relative in paths if isinstance(paths, list) else []:
        if not isinstance(relative, str):
            problems.append("attachment path must be a string")
            continue
        src = cfg.root / relative
        if src.is_symlink() or not src.resolve().is_relative_to(cfg.root.resolve()) or not src.is_file():
            problems.append(f"attachment {relative}: missing or outside the repository")
            continue
        total += src.stat().st_size
        if src.name in names:
            problems.append(f"attachment {relative}: duplicate filename")
        names.add(src.name)
        if src.stat().st_size > ATTACH_MAX or total > ATTACH_TOTAL:
            problems.append(f"attachment {relative}: too large (1 MiB each, 5 MiB total)")
        attachments.append(src)
    if problems:
        raise ConfigError("review report refused:\n  - " + "\n  - ".join(problems))
    copied = []
    for src in attachments:
        dest = d / "reviews" / "semantics" / src.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(src, dest)
        copied.append({"file": f"semantics/{src.name}", "sha256": _sha(dest)})
    doc["review"] = {"date": _dt.date.today().isoformat(),
                     "reviewer": {"kind": report["reviewer"]["kind"], "name": report["reviewer"]["name"].strip()},
                     "verdict": report["verdict"], "summary": report["summary"],
                     "criteria": report["criteria"], "findings": report.get("findings", []), "attachments": copied}
    _write(d, doc)
    return doc


def current(d: Path) -> tuple[bool, str]:
    problems = check(d)
    if problems:
        return False, "; ".join(problems)
    doc = read(d)
    if doc is None:
        return False, "no semantics review (kbv review request)"
    review = doc.get("review")
    if review is None:
        return False, "semantics review requested, not yet recorded"
    if review["verdict"] == "blocked":
        return False, "semantics review blocked: " + review["summary"]
    hashes = digest(d)
    if any(doc["requested"]["digest"].get(f) != hashes.get(f) for f in SEM_FILES[1:]):
        return False, "task provenance changed since the semantics review"
    if review["verdict"] == "changes-requested" and hashes.get("semantics.md") == doc["requested"]["digest"]["semantics.md"]:
        return False, "semantics corrections required before construction"
    who = review["reviewer"]
    return True, f"review recorded by {who['kind']} {who['name']}; constructor responsible for corrections"


def state(d: Path) -> dict:
    ok, detail = current(d)
    try:
        review = (read(d) or {}).get("review") or {}
        who = review.get("reviewer", {})
        if not isinstance(who, dict):
            who = {}
    except (OSError, ValueError, TypeError, AttributeError):
        review, who = {}, {}
    return {"completed": ok, "detail": detail, "verdict": review.get("verdict", ""),
            "kind": who.get("kind", ""), "reviewer": who.get("name", "")}


def check(d: Path) -> list[str]:
    """Check record/attachment integrity, without claiming repairs were reviewed."""
    try:
        doc = read(d)
        if doc is None:
            return []
        requested = doc["requested"]
        if (not isinstance(requested["by"], str) or not requested["by"].strip()
                or set(requested["digest"]) != set(SEM_FILES)):
            return ["malformed semantics review request"]
        review = doc["review"]
        if review is None:
            return []
        report = {k: v for k, v in review.items() if k not in ("date", "attachments")}
        problems = validate(report, requested["by"])
        for attachment in review["attachments"]:
            p = d / "reviews" / attachment["file"]
            if (p.is_symlink() or not p.resolve().is_relative_to((d / "reviews").resolve())
                    or not p.is_file() or _sha(p) != attachment["sha256"]):
                problems.append("review attachment changed or missing: " + attachment["file"])
        return problems
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return [f"unreadable semantics review: {exc}"]
