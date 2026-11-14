"""Model regression suite: positives must verify; negatives must be rejected by the labelled check."""
from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from . import verus as V
from .config import Config

LABEL_RE = re.compile(r"//\s*@check:\s*([A-Za-z0-9_.\-]+)")


def labels(cfg: Config) -> dict[tuple[str, int], str]:
    """Map (repo-relative file, line) -> label for every `// @check:` marker in gpu_model."""
    out: dict[tuple[str, int], str] = {}
    for f in sorted((cfg.root / "gpu_model" / "src").glob("*.rs")):
        rel = f.relative_to(cfg.root).as_posix()
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), start=1):
            m = LABEL_RE.search(line)
            if m:
                out[(rel, i)] = m.group(1)
    return out


def labels_hit(cfg: Config, res: V.VerusResult, table: dict[tuple[str, int], str]) -> set[str]:
    hit: set[str] = set()
    for d in res.diagnostics:
        if d.code:
            hit.add(f"rust:{d.code}")
        for (f, line) in d.locations:
            p = Path(f)
            rel = (p.relative_to(cfg.root) if p.is_absolute() and p.is_relative_to(cfg.root) else p).as_posix()
            if (rel, line) in table:
                hit.add(table[(rel, line)])
    return hit


@dataclass
class CaseResult:
    file: str
    kind: str
    passed: bool
    detail: str


def run_suite(cfg: Config, log=print) -> list[CaseResult]:
    spec = tomllib.loads((cfg.root / "tests" / "model" / "expectations.toml").read_text(encoding="utf-8"))
    table = labels(cfg)
    declared = set(table.values())
    base = V.build_base(cfg, log=log)
    results: list[CaseResult] = []
    for case in spec.get("positive", []):
        f = case["file"]
        r = V.run(cfg, V.Crate(Path(f).stem, cfg.root / f, "kernel"), base)
        results.append(CaseResult(f, "positive", r.ok, f"{r.verified} verified, {r.errors} errors"))
    for case in spec.get("negative", []):
        f = case["file"]
        want = case["expect"] if isinstance(case["expect"], list) else [case["expect"]]
        missing = [w for w in want if not w.startswith("rust:") and w not in declared]
        if missing:
            results.append(CaseResult(f, "negative", False, f"expected label(s) {missing} do not exist in gpu_model"))
            continue
        r = V.run(cfg, V.Crate(Path(f).stem, cfg.root / f, "kernel"), base, extra=["--expand-errors"])
        hit = labels_hit(cfg, r, table)
        rejected = not r.ok
        passed = rejected and any(w in hit for w in want)
        why = (f"rejected by {sorted(hit) or 'unlabelled checks'}" if rejected else "ACCEPTED (must be rejected)")
        results.append(CaseResult(f, "negative", passed, why + ("" if passed else f"; expected {want}")))
    for c in results:
        log(f"  {'PASS' if c.passed else 'FAIL'}  {c.kind:<8} {c.file}: {c.detail}")
    return results
