"""Held-out program mutants (docs/07 §3), run only in the release job.

The public mutant operators (`stages.MUTATION_OPERATORS`) are known to whoever writes a kernel, so a kernel can be
tuned to kill exactly those. Held-out mutants are drawn at random from a broader operator set, at random positions,
single and two-point, from a seed that construction agents never see: the release workflow reads it from the
repository secret `KBV_HELDOUT_SEED`, and the per-kernel seed is SHA-256(version, secret, entry). Results go to
`build/heldout/` (uploaded as a release-job artifact), never to committed evidence, so the mutants stay hidden.

A held-out mutant is judged like a public one: killed by the lint, killed by Verus, invalid (does not compile), or
SURVIVED. A survivor is a release blocker until it is triaged (a model/lint issue, a missing spec clause, or an
equivalent mutant argued in writing).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re

SEED_ENV = "KBV_HELDOUT_SEED"
DEFAULT_COUNT = 12

# (name, pattern, replacement function taking the match and the rng)
_CMP_SWAP = {"<": "<=", "<=": "<", ">": ">=", ">=": ">", "==": "!=", "!=": "=="}


def _ops():
    return [
        ("int-literal-shift", re.compile(r"(?<![\w.])(\d+)(?:u32|u64|usize)?(?![\w.])"),
         lambda m, rng: str(max(0, int(m.group(1)) + rng.choice((-1, 1)))) + m.group(0)[len(m.group(1)):]),
        # a comparison written with spaces around it (generic brackets such as `Map<int, T>` have none)
        ("comparison-flip", re.compile(r"(?<= )(<=|>=|==|!=|<|>)(?= )"),
         lambda m, rng: _CMP_SWAP[m.group(1)]),
        # the non-commutative operations only (swapping the operands of f_add or f_mul is exact in IEEE-754)
        ("operand-swap", re.compile(r"\b(f_sub|f_div)\((\w+), (\w+)\)"),
         lambda m, rng: f"{m.group(1)}({m.group(3)}, {m.group(2)})"),
        ("float-op-change", re.compile(r"\b(f_add|f_sub|f_mul|f_div)\("),
         lambda m, rng: rng.choice([o for o in ("f_add(", "f_sub(", "f_mul(", "f_div(") if o != m.group(0)])),
        # the same on plain operators, whose operands may be integers: an equally valid mutant
        ("plain-operand-swap", re.compile(r"(?<![\w.)\]])(\w+) ([\-/]) (\w+)(?![\w.(\[])"),
         lambda m, rng: f"{m.group(3)} {m.group(2)} {m.group(1)}"),
        ("plain-op-change", re.compile(r"(?<=[\w)\]]) ([+\-*/]) (?=[\w(])"),
         lambda m, rng: " " + rng.choice([o for o in "+-*/" if o != m.group(1)]) + " "),
        ("index-shift", re.compile(r"\.read\(((?:[^(),]|\((?:[^()]|\([^()]*\))*\))+)([,)])"),
         lambda m, rng: f".read({m.group(1)} {rng.choice(('+', '-'))} 1{m.group(2)}"),
        ("arith-flip", re.compile(r"(?<=\w) ([+\-]) (?=\w)"),
         lambda m, rng: " - " if m.group(1) == "+" else " + "),
    ]


def kernel_seed(secret: str, entry: str) -> int:
    return int(hashlib.sha256(f"single-kernel-v1\0{secret}\0{entry}".encode()).hexdigest()[:16], 16)


def _sites(src: str) -> list[tuple[str, int, re.Match]]:
    """Every (operator, line, match) in the executable kernel code the public generator also mutates."""
    from .stages import _body_line_ranges, _ghost_line_ranges
    lines = src.split("\n")
    body, ghost = _body_line_ranges(src), _ghost_line_ranges(src)
    out = []
    for i, line in enumerate(lines, start=1):
        if not any(i in r for r in body) or any(i in r for r in ghost):
            continue
        s = line.strip()
        if s.startswith("//") or any(w in s for w in ("assert", "proof", "invariant", "ensures", "requires", "lemma_",
                                                     "decreases", "ghost", "tracked")):
            continue
        code = line.split("//", 1)[0]  # never mutate a trailing comment
        if re.search(r"\bif \w+ > 0 \{", code) and " } else { " in code:
            # the division guard (docs/families/common.md): its `else` arm is dead, the guard being proved, so a
            # mutant there is equivalent by construction
            code = code[:code.index(" } else { ")]
        for name, rx, _ in _ops():
            for m in rx.finditer(code):
                out.append((name, i, m))
    return out


def _apply(lines: list[str], site, rng) -> list[str]:
    name, i, m = site
    fn = {n: f for n, _, f in _ops()}[name]
    line = lines[i - 1]
    out = lines.copy()
    out[i - 1] = line[:m.start()] + fn(m, rng) + line[m.end():]
    return out


def generate(src: str, seed: int, count: int = DEFAULT_COUNT) -> list[dict]:
    """`count` distinct held-out mutants of `src` (single and two-point), reproducible from `seed`."""
    rng = random.Random(seed)
    sites = _sites(src)
    lines = src.split("\n")
    seen, out = set(), []
    tries = 0
    while sites and len(out) < count and tries < 50 * count:
        tries += 1
        k = 1 if len(sites) < 2 or rng.random() < 0.6 else 2
        chosen = rng.sample(sites, k)
        if k == 2 and chosen[0][1] == chosen[1][1]:
            continue
        m = lines
        for site in sorted(chosen, key=lambda s: s[1]):
            m = _apply(m, site, rng)
        text = "\n".join(m)
        if text == src or text in seen:
            continue
        seen.add(text)
        out.append({"operators": [s[0] for s in chosen], "lines": [s[1] for s in chosen], "text": text})
    return out


def run(cfg, e, secret: str, count: int = DEFAULT_COUNT, log=print) -> dict:
    """Generate and judge the held-out mutants of one kernel; returns the report (also written to build/)."""
    from . import stages as S
    from . import verus as V
    from .commands import load_lint
    lint = load_lint(cfg)
    base = V.build_base(cfg, log=lambda *_: None)
    V.run(cfg, e.spec, base)
    kc = e.kernel
    muts = generate(kc.root.read_text(encoding="utf-8"), kernel_seed(secret, e.dir.name), count)
    work = cfg.build / "heldout" / e.dir.name
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx, m in enumerate(muts):
        f = work / f"h{idx:03d}.rs"
        f.write_text(m["text"], encoding="utf-8", newline="\n")
        verdict = S.judge_mutant(cfg, lint, base, e, kc, f)
        rows.append({"operators": m["operators"], "lines": m["lines"], "verdict": verdict, "file": f.name})
        log(f"  {'+'.join(m['operators'])}@{m['lines']}: {verdict}")
    report = {"entry": e.dir.name, "seed_schema": "single-kernel-v1", "count": len(rows),
              "killed": sum(r["verdict"].startswith("killed") for r in rows),
              "survived": [r for r in rows if r["verdict"] == "SURVIVED"], "mutants": rows}
    (work / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def secret_from_env() -> str | None:
    s = os.environ.get(SEED_ENV, "")
    return s or None
