"""SPECDIFF: compare a changed task spec with its predecessor (docs/07 §2 V3, docs/06 §3).

The obligations follow VeriContest/VERINA's specification comparison, with g = the old (frozen) spec and
c = the new one, over the same parameters:

    A1  pre-permissive    pre_old(x) ==> pre_new(x)                          the new spec accepts every old input
    A2  pre-restrictive   pre_new(x) ==> pre_old(x)                          ... and no other
    B1  post-sound        pre_old(x) && post_new(x, y) ==> post_old(x, y)    the new spec admits no wrong answer
    B2  post-complete     pre_old(x) && post_old(x, y) ==> post_new(x, y)    ... and rejects no right answer

"Not weaker" is A1 and B1. Controls detect vacuity: CTL_PRE_OLD (pre_old contradictory) and CTL_POST_NEW
(pre_old && post_new contradictory, i.e. the new postcondition admits no output). A control that verifies fires.

The one invariant: no verdict is ever derived from a failed proof. An obligation is PROVED only when Verus
verifies it (in one generated crate, no hints); everything else is UNKNOWN. SPECDIFF never refutes.

Both specs are placed in one crate as modules `old` and `new`. A spec function of the old spec whose text is
identical to the new one's (comments and whitespace ignored), and all of whose callees in the spec are also shared,
is replaced by a delegation to the new one: identical closed definitions denote the same function, and the
delegation lets the solver see it without induction (the same idea as VeriContest's `identify_helpers`).
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config

OBLIGATIONS = ("A1", "A2", "B1", "B2")
CONTROLS = ("CTL_PRE_OLD", "CTL_POST_NEW")
VERDICTS = ("EQUIVALENT", "NOT_WEAKER", "UNKNOWN", "VACUOUS", "INCOMPARABLE_SIGNATURE", "NOT_ELABORABLE")


@dataclass
class SpecFn:
    name: str
    params: list[tuple[str, str]]   # (name, type)
    ret: str
    text: str                       # full item text
    body: str


@dataclass
class Result:
    verdict: str
    obligations: dict = field(default_factory=dict)   # key -> "PROVED" | "UNKNOWN"
    controls: dict = field(default_factory=dict)      # key -> "FIRED" | "not detected" | "UNKNOWN"
    shared: list = field(default_factory=list)        # old spec fns delegated to identical new ones
    detail: str = ""

    @property
    def not_weaker(self) -> bool:
        return self.verdict in ("EQUIVALENT", "NOT_WEAKER")

    def as_dict(self) -> dict:
        return {"verdict": self.verdict, "not_weaker": self.not_weaker, "obligations": self.obligations,
                "controls": self.controls, "shared": self.shared, "detail": self.detail}


def _strip_comments(s: str) -> str:
    from .commands import load_lint
    return load_lint(Config(Path(__file__).resolve().parents[2])).lex_source(s, strings=False)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", _strip_comments(s)).strip()


def _match(s: str, i: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for j in range(i, len(s)):
        if s[j] == open_ch:
            depth += 1
        elif s[j] == close_ch:
            depth -= 1
            if depth == 0:
                return j
    raise ValueError("unbalanced")


def split_spec(src: str) -> tuple[list[str], str]:
    """The `use` lines outside verus! and the text inside the verus! block."""
    m = re.search(r"\bverus!\s*\{", src)
    if not m:
        raise ValueError("no verus! block")
    end = _match(src, m.end() - 1, "{", "}")
    uses = [ln.strip() for ln in src[:m.start()].splitlines() if ln.strip().startswith("use ")]
    return uses, src[m.end():end]


def _split_params(text: str) -> list[tuple[str, str]]:
    out, depth, cur = [], 0, ""
    for ch in text:
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
            continue
        depth += ch in "(<["
        depth -= ch in ")>]"
        cur += ch
    out.append(cur)
    res = []
    for p in out:
        if p.strip():
            n, _, t = p.partition(":")
            res.append((n.strip(), _norm(t)))
    return res


def same_params(left, right):
    """Compare names and type tokens without making layout part of the ABI."""
    tokens = lambda ps: [(name, re.findall(r"\w+|[^\s]", typ)) for name, typ in ps]
    return tokens(left) == tokens(right)


def spec_fns(block: str) -> dict[str, SpecFn]:
    """Every `spec fn` item of a verus! block (with its doc comments dropped)."""
    out = {}
    src = _strip_comments(block)
    for m in re.finditer(r"(?:pub\s+)?(?:open\s+|closed\s+)?spec\s+fn\s+(\w+)", src):
        po = src.index("(", m.end())
        pc = _match(src, po, "(", ")")
        bo = src.index("{", pc)
        bc = _match(src, bo, "{", "}")
        head = src[pc + 1:bo]
        ret = head.split("->", 1)[1].split("decreases")[0].strip() if "->" in head else ""
        out[m.group(1)] = SpecFn(m.group(1), _split_params(src[po + 1:pc]), _norm(ret), src[m.start():bc + 1],
                                 src[bo:bc + 1])
    return out


def _callees(f: SpecFn, names: set[str]) -> set[str]:
    return {n for n in names if n != f.name and re.search(rf"(?<![\w.:]){re.escape(n)}\s*[(<]", f.body)}


def shared_fns(old: dict[str, SpecFn], new: dict[str, SpecFn]) -> set[str]:
    """Greatest set of old spec fns textually identical to the new ones whose callees are all in the set."""
    names = set(old)
    shared = {n for n in old if n in new and _norm(old[n].text) == _norm(new[n].text)}
    changed = True
    while changed:
        changed = False
        for n in sorted(shared):
            if not _callees(old[n], names) <= shared:
                shared.discard(n)
                changed = True
    return shared


def _delegate(f: SpecFn) -> str:
    """`f` defined as the new module's function of the same name (same signature)."""
    head = f.text[:f.text.index("{", f.text.index(")"))]
    head = re.sub(r"\bdecreases\b.*$", "", head, flags=re.S).rstrip()
    args = ", ".join(n for n, _ in f.params)
    return f"{head} {{ crate::new::{f.name}({args}) }}"


def render(old_src: str, new_src: str) -> tuple[str, dict[str, int], list[str]] | str:
    """The comparison crate, the line of each obligation function, and the shared helpers; or an
    INCOMPARABLE_SIGNATURE reason."""
    ou, ob = split_spec(old_src)
    nu, nb = split_spec(new_src)
    of, nf = spec_fns(ob), spec_fns(nb)
    for need in ("pre", "post"):
        if need not in of or need not in nf:
            return f"`{need}` missing from the {'old' if need not in of else 'new'} spec"
        if not same_params(of[need].params, nf[need].params):
            return f"`{need}` parameters differ: {of[need].params} vs {nf[need].params}"
    pre_p, post_p = of["pre"].params, of["post"].params
    pre_names = [n for n, _ in pre_p]
    if not set(pre_names) <= {n for n, _ in post_p}:
        return "the parameters of `pre` are not among those of `post`"
    shared = shared_fns(of, nf)
    old_block = _strip_comments(ob)
    for n in sorted(shared):
        old_block = old_block.replace(of[n].text, _delegate(of[n]))
    decl = lambda ps: ", ".join(f"{n}: {t}" for n, t in ps)
    pre_args, post_args = ", ".join(pre_names), ", ".join(n for n, _ in post_p)
    ob_ = {
        "A1": (decl(pre_p), f"old::pre({pre_args}) ==> new::pre({pre_args})", None),
        "A2": (decl(pre_p), f"new::pre({pre_args}) ==> old::pre({pre_args})", None),
        "B1": (decl(post_p), f"old::pre({pre_args}) && new::post({post_args}) ==> old::post({post_args})", None),
        "B2": (decl(post_p), f"old::pre({pre_args}) && old::post({post_args}) ==> new::post({post_args})", None),
        "CTL_PRE_OLD": (decl(pre_p), "false", f"old::pre({pre_args})"),
        "CTL_POST_NEW": (decl(post_p), "false", f"old::pre({pre_args}) && new::post({post_args})"),
    }
    # Verus imports must retain dependency order (e.g. orders before moments).
    # Alphabetical sorting can make two individually valid specs unelaborable.
    uses = list(dict.fromkeys(u for u in ou + nu if "prelude" not in u))
    lines = ["#![allow(unused)]", "use vstd::prelude::*;", *uses, "",
             "pub mod old {", "    use vstd::prelude::*;", *[f"    {u}" for u in ou], "    verus! {", old_block, "    }", "}",
             "pub mod new {", "    use vstd::prelude::*;", *[f"    {u}" for u in nu], "    verus! {", _strip_comments(nb),
             "    }", "}", "", "verus! {"]
    for key, (params, concl, req) in ob_.items():
        lines.append(f"proof fn specdiff_{key.lower()}({params})")
        if req:
            lines.append(f"    requires {req},")
        lines.append(f"    ensures {concl},")
        lines.append("{")
        lines.append("}")
    lines.append("} // verus!")
    text = "\n".join(lines) + "\n"
    # the line of each obligation function in the final text (the rendered specs span many lines)
    where = {k: text[:text.index(f"proof fn specdiff_{k.lower()}(")].count("\n") + 1 for k in ob_}
    return text, where, sorted(shared)


def compare(cfg: Config, old_src: str, new_src: str, work: Path) -> Result:
    from . import verus as V
    r = render(old_src, new_src)
    if isinstance(r, str):
        return Result("INCOMPARABLE_SIGNATURE", detail=r)
    text, where, shared = r
    work.mkdir(parents=True, exist_ok=True)
    f = work / "specdiff_cmp.rs"
    f.write_text(text, encoding="utf-8", newline="\n")
    base = V.build_base(cfg, log=lambda *_: None)
    res = V.run(cfg, V.Crate("specdiff_cmp", f, "kernel"), base, extra=["--multiple-errors", "20"])
    if res.verified is None:
        return Result("NOT_ELABORABLE", shared=shared, detail=res.output[-2000:])

    def unknown(detail):
        return Result("UNKNOWN", {k: "UNKNOWN" for k in OBLIGATIONS},
                      {k: "UNKNOWN" for k in CONTROLS}, shared, detail)

    if res.errors is None or (res.returncode != 0 and res.errors == 0):
        return unknown("Verus did not complete normally; no relation established")
    if res.verified + res.errors < len(OBLIGATIONS) + len(CONTROLS):
        return unknown("Verus summary does not account for every comparison obligation and control")
    if res.errors and not res.diagnostics:
        return unknown("Verus reported errors without attributable diagnostics")
    spans = sorted(where.items(), key=lambda kv: kv[1])
    failed = set()
    for diag in res.diagnostics:
        lines = [ln for p, ln in diag.locations if Path(p).name == f.name]
        owners = set()
        for ln in lines:
            owner = [k for k, start in spans if start <= ln]
            if not owner:
                # An invalid supporting spec/proof poisons every implication, even
                # if another error was successfully attributed to an obligation.
                return unknown("Verus reported an error outside the comparison obligations")
            owners.add(owner[-1])
        if len(owners) != 1:
            return unknown("Verus error cannot be attributed to one comparison obligation")
        failed.update(owners)
    # The summary counts failing functions, not diagnostic messages. Reconcile
    # it before treating unreported obligations/controls as established.
    if res.errors != len(failed):
        return unknown("Verus error count does not match attributed failing obligations")
    obl = {k: ("UNKNOWN" if k in failed else "PROVED") for k in OBLIGATIONS}
    ctl = {k: ("not detected" if k in failed else "FIRED") for k in CONTROLS}
    if any(v == "FIRED" for v in ctl.values()):
        verdict = "VACUOUS"
    elif all(obl[k] == "PROVED" for k in OBLIGATIONS):
        verdict = "EQUIVALENT"
    elif obl["A1"] == "PROVED" and obl["B1"] == "PROVED":
        verdict = "NOT_WEAKER"
    else:
        verdict = "UNKNOWN"
    return Result(verdict, obl, ctl, shared)


# ---------------- the frozen predecessor of a spec, from git ----------------

def frozen_text(cfg: Config, rel: str, sha256: str) -> str | None:
    """The committed version of `rel` whose (line-ending-normalised) SHA-256 is `sha256`, searched in git history."""
    import hashlib
    try:
        revs = subprocess.run(["git", "log", "--format=%H", "--", rel], cwd=cfg.root, capture_output=True, text=True,
                              check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return None
    for h in revs:
        blob = subprocess.run(["git", "show", f"{h}:{rel}"], cwd=cfg.root, capture_output=True)
        if blob.returncode == 0 and hashlib.sha256(blob.stdout.replace(b"\r\n", b"\n")).hexdigest() == sha256:
            return blob.stdout.decode("utf-8")
    return None
