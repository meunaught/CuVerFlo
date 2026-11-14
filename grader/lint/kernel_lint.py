#!/usr/bin/env python3
"""kernel_lint — TRUSTED syntactic checks for kernel sources (docs/04-trusted-model.md §5, item 6).

Verus cannot see these properties, so they are part of the trusted computing base (TCB.toml).

  L1 trust scan      no escape hatches inside `verus! { }`: assume, admit, assume_new, external_body,
                     external, uninterp, assume_specification, unsafe, cfg/cfg_attr, extern crate, and
                     no #[verifier::...] attribute outside ALLOWED_VERIFIER_ATTRS.
  L2 glue shape      outside `verus!` only the device entry module
                     `#[cfg(target_arch = "nvptx64")] mod entry { ... }` (and a host `main`) may exist;
                     the glue calls exactly one `*_body(` and uses `Tracked::assume_new()` exactly once.
  L3 plan uniformity requires-clauses `l.bplan() == ...` / `l.gplan() == ...` must not mention a
                     thread-varying value, so every thread of a block receives the same plan.
  L5 entry contract  an entry kernel has a `*_body` ensuring body_post(..)/body_post_bits(..) and a
                     `proof fn launch_meets_spec` requiring pre(..) and launch_post(..), ensuring post(..).
  L6 spec purity     a task spec crate contains only spec/proof functions inside verus! and nothing outside.
  L4 barrier sites   a barrier -- `sync_threads(`, the phase skeleton's `run_block(`, or a call to a function
                     that (transitively) contains one -- must not sit under `if`/`match`/`while`/`for`/`loop`
                     whose condition, scrutinee or iterator mentions a thread-varying value; and a barrier function must
                     not `return`/`break`/`continue`/`?` under thread-varying control.

Thread-varying values: `tid`, SIMT thread-index intrinsics, and every local assigned (transitively) from
them. The checker is deliberately conservative: it may reject safe code, and must never accept unsafe code
in the fragment the templates use. Exit status: 0 = all files pass, 1 = violations, 2 = usage error.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

FORBIDDEN = [
    (r"\bassume\s*\(", "assume"),
    (r"\badmit\s*\(", "admit"),
    (r"assume_new", "Tracked::assume_new"),
    (r"external_body", "external_body"),
    (r"verifier::external\b", "verifier::external"),
    (r"\buninterp\b", "uninterp"),
    (r"\baxiom\b", "axiom"),
    (r"assume_specification", "assume_specification"),
    (r"\bunsafe\b", "unsafe"),
    (r"#\s*\[\s*cfg\b", "#[cfg]"),
    (r"\bcfg_attr\b", "cfg_attr"),
    (r"\bextern\s+crate\b", "extern crate"),
]
ALLOWED_VERIFIER_ATTRS = {"trigger", "loop_isolation", "spinoff_prover", "rlimit"}
SEED_TV = {"tid", "_thread_idx_x", "_thread_idx_y", "_thread_idx_z"}
CONTROL = re.compile(r"^(if|while|for|match|loop|else-of)\b")


@dataclass(frozen=True)
class Violation:
    rule: str
    line: int
    message: str

    def __str__(self) -> str:
        return f"{self.rule} line {self.line}: {self.message}"


def _blank(m: re.Match) -> str:
    return re.sub(r"[^\n]", " ", m.group(0))


_RAW_LITERAL = re.compile(r'(?:br|r)(#*)"')
_CHAR_LITERAL = re.compile(r"'(?:\\(?:u\{[0-9a-fA-F]+\}|x[0-9a-fA-F]{2}|.)|[^'\\\r\n])'")


def lex_source(src: str, strings: bool = True) -> str:
    """Mask Rust comments/literals without changing offsets, including nested/raw forms.

    Unsupported or unterminated tokens fail closed instead of hiding trailing code.
    Lifetimes are retained; character literals are masked.
    """
    out = list(src)
    i = 0
    def blank(a, b):
        for k in range(a, b):
            if out[k] not in "\r\n":
                out[k] = " "
    while i < len(src):
        start = i
        if src.startswith("//", i):
            i = src.find("\n", i)
            if i < 0:
                i = len(src)
            blank(start, i)
        elif src.startswith("/*", i):
            i += 2
            depth = 1
            while i < len(src) and depth:
                if src.startswith("/*", i):
                    depth += 1
                    i += 2
                elif src.startswith("*/", i):
                    depth -= 1
                    i += 2
                else:
                    i += 1
            if depth:
                raise ValueError("unterminated block comment")
            blank(start, i)
        else:
            raw = _RAW_LITERAL.match(src, i)
            if raw:
                end = src.find('"' + raw[1], raw.end())
                if end < 0:
                    raise ValueError("unterminated raw string")
                i = end + 1 + len(raw[1])
                if strings:
                    blank(start, i)
            elif src[i] == '"':
                i += 1
                while i < len(src) and src[i] != '"':
                    i += 2 if src[i] == "\\" else 1
                if i >= len(src):
                    raise ValueError("unterminated string")
                i += 1
                if strings:
                    blank(start, i)
            elif src[i] == "'" and (char := _CHAR_LITERAL.match(src, i)):
                i = char.end()
                if strings:
                    blank(start, i)
            else:
                i += 1
    return "".join(out)


def strip_comments_and_strings(src: str) -> str:
    return lex_source(src)


def _match_brace(s: str, open_idx: int) -> int:
    depth = 0
    for j in range(open_idx, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return j
    raise ValueError("unbalanced braces")


def find_verus_block(src: str) -> tuple[int, int, int] | None:
    m = re.search(r"\bverus!\s*\{", src)
    if not m:
        return None
    ob = m.end() - 1
    return m.start(), ob + 1, _match_brace(src, ob)


def _line(src: str, pos: int) -> int:
    return src.count("\n", 0, pos) + 1


def thread_varying(body: str) -> set[str]:
    tv = set(SEED_TV)
    assign = re.compile(r"(?:\blet\s+(?:mut\s+)?)?\b([A-Za-z_]\w*)\s*(?::[^=;{}]+)?=(?![=>])([^;]*);")
    changed = True
    while changed:
        changed = False
        for m in assign.finditer(body):
            name, rhs = m.group(1), m.group(2)
            if name not in tv and _mentions(rhs, tv):
                tv.add(name)
                changed = True
    return tv


def _mentions(text: str, names: set[str]) -> bool:
    """True if `text` uses one of `names` as a variable (not as a field or method, e.g. `x.tid()`)."""
    return any(re.search(rf"(?<![.\w]){re.escape(n)}\b", text) for n in names)


def enclosing_heads(body: str, pos: int) -> list[str]:
    """Headers (condition text) of every `{`-block enclosing pos, innermost first."""
    heads, depth = [], 0
    for j in range(pos - 1, -1, -1):
        c = body[j]
        if c == "}":
            depth += 1
        elif c == "{":
            if depth:
                depth -= 1
                continue
            start = max(body.rfind(";", 0, j), body.rfind("{", 0, j), body.rfind("}", 0, j)) + 1
            head = body[start:j].strip()
            # loop invariants / decreases / proof-clause text are not conditions
            head = re.split(r"\b(?:invariant|decreases|ensures|requires)\b", head)[0].strip()
            if re.fullmatch(r"else", head) or head.endswith(" else") or head == "else":
                prev_if = body.rfind("if ", 0, start)
                head = "else-of: " + body[prev_if:start]
            heads.append(head)
    return heads


@dataclass
class Fn:
    name: str
    sig: str
    body: str
    body_offset: int  # offset of body within the verus block


def functions(block: str) -> list[Fn]:
    out = []
    for fm in re.finditer(r"\bfn\s+(\w+)", block):
        depth, j = 0, fm.end()
        while j < len(block):
            ch = block[j]
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth -= 1
            elif ch == ";" and depth == 0:  # declaration without body
                j = -1
                break
            elif ch == "{" and depth == 0:
                close = _match_brace(block, j)
                after = re.compile(r"\s*").match(block, close + 1).end()
                # A braced expression in a Verus contract is not the function
                # body: if/match arms can be followed by another arm, a clause
                # separator/operator, or the actual body opening brace.
                continuation = (after < len(block) and block[after] in ";,({[.+-*/%&|^<>=!?")
                continuation |= bool(re.match(
                    r"(?:else|as|is|has|matches|implies|requires|ensures|recommends|decreases|returns|opens_invariants|no_unwind|when|via)\b",
                    block[after:]))
                if continuation:
                    j = close + 1
                    continue
                break
            j += 1
        if j < 0 or j >= len(block):
            continue
        k = _match_brace(block, j)
        out.append(Fn(fm.group(1), block[fm.end():j], block[j:k + 1], j))
    return out


def _clause_rhs(sig: str, start: int) -> str:
    """The expression starting at `start`, up to the next comma at bracket depth 0."""
    depth = 0
    for j in range(start, len(sig)):
        ch = sig[j]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                return sig[start:j]
            depth -= 1
        elif ch == "," and depth == 0:
            return sig[start:j]
    return sig[start:]


def lint_source(src_raw: str, kind: str = "kernel") -> list[Violation]:
    """kind: "kernel" (templates), "entry-kernel" (adds L5), "ref" (reference crate), "spec" (task spec, L6)."""
    try:
        src = strip_comments_and_strings(src_raw)
        src_s = lex_source(src_raw, strings=False)
    except ValueError as err:
        return [Violation("L0", 1, str(err))]
    # comments stripped but string literals kept (L2 inspects `target_arch = "nvptx64"`, `extern "ptx-kernel"`)
    vb = find_verus_block(src)
    if vb is None:
        return [Violation("L0", 1, "no verus! block")]
    vstart, bstart, bend = vb
    block = src[bstart:bend]
    viol: list[Violation] = []

    # L1
    for pat, what in FORBIDDEN:
        for m in re.finditer(pat, block):
            viol.append(Violation("L1", _line(src, bstart + m.start()), f"forbidden construct `{what}` inside verus!"))
    for m in re.finditer(r"#\s*\[\s*verifier::(\w+)", block):
        if m.group(1) not in ALLOWED_VERIFIER_ATTRS:
            viol.append(Violation("L1", _line(src, bstart + m.start()), f"verifier attribute `{m.group(1)}` is not allowed"))

    outside = src_s[:vstart] + " " * (bend + 1 - vstart) + src_s[bend + 1:]
    top = re.sub(r"\bverus!\s*\{", "", outside)

    if kind == "spec":
        # a task spec is implementation-independent: only spec and proof functions, nothing outside verus!
        for fm in re.finditer(r"\bfn\s+(\w+)", block):
            head = block[max(block.rfind(";", 0, fm.start()), block.rfind("}", 0, fm.start()),
                             block.rfind("{", 0, fm.start())) + 1:fm.start()]
            if not re.search(r"\b(spec|proof)\b", head):
                viol.append(Violation("L6", _line(src, bstart + fm.start()), f"executable function `{fm.group(1)}` in a spec crate"))
        for m in re.finditer(r"\b(fn|mod|impl|struct|enum)\s+(\w+)", top):
            viol.append(Violation("L6", _line(src, m.start()), f"`{m.group(1)} {m.group(2)}` outside verus! in a spec crate"))
        return viol

    if kind == "ref":
        # the reference crate may only add a host FFI module outside verus!
        for m in re.finditer(r"\bmod\s+(\w+)", top):
            pre = top[max(0, m.start() - 120):m.start()]
            if m.group(1) != "host_ffi" or 'not(target_arch = "nvptx64")' not in pre:
                viol.append(Violation("L2", _line(src, m.start()), f"module `{m.group(1)}` outside verus! is not the host FFI glue"))
        hm = re.search(r"\bmod\s+host_ffi\s*\{", top)
        hend = _match_brace(top, hm.end() - 1) if hm else -1
        for fm in re.finditer(r"\bfn\s+(\w+)", top):
            before = top[max(0, fm.start() - 40):fm.start()]
            if not (hm and hm.start() < fm.start() < hend) or 'extern "C"' not in before:
                viol.append(Violation("L2", _line(src, fm.start()), f"function `{fm.group(1)}` outside verus! is not an extern \"C\" function of host_ffi"))
        return viol

    # L2 (kernels)
    for m in re.finditer(r"\bmod\s+(\w+)", top):
        pre = top[max(0, m.start() - 120):m.start()]
        if m.group(1) != "entry" or 'target_arch = "nvptx64"' not in pre:
            viol.append(Violation("L2", _line(src, m.start()), f"module `{m.group(1)}` outside verus! is not the nvptx entry glue"))
    em = re.search(r"\bmod\s+entry\s*\{", top)
    if em:
        glue = top[em.end() - 1:_match_brace(top, em.end() - 1) + 1]
        n_new = len(re.findall(r"Tracked::assume_new\s*\(\s*\)", glue))
        n_body = len(re.findall(r"\b\w+_body\s*\(", glue))
        if n_new != 1:
            viol.append(Violation("L2", _line(src, em.start()), f"entry glue uses Tracked::assume_new() {n_new} times (must be 1)"))
        if n_body != 1:
            viol.append(Violation("L2", _line(src, em.start()), f"entry glue calls {n_body} *_body functions (must be 1)"))
        for fm in re.finditer(r"\bfn\s+(\w+)", glue):
            before = glue[max(0, fm.start() - 40):fm.start()]
            if fm.group(1) != "panic" and 'extern "ptx-kernel"' not in before:
                viol.append(Violation("L2", _line(src, em.start()), f"function `{fm.group(1)}` in entry glue is not a kernel entry or panic handler"))
    for fm in re.finditer(r"\bfn\s+(\w+)", top):
        inside_entry = em is not None and em.start() < fm.start() < _match_brace(top, em.end() - 1)
        if not inside_entry and fm.group(1) != "main":
            viol.append(Violation("L2", _line(src, fm.start()), f"function `{fm.group(1)}` outside verus! (only the entry glue and `main` are allowed)"))

    # L3 / L4
    fns = functions(block)
    names = {f.name for f in fns}
    # barrier primitives: the model's `sync_threads` and the phase skeleton's driver `run_block` (kbv_skeleton), which
    # executes one barrier between consecutive phases
    barrier_fns = {f.name for f in fns if re.search(r"\b(sync_threads|run_block)\s*\(", f.body)}
    changed = True
    while changed:  # transitive: functions calling barrier functions are barrier functions
        changed = False
        for f in fns:
            if f.name not in barrier_fns and any(re.search(rf"\b{re.escape(b)}\s*\(", f.body) for b in barrier_fns):
                barrier_fns.add(f.name)
                changed = True
    barrier_call = re.compile(r"\b(sync_threads|run_block|" + "|".join(map(re.escape, sorted(barrier_fns))) + r")\s*\(") if barrier_fns else re.compile(r"\b(sync_threads|run_block)\s*\(")
    for f in fns:
        tv = thread_varying(f.body)
        for cm in re.finditer(r"l\.(bplan|gplan)\(\)\s*==\s*", f.sig):
            if _mentions(_clause_rhs(f.sig, cm.end()), tv):
                viol.append(Violation("L3", _line(src, bstart + block.find(f.sig) + cm.start()), f"{cm.group(1)} depends on a thread-varying value"))
        is_barrier_fn = f.name in barrier_fns
        for bm in barrier_call.finditer(f.body):
            if bm.group(1) == f.name:
                continue
            for head in enclosing_heads(f.body, bm.start()):
                if CONTROL.match(head) and _mentions(head, tv):
                    viol.append(Violation("L4", _line(src, bstart + f.body_offset + bm.start()),
                                          f"barrier `{bm.group(1)}` under thread-varying control `{head[:60]}`"))
                    break
        if is_barrier_fn:
            for xm in re.finditer(r"\breturn\b|\bbreak\b|\bcontinue\b|\?\s*;", f.body):
                for head in enclosing_heads(f.body, xm.start()):
                    if CONTROL.match(head) and _mentions(head, tv):
                        viol.append(Violation("L4", _line(src, bstart + f.body_offset + xm.start()),
                                              "early exit under thread-varying control in a barrier function"))
                        break

    # L5 (entry kernels): the contract link used by the grid-composition rule (docs/04 §4.1)
    if kind == "entry-kernel":
        bodies = [f for f in fns if f.name.endswith("_body")]
        if not bodies:
            viol.append(Violation("L5", 1, "no `*_body` kernel function"))
        for f in bodies:
            ens = f.sig.split("ensures", 1)[1] if "ensures" in f.sig else ""
            if not re.search(r"\bbody_post(_bits|_i64)?\s*\(", ens):
                viol.append(Violation("L5", _line(src, bstart + block.find(f.sig)), f"`{f.name}` must ensure body_post(..) or body_post_bits(..)"))
        lm = [f for f in fns if f.name == "launch_meets_spec"]
        if not lm:
            viol.append(Violation("L5", 1, "missing `proof fn launch_meets_spec`"))
        else:
            sig = lm[0].sig
            req, _, ens = sig.partition("ensures")
            if not re.search(r"\blaunch_post(_bits|_i64)?\s*\(", req) or not re.search(r"(?<![.\w])post\s*\(", ens) \
                    or not re.search(r"(?<![.\w])pre\s*\(", req):
                viol.append(Violation("L5", _line(src, bstart + block.find(sig)),
                                      "launch_meets_spec must require pre(..) and launch_post(..) and ensure post(..)"))
            head = block[:block.find(sig)].rsplit("\n", 1)[-1]
            if "proof" not in head:
                viol.append(Violation("L5", _line(src, bstart + block.find(sig)), "launch_meets_spec must be a proof fn"))
    return viol


def kind_of(path: str | Path) -> str:
    p = Path(path).as_posix()
    if re.search(r"entries/[^/]+/spec/spec\.rs$", p):
        return "spec"
    if re.search(r"entries/[^/]+/spec/ref_exec\.rs$", p):
        return "ref"
    if re.search(r"entries/[^/]+/kernel/kernel\.rs$", p):
        return "entry-kernel"
    return "kernel"


def lint_file(path: str | Path, kind: str | None = None) -> list[Violation]:
    return lint_source(Path(path).read_text(encoding="utf-8"), kind or kind_of(path))


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: kernel_lint.py FILE...", file=sys.stderr)
        return 2
    bad = 0
    for p in argv:
        v = lint_file(p)
        print(f"{p}: {'PASS' if not v else 'FAIL'}")
        for x in v:
            print(f"    {x}")
        bad += bool(v)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
