"""List every trusted declaration in the model and the proof libraries, read from the source text.

    bench inventory [--markdown] [DIR ...]       default: gpu_model/src and lib/*/src

A trusted declaration is one Verus accepts without proof:
  axiom      `axiom fn` (kfloat's broadcast axioms) or a proof fn whose body is `admit()`
  binding    an exec fn marked #[verifier::external_body]: Verus trusts its ensures; the code runs on the GPU
  opaque     a struct marked #[verifier::external_body]: Verus sees the type, not its fields
  uninterp   an `uninterp spec fn`: no definition; only the axioms above say anything about it
  assume     `assume(...)` anywhere (there should be none)
This is a syntactic listing, for reading alongside the source; it is not itself a check.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ARTIFACT = Path(__file__).resolve().parents[1]
PROOF_BASE = ARTIFACT.parent / "proof-base"
TOKEN = re.compile(
    r"(?P<ext>#\[verifier::external_body\])"
    r"|(?P<struct>\bpub(?:\([^)]*\))?\s+(?:tracked\s+)?struct\s+(?P<sname>\w+))"
    r"|(?P<fn>\b(?:pub(?:\([^)]*\))?\s+)?(?:broadcast\s+)?(?:(?P<axiom>axiom)\s+fn"
    r"|(?:open\s+|closed\s+)?(?P<uninterp>uninterp\s+)?(?P<kind>spec|proof)?\s*fn)\s+(?P<fname>\w+))"
    r"|(?P<assume>\bassume\s*\()")
ADMIT_ONLY = re.compile(r"\{\s*admit\(\);?\s*\}")


def scan(path: Path) -> list[tuple[str, str, int]]:
    text = path.read_text(encoding="utf-8")
    code = re.sub(r"//[^\n]*", lambda m: " " * len(m.group()), text)
    out, external = [], False
    for m in TOKEN.finditer(code):
        line = code.count("\n", 0, m.start()) + 1
        if m["ext"]:
            external = True
        elif m["struct"]:
            if external:
                out.append(("opaque", m["sname"], line))
            external = False
        elif m["assume"]:
            out.append(("assume", "assume(...)", line))
        elif m["fn"]:
            name = m["fname"]
            if external:
                out.append(("binding", name, line))
            elif m["axiom"]:
                out.append(("axiom", name, line))
            elif m["uninterp"]:
                out.append(("uninterp", name, line))
            elif m["kind"] == "proof":
                rest = code[m.end():]
                b = rest.find("{")
                if b >= 0 and ADMIT_ONLY.fullmatch(rest[b:rest.find("}", b) + 1]):
                    out.append(("axiom", name, line))
            external = False
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bench inventory")
    p.add_argument("--markdown", action="store_true")
    p.add_argument("dirs", nargs="*")
    a = p.parse_args(argv)
    dirs = [Path(d) for d in a.dirs] or [PROOF_BASE / "gpu_model" / "src", *sorted((PROOF_BASE / "lib").glob("*/src"))]
    totals: dict[str, int] = {}
    rows = []
    for d in dirs:
        for f in sorted(d.rglob("*.rs")):
            for kind, name, line in scan(f):
                totals[kind] = totals.get(kind, 0) + 1
                rows.append((kind, f.relative_to(PROOF_BASE) if f.is_relative_to(PROOF_BASE) else f, line, name))
    order = {"axiom": 0, "assume": 1, "binding": 2, "opaque": 3, "uninterp": 4}
    rows.sort(key=lambda r: (order[r[0]], str(r[1]), r[2]))
    if a.markdown:
        print("| kind | file:line | name |\n|---|---|---|")
        for kind, f, line, name in rows:
            print(f"| {kind} | `{f}:{line}` | `{name}` |")
    else:
        for kind, f, line, name in rows:
            print(f"{kind:<9} {str(f) + ':' + str(line):<36} {name}")
    print("\n" + ", ".join(f"{totals.get(k, 0)} {k}" for k in order))
    return 0


if __name__ == "__main__":
    sys.exit(main())
