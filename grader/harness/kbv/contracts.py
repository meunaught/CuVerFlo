"""Reviewed, fixed launch/domain scaffolds and generated caller obligations.

The constructor may change a computation and its proof, but not the public domain,
ABI, imports or device glue. Capturing a scaffold is preparation, not approval:
contract.json is checked against the kernel and bound by the interface freeze.
The caller invokes the executable body on every input in the recorded domain.
"""
from __future__ import annotations

import hashlib
import json
import re

from .config import ConfigError
from . import specdiff


def norm(s):
    return re.sub(r"\s+", "", s)


def items(cfg, source):
    from .commands import load_lint
    lint = load_lint(cfg)
    clean = lint.strip_comments_and_strings(source)
    vb = lint.find_verus_block(clean)
    if vb is None:
        raise ConfigError("missing Verus block")
    _, begin, end = vb
    block = clean[begin:end]
    fns = lint.functions(block)
    if len({f.name for f in fns}) != len(fns):
        raise ConfigError("duplicate function names")
    return lint, clean, vb, fns


def capture(cfg, e):
    src = e.kernel.root.read_text(encoding="utf-8")
    lint, clean, vb, fs = items(cfg, src)
    if lint.lint_source(src, "entry-kernel"):
        raise ConfigError("cannot capture a lint-invalid scaffold")
    b = [f for f in fs if f.name.endswith("_body")]
    links = [f for f in fs if f.name == "launch_meets_spec"]
    if len(b) != 1 or len(links) != 1:
        raise ConfigError("the canonical scaffold requires one body and one launch theorem")
    headers = {f.name: f.sig for f in [*b, *links]}
    _, block = specdiff.split_spec(src)
    local = specdiff.spec_fns(block)
    domain = b[0].sig.split("requires", 1)[-1].split("ensures", 1)[0]
    locked = set()
    todo = {n for n in local if re.search(rf"\b{n}\s*\(", domain)}
    while todo:
        name = todo.pop()
        locked.add(name)
        todo |= {n for n in local if n not in locked and re.search(rf"\b{n}\s*\(", local[name].body)}
    doc = {"schema": 1, "body": b[0].name, "headers": headers,
           "domain_helpers": {n: local[n].text for n in sorted(locked)},
           "outside": lint.lex_source(src, strings=False)[:vb[0]] + lint.lex_source(src, strings=False)[vb[2] + 1:],
           "reference_spec_sha256": specdiff_hash(e.spec.root)}
    path = e.dir / "kernel/contract.json"
    if (e.dir / "spec/FROZEN.sha256").exists():
        raise ConfigError("the public scaffold is frozen; use the frozen-interface process")
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def bind_literals(cfg, e):
    """Upgrade an unapproved captured scaffold to bind literal-bearing glue.

    This changes public interface metadata and must be validated and included
    in any subsequent frozen-interface change request.
    """
    path = e.dir / "kernel/contract.json"
    doc = json.loads(path.read_text())
    source = e.kernel.root.read_text()
    lint, clean, vb, _ = items(cfg, source)
    if lint.lint_source(source, "entry-kernel"): raise ConfigError("cannot bind lint-invalid device glue")
    if norm(doc["outside"]) != norm(clean[:vb[0]] + clean[vb[2]+1:]):
        literal = lint.lex_source(source, strings=False)
        if norm(doc["outside"]) != norm(literal[:vb[0]] + literal[vb[2]+1:]): raise ConfigError("captured device glue changed before literal binding")
    literal = lint.lex_source(source, strings=False)
    doc["outside"] = literal[:vb[0]] + literal[vb[2]+1:]
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")


def specdiff_hash(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check(cfg, e, source=None):
    path = e.dir / "kernel/contract.json"
    if not path.is_file():
        return ["missing public kernel scaffold (kbv contract capture)"]
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != 1:
        return ["unsupported kernel scaffold schema"]
    src = source if source is not None else e.kernel.root.read_text(encoding="utf-8")
    try:
        lint, clean, vb, fs = items(cfg, src)
        if lint.lint_source(src, "entry-kernel"):
            return ["kernel lint failed"]
        errors = []
        literals = lint.lex_source(src, strings=False)
        if norm(literals[:vb[0]] + literals[vb[2] + 1:]) != norm(doc["outside"]):
            errors.append("imports or device glue differ from the public scaffold")
        if specdiff_hash(e.spec.root) != doc["reference_spec_sha256"]:
            errors.append("reference specification changed; recapture and freeze the scaffold")
        indexed = {f.name: f for f in fs}
        for name, signature in doc["headers"].items():
            from .eval_order import signature_options
            if name not in indexed or norm(indexed[name].sig) not in [norm(s) for s in signature_options(e, name, signature)]:
                errors.append(f"public domain/ABI/obligation changed: {name}")
        _, ref = specdiff.split_spec(e.spec.root.read_text(encoding="utf-8"))
        protected = set(specdiff.spec_fns(ref)) | {"body_post", "body_post_bits", "launch_post", "launch_post_bits",
            "start", "no_shared", "thread_per_output", "thread_per_row", "kbv_domain_call", "kbv_contract_link"}
        # A local replacement for any imported model/library API can redirect a
        # checked obligation. Fixed imports alone do not prevent such shadowing.
        for directory in (cfg.root / "gpu_model/src", *[(cfg.root / "lib" / n / "src") for n in cfg.data.get("libs", {}).get("order", [])]):
            for file in directory.glob("*.rs"):
                api = lint.strip_comments_and_strings(file.read_text(encoding="utf-8"))
                protected.update(re.findall(r"\bpub\s+(?:open\s+|closed\s+|proof\s+|spec\s+)*fn\s+(\w+)", api))
        for name in protected.intersection(indexed):
            errors.append(f"protected contract name redefined: {name}")
        _, block = specdiff.split_spec(src)
        local = specdiff.spec_fns(block)
        for name, text in doc["domain_helpers"].items():
            if name not in local or norm(local[name].text) != norm(text):
                errors.append(f"public domain helper changed: {name}")
        # Modules, macros and imports inside the candidate block can change name resolution.
        if re.search(r"\b(mod|macro_rules|use|extern|type|const|static)\b", clean[vb[1]:vb[2]]):
            errors.append("name-resolution constructs outside the supported kernel fragment")
        return errors
    except (ValueError, KeyError, IndexError) as err:
        return [f"kernel scaffold cannot be parsed: {err}"]


def render(cfg, e, source=None):
    src = source if source is not None else e.kernel.root.read_text(encoding="utf-8")
    errors = check(cfg, e, src)
    if errors:
        raise ConfigError("; ".join(errors))
    doc = json.loads((e.dir / "kernel/contract.json").read_text(encoding="utf-8"))
    _, _, vb, fns = items(cfg, src)
    indexed = {f.name: f for f in fns}
    wrappers = []
    for name, sig in doc["headers"].items():
        sig = indexed[name].sig  # check() matched one approved public order signature
        pc = specdiff._match(sig, sig.index("("), "(", ")")
        ps = specdiff._split_params(sig[sig.index("(") + 1:pc])
        args = ", ".join(n for n, _ in ps)
        if name == doc["body"]:
            wrappers.append(f"pub fn kbv_domain_call{sig} {{ crate::{name}({args}) }}")
        else:
            wrappers.append(f"pub proof fn kbv_contract_link{sig} {{ crate::{name}({args}); }}")
    return src[:vb[2]] + "\n" + "\n".join(wrappers) + "\n" + src[vb[2]:]


def verify(cfg, e, base):
    from . import verus as V
    target = cfg.build / "contracts" / e.tag / "kernel.rs"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render(cfg, e), encoding="utf-8", newline="\n")
    return V.run(cfg, V.Crate(f"contract_{e.tag}", target, "kernel"), base + [e.spec],
                 extra=["-o", str(target.with_suffix(".rlib"))])
