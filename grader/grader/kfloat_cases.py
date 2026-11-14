"""The 7 trusted rounding axioms of gpu_model::kfloat::approx, tested at boundary inputs. No GPU is needed.

    bench kfloat-cases [--list] [--only TEXT] [--tools DIR]

controls/kfloat/suite.toml lists instances and mutants.

An instance is one axiom at one pair of operands. Its case is the axiom's own text, read from
gpu_model/src/kfloat.rs, with the operands `a`, `b` replaced by float literals and the result `o` by Verus's
spec operator on them. The case does not use the `rounding` group, so Verus proves it from Z3's IEEE theory
alone. Nothing is restated here: an edited axiom changes its cases. The operand and result values come from
the harness's exact-rational interpreter (kbv.eval_f32.F32); each is written as an exact decimal and pinned
with `by(bit_vector)`, so a value on which the interpreter and Z3 disagree fails the case.

A mutant is the library with one edit. For each instance a mutant names:
  1 the instance, regenerated from the mutant's text, must be rejected against the mutant;
  2 its negation must verify against the mutant: the mutant is false at that input, not merely unprovable;
  3 the same negation must be rejected against the library.
The mutants show that the instances can tell a wrong axiom from a right one. A rejection alone would not,
because Verus also rejects what it cannot prove. A mutant is compiled without re-running the library's own
proofs: only its axiom text is under test.

This tests the axioms. It does not prove them, and it does not prove them consistent.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grader import workspace as W

W.import_harness()
from kbv.config import Config  # noqa: E402
from kbv import verus as V  # noqa: E402
from kbv.eval_f32 import F32  # noqa: E402
from kbv.toolchain import require_verus  # noqa: E402

SUITE = "controls/kfloat/suite.toml"
KFLOAT = "gpu_model/src/kfloat.rs"
OPERATORS = {"add": "+", "sub": "-", "mul": "*", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
AXIOM = r"pub broadcast axiom fn {name}\(a: f32, b: f32, o: (?:f32|bool)\)\s*ensures\s+(.*?);"
RECEIPT = re.compile(r"#\[trigger\]\s*(\w+)_ensures::<f32>\(a, b, o\)")
# Every identifier an axiom may use. Anything else is a change this generator does not understand.
KNOWN = {"a", "b", "o", "as", "real", "true", "rabs", "unit", "eta", "big", "is_finite_spec"}
# Verus has no infinite f32 constant. A literal above the largest float is infinity once rustc's
# `overflowing_literals` lint is allowed, and Verus then knows its bit pattern.
INFINITY = "1e39f32"
OWN_FAILURES = ("assertion failed", "postcondition not satisfied")


class CaseError(RuntimeError):
    pass


# ---------------------------------------------------------------- one case, as Verus source

@dataclass(frozen=True)
class Axiom:
    name: str
    operator: str  # the Rust operator whose receipt triggers it
    hypothesis: str
    conclusion: str


def read_axiom(source: str, name: str) -> Axiom:
    """The hypothesis and conclusion of `name`, as written in the library, with the receipt removed."""
    found = re.findall(AXIOM.format(name=re.escape(name)), source, flags=re.S)
    if len(found) != 1:
        raise CaseError(f"{name}: expected one axiom of the form `fn {name}(a: f32, b: f32, o: _) ensures ...;`, "
                        f"found {len(found)}")
    body = " ".join(found[0].split())
    receipts = RECEIPT.findall(body)
    if len(receipts) != 1 or receipts[0] not in OPERATORS:
        raise CaseError(f"{name}: expected one `#[trigger] <op>_ensures::<f32>(a, b, o)` receipt")
    parts = RECEIPT.sub("true", body).split("==>")
    if len(parts) != 2:
        raise CaseError(f"{name}: expected the form `hypothesis ==> conclusion`")
    unknown = set(re.findall(r"[A-Za-z_]\w*", " ".join(parts))) - KNOWN
    if unknown:
        raise CaseError(f"{name}: identifiers this generator does not know: {sorted(unknown)}")
    return Axiom(name, OPERATORS[receipts[0]], parts[0].strip(), parts[1].strip())


def decimal(q: Fraction) -> str:
    """The exact decimal expansion of |q|. Finite, because a binary32 value's denominator is a power of two."""
    k = q.denominator.bit_length() - 1
    if q.denominator != 1 << k:
        raise CaseError(f"{q} is not a dyadic rational")
    digits = str(abs(q.numerator) * 5 ** k).rjust(k + 1, "0")
    return f"{digits[:-k]}.{digits[-k:]}" if k else digits


def float_literal(x: F32) -> str:
    if x.nan:
        raise CaseError("a NaN has no literal")
    if x.inf:
        return f"(-{INFINITY})" if x.sign else INFINITY
    body = decimal(x.rational())
    body = body if "." in body else body + ".0"
    return f"(-{body}f32)" if x.sign else f"{body}f32"


def describe(x: F32) -> str:
    if x.nan:
        return "NaN"
    if x.inf:
        return "-inf" if x.sign else "+inf"
    return "-0.0" if x.zero and x.sign else repr(float(x.rational()))


def compare(operator: str, a: F32, b: F32) -> bool:
    equal = not a.nan and not b.nan and (a.bits == b.bits or (a.zero and b.zero))
    return {"<": a.lt(b), "<=": a.lt(b) or equal, ">": b.lt(a), ">=": b.lt(a) or equal}[operator]


def pins(expr: str, x: F32, computed: bool) -> list[str]:
    """Facts about one float expression, each proved from Z3's IEEE theory.

    Verus classifies a float as finite from its bit pattern, which it knows only for a literal. So a computed
    value is first pinned to the literal it equals; float `==` in a spec is equality of bit patterns.
    """
    if not x.inf and x.rational() < 0:
        raise CaseError(f"{describe(x)} is negative: `by(bit_vector)` cannot state a negative real, so the case "
                        f"could not pin its value")
    out = [f"assert({expr} == {float_literal(x)}) by(bit_vector);"] if computed else []
    if not x.inf:
        out.append(f"assert(({expr}) as real == {decimal(x.rational())}real) by(bit_vector);")
    return out


def case_text(axiom: Axiom, a: F32, b: F32, applies: bool, title: str, note: str, refute: bool = False) -> str:
    """One Verus crate: the axiom at (a, b) and whether its hypothesis holds there; or, with `refute`, its
    negation."""
    la, lb = float_literal(a), float_literal(b)
    result = f"(({la}) {axiom.operator} ({lb}))"
    names = {"a": f"({la})", "b": f"({lb})", "o": result}

    def at(text: str) -> str:
        return re.sub(r"\b[abo]\b", lambda m: names[m.group(0)], text)

    hypothesis, conclusion = at(axiom.hypothesis), at(axiom.conclusion)
    body = pins(la, a, False) + pins(lb, b, False)
    if axiom.operator in ("+", "-", "*"):
        value = {"+": a.add, "-": a.sub, "*": a.mul}[axiom.operator](b)
        if value.nan:
            raise CaseError(f"{title}: a NaN result has no literal")
        body += pins(result, value, True)
        shown = describe(value)
        if axiom.operator == "*" and not (a.inf or b.inf):
            product = decimal(a.rational() * b.rational())  # a product of two terms is nonlinear to Z3
            body.append(f"assert(({la}) as real * ({lb}) as real == {product}real);")
    else:
        value = compare(axiom.operator, a, b)
        body.append(f"assert({result} == {str(value).lower()}) by(bit_vector);")
        shown = str(value).lower()
    lines = "\n    ".join(body)
    head = f"""//! GENERATED by grader/kfloat_cases.py from {SUITE}.
//! `{axiom.name}` at {title}: {describe(a)} {axiom.operator} {describe(b)} = {shown}.
//! {note}
#![allow(overflowing_literals)] // `{INFINITY}` is how a case writes infinity
use gpu_model::kfloat::approx::*;
use vstd::float::FloatBitsProperties;
use vstd::prelude::*;
verus! {{
"""
    if refute:
        return head + f"""/// The NEGATION of the axiom's text at these operands. Proved against a mutated library, it shows the
/// mutant false here. The `rounding` group is not in use.
pub proof fn refuted()
    ensures
        !(({hypothesis}) ==> ({conclusion})),
{{
    {lines}
}}
}}
"""
    silent = ("holds here: the axiom says something at this input" if applies
              else "fails here: the axiom is silent at this input")
    return head + f"""/// The axiom's text from {KFLOAT} at these operands, with the spec operator as its result.
/// The `rounding` group is not in use, so this is proved from Z3's IEEE theory, not from the axiom.
pub proof fn instance()
    ensures
        ({hypothesis}) ==> ({conclusion}),
        // The hypothesis {silent}.
        {hypothesis if applies else f"!({hypothesis})"},
{{
    {lines}
}}
}}
"""


# ---------------------------------------------------------------- the library and its mutants

@dataclass(frozen=True)
class Mutant(Config):
    """The workspace with a mutated copy of gpu_model, built in a directory of its own."""
    name: str = ""

    @property
    def build(self) -> Path:
        return Config.build.fget(self) / "kfloat" / self.name

    @property
    def gpu_model_src(self) -> Path:
        return self.build / "gpu_model" / "src" / "lib.rs"


def make_mutant(cfg: Config, mutant: dict) -> tuple[Mutant, str]:
    """Copy gpu_model/, apply the mutant's one edit to kfloat.rs, and compile it. Returns the mutant and an
    error text, empty when it compiled."""
    m = Mutant(cfg.root, mutant["name"])
    shutil.rmtree(m.build, ignore_errors=True)
    shutil.copytree(cfg.root / "gpu_model", m.build / "gpu_model")
    path = m.gpu_model_src.parent / "kfloat.rs"
    text = path.read_text(encoding="utf-8")
    if text.count(mutant["find"]) != 1:
        raise CaseError(f"mutant {mutant['name']}: `find` occurs {text.count(mutant['find'])} times in "
                        f"{KFLOAT}, not once")
    path.write_text(text.replace(mutant["find"], mutant["replace"]), encoding="utf-8")
    out = m.verus_build
    out.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([str(require_verus(m).exe), str(m.gpu_model_src), "--crate-type=lib", "--crate-name=gpu_model",
                        "--no-verify", "--export", str(out / "gpu_model.vir"), "--compile",
                        "-o", str(out / "libgpu_model.rlib")], capture_output=True, text=True, cwd=m.root)
    ok = r.returncode == 0 and (out / "gpu_model.vir").is_file() and (out / "libgpu_model.rlib").is_file()
    return m, "" if ok else (r.stdout + r.stderr)[-600:]


def write_case(cfg: Config, variant: str, inst: dict, refute: bool = False) -> Path:
    """Write one instance's case, from the axiom text of this variant's own kfloat.rs."""
    key = f"{inst['axiom']}/{inst['name']}"
    axiom = read_axiom((cfg.gpu_model_src.parent / "kfloat.rs").read_text(encoding="utf-8"), inst["axiom"])
    out = cfg.root / "build" / "kfloat-cases" / variant
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"kf_{key.replace('/', '__').replace('-', '_')}{'__refuted' if refute else ''}.rs"
    path.write_text(case_text(axiom, F32(inst["a"]), F32(inst["b"]), inst.get("applies", True), key, inst["note"],
                              refute=refute), encoding="utf-8")
    return path


def rejected_in_own_file(result: V.VerusResult, path: Path) -> bool:
    """Rejected, with a failed assertion or postcondition located in the case's own file."""
    return not result.ok and any(
        any(Path(loc).name == path.name for loc, _ in d.locations) and any(m in d.message for m in OWN_FAILURES)
        for d in result.diagnostics)


def summary(result: V.VerusResult) -> str:
    if result.verified is None:
        first = next((d.message for d in result.diagnostics), "no result line")
        return f"Verus exit status {result.returncode}: {first[:160]}"
    return f"{result.verified} verified, {result.errors} errors"


def load(root: Path) -> tuple[dict[str, dict], list[dict]]:
    suite = tomllib.loads((root / SUITE).read_text(encoding="utf-8"))
    instances: dict[str, dict] = {}
    for inst in suite["instance"]:
        key = f"{inst['axiom']}/{inst['name']}"
        if key in instances:
            raise CaseError(f"duplicate instance {key}")
        instances[key] = inst
    for mutant in suite["mutant"]:
        unknown = [k for k in mutant["killed_by"] if k not in instances]
        if unknown:
            raise CaseError(f"mutant {mutant['name']}: no such instance {unknown}")
    return instances, suite["mutant"]


def run(cfg: Config, log=print, only: str = "", model_built: bool = False) -> list[tuple[str, bool, str]]:
    """Run the suite in the workspace `cfg`. `model_built` says that gpu_model is already verified and exported
    there (as after kbv.verus.build_base)."""
    instances, mutants = load(cfg.root)
    out: list[tuple[str, bool, str]] = []

    def report(ok: bool, name: str, detail: str) -> None:
        out.append((name, ok, detail))
        log(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}")

    def case(variant: Config, path: Path) -> V.VerusResult:
        return V.run(variant, V.Crate(path.stem, path, "kernel"), [V.model_crate(variant)])

    if not model_built:
        built = V.run(cfg, V.model_crate(cfg), [])
        report(built.ok, "gpu_model verifies", f"{summary(built)}, {built.seconds:.1f}s")
        if not built.ok:
            return out

    log("instances: each axiom's own text, proved at one input with the axiom not in use")
    for key, inst in instances.items():
        if only in key:
            r = case(cfg, write_case(cfg, "library", inst))
            report(r.ok and (r.verified or 0) >= 1, key, summary(r))

    log("mutants: the library with one edit; each named instance must be rejected, and its negation proved")
    exposing = sorted({k for m in mutants if m.get("refutable", True) for k in m["killed_by"]})
    for key in exposing:  # a negation the library also proved would show nothing about a mutant
        name = f"library not refuted at {key}"
        if only in name:
            path = write_case(cfg, "library", instances[key], refute=True)
            r = case(cfg, path)
            ok = rejected_in_own_file(r, path)
            report(ok, name, "the negation is rejected" if ok
                   else "THE NEGATION VERIFIES against the library" if r.ok else f"rejected elsewhere: {summary(r)}")
    for mutant in mutants:
        keys = [k for k in mutant["killed_by"] if only in f"mutant {mutant['name']} {k}"]
        if not keys:
            continue
        m, error = make_mutant(cfg, mutant)
        if error:
            report(False, f"mutant {mutant['name']} compiles", error)
            continue
        for key in keys:
            path = write_case(m, m.name, instances[key])  # from the mutant's text: a mutated statement changes the case
            r = case(m, path)
            ok = rejected_in_own_file(r, path)
            report(ok, f"mutant {mutant['name']} rejects {key}",
                   "the instance no longer verifies" if ok else "SURVIVED (the instance still verifies)" if r.ok
                   else f"rejected elsewhere: {summary(r)}")
            if mutant.get("refutable", True):
                r = case(m, write_case(m, m.name, instances[key], refute=True))
                report(r.ok and (r.verified or 0) >= 1, f"mutant {mutant['name']} refuted at {key}",
                       "the instance's negation verifies" if r.ok else f"NOT REFUTED: {summary(r)}")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bench kfloat-cases")
    p.add_argument("--list", action="store_true", help="print the instances and mutants, and run nothing")
    p.add_argument("--only", default="", help="run only the checks whose name contains this text")
    p.add_argument("--tools")
    a = p.parse_args(argv)
    if a.list:
        instances, mutants = load(W.ARTIFACT)
        source = (W.PROOF_BASE / KFLOAT).read_text(encoding="utf-8")
        for key, inst in instances.items():
            operator = read_axiom(source, inst["axiom"]).operator
            print(f"  instance  {key:<44} {describe(F32(inst['a']))} {operator} {describe(F32(inst['b']))}"
                  f"{'' if inst.get('applies', True) else '   (axiom silent)'}")
        for m in mutants:
            print(f"  mutant    {m['name']:<44} {'refuted' if m.get('refutable', True) else 'unprovable'} at "
                  f"{', '.join(m['killed_by'])}")
        return 0
    scratch = Path(tempfile.mkdtemp(prefix="kbv-kfloat-"))
    try:
        W.build(None, scratch / "repo", W.tools_dir(a.tools), extra=("controls",))
        results = run(Config(scratch / "repo"), print, a.only)
        bad = [r for r in results if not r[1]]
        print(f"\n{len(results) - len(bad)} of {len(results)} kfloat checks behave as written")
        return 1 if bad else 0
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
