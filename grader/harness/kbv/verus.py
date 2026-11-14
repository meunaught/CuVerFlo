"""Running Verus on crates and parsing its results.

Layering (fixed): `gpu_model` <- verified libraries in lib/ <- kernels (templates, entries, tests).
Library crates are exported (.vir + .rlib under build/verus/) so dependents can import them.
"""
from __future__ import annotations

import re
import subprocess
import time
import hashlib
import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config, ConfigError
from .toolchain import Verus, require_verus

RESULT_RE = re.compile(r"verification results:: (\d+) verified, (\d+) errors")
ERROR_RE = re.compile(r"^error(\[(E\d+)\])?: (.*)$")
# primary (-->) and secondary (:::) spans; expansion notes are attributed to the preceding error
LOC_RE = re.compile(r"^\s*(?:-->|:::) (.+?):(\d+):(\d+)\s*$")


@dataclass
class VerusError:
    message: str
    code: str | None = None  # rustc error code, e.g. E0382
    locations: list[tuple[str, int]] = field(default_factory=list)


@dataclass
class VerusResult:
    crate: str
    returncode: int
    verified: int | None
    errors: int | None
    diagnostics: list[VerusError]
    output: str
    seconds: float
    root_sha256: str | None = None  # the crate root Verus was given (evidence records it)

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and self.errors == 0 and self.verified is not None


@dataclass(frozen=True)
class Crate:
    name: str
    root: Path
    kind: str  # "model" | "lib" | "kernel"


def parse_output(text: str) -> tuple[int | None, int | None, list[VerusError]]:
    verified = errors = None
    m = RESULT_RE.search(text)
    if m:
        verified, errors = int(m.group(1)), int(m.group(2))
    diags: list[VerusError] = []
    cur: VerusError | None = None
    for line in text.splitlines():
        em = ERROR_RE.match(line)
        if em and not em.group(3).startswith("aborting due to"):
            cur = VerusError(message=em.group(3), code=em.group(2))
            diags.append(cur)
            continue
        lm = LOC_RE.match(line)
        if lm and cur is not None:
            cur.locations.append((lm.group(1).replace("\\", "/"), int(lm.group(2))))
    return verified, errors, diags


def model_crate(cfg: Config) -> Crate:
    return Crate("gpu_model", cfg.gpu_model_src, "model")


def lib_crates(cfg: Config) -> list[Crate]:
    order = cfg.data.get("libs", {}).get("order", [])
    return [Crate(n, cfg.root / "lib" / n / "src" / "lib.rs", "lib") for n in order]


def run(cfg: Config, crate: Crate, deps: list[Crate], extra: list[str] | None = None,
        verus: Verus | None = None) -> VerusResult:
    verus = verus or require_verus(cfg)
    out = cfg.verus_build
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(verus.exe), str(crate.root), "--crate-type=lib", f"--crate-name={crate.name}",
           f"--rlimit={cfg.budgets['verus_rlimit_max']}"]
    for d in deps:
        cmd += ["--extern", f"{d.name}={out / f'lib{d.name}.rlib'}", "--import", f"{d.name}={out / f'{d.name}.vir'}"]
    if crate.kind in ("model", "lib"):
        cmd += ["--export", str(out / f"{crate.name}.vir"), "--compile", "-o", str(out / f"lib{crate.name}.rlib")]
    cmd += extra or []
    t0 = time.monotonic()
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=cfg.root,
                       timeout=60 * cfg.budgets["verus_minutes_per_crate"])
    text = r.stdout + r.stderr
    v, e, diags = parse_output(text)
    return VerusResult(crate.name, r.returncode, v, e, diags, text, time.monotonic() - t0, _sha(crate.root))


def _sha(p: Path) -> str | None:
    import hashlib
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if p.is_file() else None


def diagnostics(output: str, limit: int = 80) -> list[str]:
    """Verus's diagnostics in its output: from the first `error`/`warning` line on, at most `limit` lines."""
    lines = output.rstrip().splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith(("error", "warning"))), max(0, len(lines) - limit))
    return lines[start:start + limit]


def min_verified(root: Path) -> int:
    """A lower bound on Verus's "N verified" for a crate: its executable and proof functions with a body inside
    `verus!` (each is verified; a crate-type or cfg mismatch that skips functions shows up below this bound)."""
    import re
    text = re.sub(r"//[^\n]*", "", root.read_text(encoding="utf-8"))
    m = re.search(r"\bverus!\s*\{", text)
    if not m:
        return 0
    depth, end = 1, m.end()
    while end < len(text) and depth:  # the verus! block only: code outside it is not verified
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        end += 1
    block = text[m.end():end - 1]
    n = 0
    for fm in re.finditer(r"\bfn\s+\w+", block):
        head = block[max(block.rfind(";", 0, fm.start()), block.rfind("}", 0, fm.start()),
                         block.rfind("{", 0, fm.start())) + 1:fm.start()]
        if re.search(r"\bspec\b", head):
            continue
        j = fm.end()
        depth = 0
        while j < len(block):
            ch = block[j]
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth -= 1
            elif ch == ";" and depth == 0:
                break
            elif ch == "{" and depth == 0:
                n += 1
                break
            j += 1
    return n


_base_session = ContextVar("kbv_verified_base_session", default=None)


@contextmanager
def base_session(cfg: Config):
    """Reuse dependencies only after verification in this live invocation.

    Nothing is loaded from a previous process or written as a proof cache.
    Every reuse checks inputs and exported bytes; entry proofs are never cached.
    """
    token = _base_session.set({'root': cfg.root.resolve(), 'build': cfg.verus_build.resolve()})
    try:
        yield
    finally:
        _base_session.reset(token)


def _file_digest(path: Path) -> str | None:
    if not path.is_file():
        return None
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _base_inputs(cfg: Config, verus: Verus):
    roots = [model_crate(cfg).root.parent, *(c.root.parent for c in lib_crates(cfg))]
    paths = {p for root in roots for p in root.rglob('*.rs')}
    paths.update([cfg.root / 'kbv.toml', cfg.root / 'TCB.toml', verus.exe])
    return (json.dumps(cfg.data, sort_keys=True), str(verus.exe.resolve()),
            verus.version, verus.rust_toolchain,
            tuple((str(p.resolve()), _file_digest(p)) for p in sorted(paths)))


def _base_exports(cfg: Config, crates: list[Crate]):
    paths = [p for c in crates for p in (cfg.verus_build / f'{c.name}.vir',
                                        cfg.verus_build / f'lib{c.name}.rlib')]
    result = tuple((str(p), _file_digest(p)) for p in paths)
    if any(digest is None for _, digest in result):
        raise ConfigError('verified dependency session changed: an export is missing')
    return result


def build_base(cfg: Config, log=print) -> list[Crate]:
    session = _base_session.get()
    if session is None:
        return _build_base_fresh(cfg, log)
    if session['root'] != cfg.root.resolve() or session['build'] != cfg.verus_build.resolve():
        raise ConfigError('verified dependency session changed: root or build namespace')
    verus = require_verus(cfg)
    inputs = _base_inputs(cfg, verus)
    if 'crates' in session:
        if inputs != session['inputs'] or _base_exports(cfg, session['crates']) != session['exports']:
            raise ConfigError('verified dependency session changed: inputs or exports')
        return list(session['crates'])
    crates = _build_base_fresh(cfg, log)
    if inputs != _base_inputs(cfg, require_verus(cfg)):
        raise ConfigError('verified dependency session changed during verification')
    exports = _base_exports(cfg, crates)
    session.update(inputs=inputs, exports=exports, crates=tuple(crates))
    return list(crates)


def _build_base_fresh(cfg: Config, log=print) -> list[Crate]:
    """Verify and export gpu_model and every library, in order. Raises on the first failure."""
    verus = require_verus(cfg)
    built: list[Crate] = []
    for c in [model_crate(cfg), *lib_crates(cfg)]:
        res = run(cfg, c, built, verus=verus)
        log(f"  {c.name:<12} {'OK' if res.ok else 'FAIL'}  ({res.verified} verified, {res.errors} errors, {res.seconds:.1f}s)")
        if not res.ok:
            raise RuntimeError(f"{c.name} failed verification (Verus exit status {res.returncode}):\n"
                               f"{res.output[-6000:]}")
        built.append(c)
    return built
