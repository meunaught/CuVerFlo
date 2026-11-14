"""Entry crates and their builds (docs/05-entry-format.md).

Each entry `entries/L1-NNN-*/` has these crates:
  spec_l1_NNN      spec/spec.rs           task specification (spec/proof only), exported
  ref_l1_NNN       spec/ref_exec.rs       verified executable reference, built as a host library for V2/tests
  kernel_l1_NNN    kernel/kernel.rs       the single-source GPU kernel, verified and compiled to PTX
Dependencies: spec <- gpu_model + libs; ref, kernels <- gpu_model + libs + spec.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from . import device
from . import verus as V
from .config import Config, ConfigError
from .toolchain import host_target, require_verus, rustc_cmd




@dataclass(frozen=True)
class Entry:
    dir: Path

    @property
    def id(self) -> int:
        return int(self.dir.name.split("-")[1])

    @property
    def tag(self) -> str:
        return f"l1_{self.id:03d}"

    @property
    def spec(self) -> V.Crate:
        return V.Crate(f"spec_{self.tag}", self.dir / "spec" / "spec.rs", "lib")

    @property
    def ref(self) -> V.Crate:
        return V.Crate(f"ref_{self.tag}", self.dir / "spec" / "ref_exec.rs", "kernel")

    @property
    def kernel(self) -> V.Crate:
        extras = list((self.dir / "kernel").glob("kernel_*.*"))
        if extras:
            raise ConfigError(f"{self.dir.name}: alternative kernels are not supported; keep only kernel/kernel.rs")
        return V.Crate(f"kernel_{self.tag}", self.dir / "kernel" / "kernel.rs", "kernel")

    def has_code(self) -> bool:
        return self.spec.root.is_file()


def entries(cfg: Config) -> list[Entry]:
    return [Entry(d) for d in sorted((cfg.root / "entries").glob("L1-*"))]


def verify(cfg: Config, e: Entry, base: list[V.Crate]) -> list[tuple[str, V.VerusResult]]:
    """Verify spec, ref and the canonical kernel (in dependency order); stops after a failed spec."""
    out = []
    rs = V.run(cfg, e.spec, base)
    out.append(("spec", rs))
    if not rs.ok:
        return out
    for kind, c in (("ref", e.ref), ("kernel", e.kernel)):
        if c.root.is_file():
            out.append((kind, V.run(cfg, c, base + [e.spec])))
    from . import contracts
    if not contracts.check(cfg, e):
        out.append(("contract", contracts.verify(cfg, e, base)))
    return out


# ---------------- device ----------------

def build_device(cfg: Config, e: Entry, sm: str | None = None, *,
                 base: list[V.Crate] | None = None) -> device.PtxReport:
    """Build after all four entry checks; a gate may supply its freshly verified base.

    No persisted proof cache is consulted. Standalone builds verify dependencies
    themselves; a multi-entry gate verifies them once before iterating entries.
    """
    sm = sm or cfg.default_sm
    k = e.kernel
    from . import contracts
    problems = contracts.check(cfg, e)
    if problems:
        raise ConfigError("cannot build outside the public contract: " + "; ".join(problems))
    if base is None:
        base = V.build_base(cfg, log=lambda *_: None)
    results = verify(cfg, e, base)
    if len(results) != 4 or not all(r.ok for _, r in results):
        raise ConfigError("device build requires specification, reference, kernel and full-domain caller checks")
    spec_rlib = device.build_lib(cfg, e.spec.root, e.spec.name, sm, device.build_libs(cfg, sm))
    return device.build_kernel(cfg, k.root, k.name, sm, extra=[(e.spec.name, spec_rlib)])


# ---------------- host (reference library) ----------------

def _host_rustc(cfg: Config):
    verus = require_verus(cfg)
    ht = host_target(cfg, verus)
    hl = cfg.build / "hostlibs"
    base = rustc_cmd(verus.rust_toolchain) + ["--edition", "2021", "--target", ht.triple, "-O",
                                              "-L", str(hl), "-L", f"dependency={verus.dir}",
                                              "--extern", f"vstd={hl / 'libvstd.rlib'}"]
    return base, ht


def _run(cmd: list[str], env: dict, what: str) -> None:
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise ConfigError(f"{what} failed:\n{r.stderr[-6000:]}")


def _lib_crates(cfg: Config) -> list[tuple[str, Path]]:
    """gpu_model and the verified libraries (kbv.toml [libs] order), as (crate name, root source)."""
    libs = [(n, cfg.root / "lib" / n / "src" / "lib.rs") for n in cfg.data.get("libs", {}).get("order", [])]
    return [("gpu_model", cfg.gpu_model_src)] + libs


def _sources_digest(cfg: Config, crates: list[tuple[str, Path]], src: Path) -> str:
    h = hashlib.sha256()
    files = sorted((cfg.root / "gpu_model" / "src").glob("*.rs"))
    files += [p for n in cfg.data.get("libs", {}).get("order", []) for p in sorted((cfg.root / "lib" / n / "src").glob("*.rs"))]
    files += [c for _, c in crates] + [src]
    for p in files:
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    h.update(require_verus(cfg).version.encode())
    return h.hexdigest()[:16]


def build_host_cdylib(cfg: Config, name: str, src: Path, crates: list[tuple[str, Path]] | None = None) -> Path:
    """Build gpu_model, the verified libraries and `crates` as host rlibs, then `src` as a shared library.

    The output is named by the digest of its sources and reused when unchanged (a loaded library cannot be
    overwritten on Windows, and there is no reason to rebuild identical sources)."""
    crates = list(crates or [])
    base, ht = _host_rustc(cfg)
    out = cfg.build / "host" / _sources_digest(cfg, crates, src)
    lib = out / f"{name}{ht.dylib}"
    if lib.is_file():
        return lib
    out.mkdir(parents=True, exist_ok=True)
    deps: list[tuple[str, Path]] = []
    for cname, csrc in _lib_crates(cfg) + crates:
        rlib = out / f"lib{cname}.rlib"
        ext = [a for n, p in deps for a in ("--extern", f"{n}={p}")]
        _run(base + ["--crate-type", "rlib", "--crate-name", cname, *ext, str(csrc), "-o", str(rlib)],
             ht.env, f"host build of {cname}")
        deps.append((cname, rlib))
    ext = [a for n, p in deps for a in ("--extern", f"{n}={p}")]
    _run(base + ht.link_args + ["--crate-type", "cdylib", "--crate-name", name, *ext, str(src), "-o", str(lib)],
         ht.env, f"host build of {name}")
    return lib


def build_host_ref(cfg: Config, e: Entry) -> Path:
    """The entry's verified reference as a host shared library (spec crate linked in)."""
    return build_host_cdylib(cfg, e.ref.name, e.ref.root, [(e.spec.name, e.spec.root)])
