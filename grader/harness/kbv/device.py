"""Device builds (same sources as verified, pinned rustc, nvptx64) and the PTX scan (docs/03 §3.6)."""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import Config, ConfigError
from .toolchain import device_cpu_args, device_env, require_verus, rust_available, rustc_cmd

# Instructions whose semantics differ from the float bindings in docs/03-semantics.md §3.1.
FORBIDDEN_PTX = [
    (re.compile(r"\.ftz\b"), "flush-to-zero modifier (.ftz)"),
    # Only the explicitly modeled binary32 nearest-even FMA is supported.
    (re.compile(r"\b(?:mad(?:\.[a-z]+)*\.f(?:16|32|64)|fma(?!\.rn\.f32\b)(?:\.[a-z]+)*\.f(?:16|32|64))\b"),
     "unsupported fused multiply-add"),
    (re.compile(r"\.approx\b"), "approximate instruction (.approx)"),
    (re.compile(r"\bdiv\.full\b"), "div.full (not correctly rounded)"),
    # `rcp.rn.f32/f64` is the correctly rounded IEEE reciprocal (LLVM's lowering of `1.0 / x`, equal to
    # `div.rn(1, x)`); every other reciprocal form is an approximation
    (re.compile(r"\brcp\.(?!rn\.f(?:32|64)\b)|\brsqrt\.|\bex2\.|\blg2\.|\bsin\.|\bcos\."),
     "hardware transcendental approximation"),
    (re.compile(r"^\s*\.extern\s+\.func", re.M), "unresolved external function (device code not inlined)"),
]
BAR_SYNC = re.compile(r"\bbar(?:rier)?\.sync\b")
ROUNDING_OP = re.compile(r"(?<![\w.])(?:add|sub|mul|div|sqrt|rcp|fma)(?:\.[a-z0-9_]+)+\b")
PTX_NON_CODE = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', re.S)


@dataclass
class PtxReport:
    ptx: Path
    violations: list[str]
    bar_sync_sites: int

    @property
    def ok(self) -> bool:
        return not self.violations


def scan_ptx(text: str, expect_barriers: bool) -> tuple[list[str], int]:
    # Inspect code, not debug paths/comments; preserve offsets and line numbers.
    code = PTX_NON_CODE.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), text)
    viol = []
    for rx, what in FORBIDDEN_PTX:
        for m in rx.finditer(code):
            line = text.count("\n", 0, m.start()) + 1
            viol.append(f"line {line}: {what}: {text.splitlines()[line - 1].strip()}")
    for m in ROUNDING_OP.finditer(code):
        parts = m.group().split(".")
        if parts[-1] not in ("f32", "f64"):
            continue  # integer index arithmetic has a different policy
        # Only the plain IEEE, nearest-even operation is the declared binding.
        # Saturation and other modifiers change its meaning even with .rn.
        if parts[1:-1] != ["rn"]:
            line = text.count("\n", 0, m.start()) + 1
            viol.append(f"line {line}: basic float operation requires plain .rn: {m.group()}")
    bars = len(BAR_SYNC.findall(code))
    if expect_barriers and bars == 0:
        viol.append("source calls sync_threads but the PTX contains no bar.sync")
    if not expect_barriers and bars:
        viol.append(f"PTX contains {bars} bar.sync but the source has no sync_threads")
    return viol, bars


def available(cfg: Config) -> tuple[bool, str]:
    try:
        v = require_verus(cfg)
    except ConfigError as e:
        return False, str(e)
    ok, why = rust_available(v.rust_toolchain, cfg.device_target)
    if not ok:
        return False, why
    if not (cfg.devlibs / cfg.default_sm / "libvstd.rlib").is_file():
        return False, "device libraries not built (run `kbv toolchain devlibs`)"
    return True, "ok"


def _base(cfg: Config, sm: str) -> list[str]:
    v = require_verus(cfg)
    dl = cfg.devlibs / sm
    return rustc_cmd(v.rust_toolchain) + [
        "--edition", "2021", "--target", cfg.device_target, *device_cpu_args(cfg, sm), "-O",
        "-L", str(dl), "-L", f"dependency={v.dir}", "--extern", f"vstd={dl / 'libvstd.rlib'}",
    ]


def _run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, env=device_env(), capture_output=True, text=True)
    if r.returncode != 0:
        raise ConfigError("device build failed:\n" + r.stderr[-6000:])


def build_model(cfg: Config, sm: str | None = None) -> Path:
    sm = sm or cfg.default_sm
    out = cfg.device_dir(sm)
    out.mkdir(parents=True, exist_ok=True)
    rlib = out / "libgpu_model.rlib"
    _run(_base(cfg, sm) + ["--crate-type", "rlib", "--crate-name", "gpu_model", str(cfg.gpu_model_src), "-o", str(rlib)])
    return rlib


def build_lib(cfg: Config, src: Path, name: str, sm: str, deps: list[tuple[str, Path]]) -> Path:
    """Compile a library crate (e.g. an entry's spec crate) for the device."""
    out = cfg.device_dir(sm)
    out.mkdir(parents=True, exist_ok=True)
    rlib = out / f"lib{name}.rlib"
    ext = [a for n, p in deps for a in ("--extern", f"{n}={p}")]
    _run(_base(cfg, sm) + ["--crate-type", "rlib", "--crate-name", name, *ext, str(src), "-o", str(rlib)])
    return rlib


def build_libs(cfg: Config, sm: str) -> list[tuple[str, Path]]:
    """gpu_model and the verified libraries (kbv.toml [libs] order) for the device, as extern pairs."""
    deps = [("gpu_model", build_model(cfg, sm))]
    for name in cfg.data.get("libs", {}).get("order", []):
        deps.append((name, build_lib(cfg, cfg.root / "lib" / name / "src" / "lib.rs", name, sm, list(deps))))
    return deps


def build_kernel(cfg: Config, src: Path, name: str, sm: str | None = None,
                 extra: list[tuple[str, Path]] | None = None) -> PtxReport:
    """Compile a kernel crate (the verified file itself) to PTX and scan it."""
    sm = sm or cfg.default_sm
    out = cfg.device_dir(sm)
    ptx = out / f"{name}.ptx"
    deps = build_libs(cfg, sm) + list(extra or [])
    ext = [a for n, p in deps for a in ("--extern", f"{n}={p}")]
    _run(_base(cfg, sm) + ["--crate-type", "rlib", "--crate-name", name, *ext, "--emit=asm", "-o", str(ptx), str(src)])
    text = ptx.read_text(encoding="utf-8")
    text_src = src.read_text(encoding="utf-8")
    # barriers come from direct `sync_threads` calls or from the phase skeleton's driver (kbv_skeleton::run_block)
    uses_barrier = "sync_threads(" in text_src or "run_block(" in text_src
    viol, bars = scan_ptx(text, uses_barrier)
    return PtxReport(ptx, viol, bars)
