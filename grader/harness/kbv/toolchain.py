"""Toolchain handling: fetch the pinned Verus release, locate it, build device libraries.

Nothing here writes outside build/ or .tools/.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .config import Config, ConfigError

RELEASE_URL = "https://github.com/verus-lang/verus/releases/download/release/{release}/{file}"
VERUS_SOURCE_URL = "https://github.com/verus-lang/verus/archive/{commit}.tar.gz"
EXE = ".exe" if os.name == "nt" else ""
DYLIB = {"nt": ".dll", "darwin": ".dylib"}.get(os.name if os.name == "nt" else sys.platform, ".so")


def platform_key() -> str:
    m = platform.machine().lower()
    if sys.platform.startswith("win"):
        return "x86-win"
    if sys.platform == "darwin":
        return "arm64-macos" if m in ("arm64", "aarch64") else "x86-macos"
    if sys.platform.startswith("linux") and m in ("x86_64", "amd64"):
        return "x86-linux"
    raise ConfigError(f"no pinned Verus asset for platform {sys.platform}/{m}")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Verus:
    dir: Path

    @property
    def exe(self) -> Path:
        return self.dir / f"verus{EXE}"

    @property
    def version_info(self) -> dict:
        return json.loads((self.dir / "version.json").read_text(encoding="utf-8"))["verus"]

    @property
    def version(self) -> str:
        return self.version_info["version"]

    @property
    def rust_toolchain(self) -> str:
        """Full rustup toolchain name, e.g. 1.95.0-x86_64-unknown-linux-gnu. Some releases record rustup's
        annotation after the name ("... (overridden by environment variable RUSTUP_TOOLCHAIN)"); only the name
        counts."""
        return self.version_info["toolchain"].split()[0]

    def proc_macro(self, name: str) -> Path:
        for cand in (self.dir / f"{name}{DYLIB}", self.dir / f"lib{name}{DYLIB}"):
            if cand.is_file():
                return cand
        raise ConfigError(f"proc-macro library {name} not found in {self.dir}")


def locate_verus(cfg: Config) -> Verus | None:
    env = os.environ.get("KBV_VERUS_DIR")
    cands = [Path(env)] if env else []
    cands.append(cfg.tools / f"verus-{cfg.verus_release}")
    for c in cands:
        # releases unpack to a single subdirectory; accept either layout
        for d in (c, *(sorted(c.glob("*")) if c.is_dir() else [])):
            if (d / f"verus{EXE}").is_file() and (d / "version.json").is_file():
                v = Verus(d)
                if v.version != cfg.verus_release:
                    raise ConfigError(f"Verus at {d} is {v.version}, kbv.toml pins {cfg.verus_release}")
                return v
    return None


def require_verus(cfg: Config) -> Verus:
    v = locate_verus(cfg)
    if v is None:
        raise ConfigError("pinned Verus not found: run `kbv toolchain fetch` or set KBV_VERUS_DIR")
    return v


def source_tree_sha256(root: Path, subdirs: list[str]) -> str:
    """Hash of file paths and contents under `root/<subdirs>`; independent of how an archive was compressed."""
    h = hashlib.sha256()
    for sub in subdirs:
        for p in sorted(q for q in (root / sub).rglob("*") if q.is_file()):
            h.update(p.relative_to(root).as_posix().encode() + b"\0" + bytes.fromhex(sha256_file(p)))
    return h.hexdigest()


def fetch_verus_sources(cfg: Config, verus: Verus, log=print) -> None:
    """Some Verus releases ship no `vstd/` or `builtin/` source, which the erased device and host libraries are
    built from. Fetch both at the commit pinned in `[verus.source]` and check them against its tree hash."""
    pin = cfg.verus_source
    if pin is None:
        return
    if (verus.dir / "vstd").exists() or (verus.dir / "builtin").exists():
        got = source_tree_sha256(verus.dir, ["vstd", "builtin"])
        if got != pin["tree_sha256"]:
            raise ConfigError(f"source tree hash mismatch for Verus {pin['commit']}: got {got}, pinned {pin['tree_sha256']}")
        return
    url = VERUS_SOURCE_URL.format(commit=pin["commit"])
    log(f"downloading {url}")
    work = cfg.tools / f"verus-source-fetch-{pin['commit']}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    tar = work / "source.tar.gz"
    with urllib.request.urlopen(url) as r, open(tar, "wb") as f:
        shutil.copyfileobj(r, f)
    with tarfile.open(tar) as t:
        t.extractall(work, filter="data")
    src = work / f"verus-{pin['commit']}" / "source"
    got = source_tree_sha256(src, ["vstd", "builtin"])
    if got != pin["tree_sha256"]:
        shutil.rmtree(work)
        raise ConfigError(f"source tree hash mismatch for Verus {pin['commit']}: got {got}, pinned {pin['tree_sha256']}")
    for sub in ("vstd", "builtin"):
        shutil.copytree(src / sub, verus.dir / sub)
    shutil.rmtree(work)


def fetch_verus(cfg: Config, log=print) -> Verus:
    existing = locate_verus(cfg)
    if existing is not None:
        log(f"Verus {existing.version} already available at {existing.dir}")
        fetch_verus_sources(cfg, existing, log)
        return existing
    key = platform_key()
    asset = cfg.verus_assets[key]
    dest = cfg.tools / f"verus-{cfg.verus_release}"
    zpath = cfg.tools / asset["file"]
    cfg.tools.mkdir(parents=True, exist_ok=True)
    url = RELEASE_URL.format(release=cfg.verus_release, file=asset["file"])
    log(f"downloading {url}")
    with urllib.request.urlopen(url) as r, open(zpath, "wb") as f:
        shutil.copyfileobj(r, f)
    got = sha256_file(zpath)
    if got != asset["sha256"]:
        zpath.unlink()
        raise ConfigError(f"SHA-256 mismatch for {asset['file']}: got {got}, pinned {asset['sha256']}")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest)
    zpath.unlink()
    if os.name != "nt":
        for p in dest.rglob("*"):
            if p.is_file() and (p.name in ("verus", "rust_verify", "z3", "cargo-verus") or p.suffix == ""):
                p.chmod(p.stat().st_mode | 0o111)
    v = require_verus(cfg)
    out = subprocess.run([str(v.exe), "--version"], capture_output=True, text=True)
    log(out.stdout.strip() or out.stderr.strip())
    fetch_verus_sources(cfg, v, log)
    return v


def rustc_cmd(toolchain: str) -> list[str]:
    return ["rustc", f"+{toolchain}"]


def sanitizer_path(cfg: Config) -> Path | None:
    pin = cfg.data.get("sanitizer", {})
    asset = pin.get("assets", {}).get(platform_key())
    if not asset:
        return None
    return cfg.tools / f"sanitizer-{pin['version']}" / asset["directory"] / asset["executable"]


def fetch_sanitizer(cfg: Config, log=print) -> Path:
    """Install the complete checksum-pinned distribution, including injection libraries."""
    exe = sanitizer_path(cfg)
    if exe is None:
        raise ConfigError("no pinned compute-sanitizer asset for this platform")
    pin = cfg.data["sanitizer"]
    asset = pin["assets"][platform_key()]
    cfg.tools.mkdir(parents=True, exist_ok=True)
    archive = cfg.tools / f"sanitizer-{pin['version']}.tar.xz"
    log(f"downloading {asset['url']}")
    try:
        with urllib.request.urlopen(asset["url"]) as r, open(archive, "wb") as f:
            shutil.copyfileobj(r, f)
        got = sha256_file(archive)
        if got != asset["sha256"]:
            raise ConfigError(f"SHA-256 mismatch for compute-sanitizer: got {got}, pinned {asset['sha256']}")
        dest = cfg.tools / f"sanitizer-{pin['version']}"
        with tarfile.open(archive) as tar:
            tar.extractall(dest, filter="data")
    finally:
        archive.unlink(missing_ok=True)
    if not exe.is_file():
        raise ConfigError("compute-sanitizer executable missing from pinned archive")
    log(f"compute-sanitizer {pin['version']} installed at {exe}")
    return exe


def rust_available(toolchain: str, target: str) -> tuple[bool, str]:
    try:
        out = subprocess.run(["rustup", "target", "list", "--installed", "--toolchain", toolchain],
                             capture_output=True, text=True)
    except FileNotFoundError:
        return False, "rustup not found"
    if out.returncode != 0:
        return False, f"toolchain {toolchain} not installed"
    if target not in out.stdout.split():
        return False, f"target {target} not installed for {toolchain}"
    return True, "ok"


def patched_vstd(cfg: Config, verus: Verus) -> Path:
    """Copy vstd into build/ and apply the one-line device patch (exactly once, or fail)."""
    src = verus.dir / "vstd"
    if not (src / "vstd.rs").is_file():
        raise ConfigError(f"Verus {verus.version} ships no vstd source ({src.name}/vstd.rs missing in {verus.dir.name}); "
                          "the device build compiles the erased vstd from its source")
    dst = cfg.devlibs / "vstd_src"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    old, new = _patch_lines(cfg.vstd_patch)
    root = dst / "vstd.rs"
    text = root.read_text(encoding="utf-8")
    lines = text.split("\n")
    hits = [i for i, l in enumerate(lines) if l == old]
    if len(hits) != 1:
        raise ConfigError(f"vstd patch target line found {len(hits)} times (expected 1): {old!r}")
    lines[hits[0]] = new
    root.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return root


def _patch_lines(patch: Path) -> tuple[str, str]:
    minus = [l[1:] for l in patch.read_text(encoding="utf-8").splitlines() if l.startswith("-") and not l.startswith("---")]
    plus = [l[1:] for l in patch.read_text(encoding="utf-8").splitlines() if l.startswith("+") and not l.startswith("+++")]
    if len(minus) != 1 or len(plus) != 1:
        raise ConfigError("vstd patch must replace exactly one line")
    return minus[0], plus[0]


def device_cpu_args(cfg: Config, sm: str) -> list[str]:
    """rustc treats `-Ctarget-cpu` on nvptx as ABI-affecting and rejects it against the prebuilt `core`, which is
    built for the target's default CPU. Only the independently pinned `native_sm` takes no flag; requested
    overrides must reach rustc, which rejects an incompatible target instead of mislabelling default PTX."""
    return [] if sm == cfg.native_sm else ["-C", f"target-cpu={sm}"]


def device_env() -> dict:
    env = dict(os.environ)
    env["RUSTC_BOOTSTRAP"] = "1"
    env.setdefault("RUST_MIN_STACK", str(64 * 1024 * 1024))
    return env


def _build_erased_libs(cfg: Config, verus: Verus, base: list[str], out: Path, features: list[str],
                       env: dict, what: str, log=print) -> Path:
    """Build erased verus_builtin and (patched) vstd with `base` rustc arguments into `out`."""
    out.mkdir(parents=True, exist_ok=True)
    vroot = patched_vstd(cfg, verus)
    feats = [a for f in features for a in ("--cfg", f'feature="{f}"')]
    steps = [
        base + ["--crate-type", "rlib", "--crate-name", "verus_builtin",
                str(verus.dir / "builtin" / "src" / "lib.rs"), "-o", str(out / "libverus_builtin.rlib")],
        base + feats + ["--crate-type", "rlib", "--crate-name", "vstd", str(vroot),
                        "--extern", f"verus_builtin={out / 'libverus_builtin.rlib'}",
                        "--extern", f"verus_builtin_macros={verus.proc_macro('verus_builtin_macros')}",
                        "--extern", f"verus_state_machines_macros={verus.proc_macro('verus_state_machines_macros')}",
                        "-o", str(out / "libvstd.rlib"), "--cap-lints", "allow"],
    ]
    for cmd in steps:
        log("$ " + " ".join(Path(c).name if os.sep in c else c for c in cmd[:6]) + " ...")
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise ConfigError(f"{what} library build failed:\n" + r.stderr[-4000:])
    log(f"{what} libraries built in {out}")
    return out


def build_devlibs(cfg: Config, sm: str | None = None, log=print) -> Path:
    verus = require_verus(cfg)
    ok, why = rust_available(verus.rust_toolchain, cfg.device_target)
    if not ok:
        raise ConfigError(f"device build unavailable: {why}")
    sm = sm or cfg.default_sm
    base = rustc_cmd(verus.rust_toolchain) + ["--edition", "2021", "--target", cfg.device_target,
                                              *device_cpu_args(cfg, sm), "-O"]
    return _build_erased_libs(cfg, verus, base, cfg.devlibs / sm, [], device_env(), "device", log)


# ---------------- host builds (verified executable references, loaded by the harness via ctypes) ----------------

@dataclass(frozen=True)
class HostTarget:
    triple: str
    link_args: list[str]  # extra rustc arguments for linking a cdylib
    env: dict
    dylib: str            # file extension of the produced library


def host_target(cfg: Config, verus: Verus) -> HostTarget:
    """How to build host cdylibs with the Verus toolchain's rustc.

    Windows: the Verus release uses the MSVC toolchain, but no MSVC linker is assumed. We target
    x86_64-pc-windows-gnu and link with the self-contained MinGW linker and import libraries of the
    pinned GNU toolchain (`[host] windows_link_toolchain` in kbv.toml). Linux/macOS: native target, system cc.
    """
    env = device_env()
    if os.name == "nt":
        tc = cfg.windows_link_toolchain
        if not tc:
            raise ConfigError("kbv.toml [host] windows_link_toolchain is not set")
        r = subprocess.run(["rustc", f"+{tc}", "--print", "sysroot"], capture_output=True, text=True)
        if r.returncode != 0:
            raise ConfigError(f"host link toolchain {tc} not installed (rustup toolchain install {tc} --profile minimal)")
        g = Path(r.stdout.strip()) / "lib" / "rustlib" / "x86_64-pc-windows-gnu"
        gcc = g / "bin" / "self-contained" / "x86_64-w64-mingw32-gcc.exe"
        if not gcc.is_file():
            raise ConfigError(f"self-contained MinGW linker missing in {tc}")
        env["PATH"] = str(gcc.parent) + os.pathsep + env.get("PATH", "")
        return HostTarget("x86_64-pc-windows-gnu",
                          ["-C", f"linker={gcc}", "-C", "link-self-contained=yes",
                           "-L", f"native={g / 'lib' / 'self-contained'}"], env, ".dll")
    triple = verus.rust_toolchain.split("-", 1)[1]
    return HostTarget(triple, [], env, ".dylib" if sys.platform == "darwin" else ".so")


def host_available(cfg: Config) -> tuple[bool, str]:
    try:
        v = require_verus(cfg)
        ht = host_target(cfg, v)
    except ConfigError as e:
        return False, str(e)
    ok, why = rust_available(v.rust_toolchain, ht.triple)
    if not ok:
        return False, why
    if not (cfg.build / "hostlibs" / "libvstd.rlib").is_file():
        return False, "host libraries not built (run `kbv toolchain hostlibs`)"
    return True, "ok"


def build_hostlibs(cfg: Config, log=print) -> Path:
    verus = require_verus(cfg)
    ht = host_target(cfg, verus)
    ok, why = rust_available(verus.rust_toolchain, ht.triple)
    if not ok:
        raise ConfigError(f"host build unavailable: {why} (rustup target add {ht.triple} --toolchain {verus.rust_toolchain})")
    base = rustc_cmd(verus.rust_toolchain) + ["--edition", "2021", "--target", ht.triple, "-O"]
    return _build_erased_libs(cfg, verus, base, cfg.build / "hostlibs", ["std", "alloc"], ht.env, "host", log)
