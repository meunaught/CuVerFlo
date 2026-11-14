"""TCB.toml: the list of trusted files and their SHA-256 hashes (docs/04-trusted-model.md §5, §7)."""
from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path

from .config import Config

HEADER = """# Trusted computing base (docs/04-trusted-model.md §5). Maintained by `kbv tcb-update`; checked by
# `kbv tcb-check` and CI. Changing any listed file is a TCB change (AGENTS.md §5): add a regression case,
# bump `version` if the change affects accepted entries, and commit it on its own with the `tcb:` prefix.
"""


def _hash(p: Path) -> str:
    # hash with normalised line endings so checkouts on any OS agree
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load(cfg: Config) -> dict:
    return tomllib.loads((cfg.root / "TCB.toml").read_text(encoding="utf-8"))


def expand(cfg: Config, globs: list[str]) -> list[Path]:
    files: set[Path] = set()
    for g in globs:
        files.update(p for p in cfg.root.glob(g) if p.is_file())
    return sorted(files)


def check(cfg: Config) -> list[str]:
    """Return a list of problems (empty = TCB intact)."""
    data = load(cfg)
    recorded = data.get("files", {})
    current = {p.relative_to(cfg.root).as_posix(): _hash(p) for p in expand(cfg, data["include"])}
    problems = []
    for f, h in current.items():
        if f not in recorded:
            problems.append(f"untracked trusted file: {f}")
        elif recorded[f] != h:
            problems.append(f"hash mismatch: {f}")
    for f in recorded:
        if f not in current:
            problems.append(f"recorded file missing: {f}")
    return problems


def update(cfg: Config) -> list[str]:
    data = load(cfg)
    files = {p.relative_to(cfg.root).as_posix(): _hash(p) for p in expand(cfg, data["include"])}
    lines = [HEADER, f'version = "{data["version"]}"', "include = ["]
    lines += [f'  "{g}",' for g in data["include"]]
    lines += ["]", "", "[files]"]
    lines += [f'"{f}" = "{h}"' for f, h in files.items()]
    (cfg.root / "TCB.toml").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return list(files)
