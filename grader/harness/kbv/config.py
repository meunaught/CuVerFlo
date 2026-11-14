"""Repository configuration: locate the repo root, load kbv.toml, and name every path the harness uses.

All build outputs live under build/, downloaded tools under .tools/ (both git-ignored).
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path


class ConfigError(RuntimeError):
    pass


def find_root(start: Path | None = None) -> Path:
    p = (start or Path.cwd()).resolve()
    for q in (p, *p.parents):
        if (q / "kbv.toml").is_file() and (q / "AGENTS.md").is_file():
            return q
    raise ConfigError("not inside a cuverflo checkout (kbv.toml not found)")


@dataclass(frozen=True)
class Config:
    root: Path

    @cached_property
    def data(self) -> dict:
        with open(self.root / "kbv.toml", "rb") as f:
            return tomllib.load(f)

    # --- pins ---
    @property
    def candidate(self) -> bool:
        """KBV_TOOLCHAIN=candidate selects kbv.toml [verus.candidate], the toolchain gate G0a evaluates (docs/01 §4
        D8), with its own build directory; the pin itself is unchanged."""
        return os.environ.get("KBV_TOOLCHAIN", "pinned") == "candidate"

    def _pins(self) -> dict:
        if not self.candidate:
            return self.data["verus"]
        c = self.data["verus"].get("candidate")
        if c is None:
            raise ConfigError("KBV_TOOLCHAIN=candidate, but kbv.toml has no [verus.candidate]")
        return c

    @property
    def verus_release(self) -> str:
        return self._pins()["release"]

    @property
    def rust_toolchain_version(self) -> str:
        return self._pins()["rust_toolchain"]

    @property
    def verus_assets(self) -> dict:
        return self._pins()["assets"]

    @property
    def verus_source(self) -> dict | None:
        return self._pins().get("source")

    @property
    def native_sm(self) -> str:
        """Pinned rustc target CPU, independent of a requested target override."""
        return self._pins()["native_sm"] if self.candidate else self.data["device"]["native_sm"]

    @property
    def windows_link_toolchain(self) -> str | None:
        if self.candidate:
            return self._pins().get("windows_link_toolchain")
        return self.data.get("host", {}).get("windows_link_toolchain")

    @property
    def device_target(self) -> str:
        return self.data["device"]["target"]

    @property
    def default_sm(self) -> str:
        default = self._pins()["default_sm"] if self.candidate else self.data["device"]["default_sm"]
        return os.environ.get("KBV_SM", default)

    @property
    def unstable_features(self) -> list[str]:
        return list(self.data["device"]["unstable_features"])

    @property
    def kernelbench_commit(self) -> str:
        return self.data["kernelbench"]["commit"]

    @property
    def kernelbench_repo(self) -> str:
        return self.data["kernelbench"]["repo"]

    @property
    def budgets(self) -> dict:
        return self.data["budgets"]

    # --- paths ---
    @property
    def build(self) -> Path:
        return self.root / "build" / "candidate" if self.candidate else self.root / "build"

    @property
    def tools(self) -> Path:
        return self.root / ".tools"

    @property
    def verus_build(self) -> Path:
        return self.build / "verus"

    @property
    def devlibs(self) -> Path:
        return self.build / "devlibs"

    def device_dir(self, sm: str | None = None) -> Path:
        return self.build / "device" / (sm or self.default_sm)

    @property
    def gpu_model_src(self) -> Path:
        return self.root / "gpu_model" / "src" / "lib.rs"

    @property
    def vstd_patch(self) -> Path:
        return self.root / "toolchain" / "patches" / "vstd-device-build.patch"


def load(start: Path | None = None) -> Config:
    return Config(find_root(start))
