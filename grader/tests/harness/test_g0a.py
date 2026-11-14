"""Gate G0a plumbing (docs/10, docs/01 §4 D8): KBV_TOOLCHAIN=candidate selects [verus.candidate] with its own
build directory, the pin is unchanged, and `kbv g0a` without the candidate reports INFRA-BLOCKED and downloads
nothing."""
from __future__ import annotations

import json
import os
from pathlib import Path

from kbv import cli, config

ROOT = Path(__file__).resolve().parents[2]


def test_candidate_selects_its_pins_and_build_dir(monkeypatch):
    pinned = config.Config(ROOT)
    monkeypatch.setenv("KBV_TOOLCHAIN", "candidate")
    monkeypatch.delenv("KBV_SM", raising=False)
    cand = config.Config(ROOT)
    # Distinct fixture pins exercise selection even when the promoted candidate
    # and production pin describe the same release in the checked-in config.
    import copy
    data = copy.deepcopy(cand.data)
    data['verus']['candidate']['release'] = 'independent-candidate'
    data['verus']['candidate']['default_sm'] = 'sm_80'
    cand.__dict__['data'] = data
    assert cand.verus_release == cand.data["verus"]["candidate"]["release"] != cand.data["verus"]["release"]
    assert cand.rust_toolchain_version == cand.data["verus"]["candidate"]["rust_toolchain"]
    assert cand.default_sm == "sm_80" and cand.build == ROOT / "build" / "candidate"
    assert set(cand.verus_assets) >= {"x86-linux", "x86-win"}
    monkeypatch.delenv("KBV_TOOLCHAIN")
    assert pinned.verus_release == pinned.data["verus"]["release"] and pinned.build == ROOT / "build"


def test_g0a_without_the_candidate_is_infra_blocked(monkeypatch, tmp_path):
    from kbv import toolchain as TC
    real = TC.locate_verus
    monkeypatch.setattr(TC, "locate_verus", lambda c: None if c.candidate else real(c))
    monkeypatch.setattr(TC, "fetch_verus", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no download")))
    monkeypatch.delenv("KBV_TOOLCHAIN", raising=False)
    try:
        assert cli.main(["g0a"]) == 2
    finally:
        os.environ.pop("KBV_TOOLCHAIN", None)  # cmd_g0a sets it for its own process
    rep = json.loads((ROOT / "build" / "candidate" / "g0a.json").read_text(encoding="utf-8"))
    assert rep["steps"][0]["status"] == "INFRA-BLOCKED" and "--fetch" in rep["steps"][0]["detail"]


def test_verus_toolchain_name_ignores_rustup_annotation(tmp_path):
    # Verus 0.2026.09.20.aef82ed records "1.98.1-x86_64-pc-windows-msvc (overridden by environment variable
    # RUSTUP_TOOLCHAIN)" in its version.json; the rustup toolchain is the name alone
    from kbv.toolchain import Verus
    for recorded in ("1.98.1-x86_64-pc-windows-msvc (overridden by environment variable RUSTUP_TOOLCHAIN)",
                     "1.95.0-x86_64-pc-windows-msvc"):
        (tmp_path / "version.json").write_text(json.dumps({"verus": {"version": "v", "toolchain": recorded}}),
                                               encoding="utf-8")
        assert Verus(tmp_path).rust_toolchain == recorded.split()[0]


def test_release_without_vstd_source_is_a_clear_error(tmp_path):
    # Verus 0.2026.09.20.aef82ed ships vstd.vir and libvstd.rlib but no vstd/ source directory
    import pytest
    from kbv.config import ConfigError
    from kbv.toolchain import Verus, patched_vstd
    (tmp_path / "version.json").write_text(json.dumps({"verus": {"version": "v", "toolchain": "t"}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="ships no vstd source"):
        patched_vstd(config.Config(ROOT), Verus(tmp_path))
