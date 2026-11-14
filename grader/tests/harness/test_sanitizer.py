"""compute-sanitizer judging (harness/kbv/sanitizer.py, docs/07 §3-§4): a run passes only with the sanitizer's own
banner and error summary, the child's sentinel and exit status 0; a missing sanitizer is INFRA-BLOCKED."""
from __future__ import annotations

from types import SimpleNamespace
import hashlib
import pytest
from kbv.config import ConfigError

from kbv import sanitizer as SAN

OK = ("========= COMPUTE-SANITIZER\n"
      f"{SAN.SENTINEL} 3 cases\n"
      "========= ERROR SUMMARY: 0 errors\n")
RACE_OK = ("========= COMPUTE-SANITIZER\n"
           f"{SAN.SENTINEL} 3 cases\n"
           "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n")


def test_clean_run_passes():
    assert SAN.judge("memcheck", 0, OK) == ("PASS", "0 errors")
    assert SAN.judge("racecheck", 0, RACE_OK) == ("PASS", "0 errors")


def test_sanitizer_not_attached_is_detected():
    # the child ran (sentinel present) but no sanitizer wrapped it: no banner, no summary
    res, why = SAN.judge("memcheck", 0, f"{SAN.SENTINEL} 3 cases\n")
    assert res == "FAIL" and "not attached" in why


def test_reports_and_incomplete_runs_fail():
    errs = OK.replace("0 errors", "2 errors")
    assert SAN.judge("memcheck", 99, errs)[0] == "FAIL"
    assert SAN.judge("memcheck", 0, errs)[0] == "FAIL"               # errors fail even with exit status 0
    assert SAN.judge("memcheck", 1, OK)[0] == "FAIL"                 # a crash of the child
    assert "did not complete" in SAN.judge("memcheck", 0, OK.replace(SAN.SENTINEL, "x"))[1]
    assert SAN.judge("racecheck", 0, "========= COMPUTE-SANITIZER\n" + f"{SAN.SENTINEL}\n")[0] == "FAIL"


def test_missing_sanitizer_is_infra_blocked(monkeypatch):
    monkeypatch.setattr(SAN, "locate", lambda cfg=None: None)
    r = SAN.run(SimpleNamespace(root=None), SimpleNamespace(id=47), None, log=lambda *_: None)
    assert r["result"] == "INFRA-BLOCKED" and "compute-sanitizer not found" in r["reason"]


def test_sanitizer_rejects_a_changed_device_build(tmp_path):
    cfg = SimpleNamespace(build=tmp_path / "build")
    cfg.build.mkdir()
    ptx = cfg.build / "kernel.ptx"
    ptx.write_bytes(b"verified module")
    digest = hashlib.sha256(ptx.read_bytes()).hexdigest()
    assert SAN.checked_ptx(cfg, ptx, digest) == ptx
    ptx.write_bytes(b"different module")
    with pytest.raises(ConfigError, match="differs from the verified"):
        SAN.checked_ptx(cfg, ptx, digest)


def test_sanitizer_refuses_modules_outside_build(tmp_path):
    ptx = tmp_path / "kernel.ptx"
    ptx.write_bytes(b"module")
    cfg = SimpleNamespace(build=tmp_path / "build")
    with pytest.raises(ConfigError, match="under build"):
        SAN.checked_ptx(cfg, ptx, hashlib.sha256(ptx.read_bytes()).hexdigest())
