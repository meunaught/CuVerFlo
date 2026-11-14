"""The sanitizer installation includes its injection libraries and rejects corrupt downloads."""
import hashlib
import io
import tarfile
from types import SimpleNamespace

import pytest
from kbv import toolchain as TC, sanitizer as SAN
from kbv.config import ConfigError


def fixture(tmp_path, monkeypatch):
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:xz") as tar:
        for name in ("compute-sanitizer", "libsanitizer-collection.so"):
            info = tarfile.TarInfo("package/compute-sanitizer/" + name)
            info.size = 4
            info.mode = 0o755
            tar.addfile(info, io.BytesIO(b"test"))
    data = archive.getvalue()
    pin = {"version": "test", "assets": {"x86-linux": {
        "url": "https://example.invalid/tool.tar.xz", "sha256": hashlib.sha256(data).hexdigest(),
        "directory": "package", "executable": "compute-sanitizer/compute-sanitizer"}}}
    cfg = SimpleNamespace(tools=tmp_path / ".tools", data={"sanitizer": pin})
    monkeypatch.setattr(TC, "platform_key", lambda: "x86-linux")
    monkeypatch.setattr(TC.urllib.request, "urlopen", lambda _: io.BytesIO(data))
    monkeypatch.delenv("KBV_COMPUTE_SANITIZER", raising=False)
    return cfg, pin


def test_fetch_preserves_injection_library_and_prefers_pinned_tool(tmp_path, monkeypatch):
    cfg, _ = fixture(tmp_path, monkeypatch)
    exe = TC.fetch_sanitizer(cfg, log=lambda *_: None)
    assert exe.is_file()
    assert (exe.parent / "libsanitizer-collection.so").read_bytes() == b"test"
    monkeypatch.setattr(SAN.shutil, "which", lambda _: "/broken/system/tool")
    assert SAN.locate(cfg) == str(exe)


def test_corrupt_sanitizer_is_not_installed(tmp_path, monkeypatch):
    cfg, pin = fixture(tmp_path, monkeypatch)
    pin["assets"]["x86-linux"]["sha256"] = "0" * 64
    with pytest.raises(ConfigError, match="SHA-256 mismatch"):
        TC.fetch_sanitizer(cfg, log=lambda *_: None)
    assert not list(cfg.tools.rglob("compute-sanitizer"))
