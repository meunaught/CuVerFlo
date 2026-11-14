"""Static inventory never executes source and never invents feasibility results."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("eval_preflight", ROOT / "toolchain/eval_preflight.py")
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)


def inspect(body):
    return preflight.inspect_source(body.encode())


def test_original_relu_volume_without_allocating():
    row = inspect("""import torch
batch_size = 4096
dim = 393216
def get_inputs():
    x = torch.rand(batch_size, dim)
    return [x]
""")
    assert row["known_explicit_allocation_volume_bytes"] == 6 * 2**30
    assert row["domain_status"] == row["model_support_status"] == "NOT_AUDITED"


def test_dtype_shape_keywords_and_integer_input():
    row = inspect("""import torch
n = 3
def get_inputs():
    return [torch.randn(size=(n, 2), dtype=torch.float64), torch.randint(0, 4, (n,))]
""")
    assert [a["bytes"] for a in row["get_inputs_allocations"]] == [48, 24]


def test_unknown_reassignment_does_not_reuse_constant():
    row = inspect("""import torch
n = 4
n = arbitrary_call()
def get_inputs():
    return [torch.rand(n)]
""")
    assert row["get_inputs_allocations"][0]["bytes"] is None
    assert not row["all_explicit_shapes_resolved"]


def test_local_constants_and_default_dtype_change():
    row = inspect("""import torch
torch.set_default_dtype(torch.float64)
def get_inputs():
    n = 3
    n = n + 1
    return [torch.rand(n), torch.rand(n, dtype=torch.float32)]
""")
    assert [a["bytes"] for a in row["get_inputs_allocations"]] == [None, 16]


def test_no_source_execution(tmp_path):
    sentinel = tmp_path / "executed"
    row = inspect(f"""raise RuntimeError('never execute this module')
def get_inputs():
    __import__('pathlib').Path({str(sentinel)!r}).write_text('bad')
    return []
""")
    assert not sentinel.exists()
    assert not row["all_explicit_shapes_resolved"]


def test_conditional_allocation_not_counted_as_unconditional():
    row = inspect("""def get_inputs():
    if unknown:
        x = torch.rand(100)
    return [x]
""")
    assert row["get_inputs_allocations"] == []
    assert any("control flow" in n for n in row["audit_notes"])


def test_pinned_cache_corruption_rejected(tmp_path):
    row = {"id": "1", "name": "one.py", "path": "one.py", "git_blob_sha1": preflight.blob_hash(b"expected")}
    cache = tmp_path / "build/eval/source-cache/pin/one.py"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="blob mismatch"):
        preflight.pinned_source(tmp_path, "pin", row, False)


def test_network_bytes_checked_before_caching(tmp_path, monkeypatch):
    import io
    row = {"id": "2", "name": "two.py", "path": "two.py", "git_blob_sha1": preflight.blob_hash(b"expected")}
    monkeypatch.setattr(preflight.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"wrong"))
    with pytest.raises(ValueError, match="blob mismatch"):
        preflight.pinned_source(tmp_path, "pin", row, True)
    assert not (tmp_path / "build/eval/source-cache/pin/two.py").exists()
