"""Unit tests for harness logic that decides verdicts (no Verus, Rust or GPU needed)."""
from __future__ import annotations

from pathlib import Path

import pytest

from kbv import config, device, model, tcb, toolchain
from kbv import verus as V

ROOT = Path(__file__).resolve().parents[2]
CFG = config.Config(ROOT)

SAMPLE_FAIL = r"""verification results:: 0 verified, 1 errors
error: precondition not satisfied
   --> D:\repo\tests\model\neg04.rs:11:19
    |
 11 | { let tracked a = start(l); }
    |
   ::: D:\repo\gpu_model\src\caps.rs:100:9
    |
100 |         block_plan_valid(l.bplan()),  // @check: start.block-plan
    |         --------------------------- failed precondition

note: diagnostics via expansion
   --> D:\repo\gpu_model\src\caps.rs:100:9
   ::: D:\repo\gpu_model\src\plan.rs:41:57
error: aborting due to 1 previous error
"""

SAMPLE_RUST = """error[E0382]: use of moved value: `l`
 --> tests/model/neg03.rs:8:40
error: aborting due to 1 previous error
"""


def test_parse_counts_and_spans():
    v, e, diags = V.parse_output(SAMPLE_FAIL)
    assert (v, e) == (0, 1)
    assert len(diags) == 1  # "aborting due to" is not a diagnostic
    locs = diags[0].locations
    assert ("D:/repo/gpu_model/src/caps.rs", 100) in locs  # secondary span (:::)
    assert ("D:/repo/gpu_model/src/plan.rs", 41) in locs   # expansion note attributed to the error


def test_parse_rust_error_code():
    v, e, diags = V.parse_output(SAMPLE_RUST)
    assert v is None and e is None
    assert diags[0].code == "E0382"


def test_result_ok_requires_a_results_line():
    r = V.VerusResult("x", 0, None, None, [], "", 0.0)
    assert not r.ok  # exit 0 without a verification-results line is not success


def test_model_labels_exist_and_are_unique_per_line():
    table = model.labels(CFG)
    assert table, "gpu_model must carry @check labels"
    for needed in ["read.alloc", "read.phase", "write.writable", "plan.race-free", "plan.reads-defined",
                   "plan.bounds", "sync.phase-bound", "sync.planned-writes", "out.write-once"]:
        assert needed in table.values(), needed


def test_labels_hit_maps_absolute_paths():
    table = {("gpu_model/src/caps.rs", 100): "start.block-plan"}
    d = V.VerusError("precondition not satisfied", None, [((ROOT / "gpu_model/src/caps.rs").as_posix(), 100)])
    r = V.VerusResult("x", 1, 0, 1, [d], "", 0.0)
    assert model.labels_hit(CFG, r, table) == {"start.block-plan"}


@pytest.mark.parametrize("snippet,expect_barrier,ok", [
    ("add.rn.f32 %r1, %r2, %r3;\nbar.sync 0;", True, True),
    ("add.rn.ftz.f32 %r1, %r2, %r3;\nbar.sync 0;", True, False),
    ("fma.rn.f32 %r1, %r2, %r3, %r4;", False, True),
    ("fma.rz.f32 %r1, %r2, %r3, %r4;", False, False),
    ("mad.rn.f64 %fd1, %fd2, %fd3, %fd4;", False, False),
    ("mad.lo.s64 %rd12, %rd10, %rd3, %rd11;", False, True),   # integer index arithmetic is fine
    ("ex2.approx.f32 %r1, %r2;", False, False),
    (".extern .func foo\n", False, False),
    ("add.rn.f32 %r1, %r2, %r3;", True, False),      # source has barriers, PTX has none
    ("bar.sync 0;", False, False),                    # PTX barrier without source barrier
])
def test_ptx_scan(snippet, expect_barrier, ok):
    viol, _ = device.scan_ptx(snippet, expect_barrier)
    assert (not viol) == ok, viol


def test_vstd_patch_is_single_line():
    old, new = toolchain._patch_lines(CFG.vstd_patch)
    assert old == "pub use crate as vstd;" and new == "pub extern crate self as vstd;"


def test_tcb_hash_ignores_line_endings(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"x\ny\n")
    b.write_bytes(b"x\r\ny\r\n")
    assert tcb._hash(a) == tcb._hash(b)


def test_tcb_is_intact():
    assert tcb.check(CFG) == []


def test_pins_are_consistent():
    assert CFG.verus_release in {a["file"].split("verus-")[1].rsplit("-", 2)[0] for a in CFG.verus_assets.values()}
    assert set(CFG.unstable_features) == {"abi_ptx", "stdarch_nvptx", "asm_experimental_arch"}



def test_ptx_scan_allows_only_the_correctly_rounded_reciprocal():
    from kbv.device import scan_ptx
    ok = "\trcp.rn.f32 \t%r38, %r48;\n\tdiv.rn.f32 \t%r1, %r2, %r3;\n\tsqrt.rn.f32 \t%r4, %r5;\n"
    assert scan_ptx(ok, expect_barriers=False)[0] == []
    for bad in ("\trcp.approx.f32 \t%r1, %r2;\n", "\trcp.approx.ftz.f64 \t%fd1, %fd2;\n", "\trsqrt.approx.f32 \t%r1, %r2;\n",
                "\tsqrt.approx.f32 \t%r1, %r2;\n", "\tex2.approx.f32 \t%r1, %r2;\n"):
        assert scan_ptx(bad, expect_barriers=False)[0], bad
