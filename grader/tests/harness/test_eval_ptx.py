"""P1 opcode-policy fixtures (scanner tests, not assembled device programs)."""
import pytest

from kbv.device import scan_ptx


@pytest.mark.parametrize("op", ["add", "sub", "mul", "div", "sqrt", "rcp"])
@pytest.mark.parametrize("dtype", ["f32", "f64"])
@pytest.mark.parametrize("mode", ["rz", "rm", "rp", ""])
def test_basic_float_requires_nearest_even(op, dtype, mode):
    opcode = ".".join(part for part in (op, mode, dtype) if part)
    errors, _ = scan_ptx(f"@%p1 {opcode} %r1, %r2, %r3;", False)
    assert errors, opcode


@pytest.mark.parametrize("op", ["add", "sub", "mul", "div", "sqrt", "rcp"])
@pytest.mark.parametrize("dtype", ["f32", "f64"])
def test_nearest_even_allowed(op, dtype):
    assert scan_ptx(f"{op}.rn.{dtype} %r1, %r2, %r3;", False)[0] == []


@pytest.mark.parametrize("opcode", ["fma.rz.f32", "fma.rm.f32", "fma.rp.f32", "fma.f32",
                                    "fma.rn.ftz.f32", "fma.rn.sat.f32", "fma.rn.f64", "mad.rn.f32"])
def test_fma_binding_rejects_unsupported_forms(opcode):
    assert scan_ptx(f"{opcode} %r1, %r2, %r3, %r4;", False)[0]


def test_saturating_float_is_not_plain_ieee():
    assert scan_ptx("add.rn.sat.f32 %r1, %r2, %r3;", False)[0]


def test_integer_instructions_and_negation_keep_their_policy():
    assert scan_ptx("add.u64 %r1, %r2, %r3; neg.f32 %r4, %r5;", False)[0] == []


def test_comments_and_data_are_not_instructions():
    src = '''// add.rz.f32 fma.rn.f32 bar.sync
/* mul.rm.f32 .ftz */
.file 1 "add.rz.f32 .approx bar.sync"
add.rn.f32 %r1, %r2, %r3;
'''
    assert scan_ptx(src, False) == ([], 0)


def test_line_number_survives_multiline_comments():
    errors, _ = scan_ptx("/* first\nsecond */\nadd.rz.f32 %r1, %r2, %r3;", False)
    assert any("line 3:" in e for e in errors)
