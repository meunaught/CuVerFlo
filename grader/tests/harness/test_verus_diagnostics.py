"""`kbv verify-entry` shows Verus's diagnostics for a failing crate (harness/kbv/verus.py `diagnostics`)."""
from __future__ import annotations

from kbv import verus as V

OUT = """note: verifying crate kernel_l1_023
error: possible arithmetic underflow/overflow
   --> entries/L1-023-softmax/kernel/kernel.rs:88:24
    |
 88 |             let v = x.read(base + j);
    |                            ^^^^^^^^
verification results:: 5 verified, 1 errors
"""


def test_diagnostics_start_at_the_first_error():
    d = V.diagnostics(OUT)
    assert d[0] == "error: possible arithmetic underflow/overflow" and d[-1].startswith("verification results")


def test_diagnostics_are_bounded_and_fall_back_to_the_tail():
    long = "\n".join(f"line {i}" for i in range(500))
    assert V.diagnostics(long, limit=10) == [f"line {i}" for i in range(490, 500)]
    assert len(V.diagnostics("error: x\n" + long, limit=10)) == 10
