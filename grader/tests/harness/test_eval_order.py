from pathlib import Path
import pytest
from kbv.config import Config, ConfigError
from kbv import entrybuild as EB, contracts, eval_order

ROOT = Path(__file__).resolve().parents[2]
CFG = Config(ROOT)


def test_final_theorem_binds_declared_order_and_rejects_unsupported():
    e = next(e for e in EB.entries(CFG) if e.id == 47)
    source = e.kernel.root.read_text()
    assert eval_order.declared(CFG, e, source) == ("Linear",)
    changed = source.replace("post(x, d0, d1, d2, y, Order::Linear)", "post(x, d0, d1, d2, y, kbv_order())")
    changed = changed.replace("verus! {", "verus! {pub open spec fn kbv_order() -> Order { Order::TwoLevel { k: 8 } }")
    assert not contracts.check(CFG, e, changed)
    assert eval_order.declared(CFG, e, changed) == ("TwoLevel", 256)
    unsupported = changed.replace("k: 8", "k: 7")
    with pytest.raises(ConfigError, match="allowlist"): eval_order.declared(CFG, e, unsupported)


def test_softmax_order_uses_actual_declaration_not_adapter_default():
    e = next(e for e in EB.entries(CFG) if e.id == 23)
    source = e.kernel.root.read_text()
    assert eval_order.declared(CFG, e, source) == ("Blocked", 256, ("Linear",), ("Linear",))
    source = source.replace("Order::Blocked { t: 256, inner: Flat::Linear, outer: Flat::Linear }", "Order::TwoLevel { k: 8 }")
    assert eval_order.declared(CFG, e, source) == ("TwoLevel", 256)
