"""Point a task's adapter at an answer's declared order, for the oracle and the postcondition check.

The adapters (copied unedited) were written for the harness, which runs each reference kernel in its
own order only. Two things matter once the order changes:

- Most adapters take `order` as a keyword whose default was fixed when the adapter was loaded. The
  callers here pass `order=` explicitly whenever a function accepts it.
- L1-095 and L1-099 have no `order` keyword. Their `inner(d)` reads the module-level ORDER for the
  inner (per-row) sum when d > 256, but the specification fixes that inner order (`inner_order(d)`
  in spec.rs: Linear for d <= 256, else Blocked(256, TwoLevel(256), TwoLevel(256))), which is the
  reference ORDER. Only the outer (stream) order is the answer's to declare (task.toml
  `[orders] target = "stream_order()"`). So `inner` is pinned to the reference order here, and only
  the outer order follows the declaration.
"""
from __future__ import annotations


def apply(ad, declared: str) -> None:
    reference = ad.ORDER
    base = getattr(ad, "inner", None)
    if callable(base) and not getattr(base, "_pinned_to_reference", False):
        def inner(d, _base=base, _ref=reference):
            saved = ad.ORDER
            ad.ORDER = _ref
            try:
                return _base(d)
            finally:
                ad.ORDER = saved
        inner._pinned_to_reference = True
        ad.inner = inner
    ad.ORDER = declared  # adapters without an `order` keyword read the module-level ORDER
