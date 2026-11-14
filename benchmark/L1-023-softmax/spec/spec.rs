//! L1-023 Softmax — task specification (crate `spec_l1_023`). Implementation-independent.
//!
//! `torch.softmax(x, dim=1)` on a float32 `[rows, d]` tensor (row-major), in the max-shifted form PyTorch
//! evaluates (the documented `exp(x_i) / sum_j exp(x_j)` would overflow where PyTorch does not):
//! `m` = the row maximum; `e_i = exp(x_i - m)` with the pinned exponential `fexp`; `z` = the sum of the `e_j`
//! in an order `o` of the order library (from `+0.0`); `y_i = e_i / z` (IEEE division, one `z` per row). The
//! order is a parameter of the postcondition that every kernel declares.
//! Claim level G2 relative to `fexp` (modulo NaN sign/payload); no exponential accuracy is claimed.
//! Rules confirmed against PyTorch by V2 (semantics.md section 6).
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use kbv_orders::*;
use vstd::prelude::*;

verus! {

/// One step of the row maximum: the first NaN is kept; otherwise a strictly greater value replaces.
pub open spec fn mx(acc: Option<f32>, v: f32) -> Option<f32> {
    match acc {
        None => Some(v),
        Some(a) => if is_nan(a) { Some(a) } else if is_nan(v) || ieee_lt(a, v) { Some(v) } else { Some(a) },
    }
}

/// The row maximum, scanning left to right (`None` for an empty row).
pub open spec fn rmax(s: Seq<f32>) -> Option<f32>
    decreases s.len(),
{
    if s.len() == 0 {
        None
    } else {
        mx(rmax(s.drop_last()), s.last())
    }
}

/// The shifted exponentials `exp(s_i - max(s))` of a non-empty row.
pub open spec fn exps(s: Seq<f32>) -> Seq<f32> {
    Seq::new(s.len(), |i: int| fexp(fsub(s[i], rmax(s)->Some_0)))
}

/// Row `r` of a `[rows, d]` tensor.
pub open spec fn row(x: Seq<f32>, d: nat, r: int) -> Seq<f32> {
    Seq::new(d, |i: int| x[r * d + i])
}

/// `ys` is the softmax of `xs` for the order `o`: `o` is valid for the row, and the `o`-sum of the shifted
/// exponentials divides every one of them.
pub open spec fn row_ok(xs: Seq<f32>, ys: Seq<f32>, o: Order) -> bool {
    valid(o, xs.len()) && forall|i: int| 0 <= i < xs.len() ==>
        feq(#[trigger] ys[i], fdiv(exps(xs)[i], reduce(o, exps(xs))))
}

/// Precondition: `x` holds the `rows * d` elements of a `[rows, d]` tensor (any float32 values).
pub open spec fn pre(x: Seq<f32>, rows: nat, d: nat) -> bool {
    x.len() == rows * d
}

/// Postcondition for the order `o`: `y` has `rows * d` elements and every row is the softmax of the input row.
pub open spec fn post(x: Seq<f32>, rows: nat, d: nat, y: Seq<f32>, o: Order) -> bool {
    y.len() == rows * d && forall|r: int| 0 <= r < rows ==> #[trigger] row_ok(row(x, d, r), row(y, d, r), o)
}

} // verus!
