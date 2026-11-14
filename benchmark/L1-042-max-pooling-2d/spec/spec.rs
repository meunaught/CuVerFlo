//! L1-042 Max pooling 2D — task specification (crate `spec_l1_042`). Implementation-independent.
//!
//! `nn.MaxPool2d(kernel_size=k, stride=s, padding=p, dilation=d)` (ceil_mode=False, no indices) on a float32
//! tensor `[N, C, H, W]` (row-major). Pooling acts on each of the `np = N*C` planes independently. Output cell
//! `(c, i, j)` of `[np, OH, OW]` scans the window positions `(kh, kw)` in row-major order, skipping positions in
//! the padding, starting from `-inf`: a value replaces the running maximum when it is greater (IEEE `<`) or
//! NaN. The result is that value's bit pattern (claim level G2E, bit-exact): the last NaN in scan order wins,
//! ties keep the earlier value. Rules confirmed against PyTorch by V2 (semantics.md section 6).
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_pool::*;
use vstd::prelude::*;

verus! {

/// One scan step: `v` replaces the running maximum when it is greater or NaN (`None` is the initial `-inf`).
pub open spec fn step(acc: Option<f32>, v: f32) -> Option<f32> {
    match acc {
        None => Some(v),
        Some(a) => if ieee_lt(a, v) || is_nan(v) { Some(v) } else { Some(a) },
    }
}

/// The running maximum of output `(c, i, j)` after the first `q` window positions (row-major `(kh, kw)`).
pub open spec fn win(x: Seq<f32>, h: nat, w: nat, k: nat, s: nat, p: nat, d: nat, c: int, i: int, j: int, q: nat) -> Option<f32>
    decreases q,
{
    if q == 0 {
        None
    } else {
        let prev = win(x, h, w, k, s, p, d, c, i, j, (q - 1) as nat);
        let r = i * s - p + ((q - 1) / k as int) * d;
        let cc = j * s - p + ((q - 1) % k as int) * d;
        if 0 <= r < h && 0 <= cc < w {
            step(prev, x[idx3(h as int, w as int, c, r, cc)])
        } else {
            prev
        }
    }
}

/// Bits of the pooled value (`-inf` if no window position lies inside the input).
pub open spec fn pool_bits(acc: Option<f32>) -> u32 {
    match acc {
        None => 0xff80_0000u32,
        Some(a) => bits(a),
    }
}

/// Precondition: PyTorch's parameter checks (positive kernel, stride, dilation; `p <= k / 2`; non-empty output)
/// and `x` holds the `np * h * w` elements of `[np, h, w]` (any float32 values).
pub open spec fn pre(x: Seq<f32>, np: nat, h: nat, w: nat, k: nat, s: nat, p: nat, d: nat) -> bool {
    &&& axis_ok(h, k, s, p, d) && axis_ok(w, k, s, p, d)
    &&& 2 * p <= k
    &&& x.len() == np * h * w
}

/// Output cell `(c, i, j)` of `y` (flattened `[np, OH, OW]`) has exactly the bits PyTorch's scan produces.
pub open spec fn cell_ok(x: Seq<f32>, h: nat, w: nat, k: nat, s: nat, p: nat, d: nat, y: Seq<f32>, c: int, i: int, j: int) -> bool {
    let (oh, ow) = (out_dim(h, k, s, p, d), out_dim(w, k, s, p, d));
    bits(y[idx3(oh as int, ow as int, c, i, j)]) == pool_bits(win(x, h, w, k, s, p, d, c, i, j, k * k))
}

/// Postcondition: `y` has `np * OH * OW` elements, each with the bits of its window's maximum.
pub open spec fn post(x: Seq<f32>, np: nat, h: nat, w: nat, k: nat, s: nat, p: nat, d: nat, y: Seq<f32>) -> bool {
    let (oh, ow) = (out_dim(h, k, s, p, d), out_dim(w, k, s, p, d));
    &&& y.len() == np * oh * ow
    &&& forall|c: int, i: int, j: int| 0 <= c < np && 0 <= i < oh && 0 <= j < ow ==>
        #[trigger] cell_ok(x, h, w, k, s, p, d, y, c, i, j)
}

} // verus!
