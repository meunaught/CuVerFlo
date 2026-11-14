//! L1-019 ReLU — task specification (crate `spec_l1_019`). Implementation-independent.
//!
//! `torch.relu(x)` on float32, elementwise: `+0.0` where `x < 0` (IEEE comparison), otherwise `x` itself,
//! bit for bit (so `-0.0`, `+inf` and NaN pass through unchanged). Claim level G2E (bit-exact).
//! Rules confirmed against PyTorch by V2 (see semantics.md section 6 and evidence/v2_semantic.json).
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![allow(unused)]
use gpu_model::*;
use vstd::prelude::*;

verus! {

/// `x < 0` under IEEE-754: not NaN, sign bit set, not a zero.
pub open spec fn lt_zero(x: f32) -> bool {
    !is_nan(x) && sign_neg(x) && !is_zero(x)
}

/// Result bits of torch.relu for one element.
pub open spec fn relu_bits(x: f32) -> u32 {
    if lt_zero(x) {
        0u32
    } else {
        bits(x)
    }
}

/// Precondition: none (every float32 input, any length).
pub open spec fn pre(x: Seq<f32>) -> bool {
    true
}

/// Postcondition: same length, and every output has exactly the bits torch.relu produces.
pub open spec fn post(x: Seq<f32>, y: Seq<f32>) -> bool {
    y.len() == x.len() && forall|i: int| 0 <= i < x.len() ==> #[trigger] bits(y[i]) == relu_bits(x[i])
}

/// `ieee_lt(z, x)` for a `z` with bits 0 (+0.0) is exactly "x is positive and non-zero".
pub proof fn lemma_zero_lt(z: f32, x: f32)
    requires
        bits(z) == 0u32,
    ensures
        ieee_lt(x, z) == lt_zero(x),
{
    let (bz, bx) = (bits(z), bits(x));
    assert(bz == 0u32 ==> (bz & 0x7f80_0000u32) != 0x7f80_0000u32 && (bz & 0x7fff_ffffu32) == 0
        && (bz & 0x8000_0000u32) == 0) by (bit_vector);
}

} // verus!
