//! Float semantics (docs/03-semantics.md §3). TRUSTED.
//!
//! * `fadd`, `fsub`, `fmul` and `fdiv` are Verus's spec operators, bound to IEEE-754 binary32
//!   round-to-nearest-even PTX instructions without `.ftz` by the axioms of `kfloat::ieee`. Rust leaves the
//!   sign/payload of NaN results nondeterministic (nvptx64: any payload), so an exec operator is its spec
//!   operator only modulo NaN (`feq`). `f_add` and the others are verified wrappers over the plain operators.
//! * Other operations stay uninterpreted, bound by trusted wrappers.
//! * Classification and comparison are DEFINED from IEEE bit patterns (not axiomatised); only their
//!   bindings to the hardware instructions are trusted.
use crate::kfloat::ieee::*;
use crate::pinned::*;
use vstd::float::FloatBitsProperties;
use vstd::prelude::*;

verus! {

// ---------- bit-level classification (definitions, not axioms) ----------
pub open spec fn bits(x: f32) -> u32 {
    x.to_bits_spec()
}

pub open spec fn is_nan(x: f32) -> bool {
    (bits(x) & 0x7f80_0000u32) == 0x7f80_0000u32 && (bits(x) & 0x007f_ffffu32) != 0
}

pub open spec fn is_zero(x: f32) -> bool {
    (bits(x) & 0x7fff_ffffu32) == 0
}

pub open spec fn sign_neg(x: f32) -> bool {
    (bits(x) & 0x8000_0000u32) != 0
}

pub open spec fn mag(x: f32) -> u32 {
    bits(x) & 0x7fff_ffffu32
}

/// Equality modulo NaN sign/payload.
pub open spec fn feq(a: f32, b: f32) -> bool {
    a == b || (is_nan(a) && is_nan(b))
}

/// IEEE-754 `==`: false if either operand is NaN; -0 == +0.
pub open spec fn ieee_eq(a: f32, b: f32) -> bool {
    !is_nan(a) && !is_nan(b) && (a == b || (is_zero(a) && is_zero(b)))
}

/// IEEE-754 quiet `<`: false if either operand is NaN; -0 == +0; otherwise sign-magnitude order.
pub open spec fn ieee_lt(a: f32, b: f32) -> bool {
    if is_nan(a) || is_nan(b) {
        false
    } else if is_zero(a) && is_zero(b) {
        false
    } else if sign_neg(a) && !sign_neg(b) {
        true
    } else if !sign_neg(a) && sign_neg(b) {
        false
    } else if !sign_neg(a) {
        mag(a) < mag(b)
    } else {
        mag(a) > mag(b)
    }
}

/// IEEE-754 quiet `<=`.
pub open spec fn ieee_le(a: f32, b: f32) -> bool {
    !is_nan(a) && !is_nan(b) && (ieee_lt(a, b) || bits(a) == bits(b) || (is_zero(a) && is_zero(b)))
}

// ---------- arithmetic (the spec operators, bound to .rn instructions by `kfloat::ieee`) ----------
pub open spec fn fadd(a: f32, b: f32) -> f32 {
    a + b
}

pub open spec fn fsub(a: f32, b: f32) -> f32 {
    a - b
}

pub open spec fn fmul(a: f32, b: f32) -> f32 {
    a * b
}

/// One rounding after the exact product and sum, distinct from fadd(fmul(a,b),c).
pub uninterp spec fn ffma(a: f32, b: f32, c: f32) -> f32;

pub proof fn axiom_fma_nan(a:f32,b:f32,c:f32)
    ensures (is_nan(a) || is_nan(b) || is_nan(c)) ==> is_nan(ffma(a,b,c)),
{ admit(); }

pub proof fn lemma_fma_feq(a:f32,a2:f32,b:f32,b2:f32,c:f32,c2:f32)
    requires feq(a,a2),feq(b,b2),feq(c,c2),
    ensures feq(ffma(a,b,c),ffma(a2,b2,c2)),
{
    axiom_fma_nan(a,b,c);
    axiom_fma_nan(a2,b2,c2);
}

#[verifier::external_body]
#[inline(always)]
pub fn f_fma(a:f32,b:f32,c:f32)->(r:f32)
    ensures feq(r,ffma(a,b,c)),
{
    #[cfg(target_arch="nvptx64")]
    unsafe {
        let result:f32;
        core::arch::asm!("fma.rn.f32 {}, {}, {}, {};",out(reg32) result,in(reg32) a,in(reg32) b,in(reg32) c);
        result
    }
    #[cfg(not(target_arch="nvptx64"))]
    { a.mul_add(b,c) }
}

pub open spec fn fdiv(a: f32, b: f32) -> f32 {
    a / b
}

pub uninterp spec fn attention_scale(n:u64)->f32;
/// f32(1 / sqrt(f64(n))), with each binary64 operation rounded to nearest-even.
#[verifier::external_body]
#[inline(always)]
pub fn f_attention_scale(n:u64)->(r:f32) ensures r==attention_scale(n), {
 let x=n as f64;
 #[cfg(target_arch="nvptx64")]
 unsafe {
  let root:f64;let inverse:f64;
  core::arch::asm!("sqrt.rn.f64 {}, {};",out(reg64) root,in(reg64) x);
  core::arch::asm!("div.rn.f64 {}, {}, {};",out(reg64) inverse,in(reg64) 1.0f64,in(reg64) root);
  return inverse as f32;
 }
 #[cfg(not(target_arch="nvptx64"))]
 {(1.0f64/x.sqrt()) as f32}
}

pub uninterp spec fn fneg(a: f32) -> f32;

/// Rust's unsigned 64-bit to binary32 conversion, rounded to nearest, ties to even.
/// Kept explicit because Verus does not relate separate executable float casts.
pub uninterp spec fn u64_to_f32(n: u64) -> f32;

#[verifier::external_body]
#[inline(always)]
pub fn f_from_u64(n: u64) -> (r: f32)
    ensures r == u64_to_f32(n),
{
    n as f32
}

/// The pinned float32 exponential (`pinned::expf_pinned`, identical on host and device; docs/03 §3.4).
/// Uninterpreted: no accuracy is claimed, only that host and device compute the same function.
pub uninterp spec fn fexp(a: f32) -> f32;

/// The pinned float32 natural logarithm (`pinned::logf_pinned`). Uninterpreted, as `fexp`.
pub uninterp spec fn flog(a: f32) -> f32;

/// The pinned float32 `log(1 + a)` (`pinned::log1pf_pinned`). Uninterpreted, as `fexp`.
pub uninterp spec fn flog1p(a: f32) -> f32;

/// The pinned float32 `exp(a) - 1` (`pinned::expm1f_pinned`). Uninterpreted, as `fexp`.
pub uninterp spec fn fexpm1(a: f32) -> f32;

/// The pinned float32 hyperbolic tangent (`pinned::tanhf_pinned`). Uninterpreted, as `fexp`.
pub uninterp spec fn ftanh(a: f32) -> f32;

/// The pinned float32 error function (`pinned::erff_pinned`). Uninterpreted, as `fexp`.
pub uninterp spec fn ferf(a: f32) -> f32;

/// IEEE-754 binary32 square root, correctly rounded (bound to `sqrt.rn.f32`).
pub uninterp spec fn fsqrt(a: f32) -> f32;

/// TRUSTED axioms, true of IEEE-754 (and of the pinned library, which returns a NaN input unchanged): a NaN
/// operand yields a NaN result.
pub proof fn axiom_nan_propagates(a: f32, b: f32)
    ensures
        (is_nan(a) || is_nan(b)) ==> is_nan(fadd(a, b)),
        (is_nan(a) || is_nan(b)) ==> is_nan(fsub(a, b)),
        (is_nan(a) || is_nan(b)) ==> is_nan(fmul(a, b)),
        (is_nan(a) || is_nan(b)) ==> is_nan(fdiv(a, b)),
        is_nan(a) ==> is_nan(fneg(a)),
        is_nan(a) ==> is_nan(fexp(a)),
        is_nan(a) ==> is_nan(flog(a)),
        is_nan(a) ==> is_nan(flog1p(a)),
        is_nan(a) ==> is_nan(fexpm1(a)),
        is_nan(a) ==> is_nan(ftanh(a)),
        is_nan(a) ==> is_nan(ferf(a)),
        is_nan(a) ==> is_nan(fsqrt(a)),
{
    admit();
}

/// Derived (verified): the operations respect `feq`.
pub proof fn lemma_feq_congruence(a: f32, a2: f32, b: f32, b2: f32)
    requires
        feq(a, a2),
        feq(b, b2),
    ensures
        feq(fadd(a, b), fadd(a2, b2)),
        feq(fsub(a, b), fsub(a2, b2)),
        feq(fmul(a, b), fmul(a2, b2)),
        feq(fdiv(a, b), fdiv(a2, b2)),
        feq(fneg(a), fneg(a2)),
        feq(fexp(a), fexp(a2)),
        feq(flog(a), flog(a2)),
        feq(flog1p(a), flog1p(a2)),
        feq(fexpm1(a), fexpm1(a2)),
        feq(ftanh(a), ftanh(a2)),
        feq(ferf(a), ferf(a2)),
        feq(fsqrt(a), fsqrt(a2)),
{
    axiom_nan_propagates(a, b);
    axiom_nan_propagates(a2, b2);
}

/// Verified wrapper over the plain operator, for code written before `kfloat`.
#[inline(always)]
pub fn f_add(a: f32, b: f32) -> (r: f32)
    ensures
        feq(r, fadd(a, b)),
{
    broadcast use ops;
    a + b
}

/// Verified wrapper over the plain operator, for code written before `kfloat`.
#[inline(always)]
pub fn f_sub(a: f32, b: f32) -> (r: f32)
    ensures
        feq(r, fsub(a, b)),
{
    broadcast use ops;
    a - b
}

/// Verified wrapper over the plain operator, for code written before `kfloat`.
#[inline(always)]
pub fn f_mul(a: f32, b: f32) -> (r: f32)
    ensures
        feq(r, fmul(a, b)),
{
    broadcast use ops;
    a * b
}

/// Verified wrapper over the plain operator, for code written before `kfloat`.
#[inline(always)]
pub fn f_div(a: f32, b: f32) -> (r: f32)
    ensures
        feq(r, fdiv(a, b)),
{
    broadcast use ops;
    a / b
}

#[verifier::external_body]
#[inline(always)]
pub fn f_neg(a: f32) -> (r: f32)
    ensures
        feq(r, fneg(a)),
{
    -a
}

/// TRUSTED binding: `fexp` is the function `expf_pinned` computes (the same code on host and device; the
/// GPU self-test `tests/gpu/test_exp.py` checks bitwise agreement).
#[verifier::external_body]
#[inline(always)]
pub fn f_exp(a: f32) -> (r: f32)
    ensures
        feq(r, fexp(a)),
{
    expf_pinned(a)
}

/// TRUSTED binding: `flog` is the function `logf_pinned` computes (host == device: tests/gpu/test_pinned.py).
#[verifier::external_body]
#[inline(always)]
pub fn f_log(a: f32) -> (r: f32)
    ensures
        feq(r, flog(a)),
{
    logf_pinned(a)
}

/// TRUSTED binding: `flog1p` is the function `log1pf_pinned` computes.
#[verifier::external_body]
#[inline(always)]
pub fn f_log1p(a: f32) -> (r: f32)
    ensures
        feq(r, flog1p(a)),
{
    log1pf_pinned(a)
}

/// TRUSTED binding: `fexpm1` is the function `expm1f_pinned` computes.
#[verifier::external_body]
#[inline(always)]
pub fn f_expm1(a: f32) -> (r: f32)
    ensures
        feq(r, fexpm1(a)),
{
    expm1f_pinned(a)
}

/// TRUSTED binding: `ftanh` is the function `tanhf_pinned` computes.
#[verifier::external_body]
#[inline(always)]
pub fn f_tanh(a: f32) -> (r: f32)
    ensures
        feq(r, ftanh(a)),
{
    tanhf_pinned(a)
}

/// TRUSTED binding: `ferf` is the function `erff_pinned` computes.
#[verifier::external_body]
#[inline(always)]
pub fn f_erf(a: f32) -> (r: f32)
    ensures
        feq(r, ferf(a)),
{
    erff_pinned(a)
}

/// TRUSTED binding: `fsqrt` is the correctly rounded square root: `sqrt.rn.f32` on the device, `f32::sqrt`
/// (SSE `sqrtss`, correctly rounded) on the host. Equal modulo NaN payload (tests/gpu/test_pinned.py).
#[verifier::external_body]
#[inline(always)]
pub fn f_sqrt(a: f32) -> (r: f32)
    ensures
        feq(r, fsqrt(a)),
{
    #[cfg(target_arch = "nvptx64")]
    unsafe {
        let r: f32;
        core::arch::asm!("sqrt.rn.f32 {0}, {1};", out(reg32) r, in(reg32) a);
        return r;
    }
    #[cfg(not(target_arch = "nvptx64"))]
    a.sqrt()
}

// ---------- comparison / classification (verified wrappers over the plain operators) ----------
#[inline(always)]
pub fn f_lt(a: f32, b: f32) -> (r: bool)
    ensures
        r == ieee_lt(a, b),
{
    broadcast use ops;
    a < b
}

#[inline(always)]
pub fn f_le(a: f32, b: f32) -> (r: bool)
    ensures
        r == ieee_le(a, b),
{
    broadcast use ops;
    a <= b
}

#[inline(always)]
pub fn f_is_nan(a: f32) -> (r: bool)
    ensures
        r == is_nan(a),
{
    broadcast use ops;
    !(a == a)
}

/// Equality modulo NaN sign/payload, executable (TRUSTED binding: identical bit patterns, or both NaN).
#[verifier::external_body]
#[inline(always)]
pub fn f_feq(a: f32, b: f32) -> (r: bool)
    ensures
        r == feq(a, b),
{
    a.to_bits() == b.to_bits() || (a != a && b != b)
}

/// The bit pattern of a float (TRUSTED binding: `f32::to_bits` is a reinterpretation).
#[verifier::external_body]
#[inline(always)]
pub fn f_bits(a: f32) -> (r: u32)
    ensures
        r == bits(a),
{
    a.to_bits()
}

/// The float with bit pattern `u` (TRUSTED binding: `f32::from_bits` is a reinterpretation).
#[verifier::external_body]
#[inline(always)]
pub fn f_from_bits(u: u32) -> (r: f32)
    ensures
        bits(r) == u,
{
    f32::from_bits(u)
}

/// `+0.0` with its bit pattern (Verus 0.2026.05.05 cannot bit-blast float literals).
#[verifier::external_body]
#[inline(always)]
pub fn f_pos_zero() -> (r: f32)
    ensures
        bits(r) == 0u32,
{
    0.0f32
}


pub uninterp spec fn fround_tf32(a:f32)->f32;
pub proof fn axiom_tf32_nan(a:f32)
 ensures is_nan(a) ==> is_nan(fround_tf32(a)),
{admit();}
#[verifier::external_body]
#[inline(always)]
pub fn f_round_tf32(a:f32)->(r:f32)
 ensures feq(r,fround_tf32(a)),
{tf32_rna_pinned(a)}
pub proof fn lemma_tf32_feq(a:f32,b:f32)
 requires feq(a,b),
 ensures feq(fround_tf32(a),fround_tf32(b)),
{axiom_tf32_nan(a);axiom_tf32_nan(b);}

pub uninterp spec fn fflush(a:f32)->f32;
pub proof fn axiom_flush_nan(a:f32)
 ensures is_nan(a) ==> is_nan(fflush(a)),
{admit();}
#[verifier::external_body]
#[inline(always)]
pub fn f_flush_subnormal(a:f32)->(r:f32)
 ensures feq(r,fflush(a)),
{
 let u=a.to_bits();
 if u&0x7f80_0000==0 {f32::from_bits(u&0x8000_0000)} else {a}
}
pub proof fn lemma_flush_feq(a:f32,b:f32)
 requires feq(a,b),
 ensures feq(fflush(a),fflush(b)),
{axiom_flush_nan(a);axiom_flush_nan(b);}
pub open spec fn fftz_add(a:f32,b:f32)->f32 {fflush(fadd(fflush(a),fflush(b)))}
pub open spec fn fftz_mul(a:f32,b:f32)->f32 {fflush(fmul(fflush(a),fflush(b)))}
pub proof fn lemma_ftz_congruence(a:f32,b:f32,c:f32,d:f32)
 requires feq(a,b),feq(c,d),
 ensures feq(fftz_add(a,c),fftz_add(b,d)),feq(fftz_mul(a,c),fftz_mul(b,d)),
{
 lemma_flush_feq(a,b);lemma_flush_feq(c,d);
 lemma_feq_congruence(fflush(a),fflush(b),fflush(c),fflush(d));
 lemma_flush_feq(fadd(fflush(a),fflush(c)),fadd(fflush(b),fflush(d)));
 lemma_flush_feq(fmul(fflush(a),fflush(c)),fmul(fflush(b),fflush(d)));
}
pub fn f_ftz_add(a:f32,b:f32)->(r:f32)
 ensures feq(r,fftz_add(a,b)),
{
 let aa=f_flush_subnormal(a);let bb=f_flush_subnormal(b);
 proof {lemma_feq_congruence(aa,fflush(a),bb,fflush(b));}
 let value=f_add(aa,bb);
 proof {lemma_flush_feq(value,fadd(fflush(a),fflush(b)));}
 f_flush_subnormal(value)
}
pub fn f_ftz_mul(a:f32,b:f32)->(r:f32)
 ensures feq(r,fftz_mul(a,b)),
{
 let aa=f_flush_subnormal(a);let bb=f_flush_subnormal(b);
 proof {lemma_feq_congruence(aa,fflush(a),bb,fflush(b));}
 let value=f_mul(aa,bb);
 proof {lemma_flush_feq(value,fmul(fflush(a),fflush(b)));}
 f_flush_subnormal(value)
}
} // verus!
