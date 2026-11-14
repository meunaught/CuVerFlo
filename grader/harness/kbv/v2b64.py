"""V2b in float64 (docs/07 §2): the verified executable reference instantiated at f64, compared with PyTorch f64.

The reference is verified at its declared precision. Its f64 twin uses the same executable program with the scalar type substituted:
every `f32` becomes `f64` in `spec/ref_exec.rs`, the entry's spec crate and the verified libraries it uses, and the
float bindings of `gpu_model` are replaced by the float64 shim `SHIM` below (the same names; `+ - * /` and `sqrt`
at f64; `f_exp`, `f_log`, `f_log1p`, `f_expm1`, `f_tanh` and `f_erf` are ports of fdlibm's double-precision
`e_exp.c`, `e_log.c`, `s_log1p.c`, `s_expm1.c`, `s_tanh.c` and `s_erf.c`). Ghost code is erased by the `verus!`
macro on a plain rustc build. The twin is a diagnostic: nothing is proved about it,
and a V2b-f64 failure means the spec's formula or structure disagrees with PyTorch's beyond rounding at f32.

An adapter opts in with `V2B64_TOL = (rtol, atol)`, a per-task tolerance justified in semantics.md; its `run_ref`
allocates outputs in the dtype of the case's inputs, which the harness converts to float64. `V2B64_NA = "reason"`
records why the check does not apply (G2E comparison tasks, whose every V2 probe is already exact at f32).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .config import Config, ConfigError

SHIM = r'''//! float64 twin of gpu_model's executable float bindings, for the V2b-f64 diagnostic only (docs/07 §2): the
//! same names, so the f64-substituted reference compiles unchanged. Not verified; not trusted for any claim.
#![allow(unused)]

#[inline(always)] pub fn f_add(a: f64, b: f64) -> f64 { a + b }
#[inline(always)] pub fn f_sub(a: f64, b: f64) -> f64 { a - b }
#[inline(always)] pub fn f_mul(a: f64, b: f64) -> f64 { a * b }
#[inline(always)] pub fn f_fma(a: f64, b: f64, c: f64) -> f64 { a.mul_add(b,c) }
#[inline(always)] pub fn f_div(a: f64, b: f64) -> f64 { a / b }
#[inline(always)] pub fn f_from_u64(n: u64) -> f64 { n as f64 }
#[inline(always)] pub fn f_attention_scale(n: u64) -> f64 { 1.0/(n as f64).sqrt() }
#[inline(always)] pub fn f_neg(a: f64) -> f64 { -a }
#[inline(always)] pub fn f_lt(a: f64, b: f64) -> bool { a < b }
#[inline(always)] pub fn f_le(a: f64, b: f64) -> bool { a <= b }
#[inline(always)] pub fn f_is_nan(a: f64) -> bool { a != a }
#[inline(always)] pub fn f_feq(a: f64, b: f64) -> bool { a.to_bits() == b.to_bits() || (a != a && b != b) }
#[inline(always)] pub fn f_pos_zero() -> f64 { 0.0f64 }
// Arithmetic-format promotion: subnormal is relative to the promoted type.
pub fn f_flush_subnormal(a:f64)->f64 {
 let u=a.to_bits();
 if u&0x7ff0_0000_0000_0000==0 {f64::from_bits(u&0x8000_0000_0000_0000)} else {a}
}
pub fn f_ftz_add(a:f64,b:f64)->f64 {f_flush_subnormal(f_flush_subnormal(a)+f_flush_subnormal(b))}
pub fn f_ftz_mul(a:f64,b:f64)->f64 {f_flush_subnormal(f_flush_subnormal(a)*f_flush_subnormal(b))}

pub fn f_round_tf32(a:f64)->f64 {
 let u=a.to_bits();let magnitude=u&0x7fff_ffff_ffff_ffff;
 if magnitude>=0x7ff0_0000_0000_0000 {return a;}
 if a.abs()<f64::from_bits(897u64<<52) {
  let scaled=a.abs()*f64::from_bits(1159u64<<52);
  let whole=scaled.floor();let rounded=if scaled-whole>=0.5 {whole+1.0} else {whole};
  return (rounded*f64::from_bits(887u64<<52)).copysign(a);
 }
 let rounded=(magnitude+(1u64<<41)) & !((1u64<<42)-1);
 if rounded >= (1151u64<<52) {f64::INFINITY.copysign(a)}
 else {f64::from_bits((u&0x8000_0000_0000_0000)|rounded)}
}

#[inline(always)] pub fn f_sqrt(a: f64) -> f64 { a.sqrt() }
#[inline(always)] pub fn f_exp(a: f64) -> f64 { exp_f64_pinned(a) }
#[inline(always)] pub fn f_log(a: f64) -> f64 { log_f64_pinned(a) }
#[inline(always)] pub fn f_log1p(a: f64) -> f64 { log1p_f64_pinned(a) }
#[inline(always)] pub fn f_expm1(a: f64) -> f64 { expm1_f64_pinned(a) }
#[inline(always)] pub fn f_tanh(a: f64) -> f64 { tanh_f64_pinned(a) }
#[inline(always)] pub fn f_erf(a: f64) -> f64 { erf_f64_pinned(a) }

/// The pinned float64 exponential: a port of fdlibm `e_exp.c` (see THIRD_PARTY_NOTICES.md). NaN returns its
/// argument; exp(inf) = inf, exp(-inf) = +0.
pub fn exp_f64_pinned(x0: f64) -> f64 {
    let fb = f64::from_bits;
    let mut x = x0;
    if x != x {
        return x;
    }
    let ln2_hi = [fb(0x3fe6_2e42_fee0_0000), fb(0xbfe6_2e42_fee0_0000)];
    let ln2_lo = [fb(0x3dea_39ef_3579_3c76), fb(0xbdea_39ef_3579_3c76)];
    let half = [0.5f64, -0.5f64];
    let hx0 = (x.to_bits() >> 32) as u32;
    let xsb = (hx0 >> 31) as usize;
    let hx = hx0 & 0x7fff_ffff;
    if hx >= 0x4086_2e42 {
        if hx >= 0x7ff0_0000 {
            return if xsb == 0 { x } else { 0.0f64 }; // exp(+-inf) = {inf, 0}
        }
        if x > fb(0x4086_2e42_fefa_39ef) {
            return f64::INFINITY; // overflow
        }
        if x < fb(0xc087_4910_d52d_3051) {
            return 0.0f64; // underflow
        }
    }
    let (mut hi, mut lo, mut k) = (0.0f64, 0.0f64, 0i32);
    if hx > 0x3fd6_2e42 {
        // |x| > 0.5 ln2
        if hx < 0x3ff0_a2b2 {
            // and |x| < 1.5 ln2
            hi = x - ln2_hi[xsb];
            lo = ln2_lo[xsb];
            k = 1 - 2 * xsb as i32;
        } else {
            k = (fb(0x3ff7_1547_652b_82fe) * x + half[xsb]) as i32;
            let t = k as f64;
            hi = x - t * ln2_hi[0];
            lo = t * ln2_lo[0];
        }
        x = hi - lo;
    } else if hx < 0x3e30_0000 {
        return 1.0f64 + x; // |x| < 2^-28
    }
    let t = x * x;
    let twopk = if k >= -1021 {
        fb(((0x3ff + k as i64) as u64) << 52)
    } else {
        fb(((0x3ff + k as i64 + 1000) as u64) << 52)
    };
    let c = x - t * (fb(0x3fc5_5555_5555_553e) + t * (fb(0xbf66_c16c_16be_bd93) + t * (fb(0x3f11_566a_af25_de2c)
        + t * (fb(0xbebb_bd41_c5d2_6bf1) + t * fb(0x3e66_3769_72be_a4d0)))));
    if k == 0 {
        return 1.0f64 - ((x * c) / (c - 2.0f64) - x);
    }
    let y = 1.0f64 - ((lo - (x * c) / (2.0f64 - c)) - hi);
    if k >= -1021 {
        if k == 1024 {
            return y * 2.0f64 * fb(0x7fe0_0000_0000_0000);
        }
        y * twopk
    } else {
        y * twopk * fb(0x0170_0000_0000_0000)
    }
}

// ---- word access, as fdlibm's __HI / __LO ----
#[inline(always)] fn hi_word(x: f64) -> u32 { (x.to_bits() >> 32) as u32 }
#[inline(always)] fn lo_word(x: f64) -> u32 { x.to_bits() as u32 }
#[inline(always)] fn with_hi(x: f64, h: u32) -> f64 { f64::from_bits(((h as u64) << 32) | (x.to_bits() & 0xffff_ffff)) }
#[inline(always)] fn with_lo(x: f64, l: u32) -> f64 { f64::from_bits((x.to_bits() & 0xffff_ffff_0000_0000) | l as u64) }

const LN2_HI: f64 = 6.93147180369123816490e-01;
const LN2_LO: f64 = 1.90821492927058770002e-10;
const TWO54: f64 = 1.80143985094819840000e+16;
const LG1: f64 = 6.666666666666735130e-01;
const LG2: f64 = 3.999999999940941908e-01;
const LG3: f64 = 2.857142874366239149e-01;
const LG4: f64 = 2.222219843214978396e-01;
const LG5: f64 = 1.818357216161805012e-01;
const LG6: f64 = 1.531383769920937332e-01;
const LG7: f64 = 1.479819860511658591e-01;

/// The pinned float64 natural logarithm: a port of fdlibm `e_log.c`.
pub fn log_f64_pinned(x0: f64) -> f64 {
    let mut x = x0;
    let mut hx = hi_word(x) as i32;
    let lx = lo_word(x);
    let mut k: i32 = 0;
    if hx < 0x0010_0000 {
        if ((hx & 0x7fff_ffff) as u32 | lx) == 0 {
            return f64::NEG_INFINITY; // log(+-0) = -inf
        }
        if hx < 0 {
            return f64::NAN; // log(-#) = NaN
        }
        k -= 54;
        x *= TWO54; // subnormal: scale up
        hx = hi_word(x) as i32;
    }
    if hx >= 0x7ff0_0000 {
        return x + x;
    }
    k += (hx >> 20) - 1023;
    hx &= 0x000f_ffff;
    let i = (hx + 0x95f64) & 0x10_0000;
    x = with_hi(x, (hx | (i ^ 0x3ff0_0000)) as u32); // normalize x or x/2
    k += i >> 20;
    let f = x - 1.0;
    if (0x000f_ffff & (2 + hx)) < 3 {
        // |f| < 2^-20
        if f == 0.0 {
            if k == 0 {
                return 0.0;
            }
            let dk = k as f64;
            return dk * LN2_HI + dk * LN2_LO;
        }
        let r = f * f * (0.5 - 0.33333333333333333 * f);
        if k == 0 {
            return f - r;
        }
        let dk = k as f64;
        return dk * LN2_HI - ((r - dk * LN2_LO) - f);
    }
    let s = f / (2.0 + f);
    let dk = k as f64;
    let z = s * s;
    let mut i = hx - 0x6147a;
    let w = z * z;
    let j = 0x6b851 - hx;
    let t1 = w * (LG2 + w * (LG4 + w * LG6));
    let t2 = z * (LG1 + w * (LG3 + w * (LG5 + w * LG7)));
    i |= j;
    let r = t2 + t1;
    if i > 0 {
        let hfsq = 0.5 * f * f;
        if k == 0 {
            f - (hfsq - s * (hfsq + r))
        } else {
            dk * LN2_HI - ((hfsq - (s * (hfsq + r) + dk * LN2_LO)) - f)
        }
    } else if k == 0 {
        f - s * (f - r)
    } else {
        dk * LN2_HI - ((s * (f - r) - dk * LN2_LO) - f)
    }
}

/// The pinned float64 log(1 + x): a port of fdlibm `s_log1p.c`.
pub fn log1p_f64_pinned(x: f64) -> f64 {
    let hx = hi_word(x) as i32;
    let ax = hx & 0x7fff_ffff;
    let mut k: i32 = 1;
    let (mut f, mut c, mut hu) = (0.0f64, 0.0f64, 0i32);
    if hx < 0x3FDA_827A {
        // x < 0.41422
        if ax >= 0x3ff0_0000 {
            // x <= -1.0
            return if x == -1.0 { f64::NEG_INFINITY } else { f64::NAN };
        }
        if ax < 0x3e20_0000 {
            // |x| < 2^-29
            return if ax < 0x3c90_0000 { x } else { x - x * x * 0.5 };
        }
        if hx > 0 || hx <= 0xbfd2_bec3u32 as i32 {
            // -0.2929 < x < 0.41422
            k = 0;
            f = x;
            hu = 1;
        }
    }
    if hx >= 0x7ff0_0000 {
        return x + x;
    }
    if k != 0 {
        let mut u;
        if hx < 0x4340_0000 {
            u = 1.0 + x;
            hu = hi_word(u) as i32;
            k = (hu >> 20) - 1023;
            c = if k > 0 { 1.0 - (u - x) } else { x - (u - 1.0) }; // correction term
            c /= u;
        } else {
            u = x;
            hu = hi_word(u) as i32;
            k = (hu >> 20) - 1023;
            c = 0.0;
        }
        hu &= 0x000f_ffff;
        if hu < 0x6a09e {
            u = with_hi(u, (hu | 0x3ff0_0000) as u32); // normalize u
        } else {
            k += 1;
            u = with_hi(u, (hu | 0x3fe0_0000) as u32); // normalize u/2
            hu = (0x0010_0000 - hu) >> 2;
        }
        f = u - 1.0;
    }
    let hfsq = 0.5 * f * f;
    let dk = k as f64;
    if hu == 0 {
        // |f| < 2^-20
        if f == 0.0 {
            if k == 0 {
                return 0.0;
            }
            c += dk * LN2_LO;
            return dk * LN2_HI + c;
        }
        let r = hfsq * (1.0 - 0.66666666666666666 * f);
        if k == 0 {
            return f - r;
        }
        return dk * LN2_HI - ((r - (dk * LN2_LO + c)) - f);
    }
    let s = f / (2.0 + f);
    let z = s * s;
    let r = z * (LG1 + z * (LG2 + z * (LG3 + z * (LG4 + z * (LG5 + z * (LG6 + z * LG7))))));
    if k == 0 {
        f - (hfsq - s * (hfsq + r))
    } else {
        dk * LN2_HI - ((hfsq - (s * (hfsq + r) + (dk * LN2_LO + c))) - f)
    }
}

/// The pinned float64 exp(x) - 1: a port of fdlibm `s_expm1.c`.
pub fn expm1_f64_pinned(x0: f64) -> f64 {
    const O_THRESHOLD: f64 = 7.09782712893383973096e+02;
    const INVLN2: f64 = 1.44269504088896338700e+00;
    const Q1: f64 = -3.33333333333331316428e-02;
    const Q2: f64 = 1.58730158725481460165e-03;
    const Q3: f64 = -7.93650757867487942473e-05;
    const Q4: f64 = 4.00821782732936239552e-06;
    const Q5: f64 = -2.01099218183624371326e-07;
    let mut x = x0;
    let mut hx = hi_word(x);
    let xsb = hx & 0x8000_0000;
    hx &= 0x7fff_ffff;
    // huge and non-finite arguments
    if hx >= 0x4043_687A {
        // |x| >= 56 ln2
        if hx >= 0x4086_2E42 {
            if hx >= 0x7ff0_0000 {
                if ((hx & 0xfffff) | lo_word(x)) != 0 {
                    return x + x; // NaN
                }
                return if xsb == 0 { x } else { -1.0 }; // expm1(+-inf) = {inf, -1}
            }
            if x > O_THRESHOLD {
                return f64::INFINITY; // overflow
            }
        }
        if xsb != 0 {
            return -1.0; // x < -56 ln2
        }
    }
    let (k, c);
    if hx > 0x3fd6_2e42 {
        // |x| > 0.5 ln2
        let (hi, lo);
        if hx < 0x3FF0_A2B2 {
            // and |x| < 1.5 ln2
            if xsb == 0 {
                hi = x - LN2_HI;
                lo = LN2_LO;
                k = 1;
            } else {
                hi = x + LN2_HI;
                lo = -LN2_LO;
                k = -1;
            }
        } else {
            k = (INVLN2 * x + if xsb == 0 { 0.5 } else { -0.5 }) as i32;
            let t = k as f64;
            hi = x - t * LN2_HI; // exact
            lo = t * LN2_LO;
        }
        x = hi - lo;
        c = (hi - x) - lo;
    } else if hx < 0x3c90_0000 {
        return x; // |x| < 2^-54
    } else {
        k = 0;
        c = 0.0;
    }
    // x is now in the primary range
    let hfx = 0.5 * x;
    let hxs = x * hfx;
    let r1 = 1.0 + hxs * (Q1 + hxs * (Q2 + hxs * (Q3 + hxs * (Q4 + hxs * Q5))));
    let t = 3.0 - r1 * hfx;
    let mut e = hxs * ((r1 - t) / (6.0 - x * t));
    if k == 0 {
        return x - (x * e - hxs);
    }
    e = x * (e - c) - c;
    e -= hxs;
    if k == -1 {
        return 0.5 * (x - e) - 0.5;
    }
    if k == 1 {
        return if x < -0.25 { -2.0 * (e - (x + 0.5)) } else { 1.0 + 2.0 * (x - e) };
    }
    let add_exp = |y: f64| with_hi(y, hi_word(y).wrapping_add((k << 20) as u32)); // add k to y's exponent
    if k <= -2 || k > 56 {
        let y = 1.0 - (e - x);
        return add_exp(y) - 1.0;
    }
    if k < 20 {
        let t = with_hi(1.0, 0x3ff0_0000 - (0x20_0000u32 >> k)); // 1 - 2^-k
        let y = t - (e - x);
        add_exp(y)
    } else {
        let t = with_hi(1.0, ((0x3ff - k) << 20) as u32); // 2^-k
        let mut y = x - (e + t);
        y += 1.0;
        add_exp(y)
    }
}

/// The pinned float64 hyperbolic tangent: a port of fdlibm `s_tanh.c`.
pub fn tanh_f64_pinned(x: f64) -> f64 {
    let jx = hi_word(x) as i32;
    let ix = jx & 0x7fff_ffff;
    if ix >= 0x7ff0_0000 {
        // inf or NaN
        return if jx >= 0 { 1.0 / x + 1.0 } else { 1.0 / x - 1.0 };
    }
    let z;
    if ix < 0x4036_0000 {
        // |x| < 22
        if ix < 0x3c80_0000 {
            return x * (1.0 + x); // |x| < 2^-55
        }
        if ix >= 0x3ff0_0000 {
            // |x| >= 1
            let t = expm1_f64_pinned(2.0 * x.abs());
            z = 1.0 - 2.0 / (t + 2.0);
        } else {
            let t = expm1_f64_pinned(-2.0 * x.abs());
            z = -t / (t + 2.0);
        }
    } else {
        z = 1.0; // |x| >= 22: fdlibm's `one - tiny`, which rounds to 1
    }
    if jx >= 0 { z } else { -z }
}

/// The pinned float64 error function: a port of fdlibm `s_erf.c` (erf only).
pub fn erf_f64_pinned(x0: f64) -> f64 {
    const ERX: f64 = 8.45062911510467529297e-01;
    const EFX: f64 = 1.28379167095512586316e-01;
    const EFX8: f64 = 1.02703333676410069053e+00;
    const PP: [f64; 5] = [1.28379167095512558561e-01, -3.25042107247001499370e-01, -2.84817495755985104766e-02,
                          -5.77027029648944159157e-03, -2.37630166566501626084e-05];
    const QQ: [f64; 5] = [3.97917223959155352819e-01, 6.50222499887672944485e-02, 5.08130628187576562776e-03,
                          1.32494738004321644526e-04, -3.96022827877536812320e-06];
    const PA: [f64; 7] = [-2.36211856075265944077e-03, 4.14856118683748331666e-01, -3.72207876035701323847e-01,
                          3.18346619901161753674e-01, -1.10894694282396677476e-01, 3.54783043256182359371e-02,
                          -2.16637559486879084300e-03];
    const QA: [f64; 6] = [1.06420880400844228286e-01, 5.40397917702171048937e-01, 7.18286544141962662868e-02,
                          1.26171219808761642112e-01, 1.36370839120290507362e-02, 1.19844998467991074170e-02];
    const RA: [f64; 8] = [-9.86494403484714822705e-03, -6.93858572707181764372e-01, -1.05586262253232909814e+01,
                          -6.23753324503260060396e+01, -1.62396669462573470355e+02, -1.84605092906711035994e+02,
                          -8.12874355063065934246e+01, -9.81432934416914548592e+00];
    const SA: [f64; 8] = [1.96512716674392571292e+01, 1.37657754143519042600e+02, 4.34565877475229228821e+02,
                          6.45387271733267880336e+02, 4.29008140027567833386e+02, 1.08635005541779435134e+02,
                          6.57024977031928170135e+00, -6.04244152148580987438e-02];
    const RB: [f64; 7] = [-9.86494292470009928597e-03, -7.99283237680523006574e-01, -1.77579549177547519889e+01,
                          -1.60636384855821916062e+02, -6.37566443368389627722e+02, -1.02509513161107724954e+03,
                          -4.83519191608651397019e+02];
    const SB: [f64; 7] = [3.03380607434824582924e+01, 3.25792512996573918826e+02, 1.53672958608443695994e+03,
                          3.19985821950859553908e+03, 2.55305040643316442583e+03, 4.74528541206955367215e+02,
                          -2.24409524465858183362e+01];
    let hx = hi_word(x0) as i32;
    let ix = hx & 0x7fff_ffff;
    if ix >= 0x7ff0_0000 {
        // erf(nan) = nan, erf(+-inf) = +-1
        let i = ((hx as u32) >> 31) << 1;
        return (1 - i as i32) as f64 + 1.0 / x0;
    }
    if ix < 0x3feb_0000 {
        // |x| < 0.84375
        if ix < 0x3e30_0000 {
            // |x| < 2^-28
            if ix < 0x0080_0000 {
                return 0.125 * (8.0 * x0 + EFX8 * x0); // avoid underflow
            }
            return x0 + EFX * x0;
        }
        let z = x0 * x0;
        let r = PP[0] + z * (PP[1] + z * (PP[2] + z * (PP[3] + z * PP[4])));
        let s = 1.0 + z * (QQ[0] + z * (QQ[1] + z * (QQ[2] + z * (QQ[3] + z * QQ[4]))));
        return x0 + x0 * (r / s);
    }
    if ix < 0x3ff4_0000 {
        // 0.84375 <= |x| < 1.25
        let s = x0.abs() - 1.0;
        let p = PA[0] + s * (PA[1] + s * (PA[2] + s * (PA[3] + s * (PA[4] + s * (PA[5] + s * PA[6])))));
        let q = 1.0 + s * (QA[0] + s * (QA[1] + s * (QA[2] + s * (QA[3] + s * (QA[4] + s * QA[5])))));
        return if hx >= 0 { ERX + p / q } else { -ERX - p / q };
    }
    if ix >= 0x4018_0000 {
        // inf > |x| >= 6: fdlibm's `one - tiny`, which rounds to 1
        return if hx >= 0 { 1.0 } else { -1.0 };
    }
    let x = x0.abs();
    let s = 1.0 / (x * x);
    let (r, ss);
    if ix < 0x4006_DB6E {
        // |x| < 1/0.35
        r = RA[0] + s * (RA[1] + s * (RA[2] + s * (RA[3] + s * (RA[4] + s * (RA[5] + s * (RA[6] + s * RA[7]))))));
        ss = 1.0 + s * (SA[0] + s * (SA[1] + s * (SA[2] + s * (SA[3] + s * (SA[4] + s * (SA[5] + s * (SA[6]
            + s * SA[7])))))));
    } else {
        r = RB[0] + s * (RB[1] + s * (RB[2] + s * (RB[3] + s * (RB[4] + s * (RB[5] + s * RB[6])))));
        ss = 1.0 + s * (SB[0] + s * (SB[1] + s * (SB[2] + s * (SB[3] + s * (SB[4] + s * (SB[5] + s * SB[6]))))));
    }
    let z = with_lo(x, 0);
    let rr = exp_f64_pinned(-z * z - 0.5625) * exp_f64_pinned((z - x) * (z + x) + r / ss);
    if hx >= 0 { 1.0 - rr / x } else { rr / x - 1.0 }
}
'''

EXP_NAME = "fdlibm float64 ports (e_exp, e_log, s_log1p, s_expm1, s_tanh, s_erf) in harness/kbv/v2b64.py"

_F32 = re.compile(r"(?<![A-Za-z_])f32\b")


def to_f64(src: str) -> str:
    """The float64 twin of a verified source: every `f32` token (types, literal suffixes) becomes `f64`."""
    if re.search(r"\bf_(bits|from_bits)\b|to_bits_spec", src):
        raise ConfigError("V2b-f64 substitution does not apply to code that manipulates f32 bit patterns")
    return _F32.sub("f64", src)


def _libs_used(cfg: Config, sources: list[str]) -> list[str]:
    order = cfg.data.get("libs", {}).get("order", [])
    used = set()
    todo = list(sources)
    while todo:
        s = todo.pop()
        for n in order:
            if n not in used and re.search(rf"\buse\s+{n}\b|\b{n}::", s):
                used.add(n)
                todo.append((cfg.root / "lib" / n / "src" / "lib.rs").read_text(encoding="utf-8"))
    return [n for n in order if n in used]


def build_host_ref64(cfg: Config, e) -> Path:
    """Build the f64 twin of the entry's reference as a host shared library (cached by source digest)."""
    from . import entrybuild as EB
    ref_src = e.ref.root.read_text(encoding="utf-8")
    spec_src = e.spec.root.read_text(encoding="utf-8")
    libs = _libs_used(cfg, [ref_src, spec_src])
    srcs = [("gpu_model", SHIM)] + [(n, to_f64((cfg.root / "lib" / n / "src" / "lib.rs").read_text(encoding="utf-8")))
                                    for n in libs] + [(e.spec.name, to_f64(spec_src))]
    ref64 = to_f64(ref_src)
    h = hashlib.sha256("".join(t for _, t in srcs).encode() + ref64.encode()).hexdigest()[:16]
    out = cfg.build / "host64" / h
    lib = out / f"{e.ref.name}64{EB._host_rustc(cfg)[1].dylib}"
    if lib.is_file():
        return lib
    src_dir = out / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    base, ht = EB._host_rustc(cfg)
    deps: list[tuple[str, Path]] = []
    for name, text in srcs:
        f = src_dir / f"{name}.rs"
        f.write_text(text, encoding="utf-8", newline="\n")
        rlib = out / f"lib{name}.rlib"
        ext = [a for n, p in deps for a in ("--extern", f"{n}={p}")]
        EB._run(base + ["--crate-type", "rlib", "--crate-name", name, "-A", "warnings", *ext, str(f), "-o", str(rlib)],
                ht.env, f"f64 host build of {name}")
        deps.append((name, rlib))
    f = src_dir / "ref_exec.rs"
    f.write_text(ref64, encoding="utf-8", newline="\n")
    ext = [a for n, p in deps for a in ("--extern", f"{n}={p}")]
    EB._run(base + ht.link_args + ["--crate-type", "cdylib", "--crate-name", f"{e.ref.name}64", "-A", "warnings", *ext,
                                   str(f), "-o", str(lib)], ht.env, "f64 host build of the reference")
    return lib
