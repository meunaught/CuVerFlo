//! The pinned transcendental library (docs/03-semantics.md §3.4). TRUSTED: each function is bound to an
//! uninterpreted spec function in `float.rs`, and the only trusted facts are that host and device compute the
//! same bits (GPU self-tests `tests/gpu/test_exp.py` and `tests/gpu/test_pinned.py`, exhaustive over all 2^32
//! inputs with `KBV_EXHAUSTIVE=1`) and that a NaN input gives a NaN.
//!
//! Every function uses only IEEE round-to-nearest `+`, `-`, `*`, `/` (emitted as `.rn`, never contracted to FMA:
//! Rust does not contract), comparisons, conversions of integral values, and bit operations, so the host (SSE)
//! and the device (PTX) evaluate the same expression tree. NaN results are never produced by arithmetic (whose
//! NaN payload differs between the targets): a NaN input is returned unchanged, and a NaN produced from a
//! non-NaN input is the constant `QNAN`.
//!
//! `logf_pinned`, `log1pf_pinned`, `expm1f_pinned`, `tanhf_pinned` and `erff_pinned` are ports of FreeBSD msun's
//! `e_logf.c`, `s_log1pf.c`, `s_expm1f.c`, `s_tanhf.c` and `s_erff.c` (Sun Microsystems fdlibm, see
//! THIRD_PARTY_NOTICES.md), with the NaN rules above and `erff`'s exponentials evaluated by `expf_pinned`.
//! Their measured accuracy is recorded by the self-tests; it is tested, not proved.

/// The canonical quiet NaN returned where a function produces a NaN from a non-NaN input.
pub const QNAN_BITS: u32 = 0x7fc0_0000;

#[inline(always)]
fn fb(u: u32) -> f32 {
    f32::from_bits(u)
}

#[inline(always)]
fn fabs(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

/// The pinned float32 exponential (bound to `fexp`). Cephes-style: `x = k ln2 + r` (Cody-Waite), a degree-5
/// polynomial for `e^r` on `|r| <= ln2/2`, then `2^k` applied in two exact steps. NaN returns its argument;
/// `exp(+-0) = 1`, `exp(-inf) = +0`, `exp(inf) = inf`.
#[inline(always)]
pub fn expf_pinned(x: f32) -> f32 {
    if x != x {
        return x;
    }
    if x > 88.72283935546875f32 {
        return f32::from_bits(0x7f80_0000);
    }
    if x < -103.972076416015625f32 {
        return 0.0f32;
    }
    // k = round(x / ln2) by the 1.5 * 2^23 shifter (exact for |x / ln2| < 2^22)
    let t = x * 1.44269502162933349609375f32 + 12582912.0f32;
    let kf = t - 12582912.0f32;
    let r = (x - kf * 0.693359375f32) + kf * 2.12194440e-4f32;
    let z = r * r;
    let p = ((((1.9875691500e-4f32 * r + 1.3981999507e-3f32) * r + 8.3334519073e-3f32) * r + 4.1665795894e-2f32) * r
        + 1.6666665459e-1f32) * r + 5.0000001201e-1f32;
    let y = p * z + r + 1.0f32;
    // y * 2^k with k in [-150, 128]: two factors 2^k1, 2^k2 with k1, k2 in [-75, 64] (normal, exact)
    let k = kf as i32;
    let k1 = k / 2;
    let k2 = k - k1;
    let s1 = f32::from_bits(((k1 + 127) as u32) << 23);
    let s2 = f32::from_bits(((k2 + 127) as u32) << 23);
    y * s1 * s2
}

const LN2_HI: u32 = 0x3f31_7180; // 6.9313812256e-01
const LN2_LO: u32 = 0x3717_f7d1; // 9.0580006145e-06
const TWO25: u32 = 0x4c00_0000; // 3.355443200e+07

/// The pinned float32 natural logarithm (bound to `flog`; port of msun `e_logf.c`). `log(+-0) = -inf`,
/// `log(x < 0) = QNAN`, `log(inf) = inf`, NaN returns its argument.
#[inline(always)]
pub fn logf_pinned(x0: f32) -> f32 {
    let mut x = x0;
    let mut ix = x.to_bits() as i32;
    let mut k: i32 = 0;
    if x != x {
        return x;
    }
    if ix < 0x0080_0000 {
        // x < 2^-126 (including negatives and zeros)
        if (ix & 0x7fff_ffff) == 0 {
            return fb(0xff80_0000); // log(+-0) = -inf
        }
        if ix < 0 {
            return fb(QNAN_BITS); // log(negative) = NaN
        }
        k -= 25;
        x = x * fb(TWO25); // subnormal: scale up x
        ix = x.to_bits() as i32;
    }
    if ix >= 0x7f80_0000 {
        return x; // +inf
    }
    k += (ix >> 23) - 127;
    ix &= 0x007f_ffff;
    let i = (ix + (0x95f64 << 3)) & 0x0080_0000;
    x = fb((ix | (i ^ 0x3f80_0000)) as u32); // normalise x or x/2
    k += i >> 23;
    let f = x - 1.0f32;
    if (0x007f_ffff & (0x8000 + ix)) < 0xc000 {
        // -2^-9 <= f < 2^-9
        if f == 0.0f32 {
            if k == 0 {
                return 0.0f32;
            }
            let dk = k as f32;
            return dk * fb(LN2_HI) + dk * fb(LN2_LO);
        }
        let r = f * f * (0.5f32 - fb(0x3eaa_aaab) * f);
        if k == 0 {
            return f - r;
        }
        let dk = k as f32;
        return dk * fb(LN2_HI) - ((r - dk * fb(LN2_LO)) - f);
    }
    let s = f / (2.0f32 + f);
    let dk = k as f32;
    let z = s * s;
    let mut i2 = ix - (0x6147a << 3);
    let w = z * z;
    let j = (0x6b851 << 3) - ix;
    let t1 = w * (fb(0x3ecc_ce13) + w * fb(0x3e78_9e26));
    let t2 = z * (fb(0x3f2a_aaaa) + w * fb(0x3e91_e9ee));
    i2 |= j;
    let r = t2 + t1;
    if i2 > 0 {
        let hfsq = 0.5f32 * f * f;
        if k == 0 {
            f - (hfsq - s * (hfsq + r))
        } else {
            dk * fb(LN2_HI) - ((hfsq - (s * (hfsq + r) + dk * fb(LN2_LO))) - f)
        }
    } else if k == 0 {
        f - s * (f - r)
    } else {
        dk * fb(LN2_HI) - ((s * (f - r) - dk * fb(LN2_LO)) - f)
    }
}

/// The pinned float32 `log(1 + x)` (bound to `flog1p`; port of msun `s_log1pf.c`). `log1p(-1) = -inf`,
/// `log1p(x < -1) = QNAN`, `log1p(inf) = inf`, NaN returns its argument.
#[inline(always)]
pub fn log1pf_pinned(x: f32) -> f32 {
    if x != x {
        return x;
    }
    let hx = x.to_bits() as i32;
    let ax = hx & 0x7fff_ffff;
    let mut k: i32 = 1;
    let mut f: f32 = 0.0f32;
    let mut hu: i32 = 0;
    let mut c: f32 = 0.0f32;
    if hx < 0x3ed4_13d0 {
        // 1 + x < sqrt(2)+
        if ax >= 0x3f80_0000 {
            // x <= -1.0
            if x == -1.0f32 {
                return fb(0xff80_0000); // log1p(-1) = -inf
            }
            return fb(QNAN_BITS); // log1p(x < -1) = NaN
        }
        if ax < 0x3800_0000 {
            // |x| < 2^-15
            if ax < 0x3380_0000 {
                return x; // |x| < 2^-24
            }
            return x - x * x * 0.5f32;
        }
        if hx > 0 || hx <= 0xbe95_f619u32 as i32 {
            // sqrt(2)/2- <= 1 + x < sqrt(2)+
            k = 0;
            f = x;
            hu = 1;
        }
    }
    if hx >= 0x7f80_0000 {
        return x; // +inf
    }
    if k != 0 {
        let mut u: f32;
        if hx < 0x5a00_0000 {
            u = 1.0f32 + x;
            hu = u.to_bits() as i32;
            k = (hu >> 23) - 127;
            // correction term
            c = if k > 0 { 1.0f32 - (u - x) } else { x - (u - 1.0f32) };
            c = c / u;
        } else {
            u = x;
            hu = u.to_bits() as i32;
            k = (hu >> 23) - 127;
            c = 0.0f32;
        }
        hu &= 0x007f_ffff;
        if hu < 0x3504f4 {
            u = fb((hu | 0x3f80_0000) as u32); // normalise u
        } else {
            k += 1;
            u = fb((hu | 0x3f00_0000) as u32); // normalise u/2
            hu = (0x0080_0000 - hu) >> 2;
        }
        f = u - 1.0f32;
    }
    let hfsq = 0.5f32 * f * f;
    let kf = k as f32;
    if hu == 0 {
        // |f| < 2^-20
        if f == 0.0f32 {
            if k == 0 {
                return 0.0f32;
            }
            c = c + kf * fb(LN2_LO);
            return kf * fb(LN2_HI) + c;
        }
        let r = hfsq * (1.0f32 - fb(0x3f2a_aaab) * f);
        if k == 0 {
            return f - r;
        }
        return kf * fb(LN2_HI) - ((r - (kf * fb(LN2_LO) + c)) - f);
    }
    let s = f / (2.0f32 + f);
    let z = s * s;
    let r = z * (fb(0x3f2a_aaab) + z * (fb(0x3ecc_cccd) + z * (fb(0x3e92_4925) + z * (fb(0x3e63_8e29)
        + z * (fb(0x3e3a_3325) + z * (fb(0x3e1c_d04f) + z * fb(0x3e17_8897)))))));
    if k == 0 {
        f - (hfsq - s * (hfsq + r))
    } else {
        kf * fb(LN2_HI) - ((hfsq - (s * (hfsq + r) + (kf * fb(LN2_LO) + c))) - f)
    }
}

/// The pinned float32 `exp(x) - 1` (bound to `fexpm1`; port of msun `s_expm1f.c`). `expm1(inf) = inf`,
/// `expm1(-inf) = -1`, NaN returns its argument.
#[inline(always)]
pub fn expm1f_pinned(x0: f32) -> f32 {
    let mut x = x0;
    if x != x {
        return x;
    }
    let hx0 = x.to_bits();
    let xsb = hx0 & 0x8000_0000; // sign bit of x
    let hx = hx0 & 0x7fff_ffff; // |x|
    // filter out huge and non-finite arguments
    if hx >= 0x4195_b844 {
        // |x| >= 27 ln2
        if hx >= 0x42b1_7218 {
            // |x| >= 88.721...
            if hx == 0x7f80_0000 {
                return if xsb == 0 { x } else { -1.0f32 }; // expm1(+-inf) = {inf, -1}
            }
            if x > fb(0x42b1_7180) {
                return fb(0x7f80_0000); // overflow
            }
        }
        if xsb != 0 {
            return -1.0f32; // x < -27 ln2
        }
    }
    let k: i32;
    let mut c: f32 = 0.0f32;
    // argument reduction
    if hx > 0x3eb1_7218 {
        // |x| > 0.5 ln2
        let hi: f32;
        let lo: f32;
        if hx < 0x3f85_1592 {
            // and |x| < 1.5 ln2
            if xsb == 0 {
                hi = x - fb(LN2_HI);
                lo = fb(LN2_LO);
                k = 1;
            } else {
                hi = x + fb(LN2_HI);
                lo = -fb(LN2_LO);
                k = -1;
            }
        } else {
            k = (fb(0x3fb8_aa3b) * x + if xsb == 0 { 0.5f32 } else { -0.5f32 }) as i32;
            let t = k as f32;
            hi = x - t * fb(LN2_HI); // t * ln2_hi is exact here
            lo = t * fb(LN2_LO);
        }
        x = hi - lo;
        c = (hi - x) - lo;
    } else if hx < 0x3300_0000 {
        // |x| < 2^-25: expm1(x) = x
        return x;
    } else {
        k = 0;
    }
    // x is now in the primary range
    let hfx = 0.5f32 * x;
    let hxs = x * hfx;
    let r1 = 1.0f32 + hxs * (fb(0xbd08_8868) + hxs * fb(0x3acf_3010));
    let t = 3.0f32 - r1 * hfx;
    let mut e = hxs * ((r1 - t) / (6.0f32 - x * t));
    if k == 0 {
        return x - (x * e - hxs); // c is 0
    }
    let twopk = fb(((0x7f + k) as u32) << 23); // 2^k
    e = x * (e - c) - c;
    e = e - hxs;
    if k == -1 {
        return 0.5f32 * (x - e) - 0.5f32;
    }
    if k == 1 {
        if x < -0.25f32 {
            return -2.0f32 * (e - (x + 0.5f32));
        }
        return 1.0f32 + 2.0f32 * (x - e);
    }
    if k <= -2 || k > 56 {
        // suffices to return exp(x) - 1
        let mut y = 1.0f32 - (e - x);
        if k == 128 {
            y = y * 2.0f32 * fb(0x7f00_0000); // 2^127
        } else {
            y = y * twopk;
        }
        return y - 1.0f32;
    }
    if k < 23 {
        let t = fb(0x3f80_0000 - (0x0100_0000u32 >> k)); // 1 - 2^-k
        let y = t - (e - x);
        y * twopk
    } else {
        let t = fb(((0x7f - k) as u32) << 23); // 2^-k
        let mut y = x - (e + t);
        y = y + 1.0f32;
        y * twopk
    }
}

/// The pinned float32 hyperbolic tangent (bound to `ftanh`; port of msun `s_tanhf.c`, using `expm1f_pinned`).
/// `tanh(+-inf) = +-1`, NaN returns its argument.
#[inline(always)]
pub fn tanhf_pinned(x: f32) -> f32 {
    if x != x {
        return x;
    }
    let jx = x.to_bits() as i32;
    let ix = jx & 0x7fff_ffff;
    let z: f32;
    if ix >= 0x7f80_0000 {
        return if jx >= 0 { 1.0f32 } else { -1.0f32 }; // tanh(+-inf) = +-1
    }
    if ix < 0x4110_0000 {
        // |x| < 9
        if ix < 0x3980_0000 {
            return x; // |x| < 2^-12: tanh(x) = x
        }
        if ix >= 0x3f80_0000 {
            // |x| >= 1
            let t = expm1f_pinned(2.0f32 * fabs(x));
            z = 1.0f32 - 2.0f32 / (t + 2.0f32);
        } else {
            let t = expm1f_pinned(-2.0f32 * fabs(x));
            z = -t / (t + 2.0f32);
        }
    } else {
        z = 1.0f32; // |x| >= 9: +-1
    }
    if jx >= 0 { z } else { -z }
}

/// The pinned float32 error function (bound to `ferf`; port of msun `s_erff.c`, using `expf_pinned`).
/// `erf(+-inf) = +-1`, NaN returns its argument.
#[inline(always)]
pub fn erff_pinned(x0: f32) -> f32 {
    let mut x = x0;
    if x != x {
        return x;
    }
    let hx = x.to_bits() as i32;
    let ix = hx & 0x7fff_ffff;
    if ix >= 0x7f80_0000 {
        return if hx >= 0 { 1.0f32 } else { -1.0f32 }; // erf(+-inf) = +-1
    }
    if ix < 0x3f58_0000 {
        // |x| < 0.84375
        if ix < 0x3180_0000 {
            // |x| < 2^-28
            if ix < 0x0400_0000 {
                return 0.125f32 * (8.0f32 * x + fb(0x3f83_75d4) * x); // avoid underflow
            }
            return x + fb(0x3e03_75d4) * x;
        }
        let z = x * x;
        let r = fb(0x3e03_75d4) + z * (fb(0xbea6_6beb) + z * (fb(0xbce9_528f) + z * (fb(0xbbbd_1489)
            + z * fb(0xb7c7_56b1))));
        let s = 1.0f32 + z * (fb(0x3ecb_bbce) + z * (fb(0x3d85_2a63) + z * (fb(0x3ba6_8116)
            + z * (fb(0x390a_ee49) + z * fb(0xb684_e21a)))));
        let y = r / s;
        return x + x * y;
    }
    if ix < 0x3fa0_0000 {
        // 0.84375 <= |x| < 1.25
        let s = fabs(x) - 1.0f32;
        let p = fb(0xbb1a_cdc6) + s * (fb(0x3ed4_6805) + s * (fb(0xbebe_9208) + s * (fb(0x3ea2_fe54)
            + s * (fb(0xbde3_1cc2) + s * (fb(0x3d11_51b3) + s * fb(0xbb0d_f9c0))))));
        let q = 1.0f32 + s * (fb(0x3dd9_f331) + s * (fb(0x3f0a_5785) + s * (fb(0x3d93_1ae7)
            + s * (fb(0x3e01_3307) + s * (fb(0x3c5f_6e13) + s * fb(0x3c44_5aa3))))));
        return if hx >= 0 { fb(0x3f58_560b) + p / q } else { -fb(0x3f58_560b) - p / q };
    }
    if ix >= 0x40c0_0000 {
        // inf > |x| >= 6
        return if hx >= 0 { 1.0f32 } else { -1.0f32 };
    }
    x = fabs(x);
    let s = 1.0f32 / (x * x);
    let r: f32;
    let ss: f32;
    if ix < 0x4036_db6e {
        // |x| < 1/0.35
        r = fb(0xbc21_a093) + s * (fb(0xbf31_a0b7) + s * (fb(0xc128_f022) + s * (fb(0xc279_8057)
            + s * (fb(0xc322_658c) + s * (fb(0xc338_9ae7) + s * (fb(0xc2a2_932b) + s * fb(0xc11d_077e)))))));
        ss = 1.0f32 + s * (fb(0x419d_35ce) + s * (fb(0x4309_a863) + s * (fb(0x43d9_486f) + s * (fb(0x4421_58c9)
            + s * (fb(0x43d6_810b) + s * (fb(0x42d9_451f) + s * (fb(0x40d2_3f7c) + s * fb(0xbd77_7f97))))))));
    } else {
        // |x| >= 1/0.35
        r = fb(0xbc21_a092) + s * (fb(0xbf4c_9dd4) + s * (fb(0xc18e_104b) + s * (fb(0xc320_a2ea)
            + s * (fb(0xc41f_6441) + s * (fb(0xc480_230b) + s * fb(0xc3f1_c275))))));
        ss = 1.0f32 + s * (fb(0x41f2_b459) + s * (fb(0x43a2_e571) + s * (fb(0x44c0_1759) + s * (fb(0x4547_fdbb)
            + s * (fb(0x451f_90ce) + s * (fb(0x43ed_43a7) + s * fb(0xc1b3_8712)))))));
    }
    let z = fb(x.to_bits() & 0xffff_f000);
    let rr = expf_pinned(-z * z - 0.5625f32) * expf_pinned((z - x) * (z + x) + r / ss);
    if hx >= 0 { 1.0f32 - rr / x } else { rr / x - 1.0f32 }
}


/// FP32 container rounded to ten fraction bits, nearest with ties away.
/// This fixed conversion is used only by an explicitly selected TF32 graph.
#[inline(always)]
pub fn tf32_rna_pinned(x:f32)->f32 {
 let u=x.to_bits();let magnitude=u&0x7fff_ffff;
 if magnitude>=0x7f80_0000 {x} else {
  f32::from_bits((u&0x8000_0000)|((magnitude+0x1000)&0x7fff_e000))
 }
}
