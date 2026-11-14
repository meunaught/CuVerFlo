//! L1-079 ConvTranspose1d — verified executable reference (crate `ref_l1_079`), built as a host library.
//! `convt_ref` is proved to satisfy `spec_l1_079::post` in the `Linear` order and `post_check` is proved equal to
//! `post`. V2 compares `convt_ref` with PyTorch and the GPU tests compare the kernel with it.
use gpu_model::*;
use kbv_conv::*;
use kbv_idx::*;
use kbv_orders::*;
use spec_l1_079::*;
use vstd::prelude::*;

verus! {

pub open spec fn in_domain(x: Seq<f32>, w: Seq<f32>, n: nat, ic: nat, oc: nat, l: nat, k: nat, s: nat, p: nat, d: nat) -> bool {
    convt1d_ok(n, ic, oc, l, k, s, p, d) && x.len() == n * ic * l && w.len() == ic * oc * k
}

/// The terms of cell `(b, o, t)`, computed (equal to `terms` modulo NaN sign/payload).
pub fn gather(x: &Vec<f32>, w: &Vec<f32>, n: usize, ic: usize, oc: usize, l: usize, k: usize, s: usize, p: usize, d: usize,
              b: usize, o: usize, t: usize) -> (ts: Vec<f32>)
    requires
        in_domain(x@, w@, n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat),
        b < n,
        o < oc,
        t < convt_out_len(l as nat, k as nat, s as nat, p as nat, d as nat),
    ensures
        seq_feq(ts@, terms(x@, w@, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat, b as int, o as int, t as int)),
{
    let ghost tf = terms(x@, w@, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat, b as int, o as int, t as int);
    let ghost tps = taps(t as int, k as nat, l as int, s as int, p as int, d as int);
    let mut ts: Vec<f32> = Vec::new();
    let mut j: usize = 0;
    proof {
        lemma_taps(t as int, k as nat, l as int, s as int, p as int, d as int);
        lemma_convt1d_bounds(n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat);
    }
    while j < k
        invariant
            in_domain(x@, w@, n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat),
            b < n,
            o < oc,
            t < convt_out_len(l as nat, k as nat, s as nat, p as nat, d as nat),
            j <= k,
            tf == terms(x@, w@, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat, b as int, o as int, t as int),
            tps == taps(t as int, k as nat, l as int, s as int, p as int, d as int),
            tf.len() == tps.len() * ic,
            t < 0x400_0000_0000,
            ts.len() == taps(t as int, j as nat, l as int, s as int, p as int, d as int).len() * ic,
            ts.len() <= tf.len(),
            forall|q: int| 0 <= q < ts.len() ==> #[trigger] feq(ts@[q], tf[q]),
        decreases k - j,
    {
        let ghost ntj = taps(t as int, j as nat, l as int, s as int, p as int, d as int).len();
        proof {
            lemma_taps_prefix(t as int, (j + 1) as nat, k as nat, l as int, s as int, p as int, d as int);
        }
        assert(j * d <= 0x100_0000_0000) by (nonlinear_arith) requires j < k, k <= 0x10_0000, d <= 0x10_0000;
        let tp = t + p;
        let jd = j * d;
        if tp >= jd && (tp - jd) % s == 0 && (tp - jd) / s < l {
            let i = (tp - jd) / s;
            proof {
                lemma_taps_step(t as int, j as nat, k as nat, l as int, s as int, p as int, d as int);
                assert(ntj * ic + ic <= tps.len() * ic) by (nonlinear_arith) requires ntj < tps.len(), ic >= 0;
            }
            let mut c: usize = 0;
            while c < ic
                invariant
                    in_domain(x@, w@, n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat),
                    b < n,
                    o < oc,
                    j < k,
                    i < l,
                    i == (t + p - j * d) / s as int,
                    tf == terms(x@, w@, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat, b as int, o as int, t as int),
                    tps == taps(t as int, k as nat, l as int, s as int, p as int, d as int),
                    ntj == taps(t as int, j as nat, l as int, s as int, p as int, d as int).len(),
                    ntj < tps.len(),
                    tps[ntj as int] == j,
                    tf.len() == tps.len() * ic,
                    ntj * ic + ic <= tf.len(),
                    c <= ic,
                    ts.len() == ntj * ic + c,
                    forall|q: int| 0 <= q < ts.len() ==> #[trigger] feq(ts@[q], tf[q]),
                decreases ic - c,
            {
                proof {
                    lemma_idx3_bounds(n as int, ic as int, l as int, b as int, c as int, i as int);
                    lemma_idx3_bounds(ic as int, oc as int, k as int, c as int, o as int, j as int);
                    lemma_join2(ic as int, ntj as int, c as int);
                    assert(ntj * ic + c < tps.len() * ic) by (nonlinear_arith) requires ntj < tps.len(), c < ic;
                }
                ts.push(f_mul(x[(b * ic + c) * l + i], w[(c * oc + o) * k + j]));
                c = c + 1;
            }
            proof {
                assert(ts.len() <= tf.len()) by (nonlinear_arith) requires ts.len() == ntj * ic + ic, ntj + 1 <= tps.len(), tf.len() == tps.len() * ic;
                assert((ntj + 1) * ic == ntj * ic + ic) by (nonlinear_arith);
            }
        } else {
            proof {
                assert(!tap_ok(t as int, j as int, l as int, s as int, p as int, d as int));
                assert(taps(t as int, (j + 1) as nat, l as int, s as int, p as int, d as int)
                    == taps(t as int, j as nat, l as int, s as int, p as int, d as int));
            }
        }
        j = j + 1;
    }
    proof {
        assert(tps =~= taps(t as int, k as nat, l as int, s as int, p as int, d as int));
    }
    ts
}

proof fn lemma_cell(x: Seq<f32>, w: Seq<f32>, n: nat, ic: nat, oc: nat, l: nat, k: nat, s: nat, p: nat, d: nat,
                    y: Seq<f32>, q: int, ts: Seq<f32>, ord: Order)
    requires
        convt1d_ok(n, ic, oc, l, k, s, p, d),
        0 <= q < y.len(),
        q < n * oc * convt_out_len(l, k, s, p, d),
        seq_feq(ts, terms(x, w, ic, oc, l, k, s, p, d, (q / convt_out_len(l, k, s, p, d)) / oc as int,
            (q / convt_out_len(l, k, s, p, d)) % oc as int, q % convt_out_len(l, k, s, p, d))),
        valid(ord, ts.len()),
        feq(y[q], reduce(ord, ts)),
    ensures
        cell_ok(x, w, ic, oc, l, k, s, p, d, y, (q / convt_out_len(l, k, s, p, d)) / oc as int,
            (q / convt_out_len(l, k, s, p, d)) % oc as int, q % convt_out_len(l, k, s, p, d), ord),
{
    let lo = convt_out_len(l, k, s, p, d);
    lemma_split3(n as int, oc as int, lo, q);
    let tt = terms(x, w, ic, oc, l, k, s, p, d, (q / lo) / oc as int, (q / lo) % oc as int, q % lo);
    lemma_reduce_feq(ord, ts, tt);
}

proof fn lemma_post_from_flat(x: Seq<f32>, w: Seq<f32>, n: nat, ic: nat, oc: nat, l: nat, k: nat, s: nat, p: nat, d: nat, y: Seq<f32>,
                                ord: Order)
    requires
        convt1d_ok(n, ic, oc, l, k, s, p, d),
        y.len() == n * oc * convt_out_len(l, k, s, p, d),
        forall|q: int| 0 <= q < y.len() ==> #[trigger] cell_ok(x, w, ic, oc, l, k, s, p, d, y,
            (q / convt_out_len(l, k, s, p, d)) / oc as int, (q / convt_out_len(l, k, s, p, d)) % oc as int,
            q % convt_out_len(l, k, s, p, d), ord),
    ensures
        post(x, w, n, ic, oc, l, k, s, p, d, y, ord),
{
    let lo = convt_out_len(l, k, s, p, d);
    assert forall|b: int, o: int, t: int| 0 <= b < n && 0 <= o < oc && 0 <= t < lo implies
        #[trigger] cell_ok(x, w, ic, oc, l, k, s, p, d, y, b, o, t, ord) by {
        lemma_join3(n as int, oc as int, lo, b, o, t);
        let q = idx3(oc as int, lo, b, o, t);
        assert(cell_ok(x, w, ic, oc, l, k, s, p, d, y, (q / lo) / oc as int, (q / lo) % oc as int, q % lo, ord));
    }
}

/// The reference in the declared order `ord`, which must be valid for every number of terms (output cells have
/// different numbers of contributing taps).
pub fn convt_ref(x: &Vec<f32>, w: &Vec<f32>, n: usize, ic: usize, oc: usize, l: usize, k: usize, s: usize, p: usize, d: usize,
                 lo: usize, ord: &OrderX) -> (y: Vec<f32>)
    requires
        in_domain(x@, w@, n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat),
        lo == convt_out_len(l as nat, k as nat, s as nat, p as nat, d as nat),
        ord.wf(),
        forall|m: nat| #[trigger] valid(ord@, m),
    ensures
        post(x@, w@, n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat, y@, ord@),
{
    assert(n * oc <= n * oc * lo) by (nonlinear_arith) requires lo >= 1, n >= 0, oc >= 0;
    let total = n * oc * lo;
    let mut y: Vec<f32> = Vec::new();
    let mut q: usize = 0;
    while q < total
        invariant
            in_domain(x@, w@, n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat),
            lo == convt_out_len(l as nat, k as nat, s as nat, p as nat, d as nat),
            ord.wf(),
            forall|m: nat| #[trigger] valid(ord@, m),
            total == n * oc * lo,
            q <= total,
            y.len() == q,
            forall|r: int| 0 <= r < q ==> #[trigger] cell_ok(x@, w@, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat, y@,
                (r / lo as int) / oc as int, (r / lo as int) % oc as int, r % lo as int, ord@),
        decreases total - q,
    {
        proof {
            lemma_split3(n as int, oc as int, lo as int, q as int);
        }
        let u = q / lo;
        let (b, o, t) = (u / oc, u % oc, q % lo);
        let ts = gather(x, w, n, ic, oc, l, k, s, p, d, b, o, t);
        proof {
            assert(valid(ord@, ts@.len()));
            let tt = terms(x@, w@, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat, b as int, o as int, t as int);
            lemma_taps(t as int, k as nat, l as int, s as int, p as int, d as int);
            let nt = taps(t as int, k as nat, l as int, s as int, p as int, d as int).len();
            assert(ts@.len() <= 0x100_0000_0000) by (nonlinear_arith)
                requires ts@.len() == tt.len(), tt.len() == nt * ic, nt <= k, k <= 0x10_0000, ic <= 0x10_0000;
        }
        let v = reduce_order(ord, ts.as_slice());
        let ghost yold = y@;
        y.push(v);
        proof {
            lemma_cell(x@, w@, n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat, y@, q as int, ts@, ord@);
            assert forall|r: int| 0 <= r < q + 1 implies #[trigger] cell_ok(x@, w@, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat, y@,
                (r / lo as int) / oc as int, (r / lo as int) % oc as int, r % lo as int, ord@) by {
                if r < q {
                    assert(cell_ok(x@, w@, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat, yold,
                        (r / lo as int) / oc as int, (r / lo as int) % oc as int, r % lo as int, ord@));
                    lemma_split3(n as int, oc as int, lo as int, r);
                    lemma_join3(n as int, oc as int, lo as int, (r / lo as int) / oc as int, (r / lo as int) % oc as int, r % lo as int);
                    assert(y@[r] == yold[r]);
                }
            }
        }
        q = q + 1;
    }
    proof {
        lemma_post_from_flat(x@, w@, n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat, y@, ord@);
    }
    y
}

/// Executable postcondition for the order `ord` (used to measure spec strength with output mutants, V3, and to
/// check the GPU outputs).
pub fn post_check(x: &Vec<f32>, w: &Vec<f32>, n: usize, ic: usize, oc: usize, l: usize, k: usize, s: usize, p: usize, d: usize,
                  lo: usize, y: &Vec<f32>, ord: &OrderX) -> (r: bool)
    requires
        in_domain(x@, w@, n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat),
        lo == convt_out_len(l as nat, k as nat, s as nat, p as nat, d as nat),
        ord.wf(),
    ensures
        r == post(x@, w@, n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat, y@, ord@),
{
    assert(n * oc <= n * oc * lo) by (nonlinear_arith) requires lo >= 1, n >= 0, oc >= 0;
    let total = n * oc * lo;
    if y.len() != total {
        return false;
    }
    let mut q: usize = 0;
    while q < total
        invariant
            in_domain(x@, w@, n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat),
            lo == convt_out_len(l as nat, k as nat, s as nat, p as nat, d as nat),
            ord.wf(),
            total == n * oc * lo,
            y.len() == total,
            q <= total,
            forall|r: int| 0 <= r < q ==> #[trigger] cell_ok(x@, w@, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat, y@,
                (r / lo as int) / oc as int, (r / lo as int) % oc as int, r % lo as int, ord@),
        decreases total - q,
    {
        proof {
            lemma_split3(n as int, oc as int, lo as int, q as int);
        }
        let u = q / lo;
        let (b, o, t) = (u / oc, u % oc, q % lo);
        let ts = gather(x, w, n, ic, oc, l, k, s, p, d, b, o, t);
        proof {
            let tt = terms(x@, w@, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat, b as int, o as int, t as int);
            lemma_in_order_feq(y@[q as int], ts@, tt, ord@);
            lemma_taps(t as int, k as nat, l as int, s as int, p as int, d as int);
            let nt = taps(t as int, k as nat, l as int, s as int, p as int, d as int).len();
            assert(ts@.len() <= 0x100_0000_0000) by (nonlinear_arith)
                requires ts@.len() == tt.len(), tt.len() == nt * ic, nt <= k, k <= 0x10_0000, ic <= 0x10_0000;
        }
        if !check_in_order(y[q], ts.as_slice(), ord) {
            proof {
                lemma_join3(n as int, oc as int, lo as int, b as int, o as int, t as int);
                assert(!cell_ok(x@, w@, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat, y@, b as int, o as int, t as int, ord@));
            }
            return false;
        }
        q = q + 1;
    }
    proof {
        lemma_post_from_flat(x@, w@, n as nat, ic as nat, oc as nat, l as nat, k as nat, s as nat, p as nat, d as nat, y@, ord@);
    }
    true
}

} // verus!

// ---------------- host FFI (unverified glue, shape checked by lint L2) ----------------
#[cfg(not(target_arch = "nvptx64"))]
mod host_ffi {
    use super::*;

    /// # Safety
    /// `x`, `w` and `y` point to `n*ic*l`, `ic*oc*k` and `n*oc*lo` float32 values (`lo` the output length).
    /// `code` points to a six-word order code (kbv.adapters.order_code) of an order valid for every number of terms.
    /// Returns 0 on success, -1 for an invalid order, -2 outside the domain.
    #[no_mangle]
    pub unsafe extern "C" fn kbv_ref(x: *const f32, w: *const f32, y: *mut f32, n: u64, ic: u64, oc: u64, l: u64, k: u64,
                                     s: u64, p: u64, d: u64, code: *const u64) -> i32 {
        let Some(lo) = check_convt1d(n, ic, oc, l, k, s, p, d) else { return -2 };
        let Some(ord) = order_from_code(core::slice::from_raw_parts(code, 6)) else { return -1 };
        if !valid_for_all(&ord) {
            return -1;
        }
        let xs = core::slice::from_raw_parts(x, (n * ic * l) as usize).to_vec();
        let ws = core::slice::from_raw_parts(w, (ic * oc * k) as usize).to_vec();
        let ys = convt_ref(&xs, &ws, n as usize, ic as usize, oc as usize, l as usize, k as usize, s as usize, p as usize,
                           d as usize, lo as usize, &ord);
        core::ptr::copy_nonoverlapping(ys.as_ptr(), y, ys.len());
        0
    }

    /// # Safety
    /// As `kbv_ref` (any order code). Returns 1 if the postcondition for that order holds, 0 if not, -1 for a
    /// malformed code, -2 outside the domain.
    #[no_mangle]
    pub unsafe extern "C" fn kbv_post_check(x: *const f32, w: *const f32, y: *const f32, n: u64, ic: u64, oc: u64, l: u64,
                                            k: u64, s: u64, p: u64, d: u64, code: *const u64) -> i32 {
        let Some(lo) = check_convt1d(n, ic, oc, l, k, s, p, d) else { return -2 };
        let Some(ord) = order_from_code(core::slice::from_raw_parts(code, 6)) else { return -1 };
        let xs = core::slice::from_raw_parts(x, (n * ic * l) as usize).to_vec();
        let ws = core::slice::from_raw_parts(w, (ic * oc * k) as usize).to_vec();
        let ys = core::slice::from_raw_parts(y, (n * oc * lo) as usize).to_vec();
        post_check(&xs, &ws, n as usize, ic as usize, oc as usize, l as usize, k as usize, s as usize, p as usize, d as usize,
                   lo as usize, &ys, &ord) as i32
    }
}
