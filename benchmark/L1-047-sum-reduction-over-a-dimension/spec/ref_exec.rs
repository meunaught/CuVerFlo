//! L1-047 Sum reduction over a dimension — verified executable reference (crate `ref_l1_047`), built as a host
//! library. `sum_ref` is proved to satisfy `spec_l1_047::post` for the order the caller declares (any valid
//! library order); `post_check` is proved equal to `post`. V2 compares `sum_ref` with PyTorch and the GPU tests
//! compare the kernel with it in the kernel's declared order.
use gpu_model::*;
use vstd::arithmetic::power2::*;
use kbv_idx::*;
use kbv_orders::*;
use spec_l1_047::*;
use vstd::prelude::*;

verus! {

/// Executable domain: at most 2^40 elements in the input, the output and along the reduced axis.
pub open spec fn max_n() -> nat {
    0x100_0000_0000
}

pub open spec fn in_domain(x: Seq<f32>, d0: nat, d1: nat, d2: nat) -> bool {
    pre(x, d0, d1, d2) && d0 * d1 * d2 <= max_n() && d0 * d2 <= max_n() && d1 <= max_n()
}

/// The terms of cell `(b, j)`, gathered from the input.
pub fn gather(x: &Vec<f32>, d0: usize, d1: usize, d2: usize, b: usize, j: usize) -> (t: Vec<f32>)
    requires
        in_domain(x@, d0 as nat, d1 as nat, d2 as nat),
        b < d0,
        j < d2,
    ensures
        t@ =~= terms(x@, d1 as nat, d2 as nat, b as int, j as int),
{
    let mut t: Vec<f32> = Vec::new();
    let mut k: usize = 0;
    while k < d1
        invariant
            in_domain(x@, d0 as nat, d1 as nat, d2 as nat),
            b < d0,
            j < d2,
            k <= d1,
            t.len() == k,
            forall|q: int| 0 <= q < k ==> #[trigger] t@[q] == terms(x@, d1 as nat, d2 as nat, b as int, j as int)[q],
        decreases d1 - k,
    {
        proof {
            lemma_idx3_bounds(d0 as int, d1 as int, d2 as int, b as int, k as int, j as int);
        }
        let i = (b * d1 + k) * d2 + j;
        t.push(x[i]);
        k = k + 1;
    }
    t
}

proof fn lemma_cell_ok(x: Seq<f32>, d0: nat, d1: nat, d2: nat, y: Seq<f32>, o: int, ord: Order)
    requires
        d2 >= 1,
        0 <= o < d0 * d2,
        o < y.len(),
        valid(ord, d1),
        feq(y[o], reduce(ord, terms(x, d1, d2, o / d2 as int, o % d2 as int))),
    ensures
        cell_ok(x, d1, d2, y, o / d2 as int, o % d2 as int, ord),
{
    lemma_split2(d0 as int, d2 as int, o);
}

/// The reference in the declared order `ord` (any valid library order).
pub fn sum_ref(x: &Vec<f32>, d0: usize, d1: usize, d2: usize, ord: &OrderX) -> (y: Vec<f32>)
    requires
        in_domain(x@, d0 as nat, d1 as nat, d2 as nat),
        ord.wf(),
        valid(ord@, d1 as nat),
    ensures
        post(x@, d0 as nat, d1 as nat, d2 as nat, y@, ord@),
{
    let n = d0 * d2;
    let mut y: Vec<f32> = Vec::new();
    let mut o: usize = 0;
    while o < n
        invariant
            in_domain(x@, d0 as nat, d1 as nat, d2 as nat),
            ord.wf(),
            valid(ord@, d1 as nat),
            n == d0 * d2,
            o <= n,
            y.len() == o,
            forall|q: int| 0 <= q < o ==> #[trigger] cell_ok(x@, d1 as nat, d2 as nat, y@, q / d2 as int, q % d2 as int, ord@),
        decreases n - o,
    {
        assert(d2 >= 1) by (nonlinear_arith) requires o < d0 * d2, d2 >= 0;
        proof {
            lemma_split2(d0 as int, d2 as int, o as int);
        }
        let (b, j) = (o / d2, o % d2);
        let t = gather(x, d0, d1, d2, b, j);
        let v = reduce_order(ord, t.as_slice());
        let ghost yold = y@;
        y.push(v);
        proof {
            lemma_cell_ok(x@, d0 as nat, d1 as nat, d2 as nat, y@, o as int, ord@);
            assert forall|q: int| 0 <= q < o + 1 implies #[trigger] cell_ok(x@, d1 as nat, d2 as nat, y@, q / d2 as int, q % d2 as int, ord@) by {
                if q < o {
                    assert(cell_ok(x@, d1 as nat, d2 as nat, yold, q / d2 as int, q % d2 as int, ord@));
                    lemma_split2(d0 as int, d2 as int, q);
                    assert(y@[q] == yold[q]);
                }
            }
        }
        o = o + 1;
    }
    proof {
        assert forall|b: int, j: int| 0 <= b < d0 && 0 <= j < d2 implies #[trigger] cell_ok(x@, d1 as nat, d2 as nat, y@, b, j, ord@) by {
            lemma_join2(d2 as int, b, j);
            assert(b * d2 + j < d0 * d2) by (nonlinear_arith) requires 0 <= b < d0, 0 <= j < d2;
        }
    }
    y
}

/// Executable postcondition for the order `ord` (used to measure spec strength with output mutants, V3, and to
/// check the GPU outputs).
pub fn post_check(x: &Vec<f32>, d0: usize, d1: usize, d2: usize, y: &Vec<f32>, ord: &OrderX) -> (r: bool)
    requires
        in_domain(x@, d0 as nat, d1 as nat, d2 as nat),
        ord.wf(),
    ensures
        r == post(x@, d0 as nat, d1 as nat, d2 as nat, y@, ord@),
{
    let n = d0 * d2;
    if y.len() != n {
        return false;
    }
    let mut o: usize = 0;
    while o < n
        invariant
            in_domain(x@, d0 as nat, d1 as nat, d2 as nat),
            ord.wf(),
            n == d0 * d2,
            y.len() == n,
            o <= n,
            forall|q: int| 0 <= q < o ==> #[trigger] cell_ok(x@, d1 as nat, d2 as nat, y@, q / d2 as int, q % d2 as int, ord@),
        decreases n - o,
    {
        assert(d2 >= 1) by (nonlinear_arith) requires o < d0 * d2, d2 >= 0;
        proof {
            lemma_split2(d0 as int, d2 as int, o as int);
        }
        let (b, j) = (o / d2, o % d2);
        let t = gather(x, d0, d1, d2, b, j);
        if !check_in_order(y[o], t.as_slice(), ord) {
            proof {
                assert(!cell_ok(x@, d1 as nat, d2 as nat, y@, b as int, j as int, ord@));
            }
            return false;
        }
        o = o + 1;
    }
    proof {
        assert forall|b: int, j: int| 0 <= b < d0 && 0 <= j < d2 implies #[trigger] cell_ok(x@, d1 as nat, d2 as nat, y@, b, j, ord@) by {
            lemma_join2(d2 as int, b, j);
            assert(b * d2 + j < d0 * d2) by (nonlinear_arith) requires 0 <= b < d0, 0 <= j < d2;
        }
    }
    true
}

} // verus!

// ---------------- host FFI (unverified glue, shape checked by lint L2) ----------------
#[cfg(not(target_arch = "nvptx64"))]
mod host_ffi {
    use super::*;

    /// # Safety
    /// `x` points to `d0*d1*d2` and `y` to `d0*d2` float32 values; `code` to a six-word order code
    /// (kbv.adapters.order_code). Returns 0 on success, -1 for an invalid order, -2 outside the executable domain.
    #[no_mangle]
    pub unsafe extern "C" fn kbv_ref(x: *const f32, y: *mut f32, d0: u64, d1: u64, d2: u64, code: *const u64) -> i32 {
        let (Some(n), Some(m)) = (d0.checked_mul(d1).and_then(|v| v.checked_mul(d2)), d0.checked_mul(d2)) else { return -2 };
        if n > 0x100_0000_0000 || m > 0x100_0000_0000 || d1 > 0x100_0000_0000 {
            return -2;
        }
        let Some(ord) = order_from_code(core::slice::from_raw_parts(code, 6)) else { return -1 };
        if !valid_exec(&ord, d1) {
            return -1;
        }
        let (d0, d1, d2, n) = (d0 as usize, d1 as usize, d2 as usize, n as usize);
        let xs = core::slice::from_raw_parts(x, n).to_vec();
        let ys = sum_ref(&xs, d0, d1, d2, &ord);
        core::ptr::copy_nonoverlapping(ys.as_ptr(), y, ys.len());
        0
    }

    /// # Safety
    /// `x` points to `d0*d1*d2` and `y` to `d0*d2` float32 values; `code` to a six-word order code. Returns 1 if
    /// the postcondition for that order holds, 0 if not, -1 for a malformed code, -2 outside the executable domain.
    #[no_mangle]
    pub unsafe extern "C" fn kbv_post_check(x: *const f32, y: *const f32, d0: u64, d1: u64, d2: u64, code: *const u64) -> i32 {
        let (Some(n), Some(m)) = (d0.checked_mul(d1).and_then(|v| v.checked_mul(d2)), d0.checked_mul(d2)) else { return -2 };
        if n > 0x100_0000_0000 || m > 0x100_0000_0000 || d1 > 0x100_0000_0000 {
            return -2;
        }
        let Some(ord) = order_from_code(core::slice::from_raw_parts(code, 6)) else { return -1 };
        let (d0, d1, d2, n) = (d0 as usize, d1 as usize, d2 as usize, n as usize);
        let xs = core::slice::from_raw_parts(x, n).to_vec();
        let ys = core::slice::from_raw_parts(y, d0 * d2).to_vec();
        post_check(&xs, d0, d1, d2, &ys, &ord) as i32
    }
}
