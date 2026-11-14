//! L1-001 Square matrix multiplication — verified executable reference (crate `ref_l1_001`), built as a host
//! library. `matmul_ref` is proved to satisfy `spec_l1_001::post` for the order the caller declares (any valid
//! library order); `post_check` is proved equal to `post`. V2 compares `matmul_ref` with
//! PyTorch and the GPU tests compare the kernel with it in the kernel's declared order.
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use spec_l1_001::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Executable domain: at most 2^40 elements per matrix.
pub open spec fn max_n() -> nat {
    0x100_0000_0000
}

pub open spec fn in_domain(a: Seq<f32>, b: Seq<f32>, n: nat) -> bool {
    pre(a, b, n) && n * n <= max_n()
}

/// The products of cell `(i, j)`, computed (equal to `terms` modulo NaN sign/payload).
pub fn gather(a: &Vec<f32>, b: &Vec<f32>, n: usize, i: usize, j: usize) -> (t: Vec<f32>)
    requires
        in_domain(a@, b@, n as nat),
        i < n,
        j < n,
    ensures
        seq_feq(t@, terms(a@, b@, n as nat, i as int, j as int)),
{
    let mut t: Vec<f32> = Vec::new();
    let mut k: usize = 0;
    while k < n
        invariant
            in_domain(a@, b@, n as nat),
            i < n,
            j < n,
            k <= n,
            t.len() == k,
            forall|q: int| 0 <= q < k ==> #[trigger] feq(t@[q], terms(a@, b@, n as nat, i as int, j as int)[q]),
        decreases n - k,
    {
        proof {
            lemma_idx2_bounds(n as int, n as int, i as int, k as int);
            lemma_idx2_bounds(n as int, n as int, k as int, j as int);
        }
        t.push(f_mul(a[i * n + k], b[k * n + j]));
        k = k + 1;
    }
    t
}

proof fn lemma_cell_ok(a: Seq<f32>, b: Seq<f32>, n: nat, y: Seq<f32>, t: Seq<f32>, o: int, ord: Order)
    requires
        n >= 1,
        0 <= o < n * n,
        o < y.len(),
        valid(ord, t.len()),
        seq_feq(t, terms(a, b, n, o / n as int, o % n as int)),
        feq(y[o], reduce(ord, t)),
    ensures
        cell_ok(a, b, n, y, o / n as int, o % n as int, ord),
{
    lemma_split2(n as int, n as int, o);
    lemma_reduce_feq(ord, t, terms(a, b, n, o / n as int, o % n as int));
}

/// The reference in the declared order `ord` (any valid library order).
pub fn matmul_ref(a: &Vec<f32>, b: &Vec<f32>, n: usize, ord: &OrderX) -> (y: Vec<f32>)
    requires
        in_domain(a@, b@, n as nat),
        ord.wf(),
        valid(ord@, n as nat),
    ensures
        post(a@, b@, n as nat, y@, ord@),
{
    let nn = n * n;
    let mut y: Vec<f32> = Vec::new();
    let mut o: usize = 0;
    while o < nn
        invariant
            in_domain(a@, b@, n as nat),
            ord.wf(),
            valid(ord@, n as nat),
            nn == n * n,
            o <= nn,
            y.len() == o,
            forall|q: int| 0 <= q < o ==> #[trigger] cell_ok(a@, b@, n as nat, y@, q / n as int, q % n as int, ord@),
        decreases nn - o,
    {
        assert(n >= 1) by (nonlinear_arith) requires o < n * n, n >= 0;
        proof {
            lemma_split2(n as int, n as int, o as int);
        }
        let (i, j) = (o / n, o % n);
        let t = gather(a, b, n, i, j);
        assert(n <= n * n) by (nonlinear_arith) requires n >= 1;
        let v = reduce_order(ord, t.as_slice());
        let ghost yold = y@;
        y.push(v);
        proof {
            lemma_cell_ok(a@, b@, n as nat, y@, t@, o as int, ord@);
            assert forall|q: int| 0 <= q < o + 1 implies #[trigger] cell_ok(a@, b@, n as nat, y@, q / n as int, q % n as int, ord@) by {
                if q < o {
                    assert(cell_ok(a@, b@, n as nat, yold, q / n as int, q % n as int, ord@));
                    lemma_split2(n as int, n as int, q);
                    assert(y@[q] == yold[q]);
                }
            }
        }
        o = o + 1;
    }
    proof {
        assert forall|i: int, j: int| 0 <= i < n && 0 <= j < n implies #[trigger] cell_ok(a@, b@, n as nat, y@, i, j, ord@) by {
            lemma_join2(n as int, i, j);
            assert(i * n + j < n * n) by (nonlinear_arith) requires 0 <= i < n, 0 <= j < n;
        }
    }
    y
}

/// Executable postcondition for the order `ord` (used to measure spec strength with output mutants, V3, and to
/// check the GPU outputs).
pub fn post_check(a: &Vec<f32>, b: &Vec<f32>, n: usize, y: &Vec<f32>, ord: &OrderX) -> (r: bool)
    requires
        in_domain(a@, b@, n as nat),
        ord.wf(),
    ensures
        r == post(a@, b@, n as nat, y@, ord@),
{
    let nn = n * n;
    if y.len() != nn {
        return false;
    }
    let mut o: usize = 0;
    while o < nn
        invariant
            in_domain(a@, b@, n as nat),
            ord.wf(),
            nn == n * n,
            y.len() == nn,
            o <= nn,
            forall|q: int| 0 <= q < o ==> #[trigger] cell_ok(a@, b@, n as nat, y@, q / n as int, q % n as int, ord@),
        decreases nn - o,
    {
        assert(n >= 1) by (nonlinear_arith) requires o < n * n, n >= 0;
        proof {
            lemma_split2(n as int, n as int, o as int);
        }
        let (i, j) = (o / n, o % n);
        let t = gather(a, b, n, i, j);
        proof {
            lemma_in_order_feq(y@[o as int], t@, terms(a@, b@, n as nat, i as int, j as int), ord@);
            assert(n <= n * n) by (nonlinear_arith) requires n >= 1;
        }
        if !check_in_order(y[o], t.as_slice(), ord) {
            proof {
                assert(!cell_ok(a@, b@, n as nat, y@, i as int, j as int, ord@));
            }
            return false;
        }
        o = o + 1;
    }
    proof {
        assert forall|i: int, j: int| 0 <= i < n && 0 <= j < n implies #[trigger] cell_ok(a@, b@, n as nat, y@, i, j, ord@) by {
            lemma_join2(n as int, i, j);
            assert(i * n + j < n * n) by (nonlinear_arith) requires 0 <= i < n, 0 <= j < n;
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
    /// `a`, `b` and `y` point to `n*n` float32 values each; `code` to a six-word order code
    /// (kbv.adapters.order_code). Returns 0 on success, -1 for an invalid order, -2 outside the executable domain.
    #[no_mangle]
    pub unsafe extern "C" fn kbv_ref(a: *const f32, b: *const f32, y: *mut f32, n: u64, code: *const u64) -> i32 {
        let Some(nn) = n.checked_mul(n) else { return -2 };
        if nn > 0x100_0000_0000 {
            return -2;
        }
        let Some(ord) = order_from_code(core::slice::from_raw_parts(code, 6)) else { return -1 };
        if !valid_exec(&ord, n) {
            return -1;
        }
        let av = core::slice::from_raw_parts(a, nn as usize).to_vec();
        let bv = core::slice::from_raw_parts(b, nn as usize).to_vec();
        let ys = matmul_ref(&av, &bv, n as usize, &ord);
        core::ptr::copy_nonoverlapping(ys.as_ptr(), y, ys.len());
        0
    }

    /// # Safety
    /// `a`, `b` and `y` point to `n*n` float32 values each; `code` to a six-word order code. Returns 1 if the
    /// postcondition for that order holds, 0 if not, -1 for a malformed code, -2 outside the executable domain.
    #[no_mangle]
    pub unsafe extern "C" fn kbv_post_check(a: *const f32, b: *const f32, y: *const f32, n: u64, code: *const u64) -> i32 {
        let Some(nn) = n.checked_mul(n) else { return -2 };
        if nn > 0x100_0000_0000 {
            return -2;
        }
        let Some(ord) = order_from_code(core::slice::from_raw_parts(code, 6)) else { return -1 };
        let av = core::slice::from_raw_parts(a, nn as usize).to_vec();
        let bv = core::slice::from_raw_parts(b, nn as usize).to_vec();
        let ys = core::slice::from_raw_parts(y, nn as usize).to_vec();
        post_check(&av, &bv, n as usize, &ys, &ord) as i32
    }
}
