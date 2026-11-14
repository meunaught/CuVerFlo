//! L1-023 Softmax — verified executable reference (crate `ref_l1_023`), built as a host library.
//! `softmax_ref` is proved to satisfy `spec_l1_023::post` for the order the caller declares (any valid library
//! order); `post_check` is proved equal to `post`. V2 compares `softmax_ref` with PyTorch
//! and the GPU tests compare the kernel with it in the kernel's declared order.
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use spec_l1_023::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub open spec fn in_domain(x: Seq<f32>, rows: nat, d: nat) -> bool {
    pre(x, rows, d) && rows * d <= 0x100_0000_0000 && d <= 0x100_0000_0000
}

/// Exec: one step of the row maximum.
pub fn mx_exec(acc: Option<f32>, v: f32) -> (r: Option<f32>)
    ensures
        r == mx(acc, v),
{
    match acc {
        None => Some(v),
        Some(a) => if f_is_nan(a) { Some(a) } else if f_is_nan(v) || f_lt(a, v) { Some(v) } else { Some(a) },
    }
}

/// Exec: the maximum of a non-empty row.
pub fn row_max(xs: &Vec<f32>) -> (m: f32)
    requires
        xs.len() >= 1,
    ensures
        rmax(xs@) == Some(m),
{
    let mut acc: Option<f32> = None;
    let mut i: usize = 0;
    assert(xs@.take(0) =~= Seq::<f32>::empty());
    while i < xs.len()
        invariant
            i <= xs.len(),
            acc == rmax(xs@.take(i as int)),
            i >= 1 ==> acc is Some,
        decreases xs.len() - i,
    {
        assert(xs@.take(i + 1).drop_last() =~= xs@.take(i as int));
        acc = mx_exec(acc, xs[i]);
        i = i + 1;
    }
    assert(xs@.take(xs.len() as int) =~= xs@);
    match acc {
        Some(m) => m,
        None => 0.0f32,  // unreachable: the row is not empty
    }
}

/// Exec: the shifted exponentials of a non-empty row (equal to `exps` modulo NaN sign/payload).
pub fn row_exps(xs: &Vec<f32>, m: f32) -> (es: Vec<f32>)
    requires
        xs.len() >= 1,
        rmax(xs@) == Some(m),
    ensures
        seq_feq(es@, exps(xs@)),
{
    let mut es: Vec<f32> = Vec::new();
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs.len(),
            rmax(xs@) == Some(m),
            es.len() == i,
            forall|q: int| 0 <= q < i ==> #[trigger] feq(es@[q], exps(xs@)[q]),
        decreases xs.len() - i,
    {
        let a = f_sub(xs[i], m);
        let e = f_exp(a);
        proof {
            lemma_feq_congruence(a, fsub(xs@[i as int], m), a, a);
        }
        es.push(e);
        i = i + 1;
    }
    es
}

/// Exec: `ys[i]` is `es[i] / z` modulo NaN payload, for every `i`.
pub fn all_div_ok(es: &Vec<f32>, ys: &Vec<f32>, z: f32) -> (b: bool)
    requires
        es.len() == ys.len(),
    ensures
        b == forall|i: int| 0 <= i < es.len() ==> #[trigger] feq(ys@[i], fdiv(es@[i], z)),
{
    let mut i: usize = 0;
    while i < es.len()
        invariant
            es.len() == ys.len(),
            i <= es.len(),
            forall|q: int| 0 <= q < i ==> #[trigger] feq(ys@[q], fdiv(es@[q], z)),
        decreases es.len() - i,
    {
        let v = f_div(es[i], z);
        if !f_feq(ys[i], v) {
            return false;
        }
        i = i + 1;
    }
    true
}

/// `row_ok` for the order `o`, from computed exponentials `es` (feq to `exps(xs)`) and a sum `z` feq to
/// `reduce(o, es)`: the outputs are right iff every one is feq to its quotient by `z`.
proof fn lemma_row_ok_iff(xs: Seq<f32>, ys: Seq<f32>, es: Seq<f32>, z: f32, o: Order)
    requires
        seq_feq(es, exps(xs)),
        ys.len() == xs.len(),
        valid(o, es.len()),
        feq(z, reduce(o, es)),
    ensures
        row_ok(xs, ys, o) == forall|i: int| 0 <= i < es.len() ==> #[trigger] feq(ys[i], fdiv(es[i], z)),
{
    let ex = exps(xs);
    let zz = reduce(o, ex);
    lemma_reduce_feq(o, es, ex);
    assert forall|i: int| 0 <= i < es.len() implies #[trigger] feq(fdiv(es[i], z), fdiv(ex[i], zz)) by {
        assert(feq(es[i], ex[i]));
        lemma_feq_congruence(es[i], ex[i], z, zz);
    }
    if row_ok(xs, ys, o) {
        assert forall|i: int| 0 <= i < es.len() implies #[trigger] feq(ys[i], fdiv(es[i], z)) by {
            assert(feq(ys[i], fdiv(ex[i], zz)));
            assert(feq(fdiv(es[i], z), fdiv(ex[i], zz)));
        }
    }
    if forall|i: int| 0 <= i < es.len() ==> #[trigger] feq(ys[i], fdiv(es[i], z)) {
        assert forall|i: int| 0 <= i < xs.len() implies feq(#[trigger] ys[i], fdiv(ex[i], zz)) by {
            assert(feq(ys[i], fdiv(es[i], z)));
            assert(feq(fdiv(es[i], z), fdiv(ex[i], zz)));
        }
    }
}

/// Exec: the softmax of one row in the declared order `o`.
pub fn softmax_row(xs: &Vec<f32>, o: &OrderX) -> (ys: Vec<f32>)
    requires
        xs.len() <= 0x100_0000_0000,
        o.wf(),
        valid(o@, xs.len() as nat),
    ensures
        ys.len() == xs.len(),
        row_ok(xs@, ys@, o@),
{
    if xs.len() == 0 {
        let ys: Vec<f32> = Vec::new();
        return ys;
    }
    let m = row_max(xs);
    let es = row_exps(xs, m);
    let z = reduce_order(o, es.as_slice());
    let mut ys: Vec<f32> = Vec::new();
    let mut i: usize = 0;
    while i < es.len()
        invariant
            es.len() == xs.len(),
            i <= es.len(),
            ys.len() == i,
            forall|q: int| 0 <= q < i ==> #[trigger] feq(ys@[q], fdiv(es@[q], z)),
        decreases es.len() - i,
    {
        ys.push(f_div(es[i], z));
        i = i + 1;
    }
    proof {
        lemma_row_ok_iff(xs@, ys@, es@, z, o@);
    }
    ys
}

/// Exec: decides `row_ok(xs, ys, o)`.
pub fn check_row(xs: &Vec<f32>, ys: &Vec<f32>, o: &OrderX) -> (b: bool)
    requires
        xs.len() == ys.len(),
        xs.len() <= 0x100_0000_0000,
        o.wf(),
    ensures
        b == row_ok(xs@, ys@, o@),
{
    if !valid_exec(o, xs.len() as u64) {
        return false;
    }
    if xs.len() == 0 {
        return true;
    }
    let m = row_max(xs);
    let es = row_exps(xs, m);
    let z = reduce_order(o, es.as_slice());
    let b = all_div_ok(&es, ys, z);
    proof {
        lemma_row_ok_iff(xs@, ys@, es@, z, o@);
    }
    b
}

/// Row `r` of `v` as a vector, and `r * d + d <= v.len()`.
pub fn copy_row(v: &Vec<f32>, rows: usize, d: usize, r: usize) -> (out: Vec<f32>)
    requires
        v.len() == rows * d,
        r < rows,
    ensures
        out@ =~= row(v@, d as nat, r as int),
{
    let mut out: Vec<f32> = Vec::new();
    let mut i: usize = 0;
    while i < d
        invariant
            v.len() == rows * d,
            r < rows,
            i <= d,
            out.len() == i,
            forall|q: int| 0 <= q < i ==> #[trigger] out@[q] == v@[r * d + q],
        decreases d - i,
    {
        proof {
            lemma_idx2_bounds(rows as int, d as int, r as int, i as int);
        }
        out.push(v[r * d + i]);
        i = i + 1;
    }
    out
}

/// The reference in the declared order `o` (any valid library order).
pub fn softmax_ref(x: &Vec<f32>, rows: usize, d: usize, o: &OrderX) -> (y: Vec<f32>)
    requires
        in_domain(x@, rows as nat, d as nat),
        o.wf(),
        valid(o@, d as nat),
    ensures
        post(x@, rows as nat, d as nat, y@, o@),
{
    let mut y: Vec<f32> = Vec::new();
    let mut r: usize = 0;
    while r < rows
        invariant
            in_domain(x@, rows as nat, d as nat),
            o.wf(),
            valid(o@, d as nat),
            r <= rows,
            y.len() == r * d,
            forall|q: int| 0 <= q < r ==> #[trigger] row_ok(row(x@, d as nat, q), row(y@, d as nat, q), o@),
        decreases rows - r,
    {
        let xs = copy_row(x, rows, d, r);
        let ys = softmax_row(&xs, o);
        let ghost yold = y@;
        let mut i: usize = 0;
        while i < d
            invariant
                ys.len() == d,
                i <= d,
                y.len() == r * d + i,
                forall|q: int| 0 <= q < r * d ==> #[trigger] y@[q] == yold[q],
                forall|q: int| 0 <= q < i ==> #[trigger] y@[r * d + q] == ys@[q],
            decreases d - i,
        {
            y.push(ys[i]);
            i = i + 1;
        }
        proof {
            assert(row(y@, d as nat, r as int) =~= ys@);
            assert forall|q: int| 0 <= q < r + 1 implies #[trigger] row_ok(row(x@, d as nat, q), row(y@, d as nat, q), o@) by {
                if q < r {
                    assert forall|i: int| 0 <= i < d implies #[trigger] y@[q * d + i] == yold[q * d + i] by {
                        assert(q * d + i < (q + 1) * d) by (nonlinear_arith) requires 0 <= i < d;
                        assert((q + 1) * d <= r * d) by (nonlinear_arith) requires q + 1 <= r, d >= 0;
                        assert(0 <= q * d + i) by (nonlinear_arith) requires 0 <= q, 0 <= i, d >= 0;
                    }
                    assert(row(y@, d as nat, q) =~= row(yold, d as nat, q));
                }
            }
            assert((r + 1) * d == r * d + d) by (nonlinear_arith);
        }
        r = r + 1;
    }
    y
}

/// Executable postcondition for the order `o` (used to measure spec strength with output mutants, V3, and to
/// check the GPU outputs).
pub fn post_check(x: &Vec<f32>, rows: usize, d: usize, y: &Vec<f32>, o: &OrderX) -> (b: bool)
    requires
        in_domain(x@, rows as nat, d as nat),
        o.wf(),
    ensures
        b == post(x@, rows as nat, d as nat, y@, o@),
{
    if y.len() != rows * d {
        return false;
    }
    let mut r: usize = 0;
    while r < rows
        invariant
            in_domain(x@, rows as nat, d as nat),
            o.wf(),
            y.len() == rows * d,
            r <= rows,
            forall|q: int| 0 <= q < r ==> #[trigger] row_ok(row(x@, d as nat, q), row(y@, d as nat, q), o@),
        decreases rows - r,
    {
        let xs = copy_row(x, rows, d, r);
        let ys = copy_row(y, rows, d, r);
        if !check_row(&xs, &ys, o) {
            return false;
        }
        r = r + 1;
    }
    true
}

} // verus!

// ---------------- host FFI (unverified glue, shape checked by lint L2) ----------------
#[cfg(not(target_arch = "nvptx64"))]
mod host_ffi {
    use super::*;

    /// # Safety
    /// `x` and `y` point to `rows*d` float32 values each; `code` to a six-word order code (kbv.adapters.order_code).
    /// Returns 0 on success, -1 for an invalid order, -2 outside the executable domain.
    #[no_mangle]
    pub unsafe extern "C" fn kbv_ref(x: *const f32, y: *mut f32, rows: u64, d: u64, code: *const u64) -> i32 {
        let Some(n) = rows.checked_mul(d) else { return -2 };
        if n > 0x100_0000_0000 || d > 0x100_0000_0000 {
            return -2;
        }
        let Some(ord) = order_from_code(core::slice::from_raw_parts(code, 6)) else { return -1 };
        if !valid_exec(&ord, d) {
            return -1;
        }
        let xs = core::slice::from_raw_parts(x, n as usize).to_vec();
        let ys = softmax_ref(&xs, rows as usize, d as usize, &ord);
        core::ptr::copy_nonoverlapping(ys.as_ptr(), y, ys.len());
        0
    }

    /// # Safety
    /// `x` and `y` point to `rows*d` float32 values each; `code` to a six-word order code. Returns 1 if the
    /// postcondition for that order holds, 0 if not, -1 for a malformed code, -2 outside the executable domain.
    #[no_mangle]
    pub unsafe extern "C" fn kbv_post_check(x: *const f32, y: *const f32, rows: u64, d: u64, code: *const u64) -> i32 {
        let Some(n) = rows.checked_mul(d) else { return -2 };
        if n > 0x100_0000_0000 || d > 0x100_0000_0000 {
            return -2;
        }
        let Some(ord) = order_from_code(core::slice::from_raw_parts(code, 6)) else { return -1 };
        let xs = core::slice::from_raw_parts(x, n as usize).to_vec();
        let ys = core::slice::from_raw_parts(y, n as usize).to_vec();
        post_check(&xs, rows as usize, d as usize, &ys, &ord) as i32
    }
}
