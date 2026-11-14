//! L1-042 Max pooling 2D — verified executable reference (crate `ref_l1_042`), built as a host library.
//! `pool_ref` is proved to satisfy `spec_l1_042::post` (bit-exact) and `post_check` is proved equal to `post`.
//! V2 compares `pool_ref` with PyTorch and the GPU tests compare the kernel with it, bitwise.
use gpu_model::*;
use kbv_idx::*;
use kbv_pool::*;
use spec_l1_042::*;
use vstd::prelude::*;

verus! {

/// Exec: one scan step.
pub fn step_exec(acc: Option<f32>, v: f32) -> (r: Option<f32>)
    ensures
        r == step(acc, v),
{
    match acc {
        None => Some(v),
        Some(a) => if f_lt(a, v) || f_is_nan(v) { Some(v) } else { Some(a) },
    }
}

/// Exec: the running maximum of output `(c, i, j)` over the whole window.
pub fn window(x: &Vec<f32>, np: usize, h: usize, w: usize, k: usize, s: usize, p: usize, d: usize, c: usize, i: usize, j: usize) -> (r: Option<f32>)
    requires
        pool2d_ok(np as nat, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat),
        x.len() == np * h * w,
        c < np,
        i < out_dim(h as nat, k as nat, s as nat, p as nat, d as nat),
        j < out_dim(w as nat, k as nat, s as nat, p as nat, d as nat),
    ensures
        r == win(x@, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat, c as int, i as int, j as int, (k * k) as nat),
{
    assert(k * k <= 0x10_0000) by (nonlinear_arith) requires k <= 0x400;
    let kk = k * k;
    let mut acc: Option<f32> = None;
    let mut q: usize = 0;
    while q < kk
        invariant
            pool2d_ok(np as nat, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat),
            x.len() == np * h * w,
            c < np,
            i < out_dim(h as nat, k as nat, s as nat, p as nat, d as nat),
            j < out_dim(w as nat, k as nat, s as nat, p as nat, d as nat),
            kk == k * k,
            q <= kk,
            acc == win(x@, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat, c as int, i as int, j as int, q as nat),
        decreases kk - q,
    {
        proof {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(q as int, k as int);
            vstd::arithmetic::div_mod::lemma_mod_bound(q as int, k as int);
            vstd::arithmetic::div_mod::lemma_div_pos_is_pos(q as int, k as int);
            assert(q / k < k) by (nonlinear_arith) requires q < k * k, q == k * (q / k) + q % k, q % k >= 0, k >= 1;
            lemma_window_offset(h as nat, k as nat, s as nat, p as nat, d as nat, i as int, (q / k) as int);
            lemma_window_offset(w as nat, k as nat, s as nat, p as nat, d as nat, j as int, (q % k) as int);
        }
        let kh = q / k;
        let kw = q % k;
        let ru = i * s + kh * d;
        let cu = j * s + kw * d;
        if ru >= p && ru - p < h && cu >= p && cu - p < w {
            proof {
                lemma_idx3_bounds(np as int, h as int, w as int, c as int, (ru - p) as int, (cu - p) as int);
            }
            let v = x[(c * h + (ru - p)) * w + (cu - p)];
            acc = step_exec(acc, v);
        }
        q = q + 1;
    }
    acc
}

/// Exec: the output value with the pooled bits (`-inf` when the window is empty).
pub fn pooled(acc: Option<f32>) -> (v: f32)
    ensures
        bits(v) == pool_bits(acc),
{
    match acc {
        None => f_from_bits(0xff80_0000u32),
        Some(a) => a,
    }
}

proof fn lemma_cell(x: Seq<f32>, np: nat, h: nat, w: nat, k: nat, s: nat, p: nat, d: nat, y: Seq<f32>, o: int)
    requires
        pool2d_ok(np, h, w, k, s, p, d),
        0 <= o < y.len(),
        o < np * out_dim(h, k, s, p, d) * out_dim(w, k, s, p, d),
        bits(y[o]) == pool_bits(win(x, h, w, k, s, p, d,
            (o / out_dim(w, k, s, p, d) as int) / out_dim(h, k, s, p, d) as int,
            (o / out_dim(w, k, s, p, d) as int) % out_dim(h, k, s, p, d) as int,
            o % out_dim(w, k, s, p, d) as int, k * k)),
    ensures
        cell_ok(x, h, w, k, s, p, d, y, (o / out_dim(w, k, s, p, d) as int) / out_dim(h, k, s, p, d) as int,
            (o / out_dim(w, k, s, p, d) as int) % out_dim(h, k, s, p, d) as int, o % out_dim(w, k, s, p, d) as int),
{
    lemma_out_dim(h, k, s, p, d);
    lemma_out_dim(w, k, s, p, d);
    lemma_split3(np as int, out_dim(h, k, s, p, d) as int, out_dim(w, k, s, p, d) as int, o);
}

proof fn lemma_post_from_flat(x: Seq<f32>, np: nat, h: nat, w: nat, k: nat, s: nat, p: nat, d: nat, y: Seq<f32>)
    requires
        pool2d_ok(np, h, w, k, s, p, d),
        y.len() == np * out_dim(h, k, s, p, d) * out_dim(w, k, s, p, d),
        forall|q: int| 0 <= q < y.len() ==> #[trigger] cell_ok(x, h, w, k, s, p, d, y,
            (q / out_dim(w, k, s, p, d) as int) / out_dim(h, k, s, p, d) as int,
            (q / out_dim(w, k, s, p, d) as int) % out_dim(h, k, s, p, d) as int, q % out_dim(w, k, s, p, d) as int),
    ensures
        post(x, np, h, w, k, s, p, d, y),
{
    let (oh, ow) = (out_dim(h, k, s, p, d) as int, out_dim(w, k, s, p, d) as int);
    assert forall|c: int, i: int, j: int| 0 <= c < np && 0 <= i < oh && 0 <= j < ow implies
        #[trigger] cell_ok(x, h, w, k, s, p, d, y, c, i, j) by {
        lemma_join3(np as int, oh, ow, c, i, j);
        let q = idx3(oh, ow, c, i, j);
        assert(cell_ok(x, h, w, k, s, p, d, y, (q / ow) / oh, (q / ow) % oh, q % ow));
    }
}

pub fn pool_ref(x: &Vec<f32>, np: usize, h: usize, w: usize, k: usize, s: usize, p: usize, d: usize) -> (y: Vec<f32>)
    requires
        pool2d_ok(np as nat, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat),
        x.len() == np * h * w,
    ensures
        post(x@, np as nat, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat, y@),
{
    let oh = out_dim_exec(h as u64, k as u64, s as u64, p as u64, d as u64) as usize;
    let ow = out_dim_exec(w as u64, k as u64, s as u64, p as u64, d as u64) as usize;
    proof {
        lemma_out_dim(h as nat, k as nat, s as nat, p as nat, d as nat);
        lemma_out_dim(w as nat, k as nat, s as nat, p as nat, d as nat);
    }
    assert(np * oh <= np * oh * ow) by (nonlinear_arith) requires ow >= 1, np >= 0, oh >= 0;
    let n = np * oh * ow;
    let mut y: Vec<f32> = Vec::new();
    let mut o: usize = 0;
    while o < n
        invariant
            pool2d_ok(np as nat, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat),
            x.len() == np * h * w,
            oh == out_dim(h as nat, k as nat, s as nat, p as nat, d as nat),
            ow == out_dim(w as nat, k as nat, s as nat, p as nat, d as nat),
            oh >= 1 && ow >= 1,
            n == np * oh * ow,
            o <= n,
            y.len() == o,
            forall|q: int| 0 <= q < o ==> #[trigger] cell_ok(x@, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat, y@,
                (q / ow as int) / oh as int, (q / ow as int) % oh as int, q % ow as int),
        decreases n - o,
    {
        proof {
            lemma_split3(np as int, oh as int, ow as int, o as int);
        }
        let t = o / ow;
        let (c, i, j) = (t / oh, t % oh, o % ow);
        let acc = window(x, np, h, w, k, s, p, d, c, i, j);
        let v = pooled(acc);
        let ghost yold = y@;
        y.push(v);
        proof {
            lemma_cell(x@, np as nat, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat, y@, o as int);
            assert forall|q: int| 0 <= q < o + 1 implies #[trigger] cell_ok(x@, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat, y@,
                (q / ow as int) / oh as int, (q / ow as int) % oh as int, q % ow as int) by {
                if q < o {
                    assert(cell_ok(x@, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat, yold,
                        (q / ow as int) / oh as int, (q / ow as int) % oh as int, q % ow as int));
                    lemma_split3(np as int, oh as int, ow as int, q);
                    lemma_join3(np as int, oh as int, ow as int, (q / ow as int) / oh as int, (q / ow as int) % oh as int, q % ow as int);
                    assert(y@[q] == yold[q]);
                }
            }
        }
        o = o + 1;
    }
    proof {
        lemma_post_from_flat(x@, np as nat, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat, y@);
    }
    y
}

/// Executable postcondition (used to measure spec strength with output mutants, V3).
pub fn post_check(x: &Vec<f32>, np: usize, h: usize, w: usize, k: usize, s: usize, p: usize, d: usize, y: &Vec<f32>) -> (r: bool)
    requires
        pool2d_ok(np as nat, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat),
        x.len() == np * h * w,
    ensures
        r == post(x@, np as nat, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat, y@),
{
    let oh = out_dim_exec(h as u64, k as u64, s as u64, p as u64, d as u64) as usize;
    let ow = out_dim_exec(w as u64, k as u64, s as u64, p as u64, d as u64) as usize;
    proof {
        lemma_out_dim(h as nat, k as nat, s as nat, p as nat, d as nat);
        lemma_out_dim(w as nat, k as nat, s as nat, p as nat, d as nat);
    }
    assert(np * oh <= np * oh * ow) by (nonlinear_arith) requires ow >= 1, np >= 0, oh >= 0;
    let n = np * oh * ow;
    if y.len() != n {
        return false;
    }
    let mut o: usize = 0;
    while o < n
        invariant
            pool2d_ok(np as nat, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat),
            x.len() == np * h * w,
            oh == out_dim(h as nat, k as nat, s as nat, p as nat, d as nat),
            ow == out_dim(w as nat, k as nat, s as nat, p as nat, d as nat),
            oh >= 1 && ow >= 1,
            n == np * oh * ow,
            y.len() == n,
            o <= n,
            forall|q: int| 0 <= q < o ==> #[trigger] cell_ok(x@, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat, y@,
                (q / ow as int) / oh as int, (q / ow as int) % oh as int, q % ow as int),
        decreases n - o,
    {
        proof {
            lemma_split3(np as int, oh as int, ow as int, o as int);
        }
        let t = o / ow;
        let (c, i, j) = (t / oh, t % oh, o % ow);
        let acc = window(x, np, h, w, k, s, p, d, c, i, j);
        let want: u32 = match acc { None => 0xff80_0000u32, Some(a) => f_bits(a) };
        if f_bits(y[o]) != want {
            proof {
                lemma_join3(np as int, oh as int, ow as int, c as int, i as int, j as int);
                assert(!cell_ok(x@, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat, y@, c as int, i as int, j as int));
            }
            return false;
        }
        proof {
            lemma_cell(x@, np as nat, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat, y@, o as int);
        }
        o = o + 1;
    }
    proof {
        lemma_post_from_flat(x@, np as nat, h as nat, w as nat, k as nat, s as nat, p as nat, d as nat, y@);
    }
    true
}

} // verus!

// ---------------- host FFI (unverified glue, shape checked by lint L2) ----------------
#[cfg(not(target_arch = "nvptx64"))]
mod host_ffi {
    use super::*;

    /// # Safety
    /// `x` points to `np*h*w` float32 values and `y` to `np*oh*ow` (the pooled sizes). Returns 0 on success,
    /// -2 for parameters outside PyTorch's checks or the executable domain.
    #[no_mangle]
    pub unsafe extern "C" fn kbv_ref(x: *const f32, y: *mut f32, np: u64, h: u64, w: u64, k: u64, s: u64, p: u64, d: u64) -> i32 {
        if !check_pool2d(np, h, w, k, s, p, d) {
            return -2;
        }
        let xs = core::slice::from_raw_parts(x, (np * h * w) as usize).to_vec();
        let ys = pool_ref(&xs, np as usize, h as usize, w as usize, k as usize, s as usize, p as usize, d as usize);
        core::ptr::copy_nonoverlapping(ys.as_ptr(), y, ys.len());
        0
    }

    /// # Safety
    /// As `kbv_ref`; `y` points to `np*oh*ow` float32 values. Returns 1 if the postcondition holds, 0 if not,
    /// -2 outside the domain.
    #[no_mangle]
    pub unsafe extern "C" fn kbv_post_check(x: *const f32, y: *const f32, np: u64, h: u64, w: u64, k: u64, s: u64, p: u64, d: u64) -> i32 {
        if !check_pool2d(np, h, w, k, s, p, d) {
            return -2;
        }
        let oh = out_dim_exec(h, k, s, p, d);
        let ow = out_dim_exec(w, k, s, p, d);
        let xs = core::slice::from_raw_parts(x, (np * h * w) as usize).to_vec();
        let ys = core::slice::from_raw_parts(y, (np * oh * ow) as usize).to_vec();
        post_check(&xs, np as usize, h as usize, w as usize, k as usize, s as usize, p as usize, d as usize, &ys) as i32
    }
}
