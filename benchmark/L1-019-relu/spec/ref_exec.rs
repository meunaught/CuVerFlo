//! L1-019 ReLU — verified executable reference (crate `ref_l1_019`), built as a host library.
//! `relu_ref` is proved to satisfy `spec_l1_019::post`; V2 compares it with PyTorch and the GPU
//! tests compare the kernel with it, so both tests test the spec itself (docs/07-validation.md §2, V3).
use gpu_model::*;
use spec_l1_019::*;
use vstd::prelude::*;

verus! {

pub fn relu_elem(x: f32) -> (r: f32)
    ensures
        bits(r) == relu_bits(x),
{
    let z = f_pos_zero();
    proof {
        lemma_zero_lt(z, x);
    }
    if f_lt(x, z) {
        z
    } else {
        x
    }
}

pub fn relu_ref(x: &Vec<f32>) -> (y: Vec<f32>)
    requires
        pre(x@),
    ensures
        post(x@, y@),
{
    let mut y: Vec<f32> = Vec::new();
    let mut i: usize = 0;
    while i < x.len()
        invariant
            i <= x.len(),
            y.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] bits(y[j]) == relu_bits(x[j]),
        decreases x.len() - i,
    {
        y.push(relu_elem(x[i]));
        i = i + 1;
    }
    y
}

/// Executable postcondition (used to measure spec strength with output mutants, V3).
pub fn post_check(x: &Vec<f32>, y: &Vec<f32>) -> (b: bool)
    ensures
        b == post(x@, y@),
{
    if x.len() != y.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < x.len()
        invariant
            i <= x.len(),
            x.len() == y.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] bits(y[j]) == relu_bits(x[j]),
        decreases x.len() - i,
    {
        let r = relu_elem(x[i]);
        if f_bits(y[i]) != f_bits(r) {
            return false;
        }
        i = i + 1;
    }
    true
}

} // verus!

// ---------------- host FFI (unverified glue, shape checked by lint L2) ----------------
#[cfg(not(target_arch = "nvptx64"))]
mod host_ffi {
    use super::*;

    /// # Safety
    /// `x` and `y` point to `n` float32 values each.
    #[no_mangle]
    pub unsafe extern "C" fn kbv_ref(x: *const f32, y: *mut f32, n: u64) -> i32 {
        let xs = core::slice::from_raw_parts(x, n as usize).to_vec();
        let ys = relu_ref(&xs);
        core::ptr::copy_nonoverlapping(ys.as_ptr(), y, ys.len());
        0
    }

    /// # Safety
    /// `x` and `y` point to `n` float32 values each. Returns 1 if the postcondition holds, else 0.
    #[no_mangle]
    pub unsafe extern "C" fn kbv_post_check(x: *const f32, y: *const f32, n: u64) -> i32 {
        let xs = core::slice::from_raw_parts(x, n as usize).to_vec();
        let ys = core::slice::from_raw_parts(y, n as usize).to_vec();
        post_check(&xs, &ys) as i32
    }
}
