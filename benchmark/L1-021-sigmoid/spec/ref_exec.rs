// L1-021 candidate: checks are recorded by kbv.
use gpu_model::*;
use spec_l1_021::*;
use vstd::prelude::*;

verus! {

pub fn element(x:f32)->(r:f32) ensures feq(r,formula(x)), {
proof { lemma_feq_congruence(x,x,0.0f32,0.0f32); }
let v4=f_neg(x);
assert(feq(v4,fneg(x)));
proof { lemma_feq_congruence(v4,fneg(x),0.0f32,0.0f32); }
let v5=f_exp(v4);
assert(feq(v5,fexp(fneg(x))));
proof { lemma_feq_congruence(1.0f32,1.0f32,v5,fexp(fneg(x))); }
let v6=f_add(1.0f32,v5);
assert(feq(v6,fadd(1.0f32,fexp(fneg(x)))));
proof { lemma_feq_congruence(1.0f32,1.0f32,v6,fadd(1.0f32,fexp(fneg(x)))); }
let v7=f_div(1.0f32,v6);
assert(feq(v7,fdiv(1.0f32,fadd(1.0f32,fexp(fneg(x))))));
v7
}

pub fn reference(x: &Vec<f32>) -> (y: Vec<f32>)
    requires
        pre(x@),
    ensures
        post(x@,y@),
{
    let mut y: Vec<f32> = Vec::new();
    let mut i: usize = 0;
    while i < x.len()
        invariant
            i <= x.len(),
            y.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] feq(y[j],formula(x[j])),
        decreases x.len() - i,
    {
        y.push(element(x[i]));
        i = i + 1;
    }
    y
}

pub fn post_check(x: &Vec<f32>, y: &Vec<f32>) -> (b: bool)
    ensures
        b == post(x@,y@),
{
    if x.len() != y.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < x.len()
        invariant
            i <= x.len(),
            x.len() == y.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] feq(y[j],formula(x[j])),
        decreases x.len() - i,
    {
        let r = element(x[i]);
        if !f_feq(y[i],r) {
            assert(feq(r,formula(x@[i as int])));
            assert(!feq(y@[i as int],formula(x@[i as int])));
            assert(!post(x@,y@));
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
        let ys = reference(&xs);
        core::ptr::copy_nonoverlapping(ys.as_ptr(), y, ys.len());
        0
    }

    /// # Safety
    /// `x` and `y` point to `n` float32 values each. Returns 1 if the postcondition holds, else 0.
    #[no_mangle]
    pub unsafe extern "C" fn kbv_post_check(x: *const f32, y: *const f32, n: u64) -> i32 {
        let xs = core::slice::from_raw_parts(x, n as usize).to_vec();
        let ys = core::slice::from_raw_parts(y, n as usize).to_vec();
        post_check(&xs,&ys) as i32
    }
}
