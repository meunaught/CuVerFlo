// L1-031 candidate: checks are recorded by kbv.
use gpu_model::*;
use spec_l1_031::*;
use vstd::prelude::*;

verus! {

pub fn element(x:f32,s:f32)->(r:f32) ensures feq(r,formula(x,s)), {
proof { assert(ieee_lt(0.0f32,x)==ieee_lt(0.0f32,x)); }
let v44=f_lt(0.0f32,x);
assert(v44==ieee_lt(0.0f32,x));
let v48=if v44 {
 proof { lemma_feq_congruence(x,x,1.0f32,1.0f32); }
 let v45=f_mul(x,1.0f32);
 assert(feq(v45,fmul(x,1.0f32)));
 v45
} else {
 proof { lemma_feq_congruence(x,x,0.0f32,0.0f32); }
 let v46=f_expm1(x);
 assert(feq(v46,fexpm1(x)));
 proof { lemma_feq_congruence(v46,fexpm1(x),s,s); }
 let v47=f_mul(v46,s);
 assert(feq(v47,fmul(fexpm1(x),s)));
 v47
};
assert(feq(v48,if ieee_lt(0.0f32,x) {fmul(x,1.0f32)} else {fmul(fexpm1(x),s)}));
v48
}

pub fn reference(x: &Vec<f32>, s: f32) -> (y: Vec<f32>)
    requires
        pre(x@,s),
    ensures
        post(x@,s,y@),
{
    let mut y: Vec<f32> = Vec::new();
    let mut i: usize = 0;
    while i < x.len()
        invariant
            i <= x.len(),
            y.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] feq(y[j],formula(x[j],s)),
        decreases x.len() - i,
    {
        y.push(element(x[i],s));
        i = i + 1;
    }
    y
}

pub fn post_check(x: &Vec<f32>, s: f32, y: &Vec<f32>) -> (b: bool)
    ensures
        b == post(x@,s,y@),
{
    if x.len() != y.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < x.len()
        invariant
            i <= x.len(),
            x.len() == y.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] feq(y[j],formula(x[j],s)),
        decreases x.len() - i,
    {
        let r = element(x[i],s);
        if !f_feq(y[i],r) {
            assert(feq(r,formula(x@[i as int],s)));
            assert(!feq(y@[i as int],formula(x@[i as int],s)));
            assert(!post(x@,s,y@));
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
    pub unsafe extern "C" fn kbv_ref(x: *const f32, y: *mut f32, n: u64, s: f32) -> i32 {
        let xs = core::slice::from_raw_parts(x, n as usize).to_vec();
        let ys = reference(&xs,s);
        core::ptr::copy_nonoverlapping(ys.as_ptr(), y, ys.len());
        0
    }

    /// # Safety
    /// `x` and `y` point to `n` float32 values each. Returns 1 if the postcondition holds, else 0.
    #[no_mangle]
    pub unsafe extern "C" fn kbv_post_check(x: *const f32, y: *const f32, n: u64, s: f32) -> i32 {
        let xs = core::slice::from_raw_parts(x, n as usize).to_vec();
        let ys = core::slice::from_raw_parts(y, n as usize).to_vec();
        post_check(&xs,s,&ys) as i32
    }
}
