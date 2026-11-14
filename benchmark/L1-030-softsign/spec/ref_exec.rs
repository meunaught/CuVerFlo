// L1-030 candidate: checks are recorded by kbv.
use gpu_model::*;
use spec_l1_030::*;
use vstd::prelude::*;

verus! {

pub fn element(x:f32)->(r:f32) ensures feq(r,formula(x)), {
proof { assert(ieee_le(x,0.0f32)==ieee_le(x,0.0f32)); }
let v35=f_le(x,0.0f32);
assert(v35==ieee_le(x,0.0f32));
proof { assert(ieee_le(0.0f32,x)==ieee_le(0.0f32,x)); }
let v36=f_le(0.0f32,x);
assert(v36==ieee_le(0.0f32,x));
let v37=v35 && v36;
assert(v37==(ieee_le(x,0.0f32) && ieee_le(0.0f32,x)));
let v41=if v37 {
 0.0f32
} else {
 proof { assert(ieee_lt(x,0.0f32)==ieee_lt(x,0.0f32)); }
 let v38=f_lt(x,0.0f32);
 assert(v38==ieee_lt(x,0.0f32));
 let v40=if v38 {
  proof { lemma_feq_congruence(x,x,0.0f32,0.0f32); }
  let v39=f_neg(x);
  assert(feq(v39,fneg(x)));
  v39
 } else {
  x
 };
 assert(feq(v40,if ieee_lt(x,0.0f32) {fneg(x)} else {x}));
 v40
};
assert(feq(v41,if (ieee_le(x,0.0f32) && ieee_le(0.0f32,x)) {0.0f32} else {if ieee_lt(x,0.0f32) {fneg(x)} else {x}}));
proof { lemma_feq_congruence(1.0f32,1.0f32,v41,if (ieee_le(x,0.0f32) && ieee_le(0.0f32,x)) {0.0f32} else {if ieee_lt(x,0.0f32) {fneg(x)} else {x}}); }
let v42=f_add(1.0f32,v41);
assert(feq(v42,fadd(1.0f32,if (ieee_le(x,0.0f32) && ieee_le(0.0f32,x)) {0.0f32} else {if ieee_lt(x,0.0f32) {fneg(x)} else {x}})));
proof { lemma_feq_congruence(x,x,v42,fadd(1.0f32,if (ieee_le(x,0.0f32) && ieee_le(0.0f32,x)) {0.0f32} else {if ieee_lt(x,0.0f32) {fneg(x)} else {x}})); }
let v43=f_div(x,v42);
assert(feq(v43,fdiv(x,fadd(1.0f32,if (ieee_le(x,0.0f32) && ieee_le(0.0f32,x)) {0.0f32} else {if ieee_lt(x,0.0f32) {fneg(x)} else {x}}))));
v43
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
