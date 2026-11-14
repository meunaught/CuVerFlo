// L1-012 candidate: checks are recorded by kbv.
use gpu_model::*; use kbv_idx::*;
use spec_l1_012::*;
use vstd::prelude::*;

verus! {

pub fn reference(a: &Vec<f32>,x: &Vec<f32>,n:usize,m:usize) -> (y: Vec<f32>)
    requires
        pre(a@,x@,n as nat,m as nat),
    ensures
        post(a@,x@,n as nat,m as nat,y@),
{
    let mut y: Vec<f32> = Vec::new();
    let mut i: usize = 0;
    while i < x.len()
        invariant
            pre(a@,x@,n as nat,m as nat),
            i <= x.len(),
            y.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] feq(y[j],fmul(a[j/m as int],x[j])),
        decreases x.len() - i,
    {
        assert(m>0) by (nonlinear_arith) requires i<x.len(),x.len()==n*m,m>=0,n>=0;
        proof {lemma_split2(n as int,m as int,i as int);}
        y.push(f_mul(a[i/m],x[i]));
        i = i + 1;
    }
    y
}

pub fn post_check(a: &Vec<f32>,x: &Vec<f32>,n:usize,m:usize, y: &Vec<f32>) -> (b: bool)
    requires pre(a@,x@,n as nat,m as nat),
    ensures
        b == post(a@,x@,n as nat,m as nat,y@),
{
    if x.len() != y.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < x.len()
        invariant
            pre(a@,x@,n as nat,m as nat),
            i <= x.len(),
            x.len() == y.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] feq(y[j],fmul(a[j/m as int],x[j])),
        decreases x.len() - i,
    {
        assert(m>0) by (nonlinear_arith) requires i<x.len(),x.len()==n*m,m>=0,n>=0;
        proof {lemma_split2(n as int,m as int,i as int);}
        let r = f_mul(a[i/m],x[i]);
        if !f_feq(y[i],r) {
            assert(feq(r,fmul(a@[i as int/m as int],x@[i as int])));
            assert(!feq(y@[i as int],fmul(a@[i as int/m as int],x@[i as int])));
            assert(!post(a@,x@,n as nat,m as nat,y@));
            return false;
        }
        i = i + 1;
    }
    true
}

} // verus!

#[cfg(not(target_arch = "nvptx64"))]
mod host_ffi {use super::*;
#[no_mangle]
pub unsafe extern "C" fn kbv_ref(a:*const f32,x:*const f32,y:*mut f32,n:u64,m:u64)->i32 {
let Some(sz)=n.checked_mul(m) else {return -2;};
if sz>0x100_0000_0000 || n>0x100_0000_0000 || m>0x100_0000_0000 {return -2;}
let aa=core::slice::from_raw_parts(a,n as usize).to_vec();let xx=core::slice::from_raw_parts(x,sz as usize).to_vec();
let yy=reference(&aa,&xx,n as usize,m as usize);core::ptr::copy_nonoverlapping(yy.as_ptr(),y,yy.len());0
}
#[no_mangle]
pub unsafe extern "C" fn kbv_post_check(a:*const f32,x:*const f32,y:*const f32,n:u64,m:u64)->i32 {
let Some(sz)=n.checked_mul(m) else {return -2;};
if sz>0x100_0000_0000 || n>0x100_0000_0000 || m>0x100_0000_0000 {return -2;}
let aa=core::slice::from_raw_parts(a,n as usize).to_vec();let xx=core::slice::from_raw_parts(x,sz as usize).to_vec();let yy=core::slice::from_raw_parts(y,sz as usize).to_vec();
post_check(&aa,&xx,n as usize,m as usize,&yy) as i32
}
}
