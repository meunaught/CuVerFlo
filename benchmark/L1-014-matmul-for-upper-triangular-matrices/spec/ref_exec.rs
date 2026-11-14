// K=1 shape-specific CUDA rule, owner authorized 2026-10-15.
// Task-specific stored index map.
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use spec_l1_014::*;
use vstd::prelude::*;
verus! {
pub open spec fn in_domain(a:Seq<f32>,b:Seq<f32>,batch:nat,m:nat,k:nat,n:nat)->bool {
    pre(a,b,batch,m,k,n) && batch<=0x10_0000 && m<=0x10_0000 && k<=0x10_0000 && n<=0x10_0000
        && batch*m*k<=0x100_0000_0000 && batch*k*n<=0x100_0000_0000 && batch*m*n<=0x100_0000_0000
}
pub open spec fn cache_matches(b:Seq<f32>,bt:Seq<f32>,batch:nat,k:nat,n:nat)->bool {
 b.len()==batch*k*n && bt.len()==b.len() && forall|q:int| 0<=q<bt.len() ==> #[trigger] feq(bt[q],b[(((q/k as int)/n as int)*k as int+q%k as int)*n as int+(q/k as int)%n as int])
}
pub fn transpose_cache(b:&Vec<f32>,batch:usize,k:usize,n:usize)->(bt:Vec<f32>)
 requires batch<=0x10_0000,k<=0x10_0000,n<=0x10_0000,b.len()==batch as int*k as int*n as int,b.len()<=0x100_0000_0000,
 ensures cache_matches(b@,bt@,batch as nat,k as nat,n as nat),
{
 let total=b.len();let mut bt:Vec<f32>=Vec::new();let mut q:usize=0;
 if k==0 || n==0 {assert(total==0) by (nonlinear_arith) requires total==batch as int*k as int*n as int,k==0 || n==0;return bt;}
 while q<total
  invariant batch<=0x10_0000,k<=0x10_0000,n<=0x10_0000,k>0,n>0,
   total==b.len(),total==batch as int*k as int*n as int,total<=0x100_0000_0000,q<=total,bt.len()==q,
   forall|u:int| 0<=u<q ==> #[trigger] feq(bt@[u],b@[(((u/k as int)/n as int)*k as int+u%k as int)*n as int+(u/k as int)%n as int]),
  decreases total-q,
 {
  assert(total==batch as int*n as int*k as int) by (nonlinear_arith) requires total==batch as int*k as int*n as int;
  proof {lemma_split3(batch as int,n as int,k as int,q as int);}
  let c=(q/k)/n;let j=(q/k)%n;let r=q%k;
  proof {lemma_idx3_bounds(batch as int,k as int,n as int,c as int,r as int,j as int);}
  let v=b[(c*k+r)*n+j];let ghost before=bt@;bt.push(v);
  assert forall|u:int| 0<=u<q+1 implies #[trigger] feq(bt@[u],b@[(((u/k as int)/n as int)*k as int+u%k as int)*n as int+(u/k as int)%n as int]) by {
   if u<q {assert(feq(before[u],b@[(((u/k as int)/n as int)*k as int+u%k as int)*n as int+(u/k as int)%n as int]));}
  }
  q=q+1;
 }
 bt
}

pub fn gather(a:&Vec<f32>,b:&Vec<f32>,bt:&Vec<f32>,batch:usize,m:usize,k:usize,n:usize,c:usize,i:usize,j:usize)->(t:Vec<f32>)
    requires in_domain(a@,b@,batch as nat,m as nat,k as nat,n as nat),c<batch,i<m,j<n,cache_matches(b@,bt@,batch as nat,k as nat,n as nat),
    ensures seq_feq(t@,terms(a@,b@,m as nat,k as nat,n as nat,c as int,i as int,j as int)),
{
    let mut t:Vec<f32>=Vec::new();let mut r:usize=0;
    while r<k
        invariant in_domain(a@,b@,batch as nat,m as nat,k as nat,n as nat),c<batch,i<m,j<n,cache_matches(b@,bt@,batch as nat,k as nat,n as nat),r<=k,t.len()==r,
                  forall|u:int| 0<=u<r ==> #[trigger] feq(t@[u],terms(a@,b@,m as nat,k as nat,n as nat,c as int,i as int,j as int)[u]),
        decreases k-r,
    {
        proof { lemma_idx3_bounds(batch as int,m as int,k as int,c as int,i as int,r as int);
                lemma_idx3_bounds(batch as int,k as int,n as int,c as int,r as int,j as int); }
        proof {
            lemma_idx3_bounds(batch as int,n as int,k as int,c as int,j as int,r as int);
            lemma_join3(batch as int,n as int,k as int,c as int,j as int,r as int);
            lemma_feq_congruence(a@[(c*m+i)*k+r],a@[(c*m+i)*k+r],bt@[(c*n+j)*k+r],b@[(c*k+r)*n+j]);
        }
        t.push(f_mul(a[(c*m+i)*k+r],bt[(c*n+j)*k+r]));r=r+1;
    }
    t
}

pub fn matmul_ref(a:&Vec<f32>,b:&Vec<f32>,batch:usize,m:usize,k:usize,n:usize,ord:&OrderX)->(y:Vec<f32>)
    requires in_domain(a@,b@,batch as nat,m as nat,k as nat,n as nat),ord.wf(),valid(ord@,k as nat),
    ensures post(a@,b@,batch as nat,m as nat,k as nat,n as nat,y@,ord@),
{
    assert(batch*m<=0x100_0000_0000) by (nonlinear_arith) requires batch<=0x10_0000,m<=0x10_0000;
    let bt=transpose_cache(b,batch,k,n);let total=batch*m*n;let mut y:Vec<f32>=Vec::new();let mut q:usize=0;
    while q<total
        invariant in_domain(a@,b@,batch as nat,m as nat,k as nat,n as nat),ord.wf(),valid(ord@,k as nat),
                  cache_matches(b@,bt@,batch as nat,k as nat,n as nat),total==batch*m*n,q<=total,y.len()==q,
                  forall|u:int| 0<=u<q ==> #[trigger] cell_ok(a@,b@,m as nat,k as nat,n as nat,y@,u,ord@),
        decreases total-q,
    {
        assert(m>=1 && n>=1) by (nonlinear_arith) requires q<batch*m*n,batch>=0,m>=0,n>=0,q>=0;
        proof { lemma_split3(batch as int,m as int,n as int,q as int); }
        let c=(q/n)/m;let i=(q/n)%m;let j=q%n;
        let t=gather(a,b,&bt,batch,m,k,n,c,i,j);let v=if i > j {0.0f32} else {if k==1 && (a.len()>1 || b.len()>1) {t[0]} else {reduce_order(ord,t.as_slice())}};
        proof { lemma_reduce_feq(ord@,t@,terms(a@,b@,m as nat,k as nat,n as nat,c as int,i as int,j as int)); }
        let ghost old=y@;y.push(v);
        assert forall|u:int| 0<=u<q+1 implies #[trigger] cell_ok(a@,b@,m as nat,k as nat,n as nat,y@,u,ord@) by {
            if u<q { assert(cell_ok(a@,b@,m as nat,k as nat,n as nat,old,u,ord@)); }
        }
        q=q+1;
    }
    y
}
pub fn post_check(a:&Vec<f32>,b:&Vec<f32>,batch:usize,m:usize,k:usize,n:usize,y:&Vec<f32>,ord:&OrderX)->(ok:bool)
    requires in_domain(a@,b@,batch as nat,m as nat,k as nat,n as nat),ord.wf(),
    ensures ok==post(a@,b@,batch as nat,m as nat,k as nat,n as nat,y@,ord@),
{
    assert(batch*m<=0x100_0000_0000) by (nonlinear_arith) requires batch<=0x10_0000,m<=0x10_0000;
    let total=batch*m*n;if y.len()!=total { return false; }let bt=transpose_cache(b,batch,k,n);let mut q:usize=0;
    while q<total
        invariant in_domain(a@,b@,batch as nat,m as nat,k as nat,n as nat),ord.wf(),
                  cache_matches(b@,bt@,batch as nat,k as nat,n as nat),total==batch*m*n,q<=total,y.len()==total,
                  forall|u:int| 0<=u<q ==> #[trigger] cell_ok(a@,b@,m as nat,k as nat,n as nat,y@,u,ord@),
        decreases total-q,
    {
        assert(m>=1 && n>=1) by (nonlinear_arith) requires q<batch*m*n,batch>=0,m>=0,n>=0,q>=0;
        proof { lemma_split3(batch as int,m as int,n as int,q as int); }
        let t=gather(a,b,&bt,batch,m,k,n,(q/n)/m,(q/n)%m,q%n);
        proof { lemma_in_order_feq(y@[q as int],t@,terms(a@,b@,m as nat,k as nat,n as nat,(q/n) as int/m as int,(q/n) as int%m as int,(q%n) as int),ord@); }
        proof {if k==1 && (a.len()>1 || b.len()>1) {
            assert(feq(t@[0],terms(a@,b@,m as nat,k as nat,n as nat,(q/n) as int/m as int,(q/n) as int%m as int,(q%n) as int)[0]));
        }}
        let ok=if (q/n)%m > q%n {f_feq(y[q],0.0f32)} else {if k==1 && (a.len()>1 || b.len()>1) {f_feq(y[q],t[0])} else {check_in_order(y[q],t.as_slice(),ord)}};
        if !ok {
            assert(!cell_ok(a@,b@,m as nat,k as nat,n as nat,y@,q as int,ord@));return false;
        }
        q=q+1;
    }
    true
}
} // verus!
#[cfg(not(target_arch = "nvptx64"))]
mod host_ffi {
    use super::*;
    #[no_mangle]
    pub unsafe extern "C" fn kbv_ref(a:*const f32,b:*const f32,y:*mut f32,batch:u64,m:u64,k:u64,n:u64,code:*const u64)->i32 {
        if batch!=1 || m!=k || k!=n || batch>0x10_0000 || m>0x10_0000 || k>0x10_0000 || n>0x10_0000 || batch*m*k>0x100_0000_0000 || batch*k*n>0x100_0000_0000 || batch*m*n>0x100_0000_0000 { return -2; }
        let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else { return -1; };
        if !valid_exec(&ord,k) { return -1; }
        let aa=core::slice::from_raw_parts(a,(batch*m*k) as usize).to_vec();let bb=core::slice::from_raw_parts(b,(batch*k*n) as usize).to_vec();
        let yy=matmul_ref(&aa,&bb,batch as usize,m as usize,k as usize,n as usize,&ord);
        core::ptr::copy_nonoverlapping(yy.as_ptr(),y,yy.len());0
    }
    #[no_mangle]
    pub unsafe extern "C" fn kbv_post_check(a:*const f32,b:*const f32,y:*const f32,batch:u64,m:u64,k:u64,n:u64,code:*const u64)->i32 {
        if batch!=1 || m!=k || k!=n || batch>0x10_0000 || m>0x10_0000 || k>0x10_0000 || n>0x10_0000 || batch*m*k>0x100_0000_0000 || batch*k*n>0x100_0000_0000 || batch*m*n>0x100_0000_0000 { return -2; }
        let Some(ord)=order_from_code(core::slice::from_raw_parts(code,6)) else { return -1; };
        let aa=core::slice::from_raw_parts(a,(batch*m*k) as usize).to_vec();let bb=core::slice::from_raw_parts(b,(batch*k*n) as usize).to_vec();
        let yy=core::slice::from_raw_parts(y,(batch*m*n) as usize).to_vec();
        post_check(&aa,&bb,batch as usize,m as usize,k as usize,n as usize,&yy,&ord) as i32
    }
}
