#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx,stdarch_nvptx,asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use vstd::prelude::*;
use spec_l1_097::*;
verus! {
pub open spec fn in_domain(a:Seq<f32>,b:Seq<f32>,c:Seq<f32>,batch:nat,heads:nat,l:nat,s:nat,e:nat,ev:nat)->bool {pre(a,b,c,batch,heads,l,s,e,ev) && batch<=0x100_0000_0000 && heads<=0x100_0000_0000 && l<=0x100_0000_0000 && s<=0x100_0000_0000 && e<=0x100_0000_0000 && ev<=0x100_0000_0000 && batch*heads*l*e<=0x100_0000_0000 && batch*heads*s*e<=0x100_0000_0000 && batch*heads*s*ev<=0x100_0000_0000 && batch*heads*l*ev<=0x100_0000_0000}

pub open spec fn declared_order()->Order { /* candidate body */ }
pub open spec fn kout(a:Seq<f32>,b:Seq<f32>,c:Seq<f32>,batch:nat,heads:nat,l:nat,s:nat,e:nat,ev:nat)->spec_fn(int)->f32 { /* candidate body */ }
pub fn score(a:&GlobalIn,b:&GlobalIn,c:&GlobalIn,batch:u64,heads:u64,l:u64,s:u64,e:u64,ev:u64,r:u64,j:u64)->(v:f32)
 requires in_domain(a.view(),b.view(),c.view(),batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),l>0,r<batch*heads*l,j<s,
 ensures feq(v,scores(a.view(),b.view(),l as nat,s as nat,e as nat,r as int,declared_order())[j as int]),
{ /* candidate body */ }

pub fn row_max(a:&GlobalIn,b:&GlobalIn,c:&GlobalIn,batch:u64,heads:u64,l:u64,s:u64,e:u64,ev:u64,r:u64)->(mx:f32)
 requires in_domain(a.view(),b.view(),c.view(),batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),l>0,r<batch*heads*l,s>0,
 ensures feq(mx,rmax(scores(a.view(),b.view(),l as nat,s as nat,e as nat,r as int,declared_order()))),
{ /* candidate body */ }

pub fn exp_term(a:&GlobalIn,b:&GlobalIn,c:&GlobalIn,batch:u64,heads:u64,l:u64,s:u64,e:u64,ev:u64,r:u64,j:u64,mx:f32)->(v:f32)
 requires in_domain(a.view(),b.view(),c.view(),batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),l>0,r<batch*heads*l,j<s,feq(mx,rmax(scores(a.view(),b.view(),l as nat,s as nat,e as nat,r as int,declared_order()))),
 ensures feq(v,exps(scores(a.view(),b.view(),l as nat,s as nat,e as nat,r as int,declared_order()))[j as int]),
{ /* candidate body */ }

pub fn device_cell(a:&GlobalIn,b:&GlobalIn,c:&GlobalIn,batch:u64,heads:u64,l:u64,s:u64,e:u64,ev:u64,q:u64)->(v:f32)
 requires in_domain(a.view(),b.view(),c.view(),batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),q<batch*heads*l*ev,
 ensures feq(v,value(a.view(),b.view(),c.view(),batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat,q as int,declared_order())),
{ /* candidate body */ }

pub fn row_weights(a:&GlobalIn,b:&GlobalIn,c:&GlobalIn,batch:u64,heads:u64,l:u64,s:u64,e:u64,ev:u64,r:u64)->(out:([f32;512],f32))
 requires in_domain(a.view(),b.view(),c.view(),batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),l>0,r<batch*heads*l,0<s<=512,
 ensures forall|j:int| 0<=j<s ==> #[trigger] feq(out.0@[j],exps(scores(a.view(),b.view(),l as nat,s as nat,e as nat,r as int,declared_order()))[j]),
  feq(out.1,reduce(declared_order(),exps(scores(a.view(),b.view(),l as nat,s as nat,e as nat,r as int,declared_order())))),
{ /* candidate body */ }

pub fn cached_cell(a:&GlobalIn,b:&GlobalIn,c:&GlobalIn,batch:u64,heads:u64,l:u64,s:u64,e:u64,ev:u64,q:u64,values:&[f32;512],z:f32)->(v:f32)
 requires in_domain(a.view(),b.view(),c.view(),batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),q<batch*heads*l*ev,
  s<=512,
  forall|j:int| 0<=j<s ==> #[trigger] feq(values@[j],exps(scores(a.view(),b.view(),l as nat,s as nat,e as nat,(q/ev) as int,declared_order()))[j]),
  feq(z,reduce(declared_order(),exps(scores(a.view(),b.view(),l as nat,s as nat,e as nat,(q/ev) as int,declared_order())))),
 ensures feq(v,value(a.view(),b.view(),c.view(),batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat,q as int,declared_order())),
{ /* candidate body */ }

pub fn candidate_body(a:&GlobalIn,b:&GlobalIn,c:&GlobalIn,batch:u64,heads:u64,l:u64,s:u64,e:u64,ev:u64,bdim:u32,nb:u32,bid:u32,tid:u32,out:&GlobalOut,Tracked(launch):Tracked<Launch>)->(res:(Tracked<Phase>,Tracked<Map<int,OutTok>>))
 requires 1<=bdim<=1024,1<=nb<=0x7fff_ffff,bid<nb,tid<bdim,
  in_domain(a.view(),b.view(),c.view(),batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat),batch*heads*l<=nb as int*bdim as int,out.len_spec()==batch*heads*l*ev,
  launch.tid()==tid,launch.bid()==bid,launch.oid()==out.id(),launch.bplan()==no_shared(bdim as nat),
  launch.gplan()==thread_per_row((batch*heads*l) as nat,ev as nat,nb as nat,bdim as nat),
 ensures res.0@.p()+1==no_shared(bdim as nat).nphases,
  body_post(thread_per_row((batch*heads*l) as nat,ev as nat,nb as nat,bdim as nat),bid as int,tid as int,res.1@,kout(a.view(),b.view(),c.view(),batch as nat,heads as nat,l as nat,s as nat,e as nat,ev as nat)),
{ /* candidate body */ }
pub proof fn launch_meets_spec(a:Seq<f32>,b:Seq<f32>,c:Seq<f32>,batch:nat,heads:nat,l:nat,s:nat,e:nat,ev:nat,y:Seq<f32>)
    requires pre(a,b,c,batch,heads,l,s,e,ev),launch_post(y,batch*heads*l*ev,kout(a,b,c,batch,heads,l,s,e,ev)),
    ensures post(a,b,c,batch,heads,l,s,e,ev,y,declared_order()),
{ /* candidate body */ }
}          
#[cfg(target_arch = "nvptx64")]
mod entry {
use super::*;use core::arch::nvptx::*;
#[no_mangle]
pub unsafe extern "ptx-kernel" fn candidate_kernel(a:*const f32,b:*const f32,c:*const f32,y:*mut f32,batch:u64,heads:u64,l:u64,s:u64,e:u64,ev:u64) {
let bdim=_block_dim_x() as u32;let nb=_grid_dim_x() as u32;
let Some(n_a)=batch.checked_mul(heads).and_then(|v| v.checked_mul(l)).and_then(|v| v.checked_mul(e)) else {return;};
let Some(n_b)=batch.checked_mul(heads).and_then(|v| v.checked_mul(s)).and_then(|v| v.checked_mul(e)) else {return;};
let Some(n_c)=batch.checked_mul(heads).and_then(|v| v.checked_mul(s)).and_then(|v| v.checked_mul(ev)) else {return;};
let Some(n_rows)=batch.checked_mul(heads).and_then(|v| v.checked_mul(l)) else {return;};
let Some(n_ny)=batch.checked_mul(heads).and_then(|v| v.checked_mul(l)).and_then(|v| v.checked_mul(ev)) else {return;};
if bdim<1 || bdim>1024 || nb<1 || nb>0x7fff_ffff || batch>0x100_0000_0000 || heads>0x100_0000_0000 || l>0x100_0000_0000 || s>0x100_0000_0000 || e>0x100_0000_0000 || ev>0x100_0000_0000 || n_a>0x100_0000_0000 || n_b>0x100_0000_0000 || n_c>0x100_0000_0000 || n_ny>0x100_0000_0000 || n_rows>nb as u64*bdim as u64 {return;}
if e==0 || ev==0 {return;}
let vv_a=GlobalIn::from_raw(a as u64,n_a);
let vv_b=GlobalIn::from_raw(b as u64,n_b);
let vv_c=GlobalIn::from_raw(c as u64,n_c);
let yy=GlobalOut::from_raw(y as u64,n_ny);
let _=candidate_body(&vv_a,&vv_b,&vv_c,batch,heads,l,s,e,ev,bdim,nb,_block_idx_x() as u32,_thread_idx_x() as u32,&yy,Tracked::assume_new());
}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo)->! {unsafe {trap()}}
}
