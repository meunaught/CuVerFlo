#![cfg_attr(target_arch = "nvptx64",no_std,feature(abi_ptx,stdarch_nvptx,asm_experimental_arch))]
#![allow(unused)]
use gpu_model::*;use kbv_idx::*;use kbv_orders::*;use spec_l1_043::*;use vstd::prelude::*;
verus! {
pub fn make_geo(n:u64,ic:u64,oc:u64,groups:u64,i0:u64,i1:u64,i2:u64,k0:u64,k1:u64,k2:u64,s0:u64,s1:u64,s2:u64,p0:u64,p1:u64,p2:u64,d0:u64,d1:u64,d2:u64,op0:u64,op1:u64,op2:u64,o0:u64,o1:u64,o2:u64,transposed:bool,has_bias:bool)->(r:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool)) ensures r==((n,ic,oc,groups,i0,i1,i2,k0,k1,k2,s0,s1,s2,p0,p1,p2,d0,d1,d2,op0,op1,op2,o0,o1,o2,transposed,has_bias)),
{ /* candidate body */ }
pub fn task_geometry_exec(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->(b:bool) ensures b==task_geometry(g), { /* candidate body */ }
pub open spec fn domain(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->bool {
 geometry(g) &&
 g.0<=0x10_0000 && g.1<=0x10_0000 && g.2<=0x10_0000 && g.3<=0x10_0000 &&
 g.4<=0x10_0000 && g.5<=0x10_0000 && g.6<=0x10_0000 &&
 g.7<=0x10_0000 && g.8<=0x10_0000 && g.9<=0x10_0000 &&
 g.10<=0x10_0000 && g.11<=0x10_0000 && g.12<=0x10_0000 &&
 g.13<=0x10_0000 && g.14<=0x10_0000 && g.15<=0x10_0000 &&
 g.16<=0x10_0000 && g.17<=0x10_0000 && g.18<=0x10_0000 &&
 g.19<=0x10_0000 && g.20<=0x10_0000 && g.21<=0x10_0000 &&
 g.22<=0x10_0000 && g.23<=0x10_0000 && g.24<=0x10_0000 &&
 iv(g)<=0x100_0000_0000 && ov(g)<=0x100_0000_0000 && kv(g)<=0x100_0000_0000 &&
 g.1 as nat*iv(g)<=0x100_0000_0000 && g.2 as nat*ov(g)<=0x100_0000_0000 &&
 ni(g)<=0x100_0000_0000 && no(g)<=0x100_0000_0000 && nw(g)<=0x100_0000_0000 && count(g)<=0x100_0000_0000
}
pub proof fn group_facts(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))
 requires geometry(g),
 ensures g.1 as int/g.3 as int>0,g.2 as int/g.3 as int>0,
  (g.1 as int/g.3 as int)*g.3 as int==g.1,
  (g.2 as int/g.3 as int)*g.3 as int==g.2,
{ /* candidate body */ }
pub proof fn assoc4(a:int,b:int,c:int,d:int)
 ensures a*(b*c*d)==a*b*c*d,
{ /* candidate body */ }
pub proof fn commute(a:int,b:int)
 ensures a*b==b*a,
{ /* candidate body */ }
pub proof fn geometry_algebra(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))
 requires g.3>0,
 ensures ni(g)==g.0 as int*g.1 as int*g.4 as int*g.5 as int*g.6 as int,
  no(g)==g.0 as int*g.2 as int*g.22 as int*g.23 as int*g.24 as int,
  g.1 as int*iv(g) as int==g.1 as int*g.4 as int*g.5 as int*g.6 as int,
  g.2 as int*ov(g) as int==g.2 as int*g.22 as int*g.23 as int*g.24 as int,
  nw(g)==(if g.25 {g.1 as int*(g.2 as int/g.3 as int)*g.7 as int*g.8 as int*g.9 as int} else {g.2 as int*(g.1 as int/g.3 as int)*g.7 as int*g.8 as int*g.9 as int}),
  count(g)==(g.1 as int/g.3 as int)*g.7 as int*g.8 as int*g.9 as int,
  count(g)==kv(g) as int*(g.1 as int/g.3 as int),
{ /* candidate body */ }
pub proof fn axis_bounds(t:int,k:int,i:int,s:int,p:int,d:int,tr:bool)
 requires i>0,s>0,d>0,
 ensures axis_input(t,k,i,s,p,d,tr) is Some ==> 0<=axis_input(t,k,i,s,p,d,tr)->Some_0<i,
{ /* candidate body */ }
pub open spec fn ix5(d1:int,d2:int,d3:int,d4:int,b:int,c:int,z0:int,z1:int,z2:int)->int { /* candidate body */ }
pub proof fn bounds5(d0:int,d1:int,d2:int,d3:int,d4:int,b:int,c:int,z0:int,z1:int,z2:int)
 requires 0<=b<d0,0<=c<d1,0<=z0<d2,0<=z1<d3,0<=z2<d4,
 ensures 0<=ix5(d1,d2,d3,d4,b,c,z0,z1,z2)<d0*d1*d2*d3*d4,
  0<=b*d1<=b*d1+c<=((b*d1+c)*d2+z0)<=(((b*d1+c)*d2+z0)*d3+z1)<=ix5(d1,d2,d3,d4,b,c,z0,z1,z2),
{ /* candidate body */ }
pub proof fn operands_bounds(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),q:int,r:int)
 requires geometry(g),0<=q<no(g),0<=r<count(g),
 ensures operands(g,q,r) is Some ==> 0<=operands(g,q,r)->Some_0.0<ni(g) && 0<=operands(g,q,r)->Some_0.1<nw(g),
{ /* candidate body */ }
pub fn flat5_exec(d0:u64,d1:u64,d2:u64,d3:u64,d4:u64,b:u64,c:u64,z0:u64,z1:u64,z2:u64)->(v:u64)
 requires b<d0,c<d1,z0<d2,z1<d3,z2<d4,d0*d1*d2*d3*d4<=0x100_0000_0000,
 ensures v==ix5(d1 as int,d2 as int,d3 as int,d4 as int,b as int,c as int,z0 as int,z1 as int,z2 as int),v<d0*d1*d2*d3*d4,
{ /* candidate body */ }
pub fn axis_exec(t:u64,k:u64,i:u64,s:u64,p:u64,d:u64,tr:bool)->(v:Option<u64>)
 requires t<=0x10_0000,k<=0x10_0000,0<i<=0x10_0000,0<s<=0x10_0000,p<=0x10_0000,0<d<=0x10_0000,
 ensures (match v {Some(a)=>axis_input(t as int,k as int,i as int,s as int,p as int,d as int,tr)==Some(a as int),None=>axis_input(t as int,k as int,i as int,s as int,p as int,d as int,tr) is None}),
{ /* candidate body */ }
pub fn product5(a:u64,b:u64,c:u64,d:u64,e:u64)->(v:Option<u64>)
 requires b>0,c>0,d>0,e>0,
 ensures (match v {Some(n)=>n==a*b*c*d*e,None=>a*b*c*d*e>0xffff_ffff_ffff_ffff}),
{ /* candidate body */ }
pub fn check_domain(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->(ok:bool)
 ensures ok==domain(g),
{ /* candidate body */ }
pub fn sizes(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->(v:(u64,u64,u64,u64,u64))
 requires domain(g),
 ensures v.0==ni(g),v.1==nw(g),v.2==no(g),v.3==count(g),v.4==ov(g),
{ /* candidate body */ }
pub fn operands_exec(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),q:u64,r:u64)->(result:Option<(u64,u64)>)
 requires domain(g),q<no(g),r<count(g),
 ensures (match result {Some((a,b))=>operands(g,q as int,r as int)==Some((a as int,b as int)) && a<ni(g) && b<nw(g),None=>operands(g,q as int,r as int) is None}),
{ /* candidate body */ }
pub fn axis_shape_exec(i:u64,k:u64,s:u64,p:u64,d:u64,op:u64,o:u64,tr:bool)->(ok:bool)
 requires i<=0x10_0000,k<=0x10_0000,s<=0x10_0000,p<=0x10_0000,d<=0x10_0000,op<=0x10_0000,o<=0x10_0000,
 ensures ok==axis_shape(i as nat,k as nat,s as nat,p as nat,d as nat,op as nat,o as nat,tr),
{ /* candidate body */ }
pub fn start_exec(t:u64,s:u64,p:u64,d:u64)->(v:u64)
 requires t<=0x10_0000,s<=0x10_0000,p<=0x10_0000,1<=d<=0x10_0000,
 ensures v==adjusted_start(t as int,s as int,p as int,d as int),v<=0x200_0000_0000,
{ /* candidate body */ }
pub fn initial_index_exec(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),q:u64)->(i:i64)
 requires domain(g),q<no(g),
 ensures i==initial_index(g,q as int),
{ /* candidate body */ }
pub fn pool_step_exec(acc:Option<(f32,i64)>,v:f32,i:i64)->(out:Option<(f32,i64)>)
 ensures out==pool_step(acc,v,i),
{ /* candidate body */ }
pub fn result_bits(acc:Option<(f32,i64)>,initial:i64,slot:u64)->(bits_out:u32)
 ensures bits_out==(if slot==0 {selected_bits(acc)} else if slot==1 {0u32} else if slot==2 {(match acc {None=>initial,Some((v,i))=>i}) as u32} else {((match acc {None=>initial,Some((v,i))=>i}) as u64>>32) as u32}),
{ /* candidate body */ }
pub fn output_sizes(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->(v:(u64,u64,u64,u64))
 requires domain(g),
 ensures v.0==ni(g),v.1==no(g),v.2==no(g)*width(g),v.3==width(g),1<=v.3<=4,
{ /* candidate body */ }
pub fn input_volume(g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->(v:u64)
 requires domain(g),
 ensures v==iv(g),1<=v<=0x100_0000_0000,
{ /* candidate body */ }
pub fn gather_device(x:&GlobalIn,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),q:u64)->(a:Option<(f32,i64)>)
 requires domain(g),x.view().len()==ni(g),q<no(g),
 ensures a==win(x.view(),g,q as int,count(g)),
{ /* candidate body */ }
pub open spec fn kout(x:Seq<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool))->spec_fn(int)->u32 { /* candidate body */ }
pub fn candidate_body(x:&GlobalIn,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),bdim:u32,nb:u32,bid:u32,tid:u32,out:&GlobalOut,Tracked(l):Tracked<Launch>)->(res:(Tracked<Phase>,Tracked<Map<int,OutTok>>))
 requires 1<=bdim<=1024,1<=nb<=0x7fff_ffff,bid<nb,tid<bdim,domain(g),x.view().len()==ni(g),out.len_spec()==no(g)*width(g),no(g)<=nb as int*bdim as int,
  l.tid()==tid,l.bid()==bid,l.oid()==out.id(),l.bplan()==no_shared(bdim as nat),l.gplan()==thread_per_row(no(g),width(g),nb as nat,bdim as nat),
 ensures res.0@.p()+1==no_shared(bdim as nat).nphases,body_post_bits(thread_per_row(no(g),width(g),nb as nat,bdim as nat),bid as int,tid as int,res.1@,kout(x.view(),g)),
{ /* candidate body */ }
pub proof fn launch_meets_spec(x:Seq<f32>,g:(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,bool,bool),y:Seq<f32>)
 requires pre(x,g),launch_post_bits(y,no(g)*width(g),kout(x,g)),
 ensures post(x,g,y),
{ /* candidate body */ }
}
#[cfg(target_arch = "nvptx64")]
mod entry {use super::*;use core::arch::nvptx::*;
#[no_mangle]
pub unsafe extern "ptx-kernel" fn pool3d_kernel(x:*const f32,y:*mut f32,n:u64,ic:u64,oc:u64,groups:u64,i0:u64,i1:u64,i2:u64,k0:u64,k1:u64,k2:u64,s0:u64,s1:u64,s2:u64,p0:u64,p1:u64,p2:u64,d0:u64,d1:u64,d2:u64,op0:u64,op1:u64,op2:u64,o0:u64,o1:u64,o2:u64,transposed:bool,has_bias:bool) {
 let bdim=_block_dim_x() as u32;let nb=_grid_dim_x() as u32;let g=make_geo(n,ic,oc,groups,i0,i1,i2,k0,k1,k2,s0,s1,s2,p0,p1,p2,d0,d1,d2,op0,op1,op2,o0,o1,o2,transposed,has_bias);if !check_domain(g) {return;}
 let (nx,ny,nwords,_)=output_sizes(g);if bdim<1 || bdim>1024 || nb<1 || nb>0x7fff_ffff || ny>nb as u64*bdim as u64 {return;}
 let xx=GlobalIn::from_raw(x as u64,nx);let yy=GlobalOut::from_raw(y as u64,nwords);let _=candidate_body(&xx,g,bdim,nb,_block_idx_x() as u32,_thread_idx_x() as u32,&yy,Tracked::assume_new());
}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo)->! {unsafe {trap()}}
}
