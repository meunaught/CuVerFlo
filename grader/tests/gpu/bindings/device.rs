//! Numerical regression for fused arithmetic, shape scalars and exact int64 stores.
#![cfg_attr(target_arch="nvptx64",no_std,feature(abi_ptx,stdarch_nvptx,asm_experimental_arch))]
#[cfg(target_arch="nvptx64")]
mod entry {
 use core::arch::nvptx::*;
 #[no_mangle]
 pub unsafe extern "ptx-kernel" fn fma_kernel(x:*const f32,y:*mut f32,n:u64) {
  let i=_block_idx_x() as u64*_block_dim_x() as u64+_thread_idx_x() as u64;
  if i<n {
   *y.add(i as usize)=gpu_model::f_fma(*x.add(i as usize*3),*x.add(i as usize*3+1),*x.add(i as usize*3+2));
  }
 }
 #[no_mangle]
 pub unsafe extern "ptx-kernel" fn bindings_kernel(shape:*const u64,scale:*mut f32,index:*mut i64,n:u64) {
  let i=_block_idx_x() as u64*_block_dim_x() as u64+_thread_idx_x() as u64;
  if i<n {
   *scale.add(i as usize)=gpu_model::f_attention_scale(*shape.add(i as usize));
   let out=gpu_model::GlobalOutI64::from_raw(index as u64,n);
   out.write(i,9007199254740993i64+i as i64,vstd::prelude::Tracked::assume_new());
  }
 }

 #[panic_handler] fn panic(_: &core::panic::PanicInfo)->! {unsafe {trap()}}
}
