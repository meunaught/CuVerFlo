//! Host counterpart for the trusted numeric bindings regression.
#[no_mangle]
pub unsafe extern "C" fn kbv_fma(x:*const f32,y:*mut f32,n:u64) {
 for i in 0..n as usize {
  *y.add(i)=gpu_model::f_fma(*x.add(i*3),*x.add(i*3+1),*x.add(i*3+2));
 }
}
#[no_mangle]
pub unsafe extern "C" fn kbv_bindings(shape:*const u64,scale:*mut f32,n:u64) {
 for i in 0..n as usize { *scale.add(i)=gpu_model::f_attention_scale(*shape.add(i)); }
}
