#[no_mangle]
pub unsafe extern "C" fn kbv_tf32(x:*const f32,y:*mut f32,n:u64) {
 for i in 0..n as usize { *y.add(i)=gpu_model::f_round_tf32(*x.add(i)); }
}
