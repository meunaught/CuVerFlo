//! Host side of the pinned-exponential self-test (tests/gpu/test_exp.py): y[i] = expf_pinned(x[i]).

/// # Safety
/// `x` and `y` point to `n` float32 values each.
#[no_mangle]
pub unsafe extern "C" fn kbv_exp(x: *const f32, y: *mut f32, n: u64) {
    for i in 0..n as usize {
        *y.add(i) = gpu_model::expf_pinned(*x.add(i));
    }
}
