//! Host side of the pinned-transcendental self-test (tests/gpu/test_pinned.py): y[i] = f(x[i]).

/// # Safety
/// `x` and `y` point to `n` float32 values each; `which` as in pinned_device.rs.
#[no_mangle]
pub unsafe extern "C" fn kbv_pinned(x: *const f32, y: *mut f32, n: u64, which: u32) {
    for i in 0..n as usize {
        let v = *x.add(i);
        *y.add(i) = match which {
            0 => gpu_model::logf_pinned(v),
            1 => gpu_model::log1pf_pinned(v),
            2 => gpu_model::expm1f_pinned(v),
            3 => gpu_model::tanhf_pinned(v),
            4 => gpu_model::erff_pinned(v),
            5 => gpu_model::f_sqrt(v),
            _ => gpu_model::expf_pinned(v),
        };
    }
}
