//! GPU self-test kernels for the pinned transcendentals and the square-root binding (tests/gpu/test_pinned.py):
//! y[i] = f(x[i]) for f selected by `which` (0 log, 1 log1p, 2 expm1, 3 tanh, 4 erf, 5 sqrt, 6 exp).
#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx, stdarch_nvptx, asm_experimental_arch))]
#![allow(unused)]

#[cfg(target_arch = "nvptx64")]
mod entry {
    use core::arch::nvptx::*;

    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn pinned_kernel(x: *const f32, y: *mut f32, n: u64, which: u32) {
        let i = _block_idx_x() as u64 * _block_dim_x() as u64 + _thread_idx_x() as u64;
        if i < n {
            let v = *x.add(i as usize);
            *y.add(i as usize) = match which {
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

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! {
        unsafe { trap() }
    }
}
