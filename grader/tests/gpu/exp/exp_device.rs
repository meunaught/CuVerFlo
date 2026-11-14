//! GPU self-test kernel for the pinned exponential (tests/gpu/test_exp.py): y[i] = expf_pinned(x[i]).
#![cfg_attr(target_arch = "nvptx64", no_std, feature(abi_ptx, stdarch_nvptx, asm_experimental_arch))]
#![allow(unused)]

#[cfg(target_arch = "nvptx64")]
mod entry {
    use core::arch::nvptx::*;

    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn exp_kernel(x: *const f32, y: *mut f32, n: u64) {
        let i = _block_idx_x() as u64 * _block_dim_x() as u64 + _thread_idx_x() as u64;
        if i < n {
            *y.add(i as usize) = gpu_model::expf_pinned(*x.add(i as usize));
        }
    }

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! {
        unsafe { trap() }
    }
}
