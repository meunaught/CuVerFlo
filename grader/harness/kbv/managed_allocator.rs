//! Host-only CUDA allocation callbacks. No device arithmetic is supplied here.
use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static LIMIT: AtomicUsize = AtomicUsize::new(0);
static ERROR: AtomicI32 = AtomicI32::new(0);

unsafe extern "C" {
    fn cudaSetDevice(device: i32) -> i32;
    fn cudaMallocManaged(ptr: *mut *mut c_void, size: usize, flags: u32) -> i32;
    fn cudaFree(ptr: *mut c_void) -> i32;
    fn cudaDeviceSynchronize() -> i32;
}

fn checked(code: i32) -> bool {
    if code != 0 { let _ = ERROR.compare_exchange(0, code, Ordering::SeqCst, Ordering::SeqCst); }
    code == 0
}

#[unsafe(no_mangle)]
pub extern "C" fn kbv_managed_begin(limit: usize) -> i32 {
    if limit == 0 || LIVE.load(Ordering::SeqCst) != 0 { return -1; }
    LIMIT.store(limit, Ordering::SeqCst);
    PEAK.store(0, Ordering::SeqCst);
    ERROR.store(0, Ordering::SeqCst);
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kbv_managed_alloc(size: usize, device: i32, _stream: *mut c_void) -> *mut c_void {
    let old = match LIVE.fetch_update(Ordering::SeqCst, Ordering::SeqCst,
        |v| v.checked_add(size).filter(|&n| n <= LIMIT.load(Ordering::SeqCst))) {
        Ok(v) => v,
        Err(_) => return std::ptr::null_mut(),
    };
    let mut ptr = std::ptr::null_mut();
    if !checked(unsafe { cudaSetDevice(device) }) ||
       !checked(unsafe { cudaMallocManaged(&mut ptr, size, 1) }) {
        LIVE.fetch_sub(size, Ordering::SeqCst);
        return std::ptr::null_mut();
    }
    PEAK.fetch_max(old + size, Ordering::SeqCst);
    ptr
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kbv_managed_free(ptr: *mut c_void, size: usize, device: i32, _stream: *mut c_void) {
    // Pool destruction may follow work on other streams. Finish all device work
    // before releasing its backing pages; any failure invalidates the stage.
    if checked(unsafe { cudaSetDevice(device) }) &&
       checked(unsafe { cudaDeviceSynchronize() }) && checked(unsafe { cudaFree(ptr) }) {
        LIVE.fetch_sub(size, Ordering::SeqCst);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn kbv_managed_live() -> usize { LIVE.load(Ordering::SeqCst) }
#[unsafe(no_mangle)]
pub extern "C" fn kbv_managed_peak() -> usize { PEAK.load(Ordering::SeqCst) }
#[unsafe(no_mangle)]
pub extern "C" fn kbv_managed_error() -> i32 { ERROR.load(Ordering::SeqCst) }
