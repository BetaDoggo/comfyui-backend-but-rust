//! Thin CUDA runtime bindings (statically linked cudart) and RAII wrappers.
#![allow(non_camel_case_types)]

mod transfer;
pub mod profile;
use transfer::{check_range, check_rows};
use anyhow::Result;
use std::ffi::{c_void, CStr};
use std::os::raw::{c_char, c_int};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

pub type cudaStream_t = *mut c_void;
pub type cudaEvent_t = *mut c_void;

const H2D: c_int = 1;
const D2H: c_int = 2;
const D2D: c_int = 3;

extern "C" {
    fn gpu_set_scratch_allocator(alloc: Option<extern "C" fn(i64, cudaStream_t) -> *mut c_void>, free: Option<extern "C" fn(*mut c_void)>);
    fn cudaSetDevice(dev: c_int) -> c_int;
    fn cudaFree(p: *mut c_void) -> c_int;
    fn cudaMalloc(p: *mut *mut c_void, size: usize) -> c_int;
    fn cudaMallocAsync(p: *mut *mut c_void, size: usize, s: cudaStream_t) -> c_int;
    fn cudaFreeAsync(p: *mut c_void, s: cudaStream_t) -> c_int;
    fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, n: usize, kind: c_int, s: cudaStream_t) -> c_int;
    fn cudaMemcpy2DAsync(dst: *mut c_void, dpitch: usize, src: *const c_void, spitch: usize, width: usize,
        height: usize, kind: c_int, s: cudaStream_t) -> c_int;
    fn cudaHostAlloc(p: *mut *mut c_void, size: usize, flags: u32) -> c_int;
    fn cudaFreeHost(p: *mut c_void) -> c_int;
    fn cudaHostRegister(p: *mut c_void, size: usize, flags: u32) -> c_int;
    fn cudaHostUnregister(p: *mut c_void) -> c_int;
    fn cudaStreamCreateWithFlags(s: *mut cudaStream_t, flags: u32) -> c_int;
    fn cudaStreamDestroy(s: cudaStream_t) -> c_int;
    fn cudaStreamSynchronize(s: cudaStream_t) -> c_int;
    fn cudaStreamWaitEvent(s: cudaStream_t, e: cudaEvent_t, flags: u32) -> c_int;
    fn cudaEventCreateWithFlags(e: *mut cudaEvent_t, flags: u32) -> c_int;
    fn cudaEventDestroy(e: cudaEvent_t) -> c_int;
    fn cudaEventRecord(e: cudaEvent_t, s: cudaStream_t) -> c_int;
    fn cudaEventSynchronize(e: cudaEvent_t) -> c_int;
    fn cudaEventElapsedTime(ms: *mut f32, a: cudaEvent_t, b: cudaEvent_t) -> c_int;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    fn cudaGetErrorString(e: c_int) -> *const c_char;
    fn cudaDeviceGetDefaultMemPool(pool: *mut *mut c_void, dev: c_int) -> c_int;
    fn cudaMemPoolSetAttribute(pool: *mut c_void, attr: c_int, value: *mut c_void) -> c_int;
    fn cudaMemPoolTrimTo(pool: *mut c_void, keep: usize) -> c_int;
    fn cudaDeviceGetPCIBusId(id: *mut c_char, len: c_int, dev: c_int) -> c_int;
    fn cudaGetLastError() -> c_int;
    fn cudaDeviceSynchronize() -> c_int;
    fn cudaDeviceGetAttribute(value: *mut c_int, attr: c_int, dev: c_int) -> c_int;
}

/// cudaErrorMemoryAllocation
pub const OOM: c_int = 2;

/// A CUDA call that ran out of VRAM.
#[derive(Debug)]
pub struct OutOfMemory(pub String);

impl std::fmt::Display for OutOfMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for OutOfMemory {}

/// Whether `e` comes from running out of VRAM.
pub fn is_out_of_memory(e: &anyhow::Error) -> bool {
    e.downcast_ref::<OutOfMemory>().is_some()
}

/// The error for CUDA's code `e`: [`OutOfMemory`] when it is that.
pub(crate) fn error(e: c_int, message: String) -> anyhow::Error {
    if e == OOM { OutOfMemory(message).into() } else { anyhow::anyhow!(message) }
}

/// Device memory held by live [`DevBuf`]s: what comfy-aimdo calls its recorded usage.
static USAGE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Bytes of device memory held by live [`DevBuf`]s.
pub fn usage() -> usize {
    USAGE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Wait for all work on the device, every stream included.
pub fn device_sync() -> Result<()> {
    profile::wait(|| check(unsafe { cudaDeviceSynchronize() }, "cudaDeviceSynchronize"))
}

pub fn err_str(e: i32) -> String {
    unsafe {
        let p = cudaGetErrorString(e);
        if p.is_null() {
            format!("cuda error {e}")
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

#[inline]
pub fn check(e: i32, what: &str) -> Result<()> {
    if e != 0 {
        return Err(error(e, format!("{what}: {} ({e})", if e > 0 { err_str(e) } else { "kernel launcher error".to_string() })));
    }
    Ok(())
}

macro_rules! ck {
    ($e:expr) => {
        $crate::cuda::check(unsafe { $e }, stringify!($e))
    };
}

/// The current device's compute capability times ten: 75 for an RTX 20-series, whose kernels take other paths
/// ([`crate::ffi`]'s launchers check the same, in C).
pub fn device_cc() -> Result<i32> {
    let (mut major, mut minor) = (0, 0);
    ck!(cudaDeviceGetAttribute(&mut major, 75 /* cudaDevAttrComputeCapabilityMajor */, 0))?;
    ck!(cudaDeviceGetAttribute(&mut minor, 76 /* cudaDevAttrComputeCapabilityMinor */, 0))?;
    Ok(major * 10 + minor)
}

fn use_fp16_shortcuts(requested: Option<bool>, cc: i32) -> bool {
    requested.unwrap_or(cc == 75)
}

/// Configure the process-wide GEMM path at startup, including for CLI tools without a Generator.
/// Always write both states so that a previous generator cannot leave shortcuts enabled.
pub fn configure_fp16_shortcuts(requested: Option<bool>) -> Result<bool> {
    let cc = device_cc()?;
    let enabled = use_fp16_shortcuts(requested, cc);
    if unsafe { crate::ffi::gpu_set_fp16_shortcuts(i32::from(enabled)) } != 0 {
        anyhow::bail!("--fp16-shortcuts requires Volta or Turing tensor cores (got sm_{cc})");
    }
    eprintln!("FP16 shortcuts: {} (sm_{cc}, {})", if enabled { "on" } else { "off" }, if requested.is_some() { "explicit" } else { "default" });
    Ok(enabled)
}

#[test]
fn fp16_shortcuts_default_only_on_turing() {
    for cc in [61, 70, 72, 75, 80, 86, 89, 90, 120, 121] {
        assert_eq!(use_fp16_shortcuts(None, cc), cc == 75);
        assert!(!use_fp16_shortcuts(Some(false), cc));
    }
    // Explicit enablement still goes through the kernel's capability check.
    assert!(use_fp16_shortcuts(Some(true), 70));
    assert!(use_fp16_shortcuts(Some(true), 75));
}

pub fn init(device: i32) -> Result<()> {
    ck!(cudaSetDevice(device))?;
    // Keep freed stream-ordered allocations cached in the pool (fast reuse between steps).
    let mut pool = std::ptr::null_mut();
    ck!(cudaDeviceGetDefaultMemPool(&mut pool, device))?;
    let mut thresh: u64 = u64::MAX;
    const RELEASE_THRESHOLD: c_int = 4;
    ck!(cudaMemPoolSetAttribute(pool, RELEASE_THRESHOLD, &mut thresh as *mut u64 as *mut c_void))?;
    unsafe { gpu_set_scratch_allocator(Some(scratch_alloc), Some(scratch_free)) };
    Ok(())
}

/// The kernel library's scratch (a Turing convolution's fp16 copy of its inputs, as large as they are) through
/// [`DevBuf`], so under the VRAM policy it makes room by freeing model weights; see `scratch_alloc` in common.cuh.
/// The C side gets the device pointer and gives it back to free it; the buffer itself waits here for that.
static SCRATCH: std::sync::Mutex<Vec<(usize, Box<DevBuf>)>> = std::sync::Mutex::new(Vec::new());

extern "C" fn scratch_alloc(bytes: i64, s: cudaStream_t) -> *mut c_void {
    // a panic must not unwind into C
    std::panic::catch_unwind(|| -> Option<*mut c_void> {
        let b = Box::new(DevBuf::alloc_async(bytes as usize, &*Stream::borrowed(s)).ok()?);
        let p = b.ptr();
        (*SCRATCH.lock().ok()?).push((p as usize, b));
        Some(p)
    })
    .ok()
    .flatten()
    .unwrap_or(std::ptr::null_mut())
}

extern "C" fn scratch_free(p: *mut c_void) {
    if !p.is_null() {
        if let Ok(mut live) = SCRATCH.lock() {
            if let Some(i) = live.iter().position(|&(q, _)| q == p as usize) {
                drop(live.swap_remove(i));
            }
        }
    }
}

/// Return cached-but-unused stream-ordered allocations to the driver so free memory is accurate.
pub fn trim_pool() -> Result<()> {
    let mut pool = std::ptr::null_mut();
    ck!(cudaDeviceGetDefaultMemPool(&mut pool, 0))?;
    ck!(cudaMemPoolTrimTo(pool, 0))
}

#[repr(C)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

// NVML is nvml.dll on Windows and the driver's libnvidia-ml.so elsewhere
#[cfg(windows)]
#[link(name = "nvml")]
extern "C" {
    fn nvmlInit_v2() -> c_int;
    fn nvmlDeviceGetHandleByPciBusId_v2(id: *const c_char, dev: *mut *mut c_void) -> c_int;
    fn nvmlDeviceGetMemoryInfo(dev: *mut c_void, mem: *mut NvmlMemory) -> c_int;
}
#[cfg(not(windows))]
#[link(name = "nvidia-ml")]
extern "C" {
    fn nvmlInit_v2() -> c_int;
    fn nvmlDeviceGetHandleByPciBusId_v2(id: *const c_char, dev: *mut *mut c_void) -> c_int;
    fn nvmlDeviceGetMemoryInfo(dev: *mut c_void, mem: *mut NvmlMemory) -> c_int;
}

/// NVML handle of CUDA device 0 (matched by PCI bus id), if NVML is usable.
fn nvml_device() -> Option<usize> {
    static DEV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *DEV.get_or_init(|| unsafe {
        if nvmlInit_v2() != 0 {
            return None;
        }
        let mut id = [0 as c_char; 64];
        if cudaDeviceGetPCIBusId(id.as_mut_ptr(), id.len() as c_int, 0) != 0 {
            return None;
        }
        let mut dev = std::ptr::null_mut();
        (nvmlDeviceGetHandleByPciBusId_v2(id.as_ptr(), &mut dev) == 0).then_some(dev as usize)
    })
}

extern "C" {
    fn gpu_wddm_budget(budget: *mut u64, usage: *mut u64) -> c_int;
}

/// VRAM this process can still use without the OS paging it out.
///
/// On Windows (WDDM) cudaMemGetInfo ignores other processes and NVML's device-wide figure counts
/// memory WDDM has already paged out, so the DXCore per-process budget is preferred (as ComfyUI's
/// aimdo does): budget - current usage. Falls back to NVML, then CUDA; never above CUDA's figure.
pub fn device_free() -> Result<usize> {
    let (cuda_free, _) = mem_info()?;
    let (mut budget, mut usage) = (0u64, 0u64);
    static LOGGED: std::sync::Once = std::sync::Once::new();
    if unsafe { gpu_wddm_budget(&mut budget, &mut usage) } == 0 && budget > 0 {
        LOGGED.call_once(|| eprintln!("VRAM accounting: DXCore process budget ({} MB budget, {} MB in use)",
            budget >> 20, usage >> 20));
        return Ok(cuda_free.min(budget.saturating_sub(usage) as usize));
    }
    LOGGED.call_once(|| eprintln!("VRAM accounting: {}", if nvml_device().is_some() { "NVML" } else { "CUDA" }));
    if let Some(free) = nvml_free() {
        return Ok(cuda_free.min(free));
    }
    Ok(cuda_free)
}

/// Device-wide free memory from NVML, if NVML is usable.
pub fn nvml_free() -> Option<usize> {
    let dev = nvml_device()?;
    let mut m = NvmlMemory { total: 0, free: 0, used: 0 };
    (unsafe { nvmlDeviceGetMemoryInfo(dev as *mut c_void, &mut m) } == 0).then_some(m.free as usize)
}

/// This process's DXCore local memory budget, if DXCore answers.
pub fn wddm_budget() -> Option<usize> {
    let (mut budget, mut usage) = (0u64, 0u64);
    (unsafe { gpu_wddm_budget(&mut budget, &mut usage) } == 0 && budget > 0).then_some(budget as usize)
}

pub fn mem_info() -> Result<(usize, usize)> {
    let (mut f, mut t) = (0usize, 0usize);
    ck!(cudaMemGetInfo(&mut f, &mut t))?;
    Ok((f, t))
}

// ---------------------------------------------------------------------------------------------

pub struct Stream(pub cudaStream_t);
unsafe impl Send for Stream {}
impl Stream {
    pub fn new() -> Result<Self> {
        let mut s = std::ptr::null_mut();
        ck!(cudaStreamCreateWithFlags(&mut s, 1))?; // non-blocking
        stream_users().insert(s as usize, StreamUsers { live: true, bufs: 0 });
        Ok(Stream(s))
    }
    pub fn sync(&self) -> Result<()> {
        profile::wait(|| ck!(cudaStreamSynchronize(self.0)))
    }
    pub fn wait(&self, e: &Event) -> Result<()> {
        ck!(cudaStreamWaitEvent(self.0, e.0, 0))
    }
    pub fn raw(&self) -> *mut c_void {
        self.0
    }
    /// A stream the kernel library hands over for one call. It isn't owned: dropping the value destroys nothing,
    /// where dropping a `Stream` made from a handle directly would destroy the caller's stream.
    pub fn borrowed(raw: cudaStream_t) -> std::mem::ManuallyDrop<Self> {
        std::mem::ManuallyDrop::new(Stream(raw))
    }
}
/// The [`Stream`]s that have stream-ordered [`DevBuf`]s, and how many each has.
fn stream_users() -> std::sync::MutexGuard<'static, std::collections::HashMap<usize, StreamUsers>> {
    static USERS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<usize, StreamUsers>>> =
        std::sync::OnceLock::new();
    USERS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
        .lock().unwrap_or_else(|e| e.into_inner())
}

struct StreamUsers {
    /// The `Stream` itself still exists.
    live: bool,
    /// Stream-ordered buffers not freed yet.
    bufs: usize,
}

impl Drop for Stream {
    fn drop(&mut self) {
        // A buffer allocated on the stream can outlive it (a model's stream drops before its contexts do): the stream
        // then stays until that buffer is freed on it. cudaFreeAsync on a destroyed stream is undefined, and the Linux
        // driver crashes on it.
        let destroy = {
            let mut users = stream_users();
            match users.get_mut(&(self.0 as usize)) {
                Some(u) if u.bufs > 0 => {
                    u.live = false;
                    false
                }
                Some(_) => {
                    users.remove(&(self.0 as usize));
                    true
                }
                None => true,
            }
        };
        if destroy {
            unsafe { cudaStreamDestroy(self.0) };
        }
    }
}

pub struct Event(pub cudaEvent_t);
unsafe impl Send for Event {}
unsafe impl Sync for Event {}
impl Event {
    /// Synchronization-only event (no timing).
    pub fn new() -> Result<Self> {
        let mut e = std::ptr::null_mut();
        ck!(cudaEventCreateWithFlags(&mut e, 2))?; // disable timing
        Ok(Event(e))
    }
    /// A second event recorded right after `first`, for another thread to wait on.
    pub fn new_like(_first: &Event, s: &Stream) -> Result<Self> {
        let e = Self::new()?;
        e.record(s)?;
        Ok(e)
    }

    pub fn timing() -> Result<Self> {
        let mut e = std::ptr::null_mut();
        ck!(cudaEventCreateWithFlags(&mut e, 0))?;
        Ok(Event(e))
    }
    pub fn record(&self, s: &Stream) -> Result<()> {
        ck!(cudaEventRecord(self.0, s.0))
    }
    pub fn sync(&self) -> Result<()> {
        profile::wait(|| ck!(cudaEventSynchronize(self.0)))
    }
    pub fn elapsed_ms(&self, since: &Event) -> Result<f32> {
        let mut ms = 0f32;
        ck!(cudaEventElapsedTime(&mut ms, since.0, self.0))?;
        Ok(ms)
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        unsafe { cudaEventDestroy(self.0) };
    }
}

// ---------------------------------------------------------------------------------------------

/// Device memory. `stream` is null for cudaMalloc'd (long-lived) buffers, otherwise the stream the
/// stream-ordered allocation is freed on.
pub struct DevBuf {
    ptr: *mut c_void,
    size: usize,
    stream: cudaStream_t,
}
unsafe impl Send for DevBuf {}

impl DevBuf {
    pub fn alloc(size: usize) -> Result<Self> {
        if crate::comfy_memory::enabled() {
            return crate::comfy_memory::alloc(size, None);
        }
        Self::alloc_raw(size, None)
    }
    pub fn alloc_async(size: usize, s: &Stream) -> Result<Self> {
        if crate::comfy_memory::enabled() {
            return crate::comfy_memory::alloc(size, Some(s));
        }
        Self::alloc_raw(size, Some(s))
    }
    /// cudaMalloc, or cudaMallocAsync on `s`, with no memory policy in between.
    pub(crate) fn alloc_raw(size: usize, s: Option<&Stream>) -> Result<Self> {
        Self::try_alloc_raw(size, s).map_err(|e| error(e, format!("{} of {} MB: {} ({e})",
            if s.is_some() { "cudaMallocAsync" } else { "cudaMalloc" }, size >> 20, err_str(e))))
    }
    /// As [`Self::alloc_raw`], returning the CUDA error so an out-of-memory can be retried.
    pub(crate) fn try_alloc_raw(size: usize, s: Option<&Stream>) -> std::result::Result<Self, c_int> {
        let mut p = std::ptr::null_mut();
        let stream = s.map_or(std::ptr::null_mut(), |s| s.0);
        let e = unsafe { if s.is_some() { cudaMallocAsync(&mut p, size.max(1), stream) } else { cudaMalloc(&mut p, size.max(1)) } };
        if e != 0 {
            unsafe { cudaGetLastError() };
            return Err(e);
        }
        let previous = USAGE.fetch_add(size, Ordering::Relaxed);
        profile::allocated(previous + size);
        if let Some(u) = stream_users().get_mut(&(stream as usize)) {
            u.bufs += 1;
        }
        Ok(DevBuf { ptr: p, size, stream })
    }
    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }
    pub fn at(&self, byte_off: usize) -> *mut c_void {
        assert!(byte_off <= self.size);
        unsafe { (self.ptr as *mut u8).add(byte_off) as *mut c_void }
    }
    pub fn size(&self) -> usize {
        self.size
    }
    /// The caller may reuse the host slice when this returns, including registered memory.
    pub fn upload(&self, off: usize, src: &[u8], s: &Stream) -> Result<()> {
        check_range(off, src.len(), self.size)?;
        profile::copy(ck!(cudaMemcpyAsync(self.at(off), src.as_ptr() as *const c_void, src.len(), H2D, s.0)), H2D, src.len())?;
        s.sync()
    }
    /// From a host buffer kept alive until the copy finishes on `s`.
    pub fn upload_pinned(&self, off: usize, src: &PinnedBuf, at: usize, len: usize, s: &Stream) -> Result<()> {
        check_range(off, len, self.size)?;
        check_range(at, len, src.size)?;
        src.transfer(s, || {
            let p = unsafe { src.ptr().add(at) };
            profile::copy(ck!(cudaMemcpyAsync(self.at(off), p as *const c_void, len, H2D, s.0)), H2D, len)
        })
    }
    /// Copy into a host buffer. Subsequent safe host access and transfers wait for the copy.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn download_pinned(&self, off: usize, dst: &PinnedBuf, at: usize, len: usize, s: &Stream) -> Result<()> {
        check_range(off, len, self.size)?;
        check_range(at, len, dst.size)?;
        dst.transfer(s, || {
            let p = unsafe { dst.ptr().add(at) };
            profile::copy(ck!(cudaMemcpyAsync(p as *mut c_void, self.at(off), len, D2H, s.0)), D2H, len)
        })
    }
    /// Copy packed host rows into pitched device storage. All strides and offsets are bytes.
    pub(crate) fn upload_rows(&self, off: usize, pitch: usize, src: &PinnedBuf, at: usize, width: usize, rows: usize, s: &Stream) -> Result<()> {
        check_rows(off, pitch, width, rows, self.size)?;
        check_rows(at, width, width, rows, src.size)?;
        if width == 0 || rows == 0 {
            return Ok(());
        }
        // SAFETY: both spans are checked and transfer fences host access until the copy finishes.
        src.transfer(s, || unsafe { memcpy_2d_h2d(self.at(off), pitch, src.ptr().add(at), width, width, rows, s) })
    }

    /// Pack pitched device rows into contiguous host storage.
    pub(crate) fn download_rows(&self, off: usize, pitch: usize, dst: &PinnedBuf, at: usize, width: usize, rows: usize, s: &Stream) -> Result<()> {
        check_rows(off, pitch, width, rows, self.size)?;
        check_rows(at, width, width, rows, dst.size)?;
        if width == 0 || rows == 0 {
            return Ok(());
        }
        // SAFETY: both spans are checked and transfer fences host access until the copy finishes.
        dst.transfer(s, || unsafe { memcpy_2d_d2h(dst.ptr().add(at), width, self.at(off), pitch, width, rows, s) })
    }

    pub fn download(&self, off: usize, dst: &mut [u8], s: &Stream) -> Result<()> {
        check_range(off, dst.len(), self.size)?;
        profile::copy(ck!(cudaMemcpyAsync(dst.as_mut_ptr() as *mut c_void, self.at(off), dst.len(), D2H, s.0)), D2H, dst.len())?;
        s.sync()
    }
}
impl Drop for DevBuf {
    fn drop(&mut self) {
        USAGE.fetch_sub(self.size, std::sync::atomic::Ordering::Relaxed);
        unsafe {
            if self.stream.is_null() {
                cudaFree(self.ptr);
            } else {
                cudaFreeAsync(self.ptr, self.stream);
                let last = {
                    let mut users = stream_users();
                    match users.get_mut(&(self.stream as usize)) {
                        Some(u) => {
                            u.bufs -= 1;
                            u.bufs == 0 && !u.live && users.remove(&(self.stream as usize)).is_some()
                        }
                        None => false,
                    }
                };
                if last {
                    cudaStreamDestroy(self.stream);
                }
            }
        }
    }
}

/// Host to device, issued on `s`.
///
/// # Safety
/// `src` must point to `n` readable bytes that stay alive and unchanged until `s` has run the copy.
pub unsafe fn memcpy_h2d(dst: *mut c_void, src: *const u8, n: usize, s: &Stream) -> Result<()> {
    profile::copy(ck!(cudaMemcpyAsync(dst, src as *const c_void, n, H2D, s.0)), H2D, n)
}
#[allow(clippy::not_unsafe_ptr_arg_deref)] // device addresses: a bad one is a CUDA error or a wrong result, not host UB
pub fn memcpy_d2d(dst: *mut c_void, src: *const c_void, n: usize, s: &Stream) -> Result<()> {
    ck!(cudaMemcpyAsync(dst, src, n, D2D, s.0))
}
#[allow(clippy::not_unsafe_ptr_arg_deref)] // device addresses: a bad one is a CUDA error or a wrong result, not host UB
pub fn memcpy_2d_d2d(dst: *mut c_void, dpitch: usize, src: *const c_void, spitch: usize, width: usize,
    height: usize, s: &Stream) -> Result<()> {
    ck!(cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, D2D, s.0))
}
/// Rows of device memory to page-locked host memory. Issued on `s`: the rows are there once it is synchronized.
///
/// # Safety
/// `dst` must point to `height` rows of `dpitch` writable bytes, which nothing else reads or writes until `s` has run
/// the copy.
pub unsafe fn memcpy_2d_d2h(dst: *mut u8, dpitch: usize, src: *const c_void, spitch: usize, width: usize, height: usize, s: &Stream) -> Result<()> {
    profile::copy(ck!(cudaMemcpy2DAsync(dst as *mut c_void, dpitch, src, spitch, width, height, D2H, s.0)), D2H, width.saturating_mul(height))
}

/// Rows of page-locked host memory to device memory, issued on `s`.
///
/// # Safety
/// `src` must point to `height` rows of `spitch` readable bytes that stay alive and unchanged until `s` has run the copy.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub unsafe fn memcpy_2d_h2d(dst: *mut c_void, dpitch: usize, src: *const u8, spitch: usize, width: usize, height: usize, s: &Stream) -> Result<()> {
    profile::copy(ck!(cudaMemcpy2DAsync(dst, dpitch, src as *const c_void, spitch, width, height, H2D, s.0)), H2D, width.saturating_mul(height))
}

// The CLI and server configure this once, before any worker can pin RAM.
// A file registration can span multiple units and outlive the set that used
// it. Capped processes use bounded transfer buffers instead of registering files.
static PIN_LIMIT: OnceLock<Option<usize>> = OnceLock::new();
struct PinUsage {
    used: usize,
    peak: usize,
}
static PIN_USAGE: Mutex<PinUsage> = Mutex::new(PinUsage { used: 0, peak: 0 });

/// Process-wide limit, in MiB. Call before allocating any transfer buffers or registering mappings.
pub fn set_max_pinned_ram(mib: usize) -> Result<()> {
    let bytes = mib.checked_mul(1 << 20).ok_or_else(|| anyhow::anyhow!("--max-pinned-ram {mib} MiB is too large"))?;
    anyhow::ensure!(*PIN_LIMIT.get_or_init(|| Some(bytes)) == Some(bytes),
        "--max-pinned-ram must be set once before loading models");
    eprintln!("Pinned host RAM limit: {mib} MiB for this process");
    Ok(())
}

/// Current and peak bytes reserved for CUDA host allocations, rounded up to pages.
pub fn pinned_usage() -> (usize, usize) {
    let usage = PIN_USAGE.lock().unwrap();
    (usage.used, usage.peak)
}

pub(crate) fn pinned_remaining() -> Option<usize> {
    PIN_LIMIT.get_or_init(|| None).map(|cap| cap.saturating_sub(pinned_usage().0))
}

/// Charge before entering CUDA, including when several loader threads allocate at once.
struct PinCharge(usize);

impl PinCharge {
    fn reserve(size: usize) -> Option<Self> {
        let bytes = size.max(1).checked_next_multiple_of(4096)?;
        let cap = PIN_LIMIT.get_or_init(|| None).unwrap_or(usize::MAX);
        let mut usage = PIN_USAGE.lock().unwrap();
        usage.used = usage.used.checked_add(bytes).filter(|&next| next <= cap)?;
        usage.peak = usage.peak.max(usage.used);
        Some(Self(bytes))
    }
}

impl Drop for PinCharge {
    fn drop(&mut self) {
        PIN_USAGE.lock().unwrap().used -= self.0;
    }
}

/// Host transfer buffer. Page-locked by default. A required buffer over the configured
/// budget uses ordinary host RAM, so its CUDA transfers may block the issuing thread.
/// Optional caches use [`Self::try_pinned`] and skip the copy when there is no room.
pub struct PinnedBuf {
    ptr: *mut u8,
    size: usize,
    backing: HostBacking,
    pending: Mutex<Option<Event>>,
}

enum HostBacking {
    Locked { _charge: PinCharge },
    Pageable { _bytes: Vec<u8> },
}
unsafe impl Send for PinnedBuf {}
unsafe impl Sync for PinnedBuf {}
impl PinnedBuf {
    pub fn alloc(size: usize) -> Result<Self> {
        if let Some(buf) = Self::try_pinned(size)? {
            return Ok(buf);
        }
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            eprintln!("Pinned host RAM budget exhausted. Using pageable transfer buffers as needed.");
        }
        Self::pageable(size)
    }

    fn pageable(size: usize) -> Result<Self> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size)?;
        bytes.resize(size, 0);
        Ok(Self { ptr: bytes.as_mut_ptr(), size, pending: Mutex::new(None), backing: HostBacking::Pageable { _bytes: bytes } })
    }

    pub(crate) fn try_pinned(size: usize) -> Result<Option<Self>> {
        anyhow::ensure!(size <= isize::MAX as usize, "host buffer too large");
        let Some(charge) = PinCharge::reserve(size) else { return Ok(None) };
        let mut p = std::ptr::null_mut();
        ck!(cudaHostAlloc(&mut p, size.max(1), 0))?;
        // cudaHostAlloc gives us uninitialized storage. Safe host slices must be readable
        // even when the caller has only filled part of the buffer.
        unsafe { p.cast::<u8>().write_bytes(0, size) };
        Ok(Some(Self { ptr: p as *mut u8, size, pending: Mutex::new(None), backing: HostBacking::Locked { _charge: charge } }))
    }

    // Keep transfers ordered even when the host budget makes this a Vec.
    // Record the fence before handing ownership back to the caller.
    fn transfer(&self, stream: &Stream, issue: impl FnOnce() -> Result<()>) -> Result<()> {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(event) = pending.as_ref() {
            stream.wait(event)?;
        } else {
            *pending = Some(Event::new()?);
        }
        issue()?;
        if let Err(e) = pending.as_ref().unwrap().record(stream) {
            stream.sync()?;
            return Err(e);
        }
        Ok(())
    }

    fn wait_for_transfers(&self) -> Result<std::sync::MutexGuard<'_, Option<Event>>> {
        let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(event) = pending.as_ref() {
            event.sync()?;
        }
        Ok(pending)
    }

    pub(crate) fn copy_to(&self, off: usize, dst: &mut [u8]) -> Result<()> {
        self.with_bytes(off, dst.len(), |bytes| dst.copy_from_slice(bytes))
    }

    pub(crate) fn with_bytes(&self, off: usize, len: usize, read: impl FnOnce(&[u8])) -> Result<()> {
        check_range(off, len, self.size)?;
        // Keep the lock across the read so another stream cannot begin a download.
        let _guard = self.wait_for_transfers()?;
        read(unsafe { std::slice::from_raw_parts(self.ptr.add(off), len) });
        Ok(())
    }

    pub fn is_pinned(&self) -> bool {
        matches!(self.backing, HostBacking::Locked { .. })
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        drop(self.wait_for_transfers().expect("host transfer failed"));
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size) }
    }
    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }
    pub fn size(&self) -> usize {
        self.size
    }
}
impl Drop for PinnedBuf {
    fn drop(&mut self) {
        drop(self.wait_for_transfers());
        if self.is_pinned() {
            unsafe { cudaFreeHost(self.ptr as *mut c_void) };
        }
    }
}

/// Weights that stay the same once loaded: in VRAM, or parked in page-locked RAM while something else needs the room.
/// The copy in RAM is made the first time they are parked and kept, so parking them again only frees the VRAM.
pub struct Weights {
    dev: Option<DevBuf>,
    host: Option<PinnedBuf>,
}

impl Weights {
    pub fn new(b: DevBuf) -> Self {
        Weights { dev: Some(b), host: None }
    }
    fn dev(&self) -> &DevBuf {
        self.dev.as_ref().expect("weights used while parked in RAM")
    }
    pub fn at(&self, byte_off: usize) -> *mut c_void {
        self.dev().at(byte_off)
    }
    pub fn size(&self) -> usize {
        self.dev.as_ref().map(DevBuf::size).or(self.host.as_ref().map(PinnedBuf::size)).unwrap_or(0)
    }
    pub fn parked(&self) -> bool {
        self.dev.is_none()
    }
    /// Out of VRAM. Work on `s` that reads the weights finishes first.
    pub fn park(&mut self, s: &Stream) -> Result<()> {
        let Some(d) = &self.dev else { return Ok(()) };
        if self.host.is_none() {
            let h = PinnedBuf::alloc(d.size())?;
            d.download_pinned(0, &h, 0, d.size(), s)?;
            self.host = Some(h);
        }
        s.sync()?;
        self.dev = None;
        Ok(())
    }
    /// Put `bytes` in place of the weights, wherever they are.
    pub fn rewrite(&mut self, bytes: &[u8], s: &Stream) -> Result<()> {
        check_range(0, bytes.len(), self.size())?;
        // a park or a restore may still be copying
        s.sync()?;
        if let Some(h) = &mut self.host {
            h.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
        }
        match &self.dev {
            Some(d) => d.upload(0, bytes, s),
            None => Ok(()),
        }
    }
    /// Back into VRAM. The copy is issued on `s`, which everything that reads the weights runs on.
    pub fn restore(&mut self, s: &Stream) -> Result<()> {
        if let (None, Some(h)) = (&self.dev, &self.host) {
            let d = DevBuf::alloc(h.size())?;
            d.upload_pinned(0, h, 0, h.size(), s)?;
            self.dev = Some(d);
        }
        Ok(())
    }
}

impl Drop for Weights {
    fn drop(&mut self) {
        // a restore may still be copying from the RAM about to be freed
        if self.dev.is_some() && self.host.is_some() {
            let _ = device_sync();
        }
    }
}

/// Page-lock `len` bytes at `ptr` where they are, so copies from them to the device need no staging. With `read_only`
/// the device only reads them, which a read-only file mapping needs. Returns the CUDA error when the driver refuses.
pub fn host_register(ptr: *const u8, len: usize, read_only: bool) -> std::result::Result<(), c_int> {
    if pinned_remaining().is_some() {
        return Err(OOM);
    }
    const READ_ONLY: u32 = 8;
    let e = unsafe { cudaHostRegister(ptr as *mut c_void, len, if read_only { READ_ONLY } else { 0 }) };
    if e != 0 {
        unsafe { cudaGetLastError() };
        return Err(e);
    }
    Ok(())
}

/// Undo [`host_register`]. Copies from the range must be finished.
pub fn host_unregister(ptr: *const u8) {
    unsafe { cudaHostUnregister(ptr as *mut c_void) };
}

#[cfg(test)]
mod transfer_tests {
    use super::*;

    #[test]
    fn packed_rows_cross_streams_without_touching_padding() -> Result<()> {
        init(0)?;
        let (write, read) = (Stream::new()?, Stream::new()?);
        let dev = DevBuf::alloc(12)?;
        for mut host in [PinnedBuf::alloc(7)?, PinnedBuf::pageable(7)?] {
            dev.upload(0, &[0; 12], &write)?;
            host.as_mut_slice().copy_from_slice(&[99, 1, 2, 3, 4, 5, 6]);
            assert!(dev.upload_rows(3, 4, &host, 1, 2, 3, &write).is_err());
            assert!(dev.download_rows(2, 4, &host, 2, 2, 3, &read).is_err());
            dev.upload_rows(2, 4, &host, 1, 2, 3, &write)?;
            dev.download_rows(2, 4, &host, 0, 2, 3, &read)?;
            assert_eq!(host.as_mut_slice(), &[1, 2, 3, 4, 5, 6, 6]);
            let mut bytes = [0; 12];
            dev.download(0, &mut bytes, &read)?;
            assert_eq!(bytes, [0, 0, 1, 2, 0, 0, 3, 4, 0, 0, 5, 6]);
        }
        Ok(())
    }

    #[test]
    fn host_storage_can_be_reused_immediately_after_borrowed_and_fenced_copies() -> Result<()> {
        init(0)?;
        let (write, read) = (Stream::new()?, Stream::new()?);
        let dev = DevBuf::alloc(65537)?;
        for len in [65535, 65536, 65537] {
            let mut src = vec![53; len];
            dev.upload(0, &src, &write)?;
            src.fill(0);
            dev.download(0, &mut src, &read)?;
            assert!(src.iter().all(|&v| v == 53));
            for mut host in [PinnedBuf::alloc(len)?, PinnedBuf::pageable(len)?] {
                assert!(host.as_mut_slice().iter().all(|&v| v == 0));
                assert!(host.copy_to(1, &mut src).is_err());
                host.as_mut_slice().fill(97);
                dev.upload_pinned(0, &host, 0, len, &write)?;
                host.as_mut_slice().fill(0);
                dev.download_pinned(0, &host, 0, len, &read)?;
                host.copy_to(0, &mut src)?;
                assert!(src.iter().all(|&v| v == 97));
                assert!(host.as_mut_slice().iter().all(|&v| v == 97));
                dev.upload_pinned(0, &host, 0, len, &write)?;
                src.fill(0);
                drop(host);
                dev.download(0, &mut src, &read)?;
                assert!(src.iter().all(|&v| v == 97));
            }
        }
        Ok(())
    }
}
