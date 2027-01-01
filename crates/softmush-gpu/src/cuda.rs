//! Dynamic CUDA/cuBLAS backend (`softmush_cuda.dll` / `libsoftmush_cuda.so`) resolving all 39
//! required `sm_cuda_*` C ABI exports from `cuda_backend/softmush_cuda.h` without calling the CUDA
//! runtime during [`CudaBackend::load`].
#![allow(unsafe_code)]

use std::ffi::{c_char, c_void};
use std::mem::size_of;
use std::path::Path;
use std::ptr::{null, null_mut};
use std::sync::Arc;

use crate::dynlib::{candidate_library_paths, DynLib};
use crate::types::{
    ActivationKind, BackendDeviceInfo, BackendKind, BinaryOpKind, ComputeBackend, Device, GateKind,
    GpuError, GpuResult,
};

/// C status code: success (`SM_CUDA_OK`).
pub const SM_CUDA_OK: i32 = 0;
/// C status code: no CUDA device (`SM_CUDA_ERR_NO_DEVICE`).
pub const SM_CUDA_ERR_NO_DEVICE: i32 = -4;

/// All 39 required C ABI symbols from `softmush_cuda.dll` / `libsoftmush_cuda.so`.
pub const CUDA_REQUIRED_SYMBOLS: [&str; 39] = [
    // Device info & lifecycle (6)
    "sm_cuda_device_info",
    "sm_cuda_malloc",
    "sm_cuda_free",
    "sm_cuda_htod",
    "sm_cuda_dtoh",
    "sm_cuda_sync",
    // Persistent context & pinned/async memory (9)
    "sm_cuda_ctx_create",
    "sm_cuda_ctx_destroy",
    "sm_cuda_ctx_cublas_handle",
    "sm_cuda_ctx_compute_stream",
    "sm_cuda_ctx_copy_stream",
    "sm_cuda_host_alloc",
    "sm_cuda_host_free",
    "sm_cuda_dtod",
    "sm_cuda_memset_zero",
    // CUDA Graph capture & replay (4)
    "sm_cuda_graph_begin_capture",
    "sm_cuda_graph_end_capture",
    "sm_cuda_graph_launch",
    "sm_cuda_graph_destroy",
    // FP8 (1)
    "sm_cuda_fp8_quant_dequant_f32",
    // Dense GEMM (2)
    "sm_cuda_gemm_f32",
    "sm_cuda_gemm_bf16_tc",
    // Softmax & normalization (4)
    "sm_cuda_softmax_f32",
    "sm_cuda_log_softmax_f32",
    "sm_cuda_layernorm_f32",
    "sm_cuda_rmsnorm_f32",
    // Activations & elementwise (2)
    "sm_cuda_activation_f32",
    "sm_cuda_binary_op_f32",
    // Device precision, embeddings, backward & optimizers (11)
    "sm_cuda_f32_to_bf16",
    "sm_cuda_bf16_to_f32",
    "sm_cuda_embedding_fwd_f32",
    "sm_cuda_embedding_bwd_f32",
    "sm_cuda_layernorm_bwd_f32",
    "sm_cuda_rmsnorm_bwd_f32",
    "sm_cuda_activation_bwd_f32",
    "sm_cuda_softmax_bwd_f32",
    "sm_cuda_gated_mul_fwd_f32",
    "sm_cuda_gated_mul_bwd_f32",
    "sm_cuda_adamw_step_f32",
];

/// Raw C ABI device info structure matching `SmCudaDeviceInfo` in `softmush_cuda.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SmCudaDeviceInfo {
    /// Queried CUDA device index.
    pub device_index: i32,
    /// Total CUDA device count.
    pub device_count: i32,
    /// Compute capability major version (e.g. `8` for `sm_86`/`sm_89`).
    pub compute_major: i32,
    /// Compute capability minor version (e.g. `6` or `9`).
    pub compute_minor: i32,
    /// Number of streaming multiprocessors.
    pub multiprocessor_count: i32,
    /// Currently free VRAM in bytes.
    pub free_vram_bytes: u64,
    /// Total VRAM in bytes.
    pub total_vram_bytes: u64,
    /// NUL-terminated ASCII device name buffer.
    pub name: [c_char; 256],
}

impl Default for SmCudaDeviceInfo {
    fn default() -> Self {
        Self {
            device_index: 0,
            device_count: 0,
            compute_major: 0,
            compute_minor: 0,
            multiprocessor_count: 0,
            free_vram_bytes: 0,
            total_vram_bytes: 0,
            name: [0; 256],
        }
    }
}

impl SmCudaDeviceInfo {
    /// Decodes the NUL-terminated `name` field into a UTF-8 `String`.
    pub fn name_string(&self) -> String {
        let bytes: Vec<u8> = self
            .name
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8)
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

// ---------------------------------------------------------------------------
// C ABI function pointer signatures (verbatim match with softmush_cuda.h)
// ---------------------------------------------------------------------------

type FnCudaDeviceInfo = unsafe extern "C" fn(i32, *mut SmCudaDeviceInfo) -> i32;
type FnCudaMalloc = unsafe extern "C" fn(usize, *mut *mut c_void) -> i32;
type FnCudaFree = unsafe extern "C" fn(*mut c_void) -> i32;
type FnCudaHtod = unsafe extern "C" fn(*mut c_void, *const c_void, usize, *mut c_void) -> i32;
type FnCudaDtoh = unsafe extern "C" fn(*mut c_void, *const c_void, usize, *mut c_void) -> i32;
type FnCudaSync = unsafe extern "C" fn(*mut c_void) -> i32;

type FnCudaCtxCreate = unsafe extern "C" fn(i32, *mut *mut c_void) -> i32;
type FnCudaCtxDestroy = unsafe extern "C" fn(*mut c_void) -> i32;
type FnCudaCtxGetter = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type FnCudaHostAlloc = unsafe extern "C" fn(usize, *mut *mut c_void) -> i32;
type FnCudaHostFree = unsafe extern "C" fn(*mut c_void) -> i32;
type FnCudaDtod = unsafe extern "C" fn(*mut c_void, *const c_void, usize, *mut c_void) -> i32;
type FnCudaMemsetZero = unsafe extern "C" fn(*mut c_void, usize, *mut c_void) -> i32;

type FnCudaGraphBeginCapture = unsafe extern "C" fn(*mut c_void) -> i32;
type FnCudaGraphEndCapture = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
type FnCudaGraphLaunch = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type FnCudaGraphDestroy = unsafe extern "C" fn(*mut c_void) -> i32;

type FnCudaFp8QuantDequant =
    unsafe extern "C" fn(*const f32, *mut f32, i32, f32, *mut c_void) -> i32;
type FnCudaGemmF32 = unsafe extern "C" fn(
    *const f32,
    *const f32,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    f32,
    *mut c_void,
    *mut c_void,
) -> i32;
type FnCudaGemmBf16Tc = unsafe extern "C" fn(
    *const u16,
    *const u16,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    *mut c_void,
    *mut c_void,
) -> i32;
type FnCudaGemmBf16OutBf16 = unsafe extern "C" fn(
    *const u16,
    *const u16,
    *mut u16,
    i32,
    i32,
    i32,
    i32,
    i32,
    *mut c_void,
    *mut c_void,
) -> i32;
type FnCudaSoftmax = unsafe extern "C" fn(*const f32, *mut f32, i32, i32, *mut c_void) -> i32;
type FnCudaLayerNorm = unsafe extern "C" fn(
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    i32,
    i32,
    f32,
    *mut c_void,
) -> i32;
type FnCudaRmsNorm =
    unsafe extern "C" fn(*const f32, *const f32, *mut f32, i32, i32, f32, *mut c_void) -> i32;
type FnCudaActivation = unsafe extern "C" fn(*const f32, *mut f32, i32, i32, *mut c_void) -> i32;
type FnCudaBinaryOp =
    unsafe extern "C" fn(*const f32, *const f32, *mut f32, i32, i32, *mut c_void) -> i32;

type FnCudaF32ToBf16 = unsafe extern "C" fn(*const f32, *mut u16, i32, *mut c_void) -> i32;
type FnCudaBf16ToF32 = unsafe extern "C" fn(*const u16, *mut f32, i32, *mut c_void) -> i32;
type FnCudaEmbeddingFwd =
    unsafe extern "C" fn(*const f32, *const i64, *mut f32, i32, i32, i32, *mut c_void) -> i32;
type FnCudaEmbeddingBwd =
    unsafe extern "C" fn(*const f32, *const i64, *mut f32, i32, i32, i32, *mut c_void) -> i32;
type FnCudaLayerNormBwd = unsafe extern "C" fn(
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    *mut f32,
    *mut f32,
    i32,
    i32,
    f32,
    *mut c_void,
) -> i32;
type FnCudaRmsNormBwd = unsafe extern "C" fn(
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    *mut f32,
    i32,
    i32,
    f32,
    *mut c_void,
) -> i32;
type FnCudaActivationBwd =
    unsafe extern "C" fn(*const f32, *const f32, *mut f32, i32, i32, *mut c_void) -> i32;
type FnCudaSoftmaxBwd =
    unsafe extern "C" fn(*const f32, *const f32, *mut f32, i32, i32, *mut c_void) -> i32;
type FnCudaGatedMulFwd =
    unsafe extern "C" fn(*const f32, *const f32, *mut f32, i32, i32, *mut c_void) -> i32;
type FnCudaGatedMulBwd = unsafe extern "C" fn(
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    *mut f32,
    i32,
    i32,
    *mut c_void,
) -> i32;
type FnCudaAdamwStep = unsafe extern "C" fn(
    *mut f32,
    *const f32,
    *mut f32,
    *mut f32,
    i32,
    f32,
    f32,
    f32,
    f32,
    f32,
    i32,
    *mut c_void,
) -> i32;

#[derive(Clone, Copy)]
struct CudaSymbols {
    device_info: FnCudaDeviceInfo,
    malloc: FnCudaMalloc,
    free: FnCudaFree,
    htod: FnCudaHtod,
    dtoh: FnCudaDtoh,
    sync: FnCudaSync,
    ctx_create: FnCudaCtxCreate,
    ctx_destroy: FnCudaCtxDestroy,
    ctx_cublas_handle: FnCudaCtxGetter,
    ctx_compute_stream: FnCudaCtxGetter,
    ctx_copy_stream: FnCudaCtxGetter,
    host_alloc: FnCudaHostAlloc,
    host_free: FnCudaHostFree,
    dtod: FnCudaDtod,
    memset_zero: FnCudaMemsetZero,
    graph_begin_capture: FnCudaGraphBeginCapture,
    graph_end_capture: FnCudaGraphEndCapture,
    graph_launch: FnCudaGraphLaunch,
    graph_destroy: FnCudaGraphDestroy,
    fp8_quant_dequant_f32: FnCudaFp8QuantDequant,
    gemm_f32: FnCudaGemmF32,
    gemm_bf16_tc: FnCudaGemmBf16Tc,
    gemm_bf16_out_bf16: Option<FnCudaGemmBf16OutBf16>,
    softmax_f32: FnCudaSoftmax,
    log_softmax_f32: FnCudaSoftmax,
    layernorm_f32: FnCudaLayerNorm,
    rmsnorm_f32: FnCudaRmsNorm,
    activation_f32: FnCudaActivation,
    binary_op_f32: FnCudaBinaryOp,
    f32_to_bf16: FnCudaF32ToBf16,
    bf16_to_f32: FnCudaBf16ToF32,
    embedding_fwd_f32: FnCudaEmbeddingFwd,
    embedding_bwd_f32: FnCudaEmbeddingBwd,
    layernorm_bwd_f32: FnCudaLayerNormBwd,
    rmsnorm_bwd_f32: FnCudaRmsNormBwd,
    activation_bwd_f32: FnCudaActivationBwd,
    softmax_bwd_f32: FnCudaSoftmaxBwd,
    gated_mul_fwd_f32: FnCudaGatedMulFwd,
    gated_mul_bwd_f32: FnCudaGatedMulBwd,
    adamw_step_f32: FnCudaAdamwStep,
}

impl CudaSymbols {
    fn resolve_all(lib: &DynLib) -> GpuResult<Self> {
        let bk = BackendKind::Cuda;
        // SAFETY: Every symbol name and function pointer type matches `cuda_backend/softmush_cuda.h`
        // verbatim. Resolving symbols via `GetProcAddress`/`dlsym` is strictly CPU-only and does
        // not invoke any CUDA runtime routine.
        unsafe {
            Ok(Self {
                device_info: lib.resolve(bk, "sm_cuda_device_info")?,
                malloc: lib.resolve(bk, "sm_cuda_malloc")?,
                free: lib.resolve(bk, "sm_cuda_free")?,
                htod: lib.resolve(bk, "sm_cuda_htod")?,
                dtoh: lib.resolve(bk, "sm_cuda_dtoh")?,
                sync: lib.resolve(bk, "sm_cuda_sync")?,
                ctx_create: lib.resolve(bk, "sm_cuda_ctx_create")?,
                ctx_destroy: lib.resolve(bk, "sm_cuda_ctx_destroy")?,
                ctx_cublas_handle: lib.resolve(bk, "sm_cuda_ctx_cublas_handle")?,
                ctx_compute_stream: lib.resolve(bk, "sm_cuda_ctx_compute_stream")?,
                ctx_copy_stream: lib.resolve(bk, "sm_cuda_ctx_copy_stream")?,
                host_alloc: lib.resolve(bk, "sm_cuda_host_alloc")?,
                host_free: lib.resolve(bk, "sm_cuda_host_free")?,
                dtod: lib.resolve(bk, "sm_cuda_dtod")?,
                memset_zero: lib.resolve(bk, "sm_cuda_memset_zero")?,
                graph_begin_capture: lib.resolve(bk, "sm_cuda_graph_begin_capture")?,
                graph_end_capture: lib.resolve(bk, "sm_cuda_graph_end_capture")?,
                graph_launch: lib.resolve(bk, "sm_cuda_graph_launch")?,
                graph_destroy: lib.resolve(bk, "sm_cuda_graph_destroy")?,
                fp8_quant_dequant_f32: lib.resolve(bk, "sm_cuda_fp8_quant_dequant_f32")?,
                gemm_f32: lib.resolve(bk, "sm_cuda_gemm_f32")?,
                gemm_bf16_tc: lib.resolve(bk, "sm_cuda_gemm_bf16_tc")?,
                gemm_bf16_out_bf16: lib.resolve(bk, "sm_cuda_gemm_bf16_out_bf16").ok(),
                softmax_f32: lib.resolve(bk, "sm_cuda_softmax_f32")?,
                log_softmax_f32: lib.resolve(bk, "sm_cuda_log_softmax_f32")?,
                layernorm_f32: lib.resolve(bk, "sm_cuda_layernorm_f32")?,
                rmsnorm_f32: lib.resolve(bk, "sm_cuda_rmsnorm_f32")?,
                activation_f32: lib.resolve(bk, "sm_cuda_activation_f32")?,
                binary_op_f32: lib.resolve(bk, "sm_cuda_binary_op_f32")?,
                f32_to_bf16: lib.resolve(bk, "sm_cuda_f32_to_bf16")?,
                bf16_to_f32: lib.resolve(bk, "sm_cuda_bf16_to_f32")?,
                embedding_fwd_f32: lib.resolve(bk, "sm_cuda_embedding_fwd_f32")?,
                embedding_bwd_f32: lib.resolve(bk, "sm_cuda_embedding_bwd_f32")?,
                layernorm_bwd_f32: lib.resolve(bk, "sm_cuda_layernorm_bwd_f32")?,
                rmsnorm_bwd_f32: lib.resolve(bk, "sm_cuda_rmsnorm_bwd_f32")?,
                activation_bwd_f32: lib.resolve(bk, "sm_cuda_activation_bwd_f32")?,
                softmax_bwd_f32: lib.resolve(bk, "sm_cuda_softmax_bwd_f32")?,
                gated_mul_fwd_f32: lib.resolve(bk, "sm_cuda_gated_mul_fwd_f32")?,
                gated_mul_bwd_f32: lib.resolve(bk, "sm_cuda_gated_mul_bwd_f32")?,
                adamw_step_f32: lib.resolve(bk, "sm_cuda_adamw_step_f32")?,
            })
        }
    }
}

fn check_rc(op: &'static str, rc: i32) -> GpuResult<()> {
    if rc == SM_CUDA_OK {
        Ok(())
    } else if rc == SM_CUDA_ERR_NO_DEVICE {
        Err(GpuError::NoDevice {
            backend: BackendKind::Cuda,
            detail: format!("{op} returned SM_CUDA_ERR_NO_DEVICE ({rc})"),
        })
    } else {
        Err(GpuError::BackendStatus {
            backend: BackendKind::Cuda,
            op,
            code: rc,
        })
    }
}

fn to_i32(name: &str, v: usize) -> GpuResult<i32> {
    if v == 0 {
        return Err(GpuError::InvalidArgument(format!("{name} must be > 0")));
    }
    i32::try_from(v).map_err(|_| GpuError::InvalidArgument(format!("{name}={v} overflows i32")))
}

fn check_len(name: &str, got: usize, expected: usize) -> GpuResult<()> {
    if got != expected {
        return Err(GpuError::InvalidArgument(format!(
            "{name} length mismatch: got {got}, expected {expected}"
        )));
    }
    Ok(())
}

fn check_dev_bytes(name: &str, addr: DeviceAddr, required_bytes: usize) -> GpuResult<()> {
    if required_bytes == 0 {
        return Ok(());
    }
    if addr.ptr.is_null() {
        return Err(GpuError::InvalidArgument(format!(
            "{name} device pointer is null for {required_bytes} bytes"
        )));
    }
    if addr.capacity_bytes < required_bytes {
        return Err(GpuError::InvalidArgument(format!(
            "{name} device buffer too small: capacity {} < required {required_bytes}",
            addr.capacity_bytes
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Opaque crate-internal handles (keep vram.rs 100% safe)
// ---------------------------------------------------------------------------

/// Bounds-checked opaque CUDA device allocation handle (crate-internal so callers stay 100% safe).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DeviceAddr {
    ptr: *mut c_void,
    capacity_bytes: usize,
}

// SAFETY: CUDA device pointers are opaque virtual device addresses transferable across host threads.
unsafe impl Send for DeviceAddr {}
// SAFETY: Shared references to `DeviceAddr` only copy the address value; stream ordering is
// enforced by `CudaContext`.
unsafe impl Sync for DeviceAddr {}

impl DeviceAddr {
    /// Returns a null 0-byte device address.
    #[inline]
    pub(crate) const fn null() -> Self {
        Self {
            ptr: null_mut(),
            capacity_bytes: 0,
        }
    }


    /// Returns a bounds-checked sub-view starting at `byte_offset` with length `len_bytes`.
    pub(crate) fn sub_slice(self, byte_offset: usize, len_bytes: usize) -> GpuResult<Self> {
        let end = byte_offset
            .checked_add(len_bytes)
            .ok_or_else(|| GpuError::InvalidArgument("device sub_slice offset overflow".into()))?;
        if end > self.capacity_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "device sub_slice [{byte_offset}..{end}] exceeds capacity {}",
                self.capacity_bytes
            )));
        }
        if len_bytes == 0 {
            return Ok(Self::null());
        }
        // SAFETY: `byte_offset < capacity_bytes` within a single CUDA allocation; `wrapping_add`
        // performs byte-granular pointer arithmetic without dereferencing device memory.
        let sub_ptr = unsafe { self.ptr.cast::<u8>().add(byte_offset).cast::<c_void>() };
        Ok(Self {
            ptr: sub_ptr,
            capacity_bytes: len_bytes,
        })
    }

    #[inline]
    fn as_const<T>(self) -> *const T {
        self.ptr.cast()
    }

    #[inline]
    fn as_mut<T>(self) -> *mut T {
        self.ptr.cast()
    }
}

/// Opaque handle to a persistent `SmCudaContext` created by `sm_cuda_ctx_create`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RawCtx(*mut c_void);
// SAFETY: CUDA contexts/streams/cuBLAS handles are opaque thread-safe handles managed by `CudaContext`.
unsafe impl Send for RawCtx {}
unsafe impl Sync for RawCtx {}

/// Opaque handle to a `cudaStream_t`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RawStream(*mut c_void);
// SAFETY: `cudaStream_t` is an opaque CUDA handle safe to send/share across host threads.
unsafe impl Send for RawStream {}
unsafe impl Sync for RawStream {}

/// Opaque handle to a `cublasHandle_t`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RawCublas(*mut c_void);
// SAFETY: `cublasHandle_t` is an opaque handle synchronized through `CudaContext`.
unsafe impl Send for RawCublas {}
unsafe impl Sync for RawCublas {}

/// Opaque handle to an instantiated `cudaGraphExec_t`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RawGraphExec(*mut c_void);
// SAFETY: `cudaGraphExec_t` is an opaque handle managed by `CudaGraph`.
unsafe impl Send for RawGraphExec {}
unsafe impl Sync for RawGraphExec {}

/// RAII page-locked (pinned) host memory buffer allocated via `sm_cuda_host_alloc` and released via
/// `sm_cuda_host_free`. Enables asynchronous DMA transfers on `copy_stream`.
pub struct CudaPinnedBuf {
    backend: CudaBackend,
    ptr: *mut u8,
    len: usize,
}

// SAFETY: `CudaPinnedBuf` owns a unique portable pinned host allocation (`cudaHostAllocPortable`)
// and exposes exclusive `&mut [u8]` access via `&mut self`.
unsafe impl Send for CudaPinnedBuf {}
unsafe impl Sync for CudaPinnedBuf {}

impl std::fmt::Debug for CudaPinnedBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaPinnedBuf")
            .field("len", &self.len)
            .field("allocated", &(!self.ptr.is_null()))
            .finish()
    }
}

impl CudaPinnedBuf {
    /// Allocates `bytes` of portable page-locked host memory (`sm_cuda_host_alloc`) and zero-fills it.
    pub fn alloc(backend: CudaBackend, bytes: usize) -> GpuResult<Self> {
        let mut raw: *mut c_void = null_mut();
        // SAFETY: `raw` is a valid stack slot; `sm_cuda_host_alloc` writes a pinned pointer or NULL.
        let rc = unsafe { (backend.syms().host_alloc)(bytes, &mut raw) };
        check_rc("sm_cuda_host_alloc", rc)?;
        let ptr = raw.cast::<u8>();
        if bytes > 0 && !ptr.is_null() {
            // SAFETY: `ptr` is a freshly allocated writable host buffer of `bytes` bytes.
            unsafe {
                std::ptr::write_bytes(ptr, 0, bytes);
            }
        }
        Ok(Self {
            backend,
            ptr,
            len: bytes,
        })
    }

    /// Length of the pinned buffer in bytes.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the buffer has zero length.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns an immutable byte slice view of the pinned host buffer.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 || self.ptr.is_null() {
            &[]
        } else {
            // SAFETY: `self.ptr` is valid and initialized for `self.len` bytes.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    /// Returns a mutable byte slice view of the pinned host buffer.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 || self.ptr.is_null() {
            &mut []
        } else {
            // SAFETY: `self.ptr` is uniquely owned and writable for `self.len` bytes.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    #[inline]
    pub(crate) fn as_const_void(&self) -> *const c_void {
        self.ptr.cast()
    }

    #[inline]
    pub(crate) fn as_mut_void(&mut self) -> *mut c_void {
        self.ptr.cast()
    }
}

impl Drop for CudaPinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `sm_cuda_host_alloc` and is freed exactly once.
            unsafe {
                let _ = (self.backend.syms().host_free)(self.ptr.cast());
            }
            self.ptr = null_mut();
        }
    }
}

/// RAII GPU device buffer allocated via `sm_cuda_malloc` and released via `sm_cuda_free`.
pub struct CudaDeviceBuf<'a> {
    backend: &'a CudaBackend,
    ptr: *mut c_void,
    bytes: usize,
}

impl<'a> CudaDeviceBuf<'a> {
    /// Allocates `bytes` of device memory via `sm_cuda_malloc`.
    pub fn alloc(backend: &'a CudaBackend, bytes: usize) -> GpuResult<Self> {
        let mut ptr: *mut c_void = null_mut();
        // SAFETY: `out_ptr` is a valid aligned stack pointer; `sm_cuda_malloc` writes a device
        // pointer (or NULL when `bytes == 0`) and returns a status code.
        let rc = unsafe { (backend.syms().malloc)(bytes, &mut ptr) };
        check_rc("sm_cuda_malloc", rc)?;
        Ok(Self {
            backend,
            ptr,
            bytes,
        })
    }

    /// Allocates and uploads a host slice `src` via `sm_cuda_malloc` + `sm_cuda_htod`.
    pub fn from_slice<T>(backend: &'a CudaBackend, src: &[T]) -> GpuResult<Self> {
        let bytes = std::mem::size_of_val(src);
        let buf = Self::alloc(backend, bytes)?;
        if bytes > 0 {
            buf.upload(src)?;
        }
        Ok(buf)
    }

    /// Copies `src` from host memory to this device buffer via `sm_cuda_htod`.
    pub fn upload<T>(&self, src: &[T]) -> GpuResult<()> {
        let bytes = std::mem::size_of_val(src);
        if bytes > self.bytes {
            return Err(GpuError::InvalidArgument(format!(
                "CudaDeviceBuf::upload overflow: {bytes} > {}",
                self.bytes
            )));
        }
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: `self.ptr` owns at least `bytes` device bytes and `src` is readable for `bytes`.
        let rc =
            unsafe { (self.backend.syms().htod)(self.ptr, src.as_ptr().cast(), bytes, null_mut()) };
        check_rc("sm_cuda_htod", rc)
    }

    /// Copies `dst.len() * size_of::<T>()` bytes from this device buffer into `dst` via `sm_cuda_dtoh`.
    pub fn download<T>(&self, dst: &mut [T]) -> GpuResult<()> {
        let bytes = std::mem::size_of_val(dst);
        if bytes > self.bytes {
            return Err(GpuError::InvalidArgument(format!(
                "CudaDeviceBuf::download overflow: {bytes} > {}",
                self.bytes
            )));
        }
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: `dst` is writable for `bytes` host bytes and `self.ptr` owns at least `bytes` device bytes.
        let rc = unsafe {
            (self.backend.syms().dtoh)(dst.as_mut_ptr().cast(), self.ptr, bytes, null_mut())
        };
        check_rc("sm_cuda_dtoh", rc)
    }

    /// Returns the raw typed const device pointer.
    #[inline]
    pub fn as_ptr<T>(&self) -> *const T {
        self.ptr.cast()
    }

    /// Returns the raw typed mutable device pointer.
    #[inline]
    pub fn as_mut_ptr<T>(&self) -> *mut T {
        self.ptr.cast()
    }
}

impl Drop for CudaDeviceBuf<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `sm_cuda_malloc` and is freed exactly once here.
            unsafe {
                let _ = (self.backend.syms().free)(self.ptr);
            }
            self.ptr = null_mut();
        }
    }
}

struct CudaLibInner {
    lib: DynLib,
    syms: CudaSymbols,
}

/// Dynamically loaded SoftMush CUDA/cuBLAS backend (`softmush_cuda.dll` / `libsoftmush_cuda.so`).
///
/// Loading via [`CudaBackend::load`] or [`CudaBackend::load_from_path`] is **100% CPU-only** and
/// resolves all **47/47** required `sm_cuda_*` symbols without invoking any CUDA runtime function.
#[derive(Clone)]
pub struct CudaBackend {
    inner: Arc<CudaLibInner>,
    device_index: usize,
}

impl std::fmt::Debug for CudaBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaBackend")
            .field("device_index", &self.device_index)
            .field("library_path", &self.inner.lib.path())
            .field("symbols_resolved", &CUDA_REQUIRED_SYMBOLS.len())
            .field(
                "has_bf16_out_bf16",
                &self.inner.syms.gemm_bf16_out_bf16.is_some(),
            )
            .finish()
    }
}

impl CudaBackend {
    #[inline]
    fn syms(&self) -> &CudaSymbols {
        &self.inner.syms
    }

    /// Searches standard workspace/system locations for `softmush_cuda.dll` / `libsoftmush_cuda.so`
    /// and resolves all 47 required C ABI symbols without initializing CUDA.
    pub fn load(device_index: usize) -> GpuResult<Self> {
        let candidates =
            candidate_library_paths("SOFTMUSH_CUDA_LIB", "cuda_backend", "softmush_cuda");
        let lib = DynLib::open_first(BackendKind::Cuda, &candidates)?;
        let syms = CudaSymbols::resolve_all(&lib)?;
        Ok(Self {
            inner: Arc::new(CudaLibInner { lib, syms }),
            device_index,
        })
    }

    /// Loads `softmush_cuda` from an explicit path and resolves all 47 required symbols without
    /// initializing CUDA.
    pub fn load_from_path(path: impl AsRef<Path>, device_index: usize) -> GpuResult<Self> {
        let lib = DynLib::open(BackendKind::Cuda, path.as_ref())?;
        let syms = CudaSymbols::resolve_all(&lib)?;
        Ok(Self {
            inner: Arc::new(CudaLibInner { lib, syms }),
            device_index,
        })
    }

    /// Path of the loaded CUDA backend library.
    #[inline]
    pub fn library_path(&self) -> &Path {
        self.inner.lib.path()
    }

    /// Number of required C ABI symbols resolved (`47`).
    #[inline]
    pub const fn symbol_count(&self) -> usize {
        CUDA_REQUIRED_SYMBOLS.len()
    }

    /// Returns `true` if the optional `sm_cuda_gemm_bf16_out_bf16` export is also present in the DLL.
    #[inline]
    pub fn has_gemm_bf16_out_bf16(&self) -> bool {
        self.inner.syms.gemm_bf16_out_bf16.is_some()
    }

    /// Returns the configured CUDA device index.
    #[inline]
    pub const fn device_index(&self) -> usize {
        self.device_index
    }

    /// Synchronizes the default CUDA stream (`sm_cuda_sync(NULL)`).
    pub fn sync(&self) -> GpuResult<()> {
        // SAFETY: `NULL` selects the default CUDA stream per `softmush_cuda.h`.
        let rc = unsafe { (self.syms().sync)(null_mut()) };
        check_rc("sm_cuda_sync", rc)
    }

    /// Queries raw [`SmCudaDeviceInfo`] from the CUDA runtime (`sm_cuda_device_info`).
    ///
    /// Note: touches the CUDA driver/runtime; do not call while GPU access is locked.
    pub fn device_info_raw(&self) -> GpuResult<SmCudaDeviceInfo> {
        let idx = i32::try_from(self.device_index)
            .map_err(|_| GpuError::InvalidArgument("device_index overflows i32".into()))?;
        let mut info = SmCudaDeviceInfo::default();
        // SAFETY: `info` is an aligned writable `SmCudaDeviceInfo` struct.
        let rc = unsafe { (self.syms().device_info)(idx, &mut info) };
        check_rc("sm_cuda_device_info", rc)?;
        Ok(info)
    }

    /// Runs cuBLAS BF16 Tensor Core GEMM (`CUDA_R_16BF` inputs, `CUDA_R_32F` output/accumulation):
    /// `C[m, n] = op(A)[m, k] @ op(B)[k, n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_tc(
        &self,
        a: &[u16],
        b: &[u16],
        c: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        trans_a: bool,
        trans_b: bool,
    ) -> GpuResult<()> {
        let mi = to_i32("m", m)?;
        let ki = to_i32("k", k)?;
        let ni = to_i32("n", n)?;
        check_len("a", a.len(), m * k)?;
        check_len("b", b.len(), k * n)?;
        check_len("c", c.len(), m * n)?;

        let d_a = CudaDeviceBuf::from_slice(self, a)?;
        let d_b = CudaDeviceBuf::from_slice(self, b)?;
        let d_c = CudaDeviceBuf::alloc(self, m * n * size_of::<f32>())?;
        // SAFETY: all device buffers have exact validated byte sizes matching `(m, k, n)`.
        let rc = unsafe {
            (self.syms().gemm_bf16_tc)(
                d_a.as_ptr(),
                d_b.as_ptr(),
                d_c.as_mut_ptr(),
                mi,
                ki,
                ni,
                i32::from(trans_a),
                i32::from(trans_b),
                null_mut(),
                null_mut(),
            )
        };
        check_rc("sm_cuda_gemm_bf16_tc", rc)?;
        self.sync()?;
        d_c.download(c)
    }

    /// Runs optional cuBLAS BF16 Tensor Core GEMM writing BF16 directly (`sm_cuda_gemm_bf16_out_bf16`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_out_bf16(
        &self,
        a: &[u16],
        b: &[u16],
        c: &mut [u16],
        m: usize,
        k: usize,
        n: usize,
        trans_a: bool,
        trans_b: bool,
    ) -> GpuResult<()> {
        let func = self
            .syms()
            .gemm_bf16_out_bf16
            .ok_or(GpuError::SymbolNotFound {
                backend: BackendKind::Cuda,
                symbol: "sm_cuda_gemm_bf16_out_bf16",
            })?;
        let mi = to_i32("m", m)?;
        let ki = to_i32("k", k)?;
        let ni = to_i32("n", n)?;
        check_len("a", a.len(), m * k)?;
        check_len("b", b.len(), k * n)?;
        check_len("c", c.len(), m * n)?;

        let d_a = CudaDeviceBuf::from_slice(self, a)?;
        let d_b = CudaDeviceBuf::from_slice(self, b)?;
        let d_c = CudaDeviceBuf::alloc(self, m * n * size_of::<u16>())?;
        // SAFETY: all device buffers have exact validated byte sizes matching `(m, k, n)`.
        let rc = unsafe {
            func(
                d_a.as_ptr(),
                d_b.as_ptr(),
                d_c.as_mut_ptr(),
                mi,
                ki,
                ni,
                i32::from(trans_a),
                i32::from(trans_b),
                null_mut(),
                null_mut(),
            )
        };
        check_rc("sm_cuda_gemm_bf16_out_bf16", rc)?;
        self.sync()?;
        d_c.download(c)
    }

    // -----------------------------------------------------------------------
    // Crate-internal safe wrappers over all 39 (+ optional) device symbols
    // -----------------------------------------------------------------------

    pub(crate) fn raw_ctx_create(
        &self,
        device_index: usize,
    ) -> GpuResult<(RawCtx, RawCublas, RawStream, RawStream)> {
        let idx = i32::try_from(device_index)
            .map_err(|_| GpuError::InvalidArgument("device_index overflows i32".into()))?;
        let mut ctx_ptr: *mut c_void = null_mut();
        // SAFETY: `ctx_ptr` is a valid aligned stack slot for `sm_cuda_ctx_create`.
        let rc = unsafe { (self.syms().ctx_create)(idx, &mut ctx_ptr) };
        check_rc("sm_cuda_ctx_create", rc)?;
        if ctx_ptr.is_null() {
            return Err(GpuError::Runtime(
                "sm_cuda_ctx_create returned OK with NULL context".into(),
            ));
        }
        // SAFETY: `ctx_ptr` is a live context handle created by `sm_cuda_ctx_create`.
        let (cublas, compute_stream, copy_stream) = unsafe {
            (
                (self.syms().ctx_cublas_handle)(ctx_ptr),
                (self.syms().ctx_compute_stream)(ctx_ptr),
                (self.syms().ctx_copy_stream)(ctx_ptr),
            )
        };
        Ok((
            RawCtx(ctx_ptr),
            RawCublas(cublas),
            RawStream(compute_stream),
            RawStream(copy_stream),
        ))
    }

    pub(crate) fn raw_ctx_destroy(&self, ctx: RawCtx) -> GpuResult<()> {
        if ctx.0.is_null() {
            return Ok(());
        }
        // SAFETY: `ctx.0` was created by `sm_cuda_ctx_create` and is destroyed exactly once.
        let rc = unsafe { (self.syms().ctx_destroy)(ctx.0) };
        check_rc("sm_cuda_ctx_destroy", rc)
    }

    pub(crate) fn raw_malloc(&self, bytes: usize) -> GpuResult<DeviceAddr> {
        if bytes == 0 {
            return Ok(DeviceAddr::null());
        }
        let mut ptr: *mut c_void = null_mut();
        // SAFETY: `ptr` is a valid stack pointer; `sm_cuda_malloc` allocates `bytes` in VRAM.
        let rc = unsafe { (self.syms().malloc)(bytes, &mut ptr) };
        check_rc("sm_cuda_malloc", rc)?;
        Ok(DeviceAddr {
            ptr,
            capacity_bytes: bytes,
        })
    }

    pub(crate) fn raw_free(&self, addr: DeviceAddr) -> GpuResult<()> {
        if addr.ptr.is_null() {
            return Ok(());
        }
        // SAFETY: `addr.ptr` was allocated by `sm_cuda_malloc` and is owned by caller.
        let rc = unsafe { (self.syms().free)(addr.ptr) };
        check_rc("sm_cuda_free", rc)
    }

    pub(crate) fn raw_sync_stream(&self, stream: RawStream) -> GpuResult<()> {
        // SAFETY: `stream.0` is NULL or a live `cudaStream_t` owned by `CudaContext`.
        let rc = unsafe { (self.syms().sync)(stream.0) };
        check_rc("sm_cuda_sync", rc)
    }

    pub(crate) fn raw_htod_slice<T>(
        &self,
        dst: DeviceAddr,
        src: &[T],
        stream: RawStream,
    ) -> GpuResult<()> {
        let bytes = std::mem::size_of_val(src);
        check_dev_bytes("htod dst", dst, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: `dst` has >= `bytes` capacity and `src` is readable for `bytes`.
        let rc = unsafe { (self.syms().htod)(dst.ptr, src.as_ptr().cast(), bytes, stream.0) };
        check_rc("sm_cuda_htod", rc)
    }

    pub(crate) fn raw_dtoh_slice<T>(
        &self,
        dst: &mut [T],
        src: DeviceAddr,
        stream: RawStream,
    ) -> GpuResult<()> {
        let bytes = std::mem::size_of_val(dst);
        check_dev_bytes("dtoh src", src, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: `dst` is writable for `bytes` and `src` has >= `bytes` capacity.
        let rc = unsafe { (self.syms().dtoh)(dst.as_mut_ptr().cast(), src.ptr, bytes, stream.0) };
        check_rc("sm_cuda_dtoh", rc)
    }

    pub(crate) fn raw_htod_pinned(
        &self,
        dst: DeviceAddr,
        src: &CudaPinnedBuf,
        bytes: usize,
        stream: RawStream,
    ) -> GpuResult<()> {
        if bytes > src.len() {
            return Err(GpuError::InvalidArgument(format!(
                "htod_pinned bytes ({bytes}) exceeds pinned buffer len ({})",
                src.len()
            )));
        }
        check_dev_bytes("htod_pinned dst", dst, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: `dst` has >= `bytes` VRAM and `src` is pinned host memory readable for `bytes`.
        let rc = unsafe { (self.syms().htod)(dst.ptr, src.as_const_void(), bytes, stream.0) };
        check_rc("sm_cuda_htod", rc)
    }

    pub(crate) fn raw_dtoh_pinned(
        &self,
        dst: &mut CudaPinnedBuf,
        src: DeviceAddr,
        bytes: usize,
        stream: RawStream,
    ) -> GpuResult<()> {
        if bytes > dst.len() {
            return Err(GpuError::InvalidArgument(format!(
                "dtoh_pinned bytes ({bytes}) exceeds pinned buffer len ({})",
                dst.len()
            )));
        }
        check_dev_bytes("dtoh_pinned src", src, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: `dst` is pinned host memory writable for `bytes` and `src` has >= `bytes` VRAM.
        let rc = unsafe { (self.syms().dtoh)(dst.as_mut_void(), src.ptr, bytes, stream.0) };
        check_rc("sm_cuda_dtoh", rc)
    }

    pub(crate) fn raw_dtod(
        &self,
        dst: DeviceAddr,
        src: DeviceAddr,
        bytes: usize,
        stream: RawStream,
    ) -> GpuResult<()> {
        check_dev_bytes("dtod dst", dst, bytes)?;
        check_dev_bytes("dtod src", src, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: `dst` and `src` each have >= `bytes` device memory.
        let rc = unsafe { (self.syms().dtod)(dst.ptr, src.ptr, bytes, stream.0) };
        check_rc("sm_cuda_dtod", rc)
    }

    pub(crate) fn raw_memset_zero(
        &self,
        dst: DeviceAddr,
        bytes: usize,
        stream: RawStream,
    ) -> GpuResult<()> {
        check_dev_bytes("memset_zero dst", dst, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: `dst` has >= `bytes` device memory.
        let rc = unsafe { (self.syms().memset_zero)(dst.ptr, bytes, stream.0) };
        check_rc("sm_cuda_memset_zero", rc)
    }

    pub(crate) fn raw_graph_begin_capture(&self, stream: RawStream) -> GpuResult<()> {
        // SAFETY: `stream.0` is a valid non-null non-blocking CUDA stream.
        let rc = unsafe { (self.syms().graph_begin_capture)(stream.0) };
        check_rc("sm_cuda_graph_begin_capture", rc)
    }

    pub(crate) fn raw_graph_end_capture(&self, stream: RawStream) -> GpuResult<RawGraphExec> {
        let mut exec: *mut c_void = null_mut();
        // SAFETY: `stream.0` is capturing and `exec` is a valid stack slot.
        let rc = unsafe { (self.syms().graph_end_capture)(stream.0, &mut exec) };
        check_rc("sm_cuda_graph_end_capture", rc)?;
        Ok(RawGraphExec(exec))
    }

    pub(crate) fn raw_graph_launch(&self, exec: RawGraphExec, stream: RawStream) -> GpuResult<()> {
        // SAFETY: `exec.0` is a live `cudaGraphExec_t` and `stream.0` is a valid stream.
        let rc = unsafe { (self.syms().graph_launch)(exec.0, stream.0) };
        check_rc("sm_cuda_graph_launch", rc)
    }

    pub(crate) fn raw_graph_destroy(&self, exec: RawGraphExec) -> GpuResult<()> {
        if exec.0.is_null() {
            return Ok(());
        }
        // SAFETY: `exec.0` is a live `cudaGraphExec_t` destroyed exactly once.
        let rc = unsafe { (self.syms().graph_destroy)(exec.0) };
        check_rc("sm_cuda_graph_destroy", rc)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dev_gemm_f32(
        &self,
        a: DeviceAddr,
        b: DeviceAddr,
        c: DeviceAddr,
        m: usize,
        k: usize,
        n: usize,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
        cublas: RawCublas,
        stream: RawStream,
    ) -> GpuResult<()> {
        let mi = to_i32("m", m)?;
        let ki = to_i32("k", k)?;
        let ni = to_i32("n", n)?;
        check_dev_bytes("gemm a", a, m * k * size_of::<f32>())?;
        check_dev_bytes("gemm b", b, k * n * size_of::<f32>())?;
        check_dev_bytes("gemm c", c, m * n * size_of::<f32>())?;
        // SAFETY: device buffer capacities validated above.
        let rc = unsafe {
            (self.syms().gemm_f32)(
                a.as_const(),
                b.as_const(),
                c.as_mut(),
                mi,
                ki,
                ni,
                i32::from(trans_a),
                i32::from(trans_b),
                alpha,
                beta,
                cublas.0,
                stream.0,
            )
        };
        check_rc("sm_cuda_gemm_f32", rc)
    }



    #[allow(dead_code)]
    pub(crate) fn dev_bf16_to_f32(
        &self,
        input: DeviceAddr,
        output: DeviceAddr,
        n: usize,
        stream: RawStream,
    ) -> GpuResult<()> {
        let ni = to_i32("n", n)?;
        check_dev_bytes("bf16_to_f32 in", input, n * size_of::<u16>())?;
        check_dev_bytes("bf16_to_f32 out", output, n * size_of::<f32>())?;
        // SAFETY: capacities validated above.
        let rc =
            unsafe { (self.syms().bf16_to_f32)(input.as_const(), output.as_mut(), ni, stream.0) };
        check_rc("sm_cuda_bf16_to_f32", rc)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dev_embedding_fwd_f32(
        &self,
        weight: DeviceAddr,
        indices: DeviceAddr,
        out: DeviceAddr,
        n_tokens: usize,
        vocab_size: usize,
        d: usize,
        stream: RawStream,
    ) -> GpuResult<()> {
        let nti = to_i32("n_tokens", n_tokens)?;
        let vi = to_i32("vocab_size", vocab_size)?;
        let di = to_i32("d", d)?;
        check_dev_bytes("emb weight", weight, vocab_size * d * size_of::<f32>())?;
        check_dev_bytes("emb indices", indices, n_tokens * size_of::<i64>())?;
        check_dev_bytes("emb out", out, n_tokens * d * size_of::<f32>())?;
        // SAFETY: capacities validated above.
        let rc = unsafe {
            (self.syms().embedding_fwd_f32)(
                weight.as_const(),
                indices.as_const(),
                out.as_mut(),
                nti,
                vi,
                di,
                stream.0,
            )
        };
        check_rc("sm_cuda_embedding_fwd_f32", rc)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dev_embedding_bwd_f32(
        &self,
        grad_out: DeviceAddr,
        indices: DeviceAddr,
        grad_weight: DeviceAddr,
        n_tokens: usize,
        vocab_size: usize,
        d: usize,
        stream: RawStream,
    ) -> GpuResult<()> {
        let nti = to_i32("n_tokens", n_tokens)?;
        let vi = to_i32("vocab_size", vocab_size)?;
        let di = to_i32("d", d)?;
        check_dev_bytes(
            "emb_bwd grad_out",
            grad_out,
            n_tokens * d * size_of::<f32>(),
        )?;
        check_dev_bytes("emb_bwd indices", indices, n_tokens * size_of::<i64>())?;
        check_dev_bytes(
            "emb_bwd grad_weight",
            grad_weight,
            vocab_size * d * size_of::<f32>(),
        )?;
        // SAFETY: capacities validated above.
        let rc = unsafe {
            (self.syms().embedding_bwd_f32)(
                grad_out.as_const(),
                indices.as_const(),
                grad_weight.as_mut(),
                nti,
                vi,
                di,
                stream.0,
            )
        };
        check_rc("sm_cuda_embedding_bwd_f32", rc)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dev_rmsnorm_fwd_f32(
        &self,
        x: DeviceAddr,
        w: Option<DeviceAddr>,
        out: DeviceAddr,
        rows: usize,
        d: usize,
        eps: f32,
        stream: RawStream,
    ) -> GpuResult<()> {
        let ri = to_i32("rows", rows)?;
        let di = to_i32("d", d)?;
        check_dev_bytes("rmsnorm x", x, rows * d * size_of::<f32>())?;
        check_dev_bytes("rmsnorm out", out, rows * d * size_of::<f32>())?;
        let w_ptr = match w {
            Some(wa) => {
                check_dev_bytes("rmsnorm w", wa, d * size_of::<f32>())?;
                wa.as_const()
            }
            None => null(),
        };
        // SAFETY: capacities validated above.
        let rc = unsafe {
            (self.syms().rmsnorm_f32)(x.as_const(), w_ptr, out.as_mut(), ri, di, eps, stream.0)
        };
        check_rc("sm_cuda_rmsnorm_f32", rc)
    }


    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dev_rmsnorm_bwd_f32(
        &self,
        grad_out: DeviceAddr,
        x: DeviceAddr,
        w: Option<DeviceAddr>,
        grad_x: Option<DeviceAddr>,
        grad_w: Option<DeviceAddr>,
        rows: usize,
        d: usize,
        eps: f32,
        stream: RawStream,
    ) -> GpuResult<()> {
        let ri = to_i32("rows", rows)?;
        let di = to_i32("d", d)?;
        check_dev_bytes(
            "rmsnorm_bwd grad_out",
            grad_out,
            rows * d * size_of::<f32>(),
        )?;
        check_dev_bytes("rmsnorm_bwd x", x, rows * d * size_of::<f32>())?;
        let w_ptr = match w {
            Some(wa) => {
                check_dev_bytes("rmsnorm_bwd w", wa, d * size_of::<f32>())?;
                wa.as_const()
            }
            None => null(),
        };
        let gx_ptr = match grad_x {
            Some(gx) => {
                check_dev_bytes("rmsnorm_bwd grad_x", gx, rows * d * size_of::<f32>())?;
                gx.as_mut()
            }
            None => null_mut(),
        };
        let gw_ptr = match grad_w {
            Some(gw) => {
                check_dev_bytes("rmsnorm_bwd grad_w", gw, d * size_of::<f32>())?;
                gw.as_mut()
            }
            None => null_mut(),
        };
        // SAFETY: capacities validated above.
        let rc = unsafe {
            (self.syms().rmsnorm_bwd_f32)(
                grad_out.as_const(),
                x.as_const(),
                w_ptr,
                gx_ptr,
                gw_ptr,
                ri,
                di,
                eps,
                stream.0,
            )
        };
        check_rc("sm_cuda_rmsnorm_bwd_f32", rc)
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn dev_layernorm_bwd_f32(
        &self,
        grad_out: DeviceAddr,
        x: DeviceAddr,
        w: Option<DeviceAddr>,
        grad_x: Option<DeviceAddr>,
        grad_w: Option<DeviceAddr>,
        grad_b: Option<DeviceAddr>,
        rows: usize,
        d: usize,
        eps: f32,
        stream: RawStream,
    ) -> GpuResult<()> {
        let ri = to_i32("rows", rows)?;
        let di = to_i32("d", d)?;
        check_dev_bytes(
            "layernorm_bwd grad_out",
            grad_out,
            rows * d * size_of::<f32>(),
        )?;
        check_dev_bytes("layernorm_bwd x", x, rows * d * size_of::<f32>())?;
        let w_ptr = match w {
            Some(wa) => {
                check_dev_bytes("layernorm_bwd w", wa, d * size_of::<f32>())?;
                wa.as_const()
            }
            None => null(),
        };
        let gx_ptr = match grad_x {
            Some(gx) => {
                check_dev_bytes("layernorm_bwd grad_x", gx, rows * d * size_of::<f32>())?;
                gx.as_mut()
            }
            None => null_mut(),
        };
        let gw_ptr = match grad_w {
            Some(gw) => {
                check_dev_bytes("layernorm_bwd grad_w", gw, d * size_of::<f32>())?;
                gw.as_mut()
            }
            None => null_mut(),
        };
        let gb_ptr = match grad_b {
            Some(gb) => {
                check_dev_bytes("layernorm_bwd grad_b", gb, d * size_of::<f32>())?;
                gb.as_mut()
            }
            None => null_mut(),
        };
        // SAFETY: capacities validated above.
        let rc = unsafe {
            (self.syms().layernorm_bwd_f32)(
                grad_out.as_const(),
                x.as_const(),
                w_ptr,
                gx_ptr,
                gw_ptr,
                gb_ptr,
                ri,
                di,
                eps,
                stream.0,
            )
        };
        check_rc("sm_cuda_layernorm_bwd_f32", rc)
    }

    pub(crate) fn dev_activation_fwd_f32(
        &self,
        x: DeviceAddr,
        out: DeviceAddr,
        n: usize,
        kind: ActivationKind,
        stream: RawStream,
    ) -> GpuResult<()> {
        let ni = to_i32("n", n)?;
        check_dev_bytes("act x", x, n * size_of::<f32>())?;
        check_dev_bytes("act out", out, n * size_of::<f32>())?;
        // SAFETY: capacities validated above.
        let rc = unsafe {
            (self.syms().activation_f32)(x.as_const(), out.as_mut(), ni, kind.as_i32(), stream.0)
        };
        check_rc("sm_cuda_activation_f32", rc)
    }

    pub(crate) fn dev_activation_bwd_f32(
        &self,
        grad_out: DeviceAddr,
        x: DeviceAddr,
        grad_x: DeviceAddr,
        n: usize,
        kind: ActivationKind,
        stream: RawStream,
    ) -> GpuResult<()> {
        let ni = to_i32("n", n)?;
        check_dev_bytes("act_bwd grad_out", grad_out, n * size_of::<f32>())?;
        check_dev_bytes("act_bwd x", x, n * size_of::<f32>())?;
        check_dev_bytes("act_bwd grad_x", grad_x, n * size_of::<f32>())?;
        // SAFETY: capacities validated above.
        let rc = unsafe {
            (self.syms().activation_bwd_f32)(
                grad_out.as_const(),
                x.as_const(),
                grad_x.as_mut(),
                ni,
                kind.as_i32(),
                stream.0,
            )
        };
        check_rc("sm_cuda_activation_bwd_f32", rc)
    }

    #[allow(dead_code)]
    pub(crate) fn dev_softmax_bwd_f32(
        &self,
        grad_out: DeviceAddr,
        y: DeviceAddr,
        grad_x: DeviceAddr,
        rows: usize,
        cols: usize,
        stream: RawStream,
    ) -> GpuResult<()> {
        let ri = to_i32("rows", rows)?;
        let ci = to_i32("cols", cols)?;
        let bytes = rows * cols * size_of::<f32>();
        check_dev_bytes("softmax_bwd grad_out", grad_out, bytes)?;
        check_dev_bytes("softmax_bwd y", y, bytes)?;
        check_dev_bytes("softmax_bwd grad_x", grad_x, bytes)?;
        // SAFETY: capacities validated above.
        let rc = unsafe {
            (self.syms().softmax_bwd_f32)(
                grad_out.as_const(),
                y.as_const(),
                grad_x.as_mut(),
                ri,
                ci,
                stream.0,
            )
        };
        check_rc("sm_cuda_softmax_bwd_f32", rc)
    }

    pub(crate) fn dev_binary_op_f32(
        &self,
        a: DeviceAddr,
        b: DeviceAddr,
        out: DeviceAddr,
        n: usize,
        kind: BinaryOpKind,
        stream: RawStream,
    ) -> GpuResult<()> {
        let ni = to_i32("n", n)?;
        let bytes = n * size_of::<f32>();
        check_dev_bytes("binop a", a, bytes)?;
        check_dev_bytes("binop b", b, bytes)?;
        check_dev_bytes("binop out", out, bytes)?;
        // SAFETY: capacities validated above.
        let rc = unsafe {
            (self.syms().binary_op_f32)(
                a.as_const(),
                b.as_const(),
                out.as_mut(),
                ni,
                kind.as_i32(),
                stream.0,
            )
        };
        check_rc("sm_cuda_binary_op_f32", rc)
    }

    pub(crate) fn dev_gated_mul_fwd_f32(
        &self,
        a: DeviceAddr,
        gate: DeviceAddr,
        out: DeviceAddr,
        n: usize,
        gate_kind: GateKind,
        stream: RawStream,
    ) -> GpuResult<()> {
        let ni = to_i32("n", n)?;
        let bytes = n * size_of::<f32>();
        check_dev_bytes("gated_mul a", a, bytes)?;
        check_dev_bytes("gated_mul gate", gate, bytes)?;
        check_dev_bytes("gated_mul out", out, bytes)?;
        // SAFETY: capacities validated above.
        let rc = unsafe {
            (self.syms().gated_mul_fwd_f32)(
                a.as_const(),
                gate.as_const(),
                out.as_mut(),
                ni,
                gate_kind.as_i32(),
                stream.0,
            )
        };
        check_rc("sm_cuda_gated_mul_fwd_f32", rc)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dev_gated_mul_bwd_f32(
        &self,
        grad_out: DeviceAddr,
        a: DeviceAddr,
        gate: DeviceAddr,
        grad_a: Option<DeviceAddr>,
        grad_gate: Option<DeviceAddr>,
        n: usize,
        gate_kind: GateKind,
        stream: RawStream,
    ) -> GpuResult<()> {
        let ni = to_i32("n", n)?;
        let bytes = n * size_of::<f32>();
        check_dev_bytes("gated_mul_bwd grad_out", grad_out, bytes)?;
        check_dev_bytes("gated_mul_bwd a", a, bytes)?;
        check_dev_bytes("gated_mul_bwd gate", gate, bytes)?;
        let ga_ptr = match grad_a {
            Some(ga) => {
                check_dev_bytes("gated_mul_bwd grad_a", ga, bytes)?;
                ga.as_mut()
            }
            None => null_mut(),
        };
        let gg_ptr = match grad_gate {
            Some(gg) => {
                check_dev_bytes("gated_mul_bwd grad_gate", gg, bytes)?;
                gg.as_mut()
            }
            None => null_mut(),
        };
        // SAFETY: capacities validated above.
        let rc = unsafe {
            (self.syms().gated_mul_bwd_f32)(
                grad_out.as_const(),
                a.as_const(),
                gate.as_const(),
                ga_ptr,
                gg_ptr,
                ni,
                gate_kind.as_i32(),
                stream.0,
            )
        };
        check_rc("sm_cuda_gated_mul_bwd_f32", rc)
    }

















    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dev_adamw_step_f32(
        &self,
        param: DeviceAddr,
        grad: DeviceAddr,
        m: DeviceAddr,
        v: DeviceAddr,
        n: usize,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        step: i32,
        stream: RawStream,
    ) -> GpuResult<()> {
        let ni = to_i32("n", n)?;
        let bytes = n * size_of::<f32>();
        check_dev_bytes("adamw param", param, bytes)?;
        check_dev_bytes("adamw grad", grad, bytes)?;
        check_dev_bytes("adamw m", m, bytes)?;
        check_dev_bytes("adamw v", v, bytes)?;
        // SAFETY: capacities validated above.
        let rc = unsafe {
            (self.syms().adamw_step_f32)(
                param.as_mut(),
                grad.as_const(),
                m.as_mut(),
                v.as_mut(),
                ni,
                lr,
                beta1,
                beta2,
                eps,
                weight_decay,
                step,
                stream.0,
            )
        };
        check_rc("sm_cuda_adamw_step_f32", rc)
    }

    // -----------------------------------------------------------------------
    // Public host-slice wrappers for newly exported backward / conversion ops
    // -----------------------------------------------------------------------

    /// Converts host `f32` values to raw IEEE-754 RNE `bf16` (`u16`) on GPU (`sm_cuda_f32_to_bf16`).
    pub fn f32_to_bf16(&self, input: &[f32], output: &mut [u16]) -> GpuResult<()> {
        let ni = to_i32("n", input.len())?;
        check_len("output", output.len(), input.len())?;
        let d_in = CudaDeviceBuf::from_slice(self, input)?;
        let d_out = CudaDeviceBuf::alloc(self, std::mem::size_of_val(output))?;
        // SAFETY: device buffers match validated element count `n`.
        let rc =
            unsafe { (self.syms().f32_to_bf16)(d_in.as_ptr(), d_out.as_mut_ptr(), ni, null_mut()) };
        check_rc("sm_cuda_f32_to_bf16", rc)?;
        self.sync()?;
        d_out.download(output)
    }

    /// Converts host raw `bf16` (`u16`) values losslessly to `f32` on GPU (`sm_cuda_bf16_to_f32`).
    pub fn bf16_to_f32(&self, input: &[u16], output: &mut [f32]) -> GpuResult<()> {
        let ni = to_i32("n", input.len())?;
        check_len("output", output.len(), input.len())?;
        let d_in = CudaDeviceBuf::from_slice(self, input)?;
        let d_out = CudaDeviceBuf::alloc(self, std::mem::size_of_val(output))?;
        // SAFETY: device buffers match validated element count `n`.
        let rc =
            unsafe { (self.syms().bf16_to_f32)(d_in.as_ptr(), d_out.as_mut_ptr(), ni, null_mut()) };
        check_rc("sm_cuda_bf16_to_f32", rc)?;
        self.sync()?;
        d_out.download(output)
    }

    /// Runs `sm_cuda_gated_mul_fwd_f32` on host slices (`sigmoid(gate)*a` or `silu(gate)*a`).
    pub fn gated_mul_fwd_f32(
        &self,
        a: &[f32],
        gate: &[f32],
        out: &mut [f32],
        gate_kind: GateKind,
    ) -> GpuResult<()> {
        let ni = to_i32("n", a.len())?;
        check_len("gate", gate.len(), a.len())?;
        check_len("out", out.len(), a.len())?;
        let d_a = CudaDeviceBuf::from_slice(self, a)?;
        let d_g = CudaDeviceBuf::from_slice(self, gate)?;
        let d_o = CudaDeviceBuf::alloc(self, std::mem::size_of_val(out))?;
        // SAFETY: device buffers match validated element count `n`.
        let rc = unsafe {
            (self.syms().gated_mul_fwd_f32)(
                d_a.as_ptr(),
                d_g.as_ptr(),
                d_o.as_mut_ptr(),
                ni,
                gate_kind.as_i32(),
                null_mut(),
            )
        };
        check_rc("sm_cuda_gated_mul_fwd_f32", rc)?;
        self.sync()?;
        d_o.download(out)
    }
}

impl ComputeBackend for CudaBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cuda
    }

    fn device(&self) -> Device {
        Device::Cuda(self.device_index)
    }

    fn device_info(&self) -> GpuResult<BackendDeviceInfo> {
        let raw = self.device_info_raw()?;
        Ok(BackendDeviceInfo {
            kind: BackendKind::Cuda,
            device_index: raw.device_index.max(0) as usize,
            device_count: raw.device_count.max(0) as usize,
            name: raw.name_string(),
            vram_bytes: raw.total_vram_bytes,
            free_vram_bytes: Some(raw.free_vram_bytes),
            compute_capability: Some((raw.compute_major, raw.compute_minor)),
            multiprocessor_count: Some(raw.multiprocessor_count),
            api_version: None,
            vendor_id: Some(0x10DE),
            device_id: None,
            subgroup_size: Some(32),
        })
    }

    fn gemm_f32(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    ) -> GpuResult<()> {
        let mi = to_i32("m", m)?;
        let ki = to_i32("k", k)?;
        let ni = to_i32("n", n)?;
        check_len("a", a.len(), m * k)?;
        check_len("b", b.len(), k * n)?;
        check_len("c", c.len(), m * n)?;

        let d_a = CudaDeviceBuf::from_slice(self, a)?;
        let d_b = CudaDeviceBuf::from_slice(self, b)?;
        let d_c = if beta != 0.0 {
            CudaDeviceBuf::from_slice(self, c)?
        } else {
            CudaDeviceBuf::alloc(self, m * n * size_of::<f32>())?
        };
        // SAFETY: device buffers match validated matrix dimensions `(m, k, n)`.
        let rc = unsafe {
            (self.syms().gemm_f32)(
                d_a.as_ptr(),
                d_b.as_ptr(),
                d_c.as_mut_ptr(),
                mi,
                ki,
                ni,
                i32::from(trans_a),
                i32::from(trans_b),
                alpha,
                beta,
                null_mut(),
                null_mut(),
            )
        };
        check_rc("sm_cuda_gemm_f32", rc)?;
        self.sync()?;
        d_c.download(c)
    }

    fn softmax_f32(&self, x: &[f32], out: &mut [f32], rows: usize, cols: usize) -> GpuResult<()> {
        let ri = to_i32("rows", rows)?;
        let ci = to_i32("cols", cols)?;
        check_len("x", x.len(), rows * cols)?;
        check_len("out", out.len(), rows * cols)?;

        let d_x = CudaDeviceBuf::from_slice(self, x)?;
        let d_out = CudaDeviceBuf::alloc(self, rows * cols * size_of::<f32>())?;
        // SAFETY: device buffers match `[rows, cols]`.
        let rc = unsafe {
            (self.syms().softmax_f32)(d_x.as_ptr(), d_out.as_mut_ptr(), ri, ci, null_mut())
        };
        check_rc("sm_cuda_softmax_f32", rc)?;
        self.sync()?;
        d_out.download(out)
    }

    fn log_softmax_f32(
        &self,
        x: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
    ) -> GpuResult<()> {
        let ri = to_i32("rows", rows)?;
        let ci = to_i32("cols", cols)?;
        check_len("x", x.len(), rows * cols)?;
        check_len("out", out.len(), rows * cols)?;

        let d_x = CudaDeviceBuf::from_slice(self, x)?;
        let d_out = CudaDeviceBuf::alloc(self, rows * cols * size_of::<f32>())?;
        // SAFETY: device buffers match `[rows, cols]`.
        let rc = unsafe {
            (self.syms().log_softmax_f32)(d_x.as_ptr(), d_out.as_mut_ptr(), ri, ci, null_mut())
        };
        check_rc("sm_cuda_log_softmax_f32", rc)?;
        self.sync()?;
        d_out.download(out)
    }

    fn layernorm_f32(
        &self,
        x: &[f32],
        w: Option<&[f32]>,
        b: Option<&[f32]>,
        out: &mut [f32],
        rows: usize,
        d: usize,
        eps: f32,
    ) -> GpuResult<()> {
        let ri = to_i32("rows", rows)?;
        let di = to_i32("d", d)?;
        check_len("x", x.len(), rows * d)?;
        check_len("out", out.len(), rows * d)?;
        if let Some(ws) = w {
            check_len("w", ws.len(), d)?;
        }
        if let Some(bs) = b {
            check_len("b", bs.len(), d)?;
        }

        let d_x = CudaDeviceBuf::from_slice(self, x)?;
        let d_w = match w {
            Some(ws) => Some(CudaDeviceBuf::from_slice(self, ws)?),
            None => None,
        };
        let d_b = match b {
            Some(bs) => Some(CudaDeviceBuf::from_slice(self, bs)?),
            None => None,
        };
        let d_out = CudaDeviceBuf::alloc(self, rows * d * size_of::<f32>())?;
        let w_ptr = d_w.as_ref().map_or(null(), CudaDeviceBuf::as_ptr);
        let b_ptr = d_b.as_ref().map_or(null(), CudaDeviceBuf::as_ptr);
        // SAFETY: all non-null device buffers match `[rows, d]` / `[d]`.
        let rc = unsafe {
            (self.syms().layernorm_f32)(
                d_x.as_ptr(),
                w_ptr,
                b_ptr,
                d_out.as_mut_ptr(),
                ri,
                di,
                eps,
                null_mut(),
            )
        };
        check_rc("sm_cuda_layernorm_f32", rc)?;
        self.sync()?;
        d_out.download(out)
    }

    fn rmsnorm_f32(
        &self,
        x: &[f32],
        w: Option<&[f32]>,
        out: &mut [f32],
        rows: usize,
        d: usize,
        eps: f32,
    ) -> GpuResult<()> {
        let ri = to_i32("rows", rows)?;
        let di = to_i32("d", d)?;
        check_len("x", x.len(), rows * d)?;
        check_len("out", out.len(), rows * d)?;
        if let Some(ws) = w {
            check_len("w", ws.len(), d)?;
        }

        let d_x = CudaDeviceBuf::from_slice(self, x)?;
        let d_w = match w {
            Some(ws) => Some(CudaDeviceBuf::from_slice(self, ws)?),
            None => None,
        };
        let d_out = CudaDeviceBuf::alloc(self, rows * d * size_of::<f32>())?;
        let w_ptr = d_w.as_ref().map_or(null(), CudaDeviceBuf::as_ptr);
        // SAFETY: all non-null device buffers match `[rows, d]` / `[d]`.
        let rc = unsafe {
            (self.syms().rmsnorm_f32)(
                d_x.as_ptr(),
                w_ptr,
                d_out.as_mut_ptr(),
                ri,
                di,
                eps,
                null_mut(),
            )
        };
        check_rc("sm_cuda_rmsnorm_f32", rc)?;
        self.sync()?;
        d_out.download(out)
    }

    fn activation_f32(&self, x: &[f32], out: &mut [f32], kind: ActivationKind) -> GpuResult<()> {
        let ni = to_i32("n", x.len())?;
        check_len("out", out.len(), x.len())?;

        let d_x = CudaDeviceBuf::from_slice(self, x)?;
        let d_out = CudaDeviceBuf::alloc(self, std::mem::size_of_val(out))?;
        // SAFETY: `d_x` and `d_out` hold `n` `f32` elements.
        let rc = unsafe {
            (self.syms().activation_f32)(
                d_x.as_ptr(),
                d_out.as_mut_ptr(),
                ni,
                kind.as_i32(),
                null_mut(),
            )
        };
        check_rc("sm_cuda_activation_f32", rc)?;
        self.sync()?;
        d_out.download(out)
    }

    fn binary_op_f32(
        &self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        kind: BinaryOpKind,
    ) -> GpuResult<()> {
        let ni = to_i32("n", a.len())?;
        check_len("b", b.len(), a.len())?;
        check_len("out", out.len(), a.len())?;

        let d_a = CudaDeviceBuf::from_slice(self, a)?;
        let d_b = CudaDeviceBuf::from_slice(self, b)?;
        let d_out = CudaDeviceBuf::alloc(self, std::mem::size_of_val(out))?;
        // SAFETY: `d_a`, `d_b`, and `d_out` each hold `n` `f32` elements.
        let rc = unsafe {
            (self.syms().binary_op_f32)(
                d_a.as_ptr(),
                d_b.as_ptr(),
                d_out.as_mut_ptr(),
                ni,
                kind.as_i32(),
                null_mut(),
            )
        };
        check_rc("sm_cuda_binary_op_f32", rc)?;
        self.sync()?;
        d_out.download(out)
    }

    fn fp8_quant_dequant_f32(&self, x: &[f32], out: &mut [f32], scale: f32) -> GpuResult<()> {
        let ni = to_i32("n", x.len())?;
        check_len("out", out.len(), x.len())?;

        let d_x = CudaDeviceBuf::from_slice(self, x)?;
        let d_out = CudaDeviceBuf::alloc(self, std::mem::size_of_val(out))?;
        // SAFETY: `d_x` and `d_out` hold `n` `f32` elements.
        let rc = unsafe {
            (self.syms().fp8_quant_dequant_f32)(
                d_x.as_ptr(),
                d_out.as_mut_ptr(),
                ni,
                scale,
                null_mut(),
            )
        };
        check_rc("sm_cuda_fp8_quant_dequant_f32", rc)?;
        self.sync()?;
        d_out.download(out)
    }
}
