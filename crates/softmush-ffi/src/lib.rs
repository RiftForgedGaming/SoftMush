//! C ABI and Python `ctypes` interface for SoftMush.
//!
//! `include/softmush.h` is the matching C header and `python/softmush.py` is the matching Python
//! wrapper.
//!
//! # `rust-softmax` ABI Compatibility
//!
//! `rust_softmax_f32`, `rust_softmax_in_place_f32`, `rust_softmax_f64`,
//! `rust_softmax_in_place_f64`, and `rust_softmax_version` preserve 100% C ABI and bit-exact
//! numerical compatibility with `rust-softmax`, including status codes `0..=4`, pointer/alignment/
//! length/overlap validation, and zero writes on error.
#![allow(unsafe_code)]
#![warn(missing_docs)]

use std::ffi::{c_char, CString};
use std::mem::{align_of, size_of};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr::null_mut;
use std::sync::OnceLock;

use softmush_core::Tensor;
use softmush_gpu::{
    AutoBackend, AVAILABILITY_BIT_CPU, AVAILABILITY_BIT_CUDA, AVAILABILITY_BIT_OPENCL,
    AVAILABILITY_BIT_VULKAN, AVAILABILITY_BIT_WGSL,
};
use softmush_softmax::{
    log_softmax_in_place_f32, log_softmax_in_place_f64, softmax_in_place_f32, softmax_in_place_f64,
};

/// Success (`rust-softmax` compatible).
pub const RUST_SOFTMAX_OK: i32 = 0;
/// A pointer was null and `len` was not 0 (`rust-softmax` compatible).
pub const RUST_SOFTMAX_NULL_POINTER: i32 = 1;
/// A pointer was not aligned for its type (`rust-softmax` compatible).
pub const RUST_SOFTMAX_MISALIGNED: i32 = 2;
/// `len` is too large to be a real array, or the array would run past the end of memory
/// (`rust-softmax` compatible).
pub const RUST_SOFTMAX_BAD_LENGTH: i32 = 3;
/// `x` and `out` overlap. Use the in-place function to write over the input (`rust-softmax`
/// compatible).
pub const RUST_SOFTMAX_OVERLAP: i32 = 4;

/// Success.
pub const SOFTMUSH_OK: i32 = RUST_SOFTMAX_OK;
/// A required pointer was null.
pub const SOFTMUSH_NULL_POINTER: i32 = RUST_SOFTMAX_NULL_POINTER;
/// A pointer was not aligned for its element type.
pub const SOFTMUSH_MISALIGNED: i32 = RUST_SOFTMAX_MISALIGNED;
/// A length was invalid, mismatched, or overflowed address bounds.
pub const SOFTMUSH_BAD_LENGTH: i32 = RUST_SOFTMAX_BAD_LENGTH;
/// Input and output buffers overlapped.
pub const SOFTMUSH_OVERLAP: i32 = RUST_SOFTMAX_OVERLAP;
/// An argument value (e.g. shape, dimension, or non-scalar loss) was invalid.
pub const SOFTMUSH_INVALID_ARG: i32 = 5;
/// No gradient is currently populated on the tensor.
pub const SOFTMUSH_NO_GRAD: i32 = 6;
/// An internal runtime error occurred (caught panic across FFI boundary).
pub const SOFTMUSH_RUNTIME_ERR: i32 = 7;

/// GPU availability bitmask bit 0: pure-Rust CPU backend (always set).
pub const SOFTMUSH_GPU_BIT_CPU: u32 = AVAILABILITY_BIT_CPU;
/// GPU availability bitmask bit 1: `softmush_cuda` DLL/SO loaded with all 47 symbols.
pub const SOFTMUSH_GPU_BIT_CUDA: u32 = AVAILABILITY_BIT_CUDA;
/// GPU availability bitmask bit 2: `softmush_vulkan` DLL/SO loaded with all 17 symbols.
pub const SOFTMUSH_GPU_BIT_VULKAN: u32 = AVAILABILITY_BIT_VULKAN;
/// GPU availability bitmask bit 3: WGSL shader pack (9/9) present on disk.
pub const SOFTMUSH_GPU_BIT_WGSL: u32 = AVAILABILITY_BIT_WGSL;
/// GPU availability bitmask bit 4: OpenCL 1.2 kernel pack (10/10) present on disk.
pub const SOFTMUSH_GPU_BIT_OPENCL: u32 = AVAILABILITY_BIT_OPENCL;

/// Validates address, alignment, and byte-span bounds for `len` elements of `T`.
#[inline]
fn check<T>(p: *const T, len: usize) -> i32 {
    if len == 0 {
        return RUST_SOFTMAX_OK;
    }
    if p.is_null() {
        return RUST_SOFTMAX_NULL_POINTER;
    }
    if (p as usize) % align_of::<T>() != 0 {
        return RUST_SOFTMAX_MISALIGNED;
    }
    match len.checked_mul(size_of::<T>()) {
        Some(bytes)
            if bytes <= isize::MAX as usize && (p as usize).checked_add(bytes).is_some() =>
        {
            RUST_SOFTMAX_OK
        }
        _ => RUST_SOFTMAX_BAD_LENGTH,
    }
}

/// Returns `true` if two non-empty byte ranges `[a, a + a_bytes)` and `[b, b + b_bytes)` overlap.
#[inline]
fn ranges_overlap(a: usize, a_bytes: usize, b: usize, b_bytes: usize) -> bool {
    if a_bytes == 0 || b_bytes == 0 {
        return false;
    }
    a < b + b_bytes && b < a + a_bytes
}

macro_rules! ffi_softmax_impl {
    ($T:ty, $name:ident, $in_place_name:ident, $in_place:path) => {
        /// Writes the softmax of the `len` values at `x` to `out`. The two arrays must not
        /// overlap. If `len` is 0, the pointers are ignored.
        ///
        /// # Safety
        /// `x` must be readable and `out` writable for `len` values, and no other thread may write
        /// to either array, or read `out`, during the call. `out` need not be initialised.
        #[no_mangle]
        pub unsafe extern "C" fn $name(x: *const $T, out: *mut $T, len: usize) -> i32 {
            for status in [check(x, len), check(out as *const $T, len)] {
                if status != RUST_SOFTMAX_OK {
                    return status;
                }
            }
            if len == 0 {
                return RUST_SOFTMAX_OK;
            }
            let bytes = len * size_of::<$T>();
            if ranges_overlap(x as usize, bytes, out as usize, bytes) {
                return RUST_SOFTMAX_OVERLAP;
            }
            // SAFETY: both arrays are non-null, aligned, valid size, and non-overlapping.
            let out_slice = unsafe {
                std::ptr::copy_nonoverlapping(x, out, len);
                std::slice::from_raw_parts_mut(out, len)
            };
            $in_place(out_slice);
            RUST_SOFTMAX_OK
        }

        /// Replaces the `len` values at `x` with their softmax. If `len` is 0, the pointer is
        /// ignored.
        ///
        /// # Safety
        /// `x` must be readable and writable for `len` values, and no other thread may use the
        /// array during the call.
        #[no_mangle]
        pub unsafe extern "C" fn $in_place_name(x: *mut $T, len: usize) -> i32 {
            let status = check(x as *const $T, len);
            if status != RUST_SOFTMAX_OK || len == 0 {
                return status;
            }
            // SAFETY: non-null, aligned, and valid size (checked above).
            $in_place(unsafe { std::slice::from_raw_parts_mut(x, len) });
            RUST_SOFTMAX_OK
        }
    };
}

ffi_softmax_impl!(
    f32,
    rust_softmax_f32,
    rust_softmax_in_place_f32,
    softmax_in_place_f32
);
ffi_softmax_impl!(
    f64,
    rust_softmax_f64,
    rust_softmax_in_place_f64,
    softmax_in_place_f64
);

macro_rules! ffi_log_softmax_impl {
    ($T:ty, $name:ident, $in_place:path) => {
        /// Writes the log-softmax of the `len` values at `x` to `out`. The two arrays must not
        /// overlap. If `len` is 0, the pointers are ignored.
        ///
        /// # Safety
        /// `x` must be readable and `out` writable for `len` values, and no other thread may write
        /// to either array, or read `out`, during the call. `out` need not be initialised.
        #[no_mangle]
        pub unsafe extern "C" fn $name(x: *const $T, out: *mut $T, len: usize) -> i32 {
            for status in [check(x, len), check(out as *const $T, len)] {
                if status != SOFTMUSH_OK {
                    return status;
                }
            }
            if len == 0 {
                return SOFTMUSH_OK;
            }
            let bytes = len * size_of::<$T>();
            if ranges_overlap(x as usize, bytes, out as usize, bytes) {
                return SOFTMUSH_OVERLAP;
            }
            // SAFETY: both arrays are non-null, aligned, valid size, and non-overlapping.
            let out_slice = unsafe {
                std::ptr::copy_nonoverlapping(x, out, len);
                std::slice::from_raw_parts_mut(out, len)
            };
            $in_place(out_slice);
            SOFTMUSH_OK
        }
    };
}

ffi_log_softmax_impl!(f32, softmush_log_softmax_f32, log_softmax_in_place_f32);
ffi_log_softmax_impl!(f64, softmush_log_softmax_f64, log_softmax_in_place_f64);

/// The library's version, such as `"0.1.0"`, preserved for `rust-softmax` ABI compatibility.
/// The returned NUL-terminated string is static and must never be freed.
#[no_mangle]
pub extern "C" fn rust_softmax_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// The SoftMush library version string (NUL-terminated static UTF-8). Must never be freed.
#[no_mangle]
pub extern "C" fn softmush_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// Returns a 100% CPU-only bitmask of available SoftMush compute backends and shader packs
/// without initializing any GPU driver or runtime:
/// - bit 0 (`0x01`): CPU (always set)
/// - bit 1 (`0x02`): CUDA DLL/SO loaded + all 47 `sm_cuda_*` symbols resolved
/// - bit 2 (`0x04`): Vulkan DLL/SO loaded + all 17 `sm_vk_*` symbols resolved
/// - bit 3 (`0x08`): WGSL shader pack (9/9) present on disk
/// - bit 4 (`0x10`): OpenCL 1.2 kernel pack (10/10) present on disk
#[no_mangle]
pub extern "C" fn softmush_gpu_available_mask() -> u32 {
    catch_unwind(|| AutoBackend::probe_available_libraries().bitmask())
        .unwrap_or(SOFTMUSH_GPU_BIT_CPU)
}

/// Returns a static NUL-terminated UTF-8 summary of CPU-probed GPU backend libraries and shader
/// packs (e.g. `"mask=0x1f cpu=ok cuda=ok(47/47) vulkan=ok(17/17) ..."`).
///
/// 100% CPU-only (never touches CUDA or Vulkan GPU drivers). The returned pointer is static for
/// the lifetime of the process and must never be freed.
#[no_mangle]
pub extern "C" fn softmush_gpu_backend_summary() -> *const c_char {
    static SUMMARY: OnceLock<CString> = OnceLock::new();
    let cstr = SUMMARY.get_or_init(|| {
        let text = catch_unwind(|| AutoBackend::probe_available_libraries().summary())
            .unwrap_or_else(|_| "mask=0x01 cpu=ok".to_string());
        CString::new(text)
            .unwrap_or_else(|_| CString::new("mask=0x01 cpu=ok").expect("static ASCII string"))
    });
    cstr.as_ptr()
}

// ---------------------------------------------------------------------------
// Opaque SoftMushTensor C API
// ---------------------------------------------------------------------------

/// Opaque handle wrapping a [`softmush_core::Tensor`] for C / Python FFI consumers.
pub struct SoftMushTensor(Tensor);

#[inline]
fn box_tensor(t: Tensor) -> *mut SoftMushTensor {
    Box::into_raw(Box::new(SoftMushTensor(t)))
}

/// Creates a new `SoftMushTensor` by copying `data` with shape `shape[0..ndim]`.
///
/// For a 0-D scalar tensor, pass `ndim = 0` (`shape` is ignored, `data` must point to 1 `f32`).
/// Returns `NULL` on null/misaligned pointers, shape overflow, or invalid arguments.
///
/// # Safety
/// If `ndim > 0`, `shape` must be readable for `ndim` `usize` values. `data` must be readable for
/// `prod(shape)` `f32` values (when `prod(shape) > 0`).
#[no_mangle]
pub unsafe extern "C" fn softmush_tensor_from_f32(
    data: *const f32,
    shape: *const usize,
    ndim: usize,
    requires_grad: bool,
) -> *mut SoftMushTensor {
    if check(shape, ndim) != SOFTMUSH_OK {
        return null_mut();
    }
    let shape_slice: &[usize] = if ndim == 0 {
        &[]
    } else {
        // SAFETY: validated above.
        unsafe { std::slice::from_raw_parts(shape, ndim) }
    };

    let mut numel: usize = 1;
    for &d in shape_slice {
        match numel.checked_mul(d) {
            Some(n) => numel = n,
            None => return null_mut(),
        }
    }

    if check(data, numel) != SOFTMUSH_OK {
        return null_mut();
    }
    let data_slice: &[f32] = if numel == 0 {
        &[]
    } else {
        // SAFETY: validated above.
        unsafe { std::slice::from_raw_parts(data, numel) }
    };

    match catch_unwind(AssertUnwindSafe(|| {
        Tensor::from_slice(data_slice, shape_slice).with_requires_grad(requires_grad)
    })) {
        Ok(t) => box_tensor(t),
        Err(_) => null_mut(),
    }
}

/// Frees a `SoftMushTensor` handle created by this library. Passing `NULL` is a safe no-op.
///
/// # Safety
/// `handle` must be either `NULL` or a live pointer previously returned by `softmush_tensor_*` and
/// not yet freed.
#[no_mangle]
pub unsafe extern "C" fn softmush_tensor_free(handle: *mut SoftMushTensor) {
    if !handle.is_null() {
        // SAFETY: caller transfers ownership of a valid boxed `SoftMushTensor`.
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

/// Returns the total number of elements in `handle`, or `0` if `handle` is `NULL`.
///
/// # Safety
/// `handle` must be `NULL` or a valid pointer to a live `SoftMushTensor`.
#[no_mangle]
pub unsafe extern "C" fn softmush_tensor_numel(handle: *const SoftMushTensor) -> usize {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: non-null valid handle guaranteed by caller.
    unsafe { (*handle).0.numel() }
}

/// Copies the contiguous `f32` data of `handle` into `out[0..len]`.
///
/// Returns `SOFTMUSH_BAD_LENGTH` if `len != softmush_tensor_numel(handle)`. Writes nothing on
/// error.
///
/// # Safety
/// `handle` must be a valid `SoftMushTensor` pointer and `out` must be writable for `len` `f32`
/// values.
#[no_mangle]
pub unsafe extern "C" fn softmush_tensor_copy_data(
    handle: *const SoftMushTensor,
    out: *mut f32,
    len: usize,
) -> i32 {
    if handle.is_null() {
        return SOFTMUSH_NULL_POINTER;
    }
    let out_status = check(out as *const f32, len);
    if out_status != SOFTMUSH_OK {
        return out_status;
    }
    // SAFETY: validated non-null.
    let tensor = unsafe { &(*handle).0 };
    if len != tensor.numel() {
        return SOFTMUSH_BAD_LENGTH;
    }
    if len == 0 {
        return SOFTMUSH_OK;
    }
    let data = tensor.data_read();
    // SAFETY: `out` is validated non-null, aligned, and writable for `len`.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), out, len);
    }
    SOFTMUSH_OK
}

/// Copies the accumulated gradient of `handle` into `out[0..len]`.
///
/// Returns `SOFTMUSH_NO_GRAD` if no gradient has been accumulated yet, or `SOFTMUSH_BAD_LENGTH` if
/// `len != softmush_tensor_numel(handle)`. Writes nothing on error.
///
/// # Safety
/// `handle` must be a valid `SoftMushTensor` pointer and `out` must be writable for `len` `f32`
/// values.
#[no_mangle]
pub unsafe extern "C" fn softmush_tensor_copy_grad(
    handle: *const SoftMushTensor,
    out: *mut f32,
    len: usize,
) -> i32 {
    if handle.is_null() {
        return SOFTMUSH_NULL_POINTER;
    }
    let out_status = check(out as *const f32, len);
    if out_status != SOFTMUSH_OK {
        return out_status;
    }
    // SAFETY: validated non-null.
    let tensor = unsafe { &(*handle).0 };
    if len != tensor.numel() {
        return SOFTMUSH_BAD_LENGTH;
    }
    let Some(grad) = tensor.grad() else {
        return SOFTMUSH_NO_GRAD;
    };
    if len == 0 {
        return SOFTMUSH_OK;
    }
    let data = grad.data_read();
    // SAFETY: `out` is validated non-null, aligned, and writable for `len`.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), out, len);
    }
    SOFTMUSH_OK
}

/// Sets whether gradients are tracked on `handle`.
///
/// # Safety
/// `handle` must be a valid `SoftMushTensor` pointer.
#[no_mangle]
pub unsafe extern "C" fn softmush_tensor_set_requires_grad(
    handle: *mut SoftMushTensor,
    requires_grad: bool,
) -> i32 {
    if handle.is_null() {
        return SOFTMUSH_NULL_POINTER;
    }
    // SAFETY: validated non-null.
    unsafe {
        (*handle).0.set_requires_grad(requires_grad);
    }
    SOFTMUSH_OK
}

/// Elementwise broadcasted addition `a + b`. Returns `NULL` on null handle or incompatible shapes.
///
/// # Safety
/// `a` and `b` must be valid `SoftMushTensor` pointers (or `NULL`, which returns `NULL`).
#[no_mangle]
pub unsafe extern "C" fn softmush_tensor_add(
    a: *const SoftMushTensor,
    b: *const SoftMushTensor,
) -> *mut SoftMushTensor {
    if a.is_null() || b.is_null() {
        return null_mut();
    }
    // SAFETY: validated non-null.
    let (ta, tb) = unsafe { (&(*a).0, &(*b).0) };
    match catch_unwind(AssertUnwindSafe(|| ta.add(tb))) {
        Ok(out) => box_tensor(out),
        Err(_) => null_mut(),
    }
}

/// Elementwise broadcasted multiplication `a * b`. Returns `NULL` on null handle or incompatible
/// shapes.
///
/// # Safety
/// `a` and `b` must be valid `SoftMushTensor` pointers (or `NULL`, which returns `NULL`).
#[no_mangle]
pub unsafe extern "C" fn softmush_tensor_mul(
    a: *const SoftMushTensor,
    b: *const SoftMushTensor,
) -> *mut SoftMushTensor {
    if a.is_null() || b.is_null() {
        return null_mut();
    }
    // SAFETY: validated non-null.
    let (ta, tb) = unsafe { (&(*a).0, &(*b).0) };
    match catch_unwind(AssertUnwindSafe(|| ta.mul(tb))) {
        Ok(out) => box_tensor(out),
        Err(_) => null_mut(),
    }
}

/// Matrix multiplication `a @ b` (1-D dot, 2-D GEMM, batched 3-D/N-D). Returns `NULL` on null
/// handle or incompatible shapes.
///
/// # Safety
/// `a` and `b` must be valid `SoftMushTensor` pointers (or `NULL`, which returns `NULL`).
#[no_mangle]
pub unsafe extern "C" fn softmush_tensor_matmul(
    a: *const SoftMushTensor,
    b: *const SoftMushTensor,
) -> *mut SoftMushTensor {
    if a.is_null() || b.is_null() {
        return null_mut();
    }
    // SAFETY: validated non-null.
    let (ta, tb) = unsafe { (&(*a).0, &(*b).0) };
    match catch_unwind(AssertUnwindSafe(|| ta.matmul(tb))) {
        Ok(out) => box_tensor(out),
        Err(_) => null_mut(),
    }
}

/// Softmax along `dim`. Returns `NULL` if `x` is `NULL` or `dim >= x.ndim()`.
///
/// # Safety
/// `x` must be a valid `SoftMushTensor` pointer (or `NULL`).
#[no_mangle]
pub unsafe extern "C" fn softmush_tensor_softmax(
    x: *const SoftMushTensor,
    dim: usize,
) -> *mut SoftMushTensor {
    if x.is_null() {
        return null_mut();
    }
    // SAFETY: validated non-null.
    let tx = unsafe { &(*x).0 };
    if dim >= tx.ndim() {
        return null_mut();
    }
    match catch_unwind(AssertUnwindSafe(|| tx.softmax(dim))) {
        Ok(out) => box_tensor(out),
        Err(_) => null_mut(),
    }
}

/// Elementwise ReLU `max(0, x)`. Returns `NULL` if `x` is `NULL`.
///
/// # Safety
/// `x` must be a valid `SoftMushTensor` pointer (or `NULL`).
#[no_mangle]
pub unsafe extern "C" fn softmush_tensor_relu(x: *const SoftMushTensor) -> *mut SoftMushTensor {
    if x.is_null() {
        return null_mut();
    }
    // SAFETY: validated non-null.
    let tx = unsafe { &(*x).0 };
    match catch_unwind(AssertUnwindSafe(|| tx.relu())) {
        Ok(out) => box_tensor(out),
        Err(_) => null_mut(),
    }
}

/// Scalar sum of all elements in `x` (returns a 0-D tensor). Returns `NULL` if `x` is `NULL`.
///
/// # Safety
/// `x` must be a valid `SoftMushTensor` pointer (or `NULL`).
#[no_mangle]
pub unsafe extern "C" fn softmush_tensor_sum(x: *const SoftMushTensor) -> *mut SoftMushTensor {
    if x.is_null() {
        return null_mut();
    }
    // SAFETY: validated non-null.
    let tx = unsafe { &(*x).0 };
    match catch_unwind(AssertUnwindSafe(|| tx.sum())) {
        Ok(out) => box_tensor(out),
        Err(_) => null_mut(),
    }
}

/// Runs reverse-mode automatic differentiation starting from a 1-element scalar tensor `loss`.
///
/// Returns `SOFTMUSH_INVALID_ARG` if `loss` does not have `numel() == 1`.
///
/// # Safety
/// `loss` must be a valid `SoftMushTensor` pointer.
#[no_mangle]
pub unsafe extern "C" fn softmush_tensor_backward(loss: *const SoftMushTensor) -> i32 {
    if loss.is_null() {
        return SOFTMUSH_NULL_POINTER;
    }
    // SAFETY: validated non-null.
    let t = unsafe { &(*loss).0 };
    if t.numel() != 1 {
        return SOFTMUSH_INVALID_ARG;
    }
    match catch_unwind(AssertUnwindSafe(|| t.backward())) {
        Ok(()) => SOFTMUSH_OK,
        Err(_) => SOFTMUSH_RUNTIME_ERR,
    }
}

/// Clears the accumulated gradient on `handle` (`grad = None`).
///
/// # Safety
/// `handle` must be a valid `SoftMushTensor` pointer.
#[no_mangle]
pub unsafe extern "C" fn softmush_tensor_zero_grad(handle: *mut SoftMushTensor) -> i32 {
    if handle.is_null() {
        return SOFTMUSH_NULL_POINTER;
    }
    // SAFETY: validated non-null.
    unsafe {
        (*handle).0.zero_grad();
    }
    SOFTMUSH_OK
}
