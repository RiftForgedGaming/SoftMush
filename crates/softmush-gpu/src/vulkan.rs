//! Dynamic cross-vendor Vulkan 1.1+ SPIR-V compute backend (`softmush_vulkan.dll` /
//! `libsoftmush_vulkan.so`) resolving all 11 `sm_vk_*` C ABI exports from
//! `vulkan_backend/softmush_vulkan.h` without calling `sm_vk_init` or `sm_vk_device_info` during
//! [`VulkanBackend::load`].
#![allow(unsafe_code)]

use std::ffi::c_char;
use std::path::Path;
use std::ptr::null;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::dynlib::{candidate_library_paths, DynLib};
use crate::types::{
    ActivationKind, BackendDeviceInfo, BackendKind, BinaryOpKind, ComputeBackend, Device, GpuError,
    GpuResult,
};

/// C status code: success (`SM_VK_OK`).
pub const SM_VK_OK: i32 = 0;
/// C status code: no Vulkan device (`SM_VK_ERR_NO_DEVICE`).
pub const SM_VK_ERR_NO_DEVICE: i32 = -4;

/// All 11 C ABI symbols required from `softmush_vulkan.dll` / `libsoftmush_vulkan.so`.
pub const VULKAN_REQUIRED_SYMBOLS: [&str; 11] = [
    "sm_vk_device_info",
    "sm_vk_init",
    "sm_vk_shutdown",
    "sm_vk_gemm_f32",
    "sm_vk_softmax_f32",
    "sm_vk_log_softmax_f32",
    "sm_vk_layernorm_f32",
    "sm_vk_rmsnorm_f32",
    "sm_vk_activation_f32",
    "sm_vk_binary_op_f32",
    "sm_vk_fp8_quant_dequant_f32",
];

/// Raw C ABI device info structure matching `SmVkDeviceInfo` in `softmush_vulkan.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SmVkDeviceInfo {
    /// Queried Vulkan physical device index.
    pub device_index: i32,
    /// Total Vulkan physical device count.
    pub device_count: i32,
    /// Packed Vulkan API version (`VK_API_VERSION_*`).
    pub api_version: u32,
    /// PCI vendor ID (`0x10DE` NVIDIA, `0x1002` AMD, `0x8086` Intel, `0x106B` Apple).
    pub vendor_id: u32,
    /// PCI device ID.
    pub device_id: u32,
    /// Device-local VRAM heap size in bytes.
    pub vram_bytes: u64,
    /// Hardware subgroup / warp / wavefront size.
    pub subgroup_size: u32,
    /// NUL-terminated ASCII physical device name buffer.
    pub name: [c_char; 256],
}

impl Default for SmVkDeviceInfo {
    fn default() -> Self {
        Self {
            device_index: 0,
            device_count: 0,
            api_version: 0,
            vendor_id: 0,
            device_id: 0,
            vram_bytes: 0,
            subgroup_size: 0,
            name: [0; 256],
        }
    }
}

impl SmVkDeviceInfo {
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

type FnVkDeviceInfo = unsafe extern "C" fn(i32, *mut SmVkDeviceInfo) -> i32;
type FnVkInit = unsafe extern "C" fn(i32) -> i32;
type FnVkShutdown = unsafe extern "C" fn();
type FnVkGemmF32 = unsafe extern "C" fn(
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
) -> i32;
type FnVkSoftmax = unsafe extern "C" fn(*const f32, *mut f32, i32, i32) -> i32;
type FnVkLayerNorm =
    unsafe extern "C" fn(*const f32, *const f32, *const f32, *mut f32, i32, i32, f32) -> i32;
type FnVkRmsNorm = unsafe extern "C" fn(*const f32, *const f32, *mut f32, i32, i32, f32) -> i32;
type FnVkActivation = unsafe extern "C" fn(*const f32, *mut f32, i32, i32) -> i32;
type FnVkBinaryOp = unsafe extern "C" fn(*const f32, *const f32, *mut f32, i32, i32) -> i32;
type FnVkFp8QuantDequant = unsafe extern "C" fn(*const f32, *mut f32, i32, f32) -> i32;

#[derive(Clone, Copy)]
struct VulkanSymbols {
    device_info: FnVkDeviceInfo,
    init: FnVkInit,
    shutdown: FnVkShutdown,
    gemm_f32: FnVkGemmF32,
    softmax_f32: FnVkSoftmax,
    log_softmax_f32: FnVkSoftmax,
    layernorm_f32: FnVkLayerNorm,
    rmsnorm_f32: FnVkRmsNorm,
    activation_f32: FnVkActivation,
    binary_op_f32: FnVkBinaryOp,
    fp8_quant_dequant_f32: FnVkFp8QuantDequant,
}

impl VulkanSymbols {
    fn resolve_all(lib: &DynLib) -> GpuResult<Self> {
        let bk = BackendKind::Vulkan;
        // SAFETY: Every symbol name and function pointer type matches `vulkan_backend/softmush_vulkan.h`
        // verbatim. Resolving symbols via `GetProcAddress`/`dlsym` is strictly CPU-only and never
        // calls `sm_vk_init` or `sm_vk_device_info`.
        unsafe {
            Ok(Self {
                device_info: lib.resolve(bk, "sm_vk_device_info")?,
                init: lib.resolve(bk, "sm_vk_init")?,
                shutdown: lib.resolve(bk, "sm_vk_shutdown")?,
                gemm_f32: lib.resolve(bk, "sm_vk_gemm_f32")?,
                softmax_f32: lib.resolve(bk, "sm_vk_softmax_f32")?,
                log_softmax_f32: lib.resolve(bk, "sm_vk_log_softmax_f32")?,
                layernorm_f32: lib.resolve(bk, "sm_vk_layernorm_f32")?,
                rmsnorm_f32: lib.resolve(bk, "sm_vk_rmsnorm_f32")?,
                activation_f32: lib.resolve(bk, "sm_vk_activation_f32")?,
                binary_op_f32: lib.resolve(bk, "sm_vk_binary_op_f32")?,
                fp8_quant_dequant_f32: lib.resolve(bk, "sm_vk_fp8_quant_dequant_f32")?,
            })
        }
    }
}

fn check_rc(op: &'static str, rc: i32) -> GpuResult<()> {
    if rc == SM_VK_OK {
        Ok(())
    } else if rc == SM_VK_ERR_NO_DEVICE {
        Err(GpuError::NoDevice {
            backend: BackendKind::Vulkan,
            detail: format!("{op} returned SM_VK_ERR_NO_DEVICE ({rc})"),
        })
    } else {
        Err(GpuError::BackendStatus {
            backend: BackendKind::Vulkan,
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

/// Dynamically loaded cross-vendor Vulkan 1.1+ SPIR-V compute backend (`softmush_vulkan.dll` /
/// `libsoftmush_vulkan.so`).
///
/// Loading via [`VulkanBackend::load`] or [`VulkanBackend::load_from_path`] is **100% CPU-only**:
/// `sm_vk_init(device_index)` is deferred lazily until the first GPU compute operator is called,
/// and `sm_vk_shutdown()` is called on `Drop` **only** if `sm_vk_init` actually succeeded.
pub struct VulkanBackend {
    lib: Arc<DynLib>,
    syms: VulkanSymbols,
    device_index: usize,
    initialized: AtomicBool,
    init_lock: Mutex<()>,
}

impl std::fmt::Debug for VulkanBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanBackend")
            .field("device_index", &self.device_index)
            .field("library_path", &self.lib.path())
            .field("symbols_resolved", &VULKAN_REQUIRED_SYMBOLS.len())
            .field("initialized", &self.is_initialized())
            .finish()
    }
}

impl VulkanBackend {
    /// Searches standard workspace/system locations for `softmush_vulkan.dll` /
    /// `libsoftmush_vulkan.so` and resolves all 11 C ABI symbols without initializing Vulkan.
    pub fn load(device_index: usize) -> GpuResult<Self> {
        let candidates =
            candidate_library_paths("SOFTMUSH_VULKAN_LIB", "vulkan_backend", "softmush_vulkan");
        let lib = Arc::new(DynLib::open_first(BackendKind::Vulkan, &candidates)?);
        let syms = VulkanSymbols::resolve_all(&lib)?;
        Ok(Self {
            lib,
            syms,
            device_index,
            initialized: AtomicBool::new(false),
            init_lock: Mutex::new(()),
        })
    }

    /// Loads `softmush_vulkan` from an explicit path and resolves all 11 symbols without
    /// initializing Vulkan.
    pub fn load_from_path(path: impl AsRef<Path>, device_index: usize) -> GpuResult<Self> {
        let lib = Arc::new(DynLib::open(BackendKind::Vulkan, path.as_ref())?);
        let syms = VulkanSymbols::resolve_all(&lib)?;
        Ok(Self {
            lib,
            syms,
            device_index,
            initialized: AtomicBool::new(false),
            init_lock: Mutex::new(()),
        })
    }

    /// Path of the loaded Vulkan backend library.
    #[inline]
    pub fn library_path(&self) -> &Path {
        self.lib.path()
    }

    /// Number of C ABI symbols resolved (`11`).
    #[inline]
    pub const fn symbol_count(&self) -> usize {
        VULKAN_REQUIRED_SYMBOLS.len()
    }

    /// Returns `true` if `sm_vk_init` has been invoked on this backend instance.
    #[inline]
    pub fn is_initialized(&self) -> bool {
        self.initialized.load(Ordering::Acquire)
    }

    /// Lazily initializes the Vulkan compute runtime (`sm_vk_init(device_index)`) on first GPU op.
    fn ensure_initialized(&self) -> GpuResult<()> {
        if self.initialized.load(Ordering::Acquire) {
            return Ok(());
        }
        let _guard = self
            .init_lock
            .lock()
            .map_err(|_| GpuError::Runtime("VulkanBackend init mutex poisoned".into()))?;
        if self.initialized.load(Ordering::Acquire) {
            return Ok(());
        }
        let idx = i32::try_from(self.device_index)
            .map_err(|_| GpuError::InvalidArgument("device_index overflows i32".into()))?;
        // SAFETY: `sm_vk_init` initializes the Vulkan runtime for `idx` under `init_lock`.
        let rc = unsafe { (self.syms.init)(idx) };
        check_rc("sm_vk_init", rc)?;
        self.initialized.store(true, Ordering::Release);
        Ok(())
    }

    /// Queries raw [`SmVkDeviceInfo`] via `sm_vk_device_info`.
    ///
    /// Note: opens a Vulkan instance to enumerate physical devices; do not call while GPU access is locked.
    pub fn device_info_raw(&self) -> GpuResult<SmVkDeviceInfo> {
        let idx = i32::try_from(self.device_index)
            .map_err(|_| GpuError::InvalidArgument("device_index overflows i32".into()))?;
        let mut info = SmVkDeviceInfo::default();
        // SAFETY: `info` is an aligned writable `SmVkDeviceInfo` struct.
        let rc = unsafe { (self.syms.device_info)(idx, &mut info) };
        check_rc("sm_vk_device_info", rc)?;
        Ok(info)
    }
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        if self.initialized.swap(false, Ordering::AcqRel) {
            // SAFETY: `sm_vk_init` previously succeeded on this instance; release Vulkan resources.
            unsafe {
                (self.syms.shutdown)();
            }
        }
    }
}

impl ComputeBackend for VulkanBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    fn device(&self) -> Device {
        Device::Vulkan(self.device_index)
    }

    fn device_info(&self) -> GpuResult<BackendDeviceInfo> {
        let raw = self.device_info_raw()?;
        Ok(BackendDeviceInfo {
            kind: BackendKind::Vulkan,
            device_index: raw.device_index.max(0) as usize,
            device_count: raw.device_count.max(0) as usize,
            name: raw.name_string(),
            vram_bytes: raw.vram_bytes,
            free_vram_bytes: None,
            compute_capability: None,
            multiprocessor_count: None,
            api_version: Some(raw.api_version),
            vendor_id: Some(raw.vendor_id),
            device_id: Some(raw.device_id),
            subgroup_size: Some(raw.subgroup_size),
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
        self.ensure_initialized()?;
        // SAFETY: host pointers match validated `[m, k]`, `[k, n]`, `[m, n]` spans.
        let rc = unsafe {
            (self.syms.gemm_f32)(
                a.as_ptr(),
                b.as_ptr(),
                c.as_mut_ptr(),
                mi,
                ki,
                ni,
                i32::from(trans_a),
                i32::from(trans_b),
                alpha,
                beta,
            )
        };
        check_rc("sm_vk_gemm_f32", rc)
    }

    fn softmax_f32(&self, x: &[f32], out: &mut [f32], rows: usize, cols: usize) -> GpuResult<()> {
        let ri = to_i32("rows", rows)?;
        let ci = to_i32("cols", cols)?;
        check_len("x", x.len(), rows * cols)?;
        check_len("out", out.len(), rows * cols)?;
        self.ensure_initialized()?;
        // SAFETY: host slices match `[rows, cols]`.
        let rc = unsafe { (self.syms.softmax_f32)(x.as_ptr(), out.as_mut_ptr(), ri, ci) };
        check_rc("sm_vk_softmax_f32", rc)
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
        self.ensure_initialized()?;
        // SAFETY: host slices match `[rows, cols]`.
        let rc = unsafe { (self.syms.log_softmax_f32)(x.as_ptr(), out.as_mut_ptr(), ri, ci) };
        check_rc("sm_vk_log_softmax_f32", rc)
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
        self.ensure_initialized()?;
        let w_ptr = w.map_or(null(), |s| s.as_ptr());
        let b_ptr = b.map_or(null(), |s| s.as_ptr());
        // SAFETY: host slices match `[rows, d]` / `[d]`.
        let rc = unsafe {
            (self.syms.layernorm_f32)(x.as_ptr(), w_ptr, b_ptr, out.as_mut_ptr(), ri, di, eps)
        };
        check_rc("sm_vk_layernorm_f32", rc)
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
        self.ensure_initialized()?;
        let w_ptr = w.map_or(null(), |s| s.as_ptr());
        // SAFETY: host slices match `[rows, d]` / `[d]`.
        let rc =
            unsafe { (self.syms.rmsnorm_f32)(x.as_ptr(), w_ptr, out.as_mut_ptr(), ri, di, eps) };
        check_rc("sm_vk_rmsnorm_f32", rc)
    }

    fn activation_f32(&self, x: &[f32], out: &mut [f32], kind: ActivationKind) -> GpuResult<()> {
        let ni = to_i32("n", x.len())?;
        check_len("out", out.len(), x.len())?;
        self.ensure_initialized()?;
        // SAFETY: `x` and `out` hold `n` `f32` values.
        let rc =
            unsafe { (self.syms.activation_f32)(x.as_ptr(), out.as_mut_ptr(), ni, kind.as_i32()) };
        check_rc("sm_vk_activation_f32", rc)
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
        self.ensure_initialized()?;
        // SAFETY: `a`, `b`, and `out` hold `n` `f32` values.
        let rc = unsafe {
            (self.syms.binary_op_f32)(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), ni, kind.as_i32())
        };
        check_rc("sm_vk_binary_op_f32", rc)
    }

    fn fp8_quant_dequant_f32(&self, x: &[f32], out: &mut [f32], scale: f32) -> GpuResult<()> {
        let ni = to_i32("n", x.len())?;
        check_len("out", out.len(), x.len())?;
        self.ensure_initialized()?;
        // SAFETY: `x` and `out` hold `n` `f32` values.
        let rc =
            unsafe { (self.syms.fp8_quant_dequant_f32)(x.as_ptr(), out.as_mut_ptr(), ni, scale) };
        check_rc("sm_vk_fp8_quant_dequant_f32", rc)
    }
}
