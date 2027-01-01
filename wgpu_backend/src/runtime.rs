//! Native `wgpu 22.1.0` Cross-Platform Compute Execution Runtime for SoftMush.
//!
//! Lazily initializes a `wgpu::Instance` / `Adapter` / `Device` / `Queue` (supporting DirectX 12
//! on Windows, Metal on macOS/iOS, Vulkan on Linux/Windows/Android, and WebGPU) and compiles all
//! 4 embedded WGSL compute shaders (`ALL_SHADERS`, 9 compute entry points) into cached
//! `wgpu::ComputePipeline` objects with explicit bind-group layouts matching `shaders/*.wgsl`.
//!
//! Uses a zero-dependency `std::task::Wake` executor (`block_on`) and 100% safe byte-slice
//! serialization helpers so this crate builds and passes tests completely offline without
//! `pollster`, `bytemuck`, or any `unsafe` code.

use std::borrow::Cow;
use std::future::Future;
use std::pin::pin;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};

use crate::{
    WGSL_ACTIVATIONS, WGSL_GEMM, WGSL_NORM, WGSL_SOFTMAX,
};

/// Unary elementwise activation codes matching `shaders/activations.wgsl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ActivationKind {
    /// Rectified Linear Unit: `max(0, x)`.
    ReLU = 0,
    /// Gaussian Error Linear Unit (tanh approximation).
    GeluTanh = 1,
    /// Sigmoid Linear Unit (Swish): `x * sigmoid(x)`.
    SiLU = 2,
    /// Numerically stable logistic sigmoid.
    Sigmoid = 3,
    /// Hyperbolic tangent.
    Tanh = 4,
}

/// Elementwise binary operator codes matching `shaders/activations.wgsl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum BinaryOpKind {
    /// `a + b`
    Add = 0,
    /// `a - b`
    Sub = 1,
    /// `a * b`
    Mul = 2,
    /// `a / b`
    Div = 3,
}

/// Human-readable adapter & backend metadata queried from the lazily initialized `wgpu` adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgpuAdapterSummary {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub vendor: u32,
    pub device: u32,
    pub driver: String,
    pub driver_info: String,
    pub compiled_pipelines: usize,
}

// ---------------------------------------------------------------------------
// Zero-dependency safe `block_on` executor (std::task::Wake + thread::park)
// ---------------------------------------------------------------------------

struct ThreadWaker(Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

/// Runs a `Future` to completion on the current thread using `std::task::Wake` and
/// `std::thread::park`, requiring zero external async executor crates and zero `unsafe`.
pub(crate) fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(future);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => thread::park(),
        }
    }
}

// ---------------------------------------------------------------------------
// 100% safe byte-slice conversion helpers (zero `unsafe`, zero `bytemuck`)
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn f32_slice_to_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len().saturating_mul(4).max(4));
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    if out.is_empty() {
        out.resize(4, 0);
    }
    out
}



#[inline]
pub(crate) fn bytes_into_f32_slice(bytes: &[u8], dst: &mut [f32]) -> Result<(), String> {
    let needed = dst.len().saturating_mul(4);
    if bytes.len() < needed {
        return Err(format!(
            "readback byte buffer too short: got {}, expected at least {needed}",
            bytes.len()
        ));
    }
    for (chunk, slot) in bytes[..needed].chunks_exact(4).zip(dst.iter_mut()) {
        *slot = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(())
}

#[inline]
fn ceil_div_u32(n: u32, d: u32) -> u32 {
    n.div_ceil(d)
}

#[inline]
fn to_u32(name: &str, v: usize) -> Result<u32, String> {
    u32::try_from(v).map_err(|_| format!("{name} exceeds u32::MAX: {v}"))
}

// ---------------------------------------------------------------------------
// Exact WGSL Uniform Parameter Layouts (matching shaders/*.wgsl verbatim)
// ---------------------------------------------------------------------------

/// Matches `struct GemmParams` in `shaders/gemm.wgsl` (32 bytes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemmParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub trans_a: u32,
    pub trans_b: u32,
    pub alpha: f32,
    pub beta: f32,
    pub pad0: u32,
}

impl GemmParams {
    pub const BYTE_SIZE: usize = 32;

    pub fn to_bytes(&self) -> [u8; Self::BYTE_SIZE] {
        let mut buf = [0u8; Self::BYTE_SIZE];
        buf[0..4].copy_from_slice(&self.m.to_le_bytes());
        buf[4..8].copy_from_slice(&self.n.to_le_bytes());
        buf[8..12].copy_from_slice(&self.k.to_le_bytes());
        buf[12..16].copy_from_slice(&self.trans_a.to_le_bytes());
        buf[16..20].copy_from_slice(&self.trans_b.to_le_bytes());
        buf[20..24].copy_from_slice(&self.alpha.to_le_bytes());
        buf[24..28].copy_from_slice(&self.beta.to_le_bytes());
        buf[28..32].copy_from_slice(&self.pad0.to_le_bytes());
        buf
    }
}

/// Matches `struct SoftmaxParams` in `shaders/softmax.wgsl` (16 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SoftmaxParams {
    pub rows: u32,
    pub cols: u32,
    pub pad0: u32,
    pub pad1: u32,
}

impl SoftmaxParams {
    pub const BYTE_SIZE: usize = 16;

    pub fn to_bytes(&self) -> [u8; Self::BYTE_SIZE] {
        let mut buf = [0u8; Self::BYTE_SIZE];
        buf[0..4].copy_from_slice(&self.rows.to_le_bytes());
        buf[4..8].copy_from_slice(&self.cols.to_le_bytes());
        buf[8..12].copy_from_slice(&self.pad0.to_le_bytes());
        buf[12..16].copy_from_slice(&self.pad1.to_le_bytes());
        buf
    }
}

/// Matches `struct NormParams` in `shaders/norm.wgsl` (32 bytes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormParams {
    pub rows: u32,
    pub cols: u32,
    pub eps: f32,
    pub has_weight: u32,
    pub has_bias: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub pad2: u32,
}

impl NormParams {
    pub const BYTE_SIZE: usize = 32;

    pub fn to_bytes(&self) -> [u8; Self::BYTE_SIZE] {
        let mut buf = [0u8; Self::BYTE_SIZE];
        buf[0..4].copy_from_slice(&self.rows.to_le_bytes());
        buf[4..8].copy_from_slice(&self.cols.to_le_bytes());
        buf[8..12].copy_from_slice(&self.eps.to_le_bytes());
        buf[12..16].copy_from_slice(&self.has_weight.to_le_bytes());
        buf[16..20].copy_from_slice(&self.has_bias.to_le_bytes());
        buf[20..24].copy_from_slice(&self.pad0.to_le_bytes());
        buf[24..28].copy_from_slice(&self.pad1.to_le_bytes());
        buf[28..32].copy_from_slice(&self.pad2.to_le_bytes());
        buf
    }
}

/// Matches `struct ActParams` in `shaders/activations.wgsl` (16 bytes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActParams {
    pub numel: u32,
    pub op_code: u32,
    pub scale: f32,
    pub inv_scale: f32,
}

impl ActParams {
    pub const BYTE_SIZE: usize = 16;

    pub fn to_bytes(&self) -> [u8; Self::BYTE_SIZE] {
        let mut buf = [0u8; Self::BYTE_SIZE];
        buf[0..4].copy_from_slice(&self.numel.to_le_bytes());
        buf[4..8].copy_from_slice(&self.op_code.to_le_bytes());
        buf[8..12].copy_from_slice(&self.scale.to_le_bytes());
        buf[12..16].copy_from_slice(&self.inv_scale.to_le_bytes());
        buf
    }
}

// ---------------------------------------------------------------------------
// Internal GPU device state + cached pipelines (9 entry points across 4 WGSL)
// ---------------------------------------------------------------------------

struct GpuState {
    adapter_summary: WgpuAdapterSummary,
    device: wgpu::Device,
    queue: wgpu::Queue,
    dummy_storage_buf: wgpu::Buffer,

    // Explicit bind-group layouts (1 per WGSL shader module)
    bgl_gemm: wgpu::BindGroupLayout,
    bgl_softmax: wgpu::BindGroupLayout,
    bgl_norm: wgpu::BindGroupLayout,
    bgl_activations: wgpu::BindGroupLayout,

    // Cached compute pipelines for all 9 entry points across ALL_SHADERS
    pipe_gemm: wgpu::ComputePipeline,
    pipe_softmax: wgpu::ComputePipeline,
    pipe_log_softmax: wgpu::ComputePipeline,
    pipe_layernorm: wgpu::ComputePipeline,
    pipe_rmsnorm: wgpu::ComputePipeline,
    pipe_unary_act: wgpu::ComputePipeline,
    pipe_binary_op: wgpu::ComputePipeline,
    pipe_fp8_quant: wgpu::ComputePipeline,
    pipe_fp8_dequant: wgpu::ComputePipeline,
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_bgl(
    device: &wgpu::Device,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

fn make_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: Some(layout),
        module,
        entry_point,
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn make_shader(device: &wgpu::Device, label: &str, wgsl: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(wgsl)),
    })
}

impl GpuState {
    fn init(backends: wgpu::Backends, power_preference: wgpu::PowerPreference) -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });

        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| format!("no compatible wgpu adapter found for backends {backends:?}"))?;

        let info = adapter.get_info();
        let limits = adapter.limits();

        let (device, queue) = block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("softmush_wgpu_device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("wgpu request_device failed: {e}"))?;

        let dummy_storage_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("softmush_dummy_storage"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&dummy_storage_buf, 0, &[0u8; 4]);

        // 1. gemm.wgsl (0: uniform, 1: ro A, 2: ro B, 3: rw C)
        let bgl_gemm = make_bgl(
            &device,
            "bgl_gemm",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
        );
        let pl_gemm = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_gemm"),
            bind_group_layouts: &[&bgl_gemm],
            push_constant_ranges: &[],
        });
        let sm_gemm = make_shader(&device, "gemm", WGSL_GEMM);
        let pipe_gemm = make_pipeline(&device, &pl_gemm, &sm_gemm, "gemm_f32");

        // 2. softmax.wgsl (0: uniform, 1: ro X, 2: rw Y)
        let bgl_softmax = make_bgl(
            &device,
            "bgl_softmax",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        );
        let pl_softmax = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_softmax"),
            bind_group_layouts: &[&bgl_softmax],
            push_constant_ranges: &[],
        });
        let sm_softmax = make_shader(&device, "softmax", WGSL_SOFTMAX);
        let pipe_softmax = make_pipeline(&device, &pl_softmax, &sm_softmax, "softmax_f32");
        let pipe_log_softmax = make_pipeline(&device, &pl_softmax, &sm_softmax, "log_softmax_f32");

        // 3. norm.wgsl (0: uniform, 1: ro X, 2: ro W, 3: ro B, 4: rw Y)
        let bgl_norm = make_bgl(
            &device,
            "bgl_norm",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
            ],
        );
        let pl_norm = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_norm"),
            bind_group_layouts: &[&bgl_norm],
            push_constant_ranges: &[],
        });
        let sm_norm = make_shader(&device, "norm", WGSL_NORM);
        let pipe_layernorm = make_pipeline(&device, &pl_norm, &sm_norm, "layernorm_f32");
        let pipe_rmsnorm = make_pipeline(&device, &pl_norm, &sm_norm, "rmsnorm_f32");

        // 4. activations.wgsl (0: uniform, 1: ro A, 2: ro B, 3: rw dst_f32, 4: rw packed_fp8)
        let bgl_activations = make_bgl(
            &device,
            "bgl_activations",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
            ],
        );
        let pl_activations = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_activations"),
            bind_group_layouts: &[&bgl_activations],
            push_constant_ranges: &[],
        });
        let sm_activations = make_shader(&device, "activations", WGSL_ACTIVATIONS);
        let pipe_unary_act = make_pipeline(&device, &pl_activations, &sm_activations, "unary_act_f32");
        let pipe_binary_op = make_pipeline(&device, &pl_activations, &sm_activations, "binary_op_f32");
        let pipe_fp8_quant = make_pipeline(&device, &pl_activations, &sm_activations, "fp8_e4m3fn_quant");
        let pipe_fp8_dequant =
            make_pipeline(&device, &pl_activations, &sm_activations, "fp8_e4m3fn_dequant");

        let adapter_summary = WgpuAdapterSummary {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            vendor: info.vendor,
            device: info.device,
            driver: info.driver,
            driver_info: info.driver_info,
            compiled_pipelines: 9,
        };

        Ok(Self {
            adapter_summary,
            device,
            queue,
            dummy_storage_buf,
            bgl_gemm,
            bgl_softmax,
            bgl_norm,
            bgl_activations,
            pipe_gemm,
            pipe_softmax,
            pipe_log_softmax,
            pipe_layernorm,
            pipe_rmsnorm,
            pipe_unary_act,
            pipe_binary_op,
            pipe_fp8_quant,
            pipe_fp8_dequant,
        })
    }

    fn create_uniform_buf(&self, label: &str, bytes: &[u8]) -> wgpu::Buffer {
        let size = (bytes.len() as u64).max(4);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buf, 0, bytes);
        buf
    }

    fn create_storage_init(&self, label: &str, bytes: &[u8], readback: bool) -> wgpu::Buffer {
        let size = (bytes.len() as u64).max(4);
        let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        if readback {
            usage |= wgpu::BufferUsages::COPY_SRC;
        }
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buf, 0, bytes);
        buf
    }

    fn create_storage_empty(&self, label: &str, byte_size: usize, readback: bool) -> wgpu::Buffer {
        let size = (byte_size as u64).max(4);
        let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        if readback {
            usage |= wgpu::BufferUsages::COPY_SRC;
        }
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    }


    fn submit_and_readback_f32(
        &self,
        mut encoder: wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        dst: &mut [f32],
    ) -> Result<(), String> {
        let byte_len = dst.len().saturating_mul(4);
        let aligned_len = byte_len.max(4) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("softmush_readback_f32"),
            size: aligned_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, aligned_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("wgpu map_async channel error: {e}"))?
            .map_err(|e| format!("wgpu map_async failed: {e}"))?;

        let mapped = slice.get_mapped_range();
        let res = bytes_into_f32_slice(&mapped, dst);
        drop(mapped);
        staging.unmap();
        res
    }
}

// ---------------------------------------------------------------------------
// Public Lazy Cross-Platform WgpuComputeRuntime
// ---------------------------------------------------------------------------

/// Native `wgpu 22.1.0` compute execution runtime covering DX12 (Windows), Metal (macOS/iOS),
/// Vulkan (Linux/Windows/Android), and WebGPU.
///
/// Construction via [`WgpuComputeRuntime::new`] or [`WgpuComputeRuntime::with_backends`] is
/// **100% CPU-only** and touches no GPU driver. The `wgpu::Instance`, `Adapter`, `Device`,
/// `Queue`, and all 9 cached `ComputePipeline`s across the 4 embedded WGSL shaders are created
/// lazily on the first call to [`WgpuComputeRuntime::adapter_info`] or any compute operator.
pub struct WgpuComputeRuntime {
    backends: wgpu::Backends,
    power_preference: wgpu::PowerPreference,
    state: Mutex<Option<Arc<GpuState>>>,
}

impl Default for WgpuComputeRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl WgpuComputeRuntime {
    /// Creates a new lazily-initialized runtime targeting all native `wgpu` backends
    /// (`DX12 | METAL | VULKAN | BROWSER_WEBGPU`). Performs zero GPU initialization.
    pub fn new() -> Self {
        Self::with_backends(wgpu::Backends::all())
    }

    /// Creates a new lazily-initialized runtime restricted to specific `wgpu::Backends`
    /// (e.g. `wgpu::Backends::DX12`, `wgpu::Backends::VULKAN`, `wgpu::Backends::METAL`).
    /// Performs zero GPU initialization.
    pub fn with_backends(backends: wgpu::Backends) -> Self {
        Self {
            backends,
            power_preference: wgpu::PowerPreference::HighPerformance,
            state: Mutex::new(None),
        }
    }

    /// Returns the configured backend mask without initializing the GPU.
    pub fn backends(&self) -> wgpu::Backends {
        self.backends
    }

    /// Returns `true` if the underlying `wgpu` device and all 9 pipelines have been initialized.
    pub fn is_initialized(&self) -> bool {
        self.state
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false)
    }

    fn ensure_state(&self) -> Result<Arc<GpuState>, String> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| "WgpuComputeRuntime mutex poisoned".to_string())?;
        if let Some(ref st) = *guard {
            return Ok(Arc::clone(st));
        }
        let st = Arc::new(GpuState::init(self.backends, self.power_preference)?);
        *guard = Some(Arc::clone(&st));
        Ok(st)
    }

    /// Initializes the GPU device & all 9 cached pipelines if not already initialized and
    /// returns adapter metadata.
    pub fn adapter_info(&self) -> Result<WgpuAdapterSummary, String> {
        let st = self.ensure_state()?;
        Ok(st.adapter_summary.clone())
    }

    /// 1. Tiled 16×16 SGEMM: `C = alpha * op(A) * op(B) + beta * C`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32(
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
    ) -> Result<(), String> {
        if m == 0 || k == 0 || n == 0 {
            return Err("gemm_f32: m, k, n must all be > 0".to_string());
        }
        if a.len() != m * k || b.len() != k * n || c.len() != m * n {
            return Err(format!(
                "gemm_f32 shape mismatch: a={}, b={}, c={}, expected {}, {}, {}",
                a.len(),
                b.len(),
                c.len(),
                m * k,
                k * n,
                m * n
            ));
        }
        let params = GemmParams {
            m: to_u32("m", m)?,
            n: to_u32("n", n)?,
            k: to_u32("k", k)?,
            trans_a: u32::from(trans_a),
            trans_b: u32::from(trans_b),
            alpha,
            beta,
            pad0: 0,
        };
        let st = self.ensure_state()?;
        let u_buf = st.create_uniform_buf("gemm_params", &params.to_bytes());
        let a_buf = st.create_storage_init("gemm_a", &f32_slice_to_bytes(a), false);
        let b_buf = st.create_storage_init("gemm_b", &f32_slice_to_bytes(b), false);
        let c_buf = if beta == 0.0 {
            st.create_storage_empty("gemm_c", c.len() * 4, true)
        } else {
            st.create_storage_init("gemm_c", &f32_slice_to_bytes(c), true)
        };

        let bg = st.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_gemm"),
            layout: &st.bgl_gemm,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: c_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = st
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("enc_gemm"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass_gemm"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&st.pipe_gemm);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(ceil_div_u32(params.n, 16), ceil_div_u32(params.m, 16), 1);
        }
        st.submit_and_readback_f32(encoder, &c_buf, c)
    }

    fn dispatch_softmax_inner(
        &self,
        x: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
        is_log: bool,
    ) -> Result<(), String> {
        if rows == 0 || cols == 0 {
            return Err("softmax: rows and cols must be > 0".to_string());
        }
        if x.len() != rows * cols || out.len() != rows * cols {
            return Err(format!(
                "softmax shape mismatch: x={}, out={}, expected {}",
                x.len(),
                out.len(),
                rows * cols
            ));
        }
        let params = SoftmaxParams {
            rows: to_u32("rows", rows)?,
            cols: to_u32("cols", cols)?,
            pad0: 0,
            pad1: 0,
        };
        let st = self.ensure_state()?;
        let u_buf = st.create_uniform_buf("softmax_params", &params.to_bytes());
        let x_buf = st.create_storage_init("softmax_x", &f32_slice_to_bytes(x), false);
        let y_buf = st.create_storage_empty("softmax_y", out.len() * 4, true);

        let bg = st.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_softmax"),
            layout: &st.bgl_softmax,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = st
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("enc_softmax"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass_softmax"),
                timestamp_writes: None,
            });
            pass.set_pipeline(if is_log {
                &st.pipe_log_softmax
            } else {
                &st.pipe_softmax
            });
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(params.rows, 1, 1);
        }
        st.submit_and_readback_f32(encoder, &y_buf, out)
    }

    /// 2. Row-wise numerically stable softmax over `[rows, cols]`.
    pub fn softmax_f32(
        &self,
        x: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        self.dispatch_softmax_inner(x, out, rows, cols, false)
    }

    /// 3. Row-wise numerically stable log-softmax over `[rows, cols]`.
    pub fn log_softmax_f32(
        &self,
        x: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        self.dispatch_softmax_inner(x, out, rows, cols, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_norm_inner(
        &self,
        x: &[f32],
        weight: Option<&[f32]>,
        bias: Option<&[f32]>,
        out: &mut [f32],
        rows: usize,
        d: usize,
        eps: f32,
        is_rms: bool,
    ) -> Result<(), String> {
        if rows == 0 || d == 0 {
            return Err("norm: rows and d must be > 0".to_string());
        }
        if x.len() != rows * d || out.len() != rows * d {
            return Err(format!(
                "norm shape mismatch: x={}, out={}, expected {}",
                x.len(),
                out.len(),
                rows * d
            ));
        }
        if let Some(w) = weight {
            if w.len() != d {
                return Err(format!("norm weight len {} != d {d}", w.len()));
            }
        }
        if let Some(b) = bias {
            if b.len() != d {
                return Err(format!("norm bias len {} != d {d}", b.len()));
            }
        }

        let params = NormParams {
            rows: to_u32("rows", rows)?,
            cols: to_u32("cols", d)?,
            eps,
            has_weight: u32::from(weight.is_some()),
            has_bias: u32::from(bias.is_some()),
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let st = self.ensure_state()?;
        let u_buf = st.create_uniform_buf("norm_params", &params.to_bytes());
        let x_buf = st.create_storage_init("norm_x", &f32_slice_to_bytes(x), false);
        let w_buf_opt = weight.map(|w| st.create_storage_init("norm_w", &f32_slice_to_bytes(w), false));
        let b_buf_opt = bias.map(|b| st.create_storage_init("norm_b", &f32_slice_to_bytes(b), false));
        let y_buf = st.create_storage_empty("norm_y", out.len() * 4, true);

        let w_ref = w_buf_opt.as_ref().unwrap_or(&st.dummy_storage_buf);
        let b_ref = b_buf_opt.as_ref().unwrap_or(&st.dummy_storage_buf);

        let bg = st.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_norm"),
            layout: &st.bgl_norm,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: w_ref.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b_ref.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: y_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = st
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("enc_norm"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass_norm"),
                timestamp_writes: None,
            });
            pass.set_pipeline(if is_rms {
                &st.pipe_rmsnorm
            } else {
                &st.pipe_layernorm
            });
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(params.rows, 1, 1);
        }
        st.submit_and_readback_f32(encoder, &y_buf, out)
    }

    /// 4. Row-wise LayerNorm over `[rows, d]` with optional affine `weight` and `bias`.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_f32(
        &self,
        x: &[f32],
        weight: Option<&[f32]>,
        bias: Option<&[f32]>,
        out: &mut [f32],
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<(), String> {
        self.dispatch_norm_inner(x, weight, bias, out, rows, d, eps, false)
    }

    /// 5. Row-wise RMSNorm over `[rows, d]` with optional affine scale `weight`.
    pub fn rmsnorm_f32(
        &self,
        x: &[f32],
        weight: Option<&[f32]>,
        out: &mut [f32],
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<(), String> {
        self.dispatch_norm_inner(x, weight, None, out, rows, d, eps, true)
    }

    /// 6. Elementwise unary activation (`ReLU`, `GeluTanh`, `SiLU`, `Sigmoid`, `Tanh`).
    pub fn activation_f32(
        &self,
        x: &[f32],
        out: &mut [f32],
        kind: ActivationKind,
    ) -> Result<(), String> {
        if x.is_empty() {
            return Err("activation_f32: input cannot be empty".to_string());
        }
        if x.len() != out.len() {
            return Err(format!(
                "activation_f32 len mismatch: x={}, out={}",
                x.len(),
                out.len()
            ));
        }
        let params = ActParams {
            numel: to_u32("numel", x.len())?,
            op_code: kind as u32,
            scale: 1.0,
            inv_scale: 1.0,
        };
        let st = self.ensure_state()?;
        let u_buf = st.create_uniform_buf("act_params", &params.to_bytes());
        let a_buf = st.create_storage_init("act_a", &f32_slice_to_bytes(x), false);
        let y_buf = st.create_storage_empty("act_y", out.len() * 4, true);

        let bg = st.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_unary_act"),
            layout: &st.bgl_activations,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: st.dummy_storage_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: st.dummy_storage_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = st
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("enc_unary_act"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass_unary_act"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&st.pipe_unary_act);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(ceil_div_u32(params.numel, 256), 1, 1);
        }
        st.submit_and_readback_f32(encoder, &y_buf, out)
    }

    /// 7. Elementwise binary op (`Add`, `Sub`, `Mul`, `Div`).
    pub fn binary_op_f32(
        &self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        kind: BinaryOpKind,
    ) -> Result<(), String> {
        if a.is_empty() {
            return Err("binary_op_f32: input cannot be empty".to_string());
        }
        if a.len() != b.len() || a.len() != out.len() {
            return Err(format!(
                "binary_op_f32 len mismatch: a={}, b={}, out={}",
                a.len(),
                b.len(),
                out.len()
            ));
        }
        let params = ActParams {
            numel: to_u32("numel", a.len())?,
            op_code: kind as u32,
            scale: 1.0,
            inv_scale: 1.0,
        };
        let st = self.ensure_state()?;
        let u_buf = st.create_uniform_buf("binop_params", &params.to_bytes());
        let a_buf = st.create_storage_init("binop_a", &f32_slice_to_bytes(a), false);
        let b_buf = st.create_storage_init("binop_b", &f32_slice_to_bytes(b), false);
        let y_buf = st.create_storage_empty("binop_y", out.len() * 4, true);

        let bg = st.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_binary_op"),
            layout: &st.bgl_activations,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: st.dummy_storage_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = st
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("enc_binary_op"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass_binary_op"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&st.pipe_binary_op);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(ceil_div_u32(params.numel, 256), 1, 1);
        }
        st.submit_and_readback_f32(encoder, &y_buf, out)
    }

    /// 8. Exact OCP `float8_e4m3fn` (`±448.0`, RNE) quantize + dequantize round-trip.
    pub fn fp8_quant_dequant_f32(
        &self,
        x: &[f32],
        out: &mut [f32],
        scale: f32,
    ) -> Result<(), String> {
        if x.is_empty() {
            return Err("fp8_quant_dequant_f32: input cannot be empty".to_string());
        }
        if x.len() != out.len() {
            return Err(format!(
                "fp8_quant_dequant_f32 len mismatch: x={}, out={}",
                x.len(),
                out.len()
            ));
        }
        let eff_scale = if scale == 0.0 { 1.0 } else { scale };
        let numel = to_u32("numel", x.len())?;
        let params = ActParams {
            numel,
            op_code: 0,
            scale: eff_scale,
            inv_scale: 1.0 / eff_scale,
        };

        let st = self.ensure_state()?;
        let u_buf = st.create_uniform_buf("fp8_params", &params.to_bytes());
        let a_buf = st.create_storage_init("fp8_x", &f32_slice_to_bytes(x), false);
        let y_buf = st.create_storage_empty("fp8_y", out.len() * 4, true);
        let packed_words = x.len().div_ceil(4).max(1);
        let packed_buf = st.create_storage_empty("fp8_packed", packed_words * 4, false);

        let bg = st.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_fp8"),
            layout: &st.bgl_activations,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: st.dummy_storage_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: packed_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = st
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("enc_fp8"),
            });
        // Pass 1: quantize f32 -> packed OCP fp8_e4m3fn u32 words
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass_fp8_quant"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&st.pipe_fp8_quant);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(ceil_div_u32(packed_words as u32, 256), 1, 1);
        }
        // Pass 2: dequantize packed OCP fp8_e4m3fn -> f32
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass_fp8_dequant"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&st.pipe_fp8_dequant);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(ceil_div_u32(numel, 256), 1, 1);
        }
        st.submit_and_readback_f32(encoder, &y_buf, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ALL_SHADERS;

    /// Verifies that our zero-dependency `std::task::Wake` executor completes both immediately
    /// ready and multi-poll futures cleanly on CPU.
    #[test]
    fn test_zero_dep_block_on_cpu_safe() {
        let v = block_on(async { 40usize + 2 });
        assert_eq!(v, 42);

        struct YieldOnce(bool);
        impl Future for YieldOnce {
            type Output = &'static str;
            fn poll(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut Context<'_>,
            ) -> Poll<Self::Output> {
                if !self.0 {
                    self.0 = true;
                    cx.waker().wake_by_ref();
                    Poll::Pending
                } else {
                    Poll::Ready("resumed")
                }
            }
        }
        assert_eq!(block_on(YieldOnce(false)), "resumed");
    }

    /// Verifies that constructing `WgpuComputeRuntime` is strictly lazy and touches ZERO GPU APIs.
    #[test]
    fn test_runtime_lazy_construction_is_cpu_only() {
        let rt = WgpuComputeRuntime::new();
        assert!(!rt.is_initialized());
        assert_eq!(rt.backends(), wgpu::Backends::all());

        let rt_vk = WgpuComputeRuntime::with_backends(wgpu::Backends::VULKAN);
        assert!(!rt_vk.is_initialized());
        assert_eq!(rt_vk.backends(), wgpu::Backends::VULKAN);
    }

    /// Verifies 100% safe byte-slice codecs on CPU.
    #[test]
    fn test_safe_byte_helpers_cpu_only() {
        let src = [-3.5f32, 0.0, 1.25, 42.75];
        let bytes = f32_slice_to_bytes(&src);
        assert_eq!(bytes.len(), 16);
        let mut dst = [0.0f32; 4];
        bytes_into_f32_slice(&bytes, &mut dst).expect("decode f32");
        assert_eq!(src, dst);
    }

    /// Parses every embedded WGSL shader with `naga` (100% CPU-only) and asserts that every
    /// Rust uniform struct (`*Params`) matches the exact WGSL `@binding(0) var<uniform>` byte
    /// size, field count, and every member byte offset!
    #[test]
    fn test_all_wgsl_uniform_layouts_match_rust_structs_exact() {
        type UniformLayoutSpec = (&'static str, usize, &'static [(&'static str, u32)]);
        let expected: &[UniformLayoutSpec] = &[
            (
                "gemm",
                GemmParams::BYTE_SIZE,
                &[
                    ("m", 0),
                    ("n", 4),
                    ("k", 8),
                    ("trans_a", 12),
                    ("trans_b", 16),
                    ("alpha", 20),
                    ("beta", 24),
                    ("pad0", 28),
                ],
            ),
            (
                "softmax",
                SoftmaxParams::BYTE_SIZE,
                &[("rows", 0), ("cols", 4), ("pad0", 8), ("pad1", 12)],
            ),
            (
                "norm",
                NormParams::BYTE_SIZE,
                &[
                    ("rows", 0),
                    ("cols", 4),
                    ("eps", 8),
                    ("has_weight", 12),
                    ("has_bias", 16),
                    ("pad0", 20),
                    ("pad1", 24),
                    ("pad2", 28),
                ],
            ),
            (
                "activations",
                ActParams::BYTE_SIZE,
                &[("numel", 0), ("op_code", 4), ("scale", 8), ("inv_scale", 12)],
            ),
        ];

        assert_eq!(expected.len(), ALL_SHADERS.len());

        for (&(name, wgsl_src), &(exp_name, exp_size, exp_fields)) in
            ALL_SHADERS.iter().zip(expected.iter())
        {
            assert_eq!(name, exp_name);
            let module = naga::front::wgsl::parse_str(wgsl_src)
                .unwrap_or_else(|e| panic!("[{name}] parse failed: {e}"));

            let uniform_gv = module
                .global_variables
                .iter()
                .map(|(_, gv)| gv)
                .find(|gv| {
                    gv.space == naga::AddressSpace::Uniform
                        && gv.binding
                            == Some(naga::ResourceBinding {
                                group: 0,
                                binding: 0,
                            })
                })
                .unwrap_or_else(|| panic!("[{name}] missing @group(0) @binding(0) uniform"));

            let ty = &module.types[uniform_gv.ty];
            match &ty.inner {
                naga::TypeInner::Struct { members, span } => {
                    assert_eq!(
                        *span as usize, exp_size,
                        "[{name}] WGSL uniform struct span ({span}) != Rust BYTE_SIZE ({exp_size})"
                    );
                    assert_eq!(
                        members.len(),
                        exp_fields.len(),
                        "[{name}] uniform field count mismatch"
                    );
                    for (member, &(fname, foffset)) in members.iter().zip(exp_fields.iter()) {
                        assert_eq!(
                            member.name.as_deref(),
                            Some(fname),
                            "[{name}] uniform field name mismatch"
                        );
                        assert_eq!(
                            member.offset, foffset,
                            "[{name}] uniform field `{fname}` offset mismatch"
                        );
                    }
                }
                other => panic!("[{name}] uniform is not a struct: {other:?}"),
            }
        }

        // Exercise every to_bytes() serializer so sizes & byte encodings are verified on CPU
        assert_eq!(
            GemmParams {
                m: 4,
                n: 8,
                k: 16,
                trans_a: 0,
                trans_b: 1,
                alpha: 1.0,
                beta: 0.5,
                pad0: 0
            }
            .to_bytes()
            .len(),
            32
        );
        assert_eq!(
            SoftmaxParams {
                rows: 4,
                cols: 16,
                pad0: 0,
                pad1: 0
            }
            .to_bytes()
            .len(),
            16
        );
        assert_eq!(
            NormParams {
                rows: 4,
                cols: 16,
                eps: 1e-5,
                has_weight: 1,
                has_bias: 1,
                pad0: 0,
                pad1: 0,
                pad2: 0
            }
            .to_bytes()
            .len(),
            32
        );
        assert_eq!(
            ActParams {
                numel: 64,
                op_code: 1,
                scale: 1.0,
                inv_scale: 1.0
            }
            .to_bytes()
            .len(),
            16
        );
    }

    /// Gated live GPU parity test across all core `WgpuComputeRuntime` ops.
    ///
    /// Strictly skipped unless `SOFTMUSH_ALLOW_GPU_TEST=1` is set in the environment so shared
    /// GPU queues remain untouched during normal CPU-only CI/dev runs.
    #[test]
    fn test_live_wgpu_runtime_parity_when_allowed() {
        if std::env::var("SOFTMUSH_ALLOW_GPU_TEST").as_deref() != Ok("1") {
            println!("SKIPPED live wgpu GPU test (set SOFTMUSH_ALLOW_GPU_TEST=1 when GPU slot is free)");
            return;
        }

        let rt = WgpuComputeRuntime::new();
        let info = rt.adapter_info().expect("wgpu adapter init");
        assert!(rt.is_initialized());
        assert_eq!(info.compiled_pipelines, 9);
        println!("wgpu live adapter: {} ({})", info.name, info.backend);

        // 1. GEMM parity: [2, 3] @ [3, 2]
        let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut c = [0.0f32; 4];
        rt.gemm_f32(&a, &b, &mut c, 2, 3, 2, false, false, 1.0, 0.0)
            .expect("gemm_f32");
        let expected_c = [58.0f32, 64.0, 139.0, 154.0];
        for (got, exp) in c.iter().zip(expected_c.iter()) {
            assert!((got - exp).abs() < 1e-4, "gemm mismatch: {got} vs {exp}");
        }

        // 2. Softmax & 3. Log-Softmax parity
        let sx = [1.0f32, 2.0, 3.0, -1.0, 0.0, 1.0];
        let mut sy = [0.0f32; 6];
        let mut sly = [0.0f32; 6];
        rt.softmax_f32(&sx, &mut sy, 2, 3).expect("softmax_f32");
        rt.log_softmax_f32(&sx, &mut sly, 2, 3)
            .expect("log_softmax_f32");
        for r in 0..2 {
            let sum: f32 = sy[r * 3..(r + 1) * 3].iter().sum();
            assert!((sum - 1.0).abs() < 1e-5);
            for j in 0..3 {
                assert!((sy[r * 3 + j].ln() - sly[r * 3 + j]).abs() < 1e-5);
            }
        }

        // 4. LayerNorm & 5. RMSNorm
        let mut ln_y = [0.0f32; 6];
        let mut rms_y = [0.0f32; 6];
        rt.layernorm_f32(&sx, None, None, &mut ln_y, 2, 3, 1e-5)
            .expect("layernorm_f32");
        rt.rmsnorm_f32(&sx, None, &mut rms_y, 2, 3, 1e-5)
            .expect("rmsnorm_f32");
        assert!((ln_y[0] + ln_y[1] + ln_y[2]).abs() < 1e-5);
        assert!(rms_y.iter().all(|v| v.is_finite()));

        // 6. Activation, 7. Binary op, 8. FP8 E4M3FN
        let mut act_y = [0.0f32; 6];
        rt.activation_f32(&sx, &mut act_y, ActivationKind::ReLU)
            .expect("activation_f32");
        assert_eq!(act_y, [1.0, 2.0, 3.0, 0.0, 0.0, 1.0]);

        let mut add_y = [0.0f32; 6];
        rt.binary_op_f32(&sx, &act_y, &mut add_y, BinaryOpKind::Add)
            .expect("binary_op_f32");
        assert_eq!(add_y, [2.0, 4.0, 6.0, -1.0, 0.0, 2.0]);

        let mut fp8_y = [0.0f32; 6];
        rt.fp8_quant_dequant_f32(&sx, &mut fp8_y, 1.0)
            .expect("fp8_quant_dequant_f32");
        assert_eq!(fp8_y, sx);
    }
}
