//! Persistent CUDA execution context ([`CudaContext`]), power-of-2 bucketed slab VRAM allocator
//! ([`VramPool`] / [`PooledGpuBuf`]), VRAM [`GpuTensor`], and RAII [`CudaGraph`] capture
//! and replay.
//!
//! All types in this module are 100% safe Rust; raw CUDA FFI calls are encapsulated inside
//! [`crate::cuda`].

use std::collections::BTreeMap;
use std::mem::size_of;
use std::sync::{Arc, Mutex};

use crate::cuda::{
    CudaBackend, CudaPinnedBuf, DeviceAddr, RawCtx, RawCublas, RawGraphExec, RawStream,
};
use crate::types::{GpuError, GpuResult};

/// Minimum VRAM slab alignment/bucket size in bytes (`256` bytes, cuBLAS/Tensor-Core friendly).
pub const VRAM_POOL_MIN_BUCKET_BYTES: usize = 256;

/// Snapshot of [`VramPool`] allocation and reuse statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VramPoolStats {
    /// Total VRAM bytes currently allocated from CUDA (live + cached free slabs).
    pub allocated_bytes: usize,
    /// VRAM bytes currently checked out in live [`PooledGpuBuf`] handles.
    pub in_use_bytes: usize,
    /// High-water mark of `in_use_bytes` observed over the pool's lifetime.
    pub peak_bytes: usize,
    /// Total allocations satisfied from cached power-of-2 free lists without `sm_cuda_malloc`.
    pub reuse_hits: u64,
    /// Total underlying `sm_cuda_malloc` calls performed by this pool.
    pub malloc_calls: u64,
}

struct VramPoolInner {
    backend: CudaBackend,
    free_buckets: BTreeMap<usize, Vec<DeviceAddr>>,
    allocated_bytes: usize,
    in_use_bytes: usize,
    peak_bytes: usize,
    reuse_hits: u64,
    malloc_calls: u64,
}

impl Drop for VramPoolInner {
    fn drop(&mut self) {
        for slabs in self.free_buckets.values_mut() {
            for addr in slabs.drain(..) {
                let _ = self.backend.raw_free(addr);
            }
        }
        self.allocated_bytes = 0;
        self.in_use_bytes = 0;
    }
}

/// Power-of-2 bucketed VRAM slab allocator eliminating per-step `cudaMalloc` / `cudaFree` overhead.
///
/// Returned [`PooledGpuBuf`] handles automatically return their device slabs to the pool's
/// free list on `Drop`, so steady-state training steps after warmup achieve **zero** CUDA mallocs.
#[derive(Clone)]
pub struct VramPool {
    inner: Arc<Mutex<VramPoolInner>>,
}

impl std::fmt::Debug for VramPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = self.stats();
        f.debug_struct("VramPool")
            .field("allocated_bytes", &s.allocated_bytes)
            .field("in_use_bytes", &s.in_use_bytes)
            .field("peak_bytes", &s.peak_bytes)
            .field("reuse_hits", &s.reuse_hits)
            .field("malloc_calls", &s.malloc_calls)
            .finish()
    }
}

impl VramPool {
    /// Creates an empty [`VramPool`] bound to `backend` (100% CPU-only until `alloc` is called).
    pub fn new(backend: CudaBackend) -> Self {
        Self {
            inner: Arc::new(Mutex::new(VramPoolInner {
                backend,
                free_buckets: BTreeMap::new(),
                allocated_bytes: 0,
                in_use_bytes: 0,
                peak_bytes: 0,
                reuse_hits: 0,
                malloc_calls: 0,
            })),
        }
    }

    /// Computes the power-of-2 bucket size in bytes for a requested allocation size (`0 -> 0`,
    /// otherwise `max(bytes, 256).next_power_of_two()`).
    pub fn bucket_size_for(bytes: usize) -> GpuResult<usize> {
        if bytes == 0 {
            return Ok(0);
        }
        bytes
            .max(VRAM_POOL_MIN_BUCKET_BYTES)
            .checked_next_power_of_two()
            .ok_or_else(|| {
                GpuError::InvalidArgument(format!(
                    "VRAM allocation size {bytes} overflows power-of-2 bucket"
                ))
            })
    }

    /// Allocates a [`PooledGpuBuf`] of at least `bytes` VRAM bytes from the matching power-of-2
    /// bucket, reusing a cached slab when available.
    pub fn alloc(&self, bytes: usize) -> GpuResult<PooledGpuBuf> {
        let bucket_bytes = Self::bucket_size_for(bytes)?;
        if bucket_bytes == 0 {
            return Ok(PooledGpuBuf {
                pool: Arc::clone(&self.inner),
                addr: None,
                requested_bytes: 0,
                bucket_bytes: 0,
            });
        }

        let mut guard = self
            .inner
            .lock()
            .map_err(|_| GpuError::Runtime("VramPool mutex poisoned".into()))?;

        let addr = if let Some(list) = guard.free_buckets.get_mut(&bucket_bytes) {
            if let Some(reused) = list.pop() {
                guard.reuse_hits += 1;
                reused
            } else {
                let fresh = guard.backend.raw_malloc(bucket_bytes)?;
                guard.malloc_calls += 1;
                guard.allocated_bytes = guard.allocated_bytes.saturating_add(bucket_bytes);
                fresh
            }
        } else {
            let fresh = guard.backend.raw_malloc(bucket_bytes)?;
            guard.malloc_calls += 1;
            guard.allocated_bytes = guard.allocated_bytes.saturating_add(bucket_bytes);
            fresh
        };

        guard.in_use_bytes = guard.in_use_bytes.saturating_add(bucket_bytes);
        if guard.in_use_bytes > guard.peak_bytes {
            guard.peak_bytes = guard.in_use_bytes;
        }

        Ok(PooledGpuBuf {
            pool: Arc::clone(&self.inner),
            addr: Some(addr),
            requested_bytes: bytes,
            bucket_bytes,
        })
    }

    /// Frees all currently unused cached slabs back to CUDA, returning total bytes released.
    pub fn clear_cache(&self) -> GpuResult<usize> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| GpuError::Runtime("VramPool mutex poisoned".into()))?;
        let mut freed_bytes = 0usize;
        let backend = guard.backend.clone();
        for (&bucket, slabs) in guard.free_buckets.iter_mut() {
            for addr in slabs.drain(..) {
                backend.raw_free(addr)?;
                freed_bytes = freed_bytes.saturating_add(bucket);
            }
        }
        guard.allocated_bytes = guard.allocated_bytes.saturating_sub(freed_bytes);
        Ok(freed_bytes)
    }

    /// Returns a consistent snapshot of all pool counters.
    pub fn stats(&self) -> VramPoolStats {
        match self.inner.lock() {
            Ok(g) => VramPoolStats {
                allocated_bytes: g.allocated_bytes,
                in_use_bytes: g.in_use_bytes,
                peak_bytes: g.peak_bytes,
                reuse_hits: g.reuse_hits,
                malloc_calls: g.malloc_calls,
            },
            Err(_) => VramPoolStats::default(),
        }
    }

    /// Total VRAM bytes currently allocated from CUDA (live + cached free slabs).
    pub fn allocated_bytes(&self) -> usize {
        self.stats().allocated_bytes
    }

    /// VRAM bytes currently checked out in live [`PooledGpuBuf`] handles.
    pub fn in_use_bytes(&self) -> usize {
        self.stats().in_use_bytes
    }

    /// Peak `in_use_bytes` high-water mark recorded by this pool.
    pub fn peak_bytes(&self) -> usize {
        self.stats().peak_bytes
    }

    /// Cumulative number of slab reuse hits (allocations satisfied without `sm_cuda_malloc`).
    pub fn reuse_hits(&self) -> u64 {
        self.stats().reuse_hits
    }

    /// Cumulative number of underlying `sm_cuda_malloc` calls performed by this pool.
    pub fn malloc_calls(&self) -> u64 {
        self.stats().malloc_calls
    }
}

/// RAII VRAM slab checked out from a [`VramPool`]. Automatically returns to its power-of-2 bucket
/// on `Drop` so subsequent allocations reuse it with zero `cudaMalloc` overhead.
pub struct PooledGpuBuf {
    pool: Arc<Mutex<VramPoolInner>>,
    addr: Option<DeviceAddr>,
    requested_bytes: usize,
    bucket_bytes: usize,
}

impl std::fmt::Debug for PooledGpuBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PooledGpuBuf")
            .field("requested_bytes", &self.requested_bytes)
            .field("bucket_bytes", &self.bucket_bytes)
            .field("allocated", &self.addr.is_some())
            .finish()
    }
}

impl PooledGpuBuf {
    /// Requested logical size in bytes.
    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.requested_bytes
    }

    /// Underlying power-of-2 slab capacity in bytes.
    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.bucket_bytes
    }

    /// Returns `true` if `len_bytes() == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.requested_bytes == 0
    }

    #[inline]
    pub(crate) fn addr(&self) -> DeviceAddr {
        self.addr.unwrap_or_else(DeviceAddr::null)
    }

    #[allow(dead_code)]
    pub(crate) fn sub_slice(&self, byte_offset: usize, len_bytes: usize) -> GpuResult<DeviceAddr> {
        self.addr().sub_slice(byte_offset, len_bytes)
    }
}

impl Drop for PooledGpuBuf {
    fn drop(&mut self) {
        if let Some(addr) = self.addr.take() {
            if let Ok(mut guard) = self.pool.lock() {
                guard.in_use_bytes = guard.in_use_bytes.saturating_sub(self.bucket_bytes);
                guard
                    .free_buckets
                    .entry(self.bucket_bytes)
                    .or_default()
                    .push(addr);
            }
        }
    }
}

struct CudaCtxGuard {
    backend: CudaBackend,
    raw_ctx: RawCtx,
}

impl Drop for CudaCtxGuard {
    fn drop(&mut self) {
        let _ = self.backend.raw_ctx_destroy(self.raw_ctx);
    }
}

struct CudaContextInner {
    device_index: usize,
    cublas: RawCublas,
    compute_stream: RawStream,
    copy_stream: RawStream,
    // Field order guarantees `pool` drops (freeing cached slabs) BEFORE `ctx_guard` destroys ctx!
    pool: VramPool,
    ctx_guard: CudaCtxGuard,
}

/// Persistent CUDA execution context owning a TF32-enabled `cublasHandle_t`, non-blocking
/// `compute_stream` and `copy_stream`, and a shared [`VramPool`].
#[derive(Clone)]
pub struct CudaContext {
    inner: Arc<CudaContextInner>,
}

impl std::fmt::Debug for CudaContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaContext")
            .field("device_index", &self.inner.device_index)
            .field("pool", &self.inner.pool)
            .finish()
    }
}

impl CudaContext {
    /// Loads `softmush_cuda` and creates a persistent CUDA context on `device_index`.
    ///
    /// Note: initializes the CUDA runtime on `device_index`.
    pub fn create(device_index: usize) -> GpuResult<Self> {
        let backend = CudaBackend::load(device_index)?;
        Self::new(backend, device_index)
    }

    /// Creates a persistent CUDA context on `device_index` using an already-loaded [`CudaBackend`].
    ///
    /// Note: initializes the CUDA runtime on `device_index`.
    pub fn new(backend: CudaBackend, device_index: usize) -> GpuResult<Self> {
        let (raw_ctx, cublas, compute_stream, copy_stream) =
            backend.raw_ctx_create(device_index)?;
        let pool = VramPool::new(backend.clone());
        Ok(Self {
            inner: Arc::new(CudaContextInner {
                device_index,
                cublas,
                compute_stream,
                copy_stream,
                pool,
                ctx_guard: CudaCtxGuard { backend, raw_ctx },
            }),
        })
    }

    /// Returns the underlying [`CudaBackend`].
    #[inline]
    pub fn backend(&self) -> &CudaBackend {
        &self.inner.ctx_guard.backend
    }

    /// Returns the shared [`VramPool`] slab allocator.
    #[inline]
    pub fn pool(&self) -> &VramPool {
        &self.inner.pool
    }

    /// Returns the CUDA device index bound to this context.
    #[inline]
    pub fn device_index(&self) -> usize {
        self.inner.device_index
    }

    /// Allocates a [`PooledGpuBuf`] of at least `bytes` bytes from this context's [`VramPool`].
    pub fn alloc_bytes(&self, bytes: usize) -> GpuResult<PooledGpuBuf> {
        self.inner.pool.alloc(bytes)
    }

    /// Allocates `bytes` of portable page-locked (pinned) host memory (`sm_cuda_host_alloc`).
    pub fn alloc_pinned(&self, bytes: usize) -> GpuResult<CudaPinnedBuf> {
        CudaPinnedBuf::alloc(self.backend().clone(), bytes)
    }

    /// Synchronizes the persistent `compute_stream`.
    pub fn sync_compute(&self) -> GpuResult<()> {
        self.backend().raw_sync_stream(self.inner.compute_stream)
    }

    /// Synchronizes the persistent `copy_stream`.
    pub fn sync_copy(&self) -> GpuResult<()> {
        self.backend().raw_sync_stream(self.inner.copy_stream)
    }

    /// Asynchronously zero-fills `buf` on `compute_stream`.
    pub fn memset_zero(&self, buf: &PooledGpuBuf) -> GpuResult<()> {
        self.backend()
            .raw_memset_zero(buf.addr(), buf.len_bytes(), self.inner.compute_stream)
    }

    /// Asynchronously copies `bytes` from `src` to `dst` in VRAM on `compute_stream`.
    pub fn dtod(&self, dst: &PooledGpuBuf, src: &PooledGpuBuf, bytes: usize) -> GpuResult<()> {
        self.backend()
            .raw_dtod(dst.addr(), src.addr(), bytes, self.inner.compute_stream)
    }

    /// Uploads a typed host slice `src` to `dst` on `compute_stream` and synchronizes.
    pub fn upload_slice<T>(&self, dst: &PooledGpuBuf, src: &[T]) -> GpuResult<()> {
        self.backend()
            .raw_htod_slice(dst.addr(), src, self.inner.compute_stream)?;
        self.sync_compute()
    }

    /// Downloads from `src` into a typed host slice `dst` on `compute_stream` and synchronizes.
    pub fn download_slice<T>(&self, dst: &mut [T], src: &PooledGpuBuf) -> GpuResult<()> {
        self.backend()
            .raw_dtoh_slice(dst, src.addr(), self.inner.compute_stream)?;
        self.sync_compute()
    }

    /// Asynchronously copies `bytes` from pinned host buffer `src` to VRAM `dst` on `copy_stream`.
    pub fn htod_pinned_async(
        &self,
        dst: &PooledGpuBuf,
        src: &CudaPinnedBuf,
        bytes: usize,
    ) -> GpuResult<()> {
        self.backend()
            .raw_htod_pinned(dst.addr(), src, bytes, self.inner.copy_stream)
    }

    /// Asynchronously copies `bytes` from VRAM `src` to pinned host buffer `dst` on `copy_stream`.
    pub fn dtoh_pinned_async(
        &self,
        dst: &mut CudaPinnedBuf,
        src: &PooledGpuBuf,
        bytes: usize,
    ) -> GpuResult<()> {
        self.backend()
            .raw_dtoh_pinned(dst, src.addr(), bytes, self.inner.copy_stream)
    }

    #[inline]
    pub(crate) fn cublas(&self) -> RawCublas {
        self.inner.cublas
    }

    #[inline]
    pub(crate) fn compute_stream(&self) -> RawStream {
        self.inner.compute_stream
    }
}

/// Contiguous `f32` VRAM tensor backed by a pooled [`PooledGpuBuf`].
#[derive(Debug)]
pub struct GpuTensor {
    buf: PooledGpuBuf,
    shape: Vec<usize>,
    numel: usize,
}

impl GpuTensor {
    fn checked_numel(shape: &[usize]) -> GpuResult<usize> {
        let mut total = 1usize;
        for &d in shape {
            total = total.checked_mul(d).ok_or_else(|| {
                GpuError::InvalidArgument(format!("GpuTensor shape {shape:?} numel overflow"))
            })?;
        }
        Ok(total)
    }

    /// Allocates an uninitialized `f32` tensor of `shape` from `ctx.pool()`.
    pub fn uninit(ctx: &CudaContext, shape: &[usize]) -> GpuResult<Self> {
        let numel = Self::checked_numel(shape)?;
        let bytes = numel
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| GpuError::InvalidArgument("GpuTensor byte size overflow".into()))?;
        let buf = ctx.alloc_bytes(bytes)?;
        Ok(Self {
            buf,
            shape: shape.to_vec(),
            numel,
        })
    }

    /// Allocates a zero-initialized `f32` tensor of `shape` in VRAM (`sm_cuda_memset_zero`).
    pub fn zeros(ctx: &CudaContext, shape: &[usize]) -> GpuResult<Self> {
        let t = Self::uninit(ctx, shape)?;
        t.zero_in_place(ctx)?;
        Ok(t)
    }

    /// Allocates a VRAM tensor of `shape` and uploads host `f32` slice `data`.
    pub fn upload_f32(ctx: &CudaContext, data: &[f32], shape: &[usize]) -> GpuResult<Self> {
        let t = Self::uninit(ctx, shape)?;
        t.copy_from_host_f32(ctx, data)?;
        Ok(t)
    }

    /// Overwrites this tensor's VRAM buffer from host slice `data`.
    pub fn copy_from_host_f32(&self, ctx: &CudaContext, data: &[f32]) -> GpuResult<()> {
        if data.len() != self.numel {
            return Err(GpuError::InvalidArgument(format!(
                "GpuTensor::copy_from_host_f32 length mismatch: got {}, expected {}",
                data.len(),
                self.numel
            )));
        }
        ctx.upload_slice(&self.buf, data)
    }

    /// Downloads this tensor's VRAM contents into a newly allocated host `Vec<f32>`.
    pub fn download_f32(&self, ctx: &CudaContext) -> GpuResult<Vec<f32>> {
        let mut out = vec![0.0f32; self.numel];
        self.download_f32_into(ctx, &mut out)?;
        Ok(out)
    }

    /// Downloads this tensor's VRAM contents into caller-provided `dst`.
    pub fn download_f32_into(&self, ctx: &CudaContext, dst: &mut [f32]) -> GpuResult<()> {
        if dst.len() != self.numel {
            return Err(GpuError::InvalidArgument(format!(
                "GpuTensor::download_f32_into length mismatch: got {}, expected {}",
                dst.len(),
                self.numel
            )));
        }
        ctx.download_slice(dst, &self.buf)
    }

    /// Zero-fills this tensor in place on `ctx`'s `compute_stream`.
    pub fn zero_in_place(&self, ctx: &CudaContext) -> GpuResult<()> {
        ctx.memset_zero(&self.buf)
    }

    /// Tensor shape dimensions.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Total number of `f32` elements.
    #[inline]
    pub fn numel(&self) -> usize {
        self.numel
    }

    /// Logical size in bytes (`numel * 4`).
    #[inline]
    pub fn nbytes(&self) -> usize {
        self.numel * size_of::<f32>()
    }

    /// Returns a reference to the underlying pooled VRAM buffer.
    #[inline]
    pub fn buffer(&self) -> &PooledGpuBuf {
        &self.buf
    }

    #[inline]
    pub(crate) fn addr(&self) -> DeviceAddr {
        self.buf.addr()
    }

    #[allow(dead_code)]
    pub(crate) fn sub_slice_f32(
        &self,
        elem_offset: usize,
        elem_len: usize,
    ) -> GpuResult<DeviceAddr> {
        let end = elem_offset
            .checked_add(elem_len)
            .ok_or_else(|| GpuError::InvalidArgument("GpuTensor sub_slice_f32 overflow".into()))?;
        if end > self.numel {
            return Err(GpuError::InvalidArgument(format!(
                "GpuTensor sub_slice_f32 [{elem_offset}..{end}] exceeds numel {}",
                self.numel
            )));
        }
        self.buf
            .sub_slice(elem_offset * size_of::<f32>(), elem_len * size_of::<f32>())
    }
}

/// RAII CUDA Graph executable (`cudaGraphExec_t`) captured over [`CudaContext`]'s `compute_stream`.
///
/// Destroys the instantiated graph automatically on `Drop` via `sm_cuda_graph_destroy`.
pub struct CudaGraph {
    ctx: CudaContext,
    exec: RawGraphExec,
}

impl std::fmt::Debug for CudaGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaGraph")
            .field("device_index", &self.ctx.device_index())
            .finish()
    }
}

impl CudaGraph {
    /// Begins thread-local CUDA graph capture on `ctx`'s `compute_stream`.
    pub fn begin_capture(ctx: &CudaContext) -> GpuResult<()> {
        ctx.backend().raw_graph_begin_capture(ctx.compute_stream())
    }

    /// Ends CUDA graph capture on `ctx`'s `compute_stream` and instantiates an executable [`CudaGraph`].
    pub fn end_capture(ctx: &CudaContext) -> GpuResult<Self> {
        let exec = ctx.backend().raw_graph_end_capture(ctx.compute_stream())?;
        Ok(Self {
            ctx: ctx.clone(),
            exec,
        })
    }

    /// Convenience helper that begins capture on `ctx`, executes `f`, and finishes capture.
    pub fn capture<F>(ctx: &CudaContext, f: F) -> GpuResult<Self>
    where
        F: FnOnce() -> GpuResult<()>,
    {
        Self::begin_capture(ctx)?;
        match f() {
            Ok(()) => Self::end_capture(ctx),
            Err(err) => {
                // Attempt to end capture cleanly so stream does not stay stuck in capture mode.
                let _ = Self::end_capture(ctx);
                Err(err)
            }
        }
    }

    /// Replays the captured CUDA graph on `ctx`'s `compute_stream`.
    pub fn launch(&self, ctx: &CudaContext) -> GpuResult<()> {
        ctx.backend()
            .raw_graph_launch(self.exec, ctx.compute_stream())
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        let _ = self.ctx.backend().raw_graph_destroy(self.exec);
    }
}
