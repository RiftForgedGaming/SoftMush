//! Fast cache- and register-blocked pure-Rust GEMM (`MC=NC=KC=64`, `4x8` + `4x4` safe
//! microkernels, optional deterministic `std::thread::scope` row-slab parallelism) and N-D
//! broadcasting `matmul`, `mm`, `bmm` with exact analytical backward passes.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::autograd::BackwardFn;
use crate::shape::{broadcast_shape, broadcast_strides, numel};
use crate::Tensor;

const MC: usize = 64;
const KC: usize = 64;
const NC: usize = 64;

/// Minimum `m * n * k` multiply-add count before spawning `std::thread::scope` row-slab workers.
const PAR_GEMM_FLOPS_THRESHOLD: usize = 262_144;

static CPU_NUM_THREADS: AtomicUsize = AtomicUsize::new(0);

fn init_default_threads() -> usize {
    let parsed = std::env::var("SOFTMUSH_NUM_THREADS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    match CPU_NUM_THREADS.compare_exchange(0, parsed, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => parsed,
        Err(existing) => existing,
    }
}

/// Returns the configured CPU worker thread count for large GEMM operations.
///
/// Reads the `SOFTMUSH_NUM_THREADS` environment variable once on first call, defaulting to `1`
/// (single-core, laptop-friendly) unless explicitly opted in via environment variable or
/// [`set_cpu_num_threads`].
pub fn cpu_num_threads() -> usize {
    let cur = CPU_NUM_THREADS.load(Ordering::Acquire);
    if cur == 0 {
        init_default_threads()
    } else {
        cur
    }
}

/// Sets the CPU worker thread count for large GEMM operations (clamped to `>= 1`).
pub fn set_cpu_num_threads(n: usize) {
    CPU_NUM_THREADS.store(n.max(1), Ordering::Release);
}

/// Unrolled `4x8` register-tiled inner microkernel accumulating
/// `C[row0..row0+4, col0..col0+8] += A[row0..row0+4, 0..k_len] @ B_strip[0..k_len, 0..8]`.
///
/// Keeps all 32 `f32` accumulators live in CPU registers across the entire `k_len` loop while
/// reading packed 8-wide contiguous `B` vectors, letting LLVM emit clean AVX2/FMA instructions
/// with zero `unsafe` code.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn microkernel_4x8(
    a0: &[f32],
    a1: &[f32],
    a2: &[f32],
    a3: &[f32],
    b_strip: &[f32],
    c: &mut [f32],
    ldc: usize,
    row0: usize,
    col0: usize,
) {
    let mut acc0 = [0.0f32; 8];
    let mut acc1 = [0.0f32; 8];
    let mut acc2 = [0.0f32; 8];
    let mut acc3 = [0.0f32; 8];

    let r0 = row0 * ldc + col0;
    let r1 = (row0 + 1) * ldc + col0;
    let r2 = (row0 + 2) * ldc + col0;
    let r3 = (row0 + 3) * ldc + col0;

    acc0.copy_from_slice(&c[r0..r0 + 8]);
    acc1.copy_from_slice(&c[r1..r1 + 8]);
    acc2.copy_from_slice(&c[r2..r2 + 8]);
    acc3.copy_from_slice(&c[r3..r3 + 8]);

    for ((((bv, &a0v), &a1v), &a2v), &a3v) in b_strip
        .chunks_exact(8)
        .zip(a0.iter())
        .zip(a1.iter())
        .zip(a2.iter())
        .zip(a3.iter())
    {
        let b = [bv[0], bv[1], bv[2], bv[3], bv[4], bv[5], bv[6], bv[7]];
        for l in 0..8 {
            let bvl = b[l];
            acc0[l] += a0v * bvl;
            acc1[l] += a1v * bvl;
            acc2[l] += a2v * bvl;
            acc3[l] += a3v * bvl;
        }
    }

    c[r0..r0 + 8].copy_from_slice(&acc0);
    c[r1..r1 + 8].copy_from_slice(&acc1);
    c[r2..r2 + 8].copy_from_slice(&acc2);
    c[r3..r3 + 8].copy_from_slice(&acc3);
}

/// Unrolled `4x4` register-accumulated inner microkernel for 4-column remainder strips.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn microkernel_4x4(
    a0: &[f32],
    a1: &[f32],
    a2: &[f32],
    a3: &[f32],
    b_strip4: &[f32],
    c: &mut [f32],
    ldc: usize,
    row0: usize,
    col0: usize,
) {
    let mut acc0 = [0.0f32; 4];
    let mut acc1 = [0.0f32; 4];
    let mut acc2 = [0.0f32; 4];
    let mut acc3 = [0.0f32; 4];

    let r0 = row0 * ldc + col0;
    let r1 = (row0 + 1) * ldc + col0;
    let r2 = (row0 + 2) * ldc + col0;
    let r3 = (row0 + 3) * ldc + col0;

    acc0.copy_from_slice(&c[r0..r0 + 4]);
    acc1.copy_from_slice(&c[r1..r1 + 4]);
    acc2.copy_from_slice(&c[r2..r2 + 4]);
    acc3.copy_from_slice(&c[r3..r3 + 4]);

    for ((((bv, &a0v), &a1v), &a2v), &a3v) in b_strip4
        .chunks_exact(4)
        .zip(a0.iter())
        .zip(a1.iter())
        .zip(a2.iter())
        .zip(a3.iter())
    {
        let b = [bv[0], bv[1], bv[2], bv[3]];
        for l in 0..4 {
            let bvl = b[l];
            acc0[l] += a0v * bvl;
            acc1[l] += a1v * bvl;
            acc2[l] += a2v * bvl;
            acc3[l] += a3v * bvl;
        }
    }

    c[r0..r0 + 4].copy_from_slice(&acc0);
    c[r1..r1 + 4].copy_from_slice(&acc1);
    c[r2..r2 + 4].copy_from_slice(&acc2);
    c[r3..r3 + 4].copy_from_slice(&acc3);
}

/// Unrolled `1x8` register-tiled microkernel for tail rows (`m % 4 != 0`).
#[inline(always)]
fn microkernel_1x8(a0: &[f32], b_strip: &[f32], c_row: &mut [f32]) {
    let mut acc = [0.0f32; 8];
    acc.copy_from_slice(&c_row[..8]);
    for (bv, &a0v) in b_strip.chunks_exact(8).zip(a0.iter()) {
        let b = [bv[0], bv[1], bv[2], bv[3], bv[4], bv[5], bv[6], bv[7]];
        for l in 0..8 {
            acc[l] += a0v * b[l];
        }
    }
    c_row[..8].copy_from_slice(&acc);
}

/// Unrolled `1x4` register-tiled microkernel for tail rows and 4-column remainder strips.
#[inline(always)]
fn microkernel_1x4(a0: &[f32], b_strip4: &[f32], c_row: &mut [f32]) {
    let mut acc = [0.0f32; 4];
    acc.copy_from_slice(&c_row[..4]);
    for (bv, &a0v) in b_strip4.chunks_exact(4).zip(a0.iter()) {
        let b = [bv[0], bv[1], bv[2], bv[3]];
        for l in 0..4 {
            acc[l] += a0v * b[l];
        }
    }
    c_row[..4].copy_from_slice(&acc);
}

/// Computes row-slab size aligned to multiples of 4 rows for deterministic parallel GEMM.
#[inline]
fn parallel_slab_rows(m: usize, k: usize, n: usize) -> Option<usize> {
    let threads = cpu_num_threads();
    if threads <= 1 || m < 8 {
        return None;
    }
    let flops = m.saturating_mul(n).saturating_mul(k);
    if flops < PAR_GEMM_FLOPS_THRESHOLD {
        return None;
    }
    let workers = threads.min(m / 4);
    if workers <= 1 {
        return None;
    }
    // Round slab height up to a multiple of 4 rows so every worker stays 4-row aligned
    let raw = m.div_ceil(workers);
    let aligned = raw.div_ceil(4) * 4;
    if aligned >= m {
        None
    } else {
        Some(aligned)
    }
}

/// Single-threaded cache- and register-blocked GEMM `C[M, N] += A[M, K] @ B[K, N]`.
fn gemm_nn_add_single(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }

    let mut b_pack = [0.0f32; KC * NC];
    let mut b_pack4 = [0.0f32; KC * 4];

    for k0 in (0..k).step_by(KC) {
        let kmax = (k0 + KC).min(k);
        let k_len = kmax - k0;

        for j0 in (0..n).step_by(NC) {
            let jmax = (j0 + NC).min(n);
            let j_len = jmax - j0;
            let n_full8 = j_len / 8;
            let j_rem4_start = j0 + n_full8 * 8;
            let has_rem4 = (jmax - j_rem4_start) >= 4;
            let j_tail_start = if has_rem4 {
                j_rem4_start + 4
            } else {
                j_rem4_start
            };

            for jr in 0..n_full8 {
                let col = j0 + jr * 8;
                let strip = &mut b_pack[jr * k_len * 8..(jr + 1) * k_len * 8];
                for kk in 0..k_len {
                    let src = &b[(k0 + kk) * n + col..(k0 + kk) * n + col + 8];
                    strip[kk * 8..kk * 8 + 8].copy_from_slice(src);
                }
            }
            if has_rem4 {
                let strip4 = &mut b_pack4[..k_len * 4];
                for kk in 0..k_len {
                    let src = &b[(k0 + kk) * n + j_rem4_start..(k0 + kk) * n + j_rem4_start + 4];
                    strip4[kk * 4..kk * 4 + 4].copy_from_slice(src);
                }
            }

            for i0 in (0..m).step_by(MC) {
                let imax = (i0 + MC).min(m);
                let mut i = i0;

                while i + 4 <= imax {
                    let a0 = &a[i * k + k0..i * k + kmax];
                    let a1 = &a[(i + 1) * k + k0..(i + 1) * k + kmax];
                    let a2 = &a[(i + 2) * k + k0..(i + 2) * k + kmax];
                    let a3 = &a[(i + 3) * k + k0..(i + 3) * k + kmax];

                    for jr in 0..n_full8 {
                        let col = j0 + jr * 8;
                        let strip = &b_pack[jr * k_len * 8..(jr + 1) * k_len * 8];
                        microkernel_4x8(a0, a1, a2, a3, strip, c, n, i, col);
                    }
                    if has_rem4 {
                        microkernel_4x4(
                            a0,
                            a1,
                            a2,
                            a3,
                            &b_pack4[..k_len * 4],
                            c,
                            n,
                            i,
                            j_rem4_start,
                        );
                    }
                    if j_tail_start < jmax {
                        for row in i..i + 4 {
                            let c_tail = &mut c[row * n + j_tail_start..row * n + jmax];
                            let a_row = &a[row * k + k0..row * k + kmax];
                            for (kk, &av) in a_row.iter().enumerate() {
                                let b_tail = &b[(k0 + kk) * n + j_tail_start..(k0 + kk) * n + jmax];
                                for (cv, &bv) in c_tail.iter_mut().zip(b_tail.iter()) {
                                    *cv += av * bv;
                                }
                            }
                        }
                    }

                    i += 4;
                }

                while i < imax {
                    let a0 = &a[i * k + k0..i * k + kmax];
                    for jr in 0..n_full8 {
                        let col = j0 + jr * 8;
                        let strip = &b_pack[jr * k_len * 8..(jr + 1) * k_len * 8];
                        microkernel_1x8(a0, strip, &mut c[i * n + col..i * n + col + 8]);
                    }
                    if has_rem4 {
                        microkernel_1x4(
                            a0,
                            &b_pack4[..k_len * 4],
                            &mut c[i * n + j_rem4_start..i * n + j_rem4_start + 4],
                        );
                    }
                    if j_tail_start < jmax {
                        let c_tail = &mut c[i * n + j_tail_start..i * n + jmax];
                        for (kk, &av) in a0.iter().enumerate() {
                            let b_tail = &b[(k0 + kk) * n + j_tail_start..(k0 + kk) * n + jmax];
                            for (cv, &bv) in c_tail.iter_mut().zip(b_tail.iter()) {
                                *cv += av * bv;
                            }
                        }
                    }
                    i += 1;
                }
            }
        }
    }
}

/// Cache- and register-blocked row-major GEMM accumulating `C[M, N] += A[M, K] @ B[K, N]`.
///
/// Uses an L1-cached `B` micro-panel pack (`64x64` on stack), unrolled `4x8` + `4x4`
/// register-tiled inner microkernels, and optional bit-exact `std::thread::scope` row-slab
/// parallelism with 100% safe Rust (`#![deny(unsafe_code)]`).
pub(crate) fn gemm_nn_add(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    if let Some(slab_rows) = parallel_slab_rows(m, k, n) {
        std::thread::scope(|s| {
            let mut row_start = 0usize;
            for c_slab in c.chunks_mut(slab_rows * n) {
                let slab_m = c_slab.len() / n;
                let a_slab = &a[row_start * k..(row_start + slab_m) * k];
                row_start += slab_m;
                s.spawn(move || {
                    gemm_nn_add_single(a_slab, b, c_slab, slab_m, k, n);
                });
            }
        });
    } else {
        gemm_nn_add_single(a, b, c, m, k, n);
    }
}

/// Single-threaded cache- and register-blocked GEMM `C[M, N] += A[M, K] @ B[N, K]^T`.
fn gemm_nt_add_single(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }

    let mut b_pack = [0.0f32; KC * NC];
    let mut b_pack4 = [0.0f32; KC * 4];

    for k0 in (0..k).step_by(KC) {
        let kmax = (k0 + KC).min(k);
        let k_len = kmax - k0;

        for j0 in (0..n).step_by(NC) {
            let jmax = (j0 + NC).min(n);
            let j_len = jmax - j0;
            let n_full8 = j_len / 8;
            let j_rem4_start = j0 + n_full8 * 8;
            let has_rem4 = (jmax - j_rem4_start) >= 4;
            let j_tail_start = if has_rem4 {
                j_rem4_start + 4
            } else {
                j_rem4_start
            };

            // Pack B^T[k0..kmax, j0..j_rem4_start] directly from row-major B[N, K]
            for jr in 0..n_full8 {
                let col = j0 + jr * 8;
                let strip = &mut b_pack[jr * k_len * 8..(jr + 1) * k_len * 8];
                for l in 0..8 {
                    let b_row = &b[(col + l) * k + k0..(col + l) * k + kmax];
                    for (kk, &bv) in b_row.iter().enumerate() {
                        strip[kk * 8 + l] = bv;
                    }
                }
            }
            if has_rem4 {
                let strip4 = &mut b_pack4[..k_len * 4];
                for l in 0..4 {
                    let b_row = &b[(j_rem4_start + l) * k + k0..(j_rem4_start + l) * k + kmax];
                    for (kk, &bv) in b_row.iter().enumerate() {
                        strip4[kk * 4 + l] = bv;
                    }
                }
            }

            for i0 in (0..m).step_by(MC) {
                let imax = (i0 + MC).min(m);
                let mut i = i0;

                while i + 4 <= imax {
                    let a0 = &a[i * k + k0..i * k + kmax];
                    let a1 = &a[(i + 1) * k + k0..(i + 1) * k + kmax];
                    let a2 = &a[(i + 2) * k + k0..(i + 2) * k + kmax];
                    let a3 = &a[(i + 3) * k + k0..(i + 3) * k + kmax];

                    for jr in 0..n_full8 {
                        let col = j0 + jr * 8;
                        let strip = &b_pack[jr * k_len * 8..(jr + 1) * k_len * 8];
                        microkernel_4x8(a0, a1, a2, a3, strip, c, n, i, col);
                    }
                    if has_rem4 {
                        microkernel_4x4(
                            a0,
                            a1,
                            a2,
                            a3,
                            &b_pack4[..k_len * 4],
                            c,
                            n,
                            i,
                            j_rem4_start,
                        );
                    }
                    if j_tail_start < jmax {
                        for row in i..i + 4 {
                            let a_row = &a[row * k + k0..row * k + kmax];
                            for j in j_tail_start..jmax {
                                let b_row = &b[j * k + k0..j * k + kmax];
                                let mut acc = 0.0f32;
                                for (&av, &bv) in a_row.iter().zip(b_row.iter()) {
                                    acc += av * bv;
                                }
                                c[row * n + j] += acc;
                            }
                        }
                    }

                    i += 4;
                }

                while i < imax {
                    let a0 = &a[i * k + k0..i * k + kmax];
                    for jr in 0..n_full8 {
                        let col = j0 + jr * 8;
                        let strip = &b_pack[jr * k_len * 8..(jr + 1) * k_len * 8];
                        microkernel_1x8(a0, strip, &mut c[i * n + col..i * n + col + 8]);
                    }
                    if has_rem4 {
                        microkernel_1x4(
                            a0,
                            &b_pack4[..k_len * 4],
                            &mut c[i * n + j_rem4_start..i * n + j_rem4_start + 4],
                        );
                    }
                    if j_tail_start < jmax {
                        for j in j_tail_start..jmax {
                            let b_row = &b[j * k + k0..j * k + kmax];
                            let mut acc = 0.0f32;
                            for (&av, &bv) in a0.iter().zip(b_row.iter()) {
                                acc += av * bv;
                            }
                            c[i * n + j] += acc;
                        }
                    }
                    i += 1;
                }
            }
        }
    }
}

/// Cache- and register-blocked GEMM accumulating `C[M, N] += A[M, K] @ B[N, K]^T` without
/// allocating a transposed copy of `B`.
pub(crate) fn gemm_nt_add(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    if let Some(slab_rows) = parallel_slab_rows(m, k, n) {
        std::thread::scope(|s| {
            let mut row_start = 0usize;
            for c_slab in c.chunks_mut(slab_rows * n) {
                let slab_m = c_slab.len() / n;
                let a_slab = &a[row_start * k..(row_start + slab_m) * k];
                row_start += slab_m;
                s.spawn(move || {
                    gemm_nt_add_single(a_slab, b, c_slab, slab_m, k, n);
                });
            }
        });
    } else {
        gemm_nt_add_single(a, b, c, m, k, n);
    }
}

/// Single-threaded slab GEMM accumulating `C_slab[slab_m, N] += A[K, total_m]^T[row_start..row_start+slab_m, :] @ B[K, N]`.
#[allow(clippy::too_many_arguments)]
fn gemm_tn_add_slab(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    total_m: usize,
    row_start: usize,
    slab_m: usize,
    k: usize,
    n: usize,
) {
    if slab_m == 0 || k == 0 || n == 0 {
        return;
    }

    let mut a_pack = [0.0f32; MC * KC];
    let mut b_pack = [0.0f32; KC * NC];
    let mut b_pack4 = [0.0f32; KC * 4];

    for k0 in (0..k).step_by(KC) {
        let kmax = (k0 + KC).min(k);
        let k_len = kmax - k0;

        for j0 in (0..n).step_by(NC) {
            let jmax = (j0 + NC).min(n);
            let j_len = jmax - j0;
            let n_full8 = j_len / 8;
            let j_rem4_start = j0 + n_full8 * 8;
            let has_rem4 = (jmax - j_rem4_start) >= 4;
            let j_tail_start = if has_rem4 {
                j_rem4_start + 4
            } else {
                j_rem4_start
            };

            for jr in 0..n_full8 {
                let col = j0 + jr * 8;
                let strip = &mut b_pack[jr * k_len * 8..(jr + 1) * k_len * 8];
                for kk in 0..k_len {
                    let src = &b[(k0 + kk) * n + col..(k0 + kk) * n + col + 8];
                    strip[kk * 8..kk * 8 + 8].copy_from_slice(src);
                }
            }
            if has_rem4 {
                let strip4 = &mut b_pack4[..k_len * 4];
                for kk in 0..k_len {
                    let src = &b[(k0 + kk) * n + j_rem4_start..(k0 + kk) * n + j_rem4_start + 4];
                    strip4[kk * 4..kk * 4 + 4].copy_from_slice(src);
                }
            }

            for i0 in (0..slab_m).step_by(MC) {
                let imax = (i0 + MC).min(slab_m);
                let i_len = imax - i0;
                let global_i0 = row_start + i0;

                // Pack A^T[global_i0..global_i0+i_len, k0..kmax] into stack buffer a_pack[i_len, k_len]
                for kk in 0..k_len {
                    let a_src = &a
                        [(k0 + kk) * total_m + global_i0..(k0 + kk) * total_m + global_i0 + i_len];
                    for (ii, &av) in a_src.iter().enumerate() {
                        a_pack[ii * k_len + kk] = av;
                    }
                }

                let mut ii = 0;
                while ii + 4 <= i_len {
                    let i = i0 + ii;
                    let a0 = &a_pack[ii * k_len..(ii + 1) * k_len];
                    let a1 = &a_pack[(ii + 1) * k_len..(ii + 2) * k_len];
                    let a2 = &a_pack[(ii + 2) * k_len..(ii + 3) * k_len];
                    let a3 = &a_pack[(ii + 3) * k_len..(ii + 4) * k_len];

                    for jr in 0..n_full8 {
                        let col = j0 + jr * 8;
                        let strip = &b_pack[jr * k_len * 8..(jr + 1) * k_len * 8];
                        microkernel_4x8(a0, a1, a2, a3, strip, c, n, i, col);
                    }
                    if has_rem4 {
                        microkernel_4x4(
                            a0,
                            a1,
                            a2,
                            a3,
                            &b_pack4[..k_len * 4],
                            c,
                            n,
                            i,
                            j_rem4_start,
                        );
                    }
                    if j_tail_start < jmax {
                        for dr in 0..4 {
                            let row = i + dr;
                            let c_tail = &mut c[row * n + j_tail_start..row * n + jmax];
                            let a_row = &a_pack[(ii + dr) * k_len..(ii + dr + 1) * k_len];
                            for (kk, &av) in a_row.iter().enumerate() {
                                let b_tail = &b[(k0 + kk) * n + j_tail_start..(k0 + kk) * n + jmax];
                                for (cv, &bv) in c_tail.iter_mut().zip(b_tail.iter()) {
                                    *cv += av * bv;
                                }
                            }
                        }
                    }

                    ii += 4;
                }

                while ii < i_len {
                    let i = i0 + ii;
                    let a0 = &a_pack[ii * k_len..(ii + 1) * k_len];
                    for jr in 0..n_full8 {
                        let col = j0 + jr * 8;
                        let strip = &b_pack[jr * k_len * 8..(jr + 1) * k_len * 8];
                        microkernel_1x8(a0, strip, &mut c[i * n + col..i * n + col + 8]);
                    }
                    if has_rem4 {
                        microkernel_1x4(
                            a0,
                            &b_pack4[..k_len * 4],
                            &mut c[i * n + j_rem4_start..i * n + j_rem4_start + 4],
                        );
                    }
                    if j_tail_start < jmax {
                        let c_tail = &mut c[i * n + j_tail_start..i * n + jmax];
                        for (kk, &av) in a0.iter().enumerate() {
                            let b_tail = &b[(k0 + kk) * n + j_tail_start..(k0 + kk) * n + jmax];
                            for (cv, &bv) in c_tail.iter_mut().zip(b_tail.iter()) {
                                *cv += av * bv;
                            }
                        }
                    }
                    ii += 1;
                }
            }
        }
    }
}

/// Cache- and register-blocked GEMM accumulating `C[M, N] += A[K, M]^T @ B[K, N]` without
/// allocating a full transposed copy of `A`.
pub(crate) fn gemm_tn_add(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    if let Some(slab_rows) = parallel_slab_rows(m, k, n) {
        std::thread::scope(|s| {
            let mut row_start = 0usize;
            for c_slab in c.chunks_mut(slab_rows * n) {
                let slab_m = c_slab.len() / n;
                let r0 = row_start;
                row_start += slab_m;
                s.spawn(move || {
                    gemm_tn_add_slab(a, b, c_slab, m, r0, slab_m, k, n);
                });
            }
        });
    } else {
        gemm_tn_add_slab(a, b, c, m, 0, m, k, n);
    }
}

/// Calls `f(out_bi, a_bi, b_bi)` for every broadcasted batch index in `out_batch`.
fn for_each_batch<F>(a_batch: &[usize], b_batch: &[usize], out_batch: &[usize], mut f: F)
where
    F: FnMut(usize, usize, usize),
{
    let total = numel(out_batch);
    if total == 0 {
        return;
    }
    let nd = out_batch.len();
    if nd == 0 {
        f(0, 0, 0);
        return;
    }
    let sa = broadcast_strides(a_batch, out_batch);
    let sb = broadcast_strides(b_batch, out_batch);
    let mut coords = vec![0usize; nd];
    let mut ia = 0usize;
    let mut ib = 0usize;
    for io in 0..total {
        f(io, ia, ib);
        for d in (0..nd).rev() {
            coords[d] += 1;
            ia += sa[d];
            ib += sb[d];
            if coords[d] < out_batch[d] {
                break;
            }
            ia -= coords[d] * sa[d];
            ib -= coords[d] * sb[d];
            coords[d] = 0;
        }
    }
}

impl Tensor {
    /// Strict 2-D matrix multiplication `[M, K] @ [K, N] -> [M, N]`.
    pub fn mm(&self, other: &Tensor) -> Self {
        assert_eq!(self.ndim(), 2, "mm expects 2-D lhs, got {:?}", self.shape());
        assert_eq!(
            other.ndim(),
            2,
            "mm expects 2-D rhs, got {:?}",
            other.shape()
        );
        self.matmul(other)
    }

    /// Strict 3-D batched matrix multiplication `[B, M, K] @ [B, K, N] -> [B, M, N]`.
    pub fn bmm(&self, other: &Tensor) -> Self {
        assert_eq!(
            self.ndim(),
            3,
            "bmm expects 3-D lhs, got {:?}",
            self.shape()
        );
        assert_eq!(
            other.ndim(),
            3,
            "bmm expects 3-D rhs, got {:?}",
            other.shape()
        );
        assert_eq!(
            self.shape()[0],
            other.shape()[0],
            "bmm batch size mismatch: {} vs {}",
            self.shape()[0],
            other.shape()[0]
        );
        self.matmul(other)
    }

    /// General matrix multiplication supporting 1-D dot products, 2-D `[M, K] @ [K, N]`,
    /// 3-D batched `[B, M, K] @ [B, K, N]`, and arbitrary broadcast N-D `[..., M, K] @ [..., K, N]`
    /// (e.g. `(H, 1, C, C) @ (B, H, N, C, hd)`).
    pub fn matmul(&self, other: &Tensor) -> Self {
        let a_nd = self.ndim();
        let b_nd = other.ndim();
        assert!(
            a_nd >= 1 && b_nd >= 1,
            "matmul requires operands of rank >= 1, got {:?} and {:?}",
            self.shape(),
            other.shape()
        );

        // 1-D convenience cases (automatically differentiable via composed ops)
        if a_nd == 1 && b_nd == 1 {
            assert_eq!(
                self.shape()[0],
                other.shape()[0],
                "1-D matmul length mismatch: {:?} vs {:?}",
                self.shape(),
                other.shape()
            );
            return self.mul(other).sum();
        }
        if b_nd == 1 {
            let res = self.matmul(&other.unsqueeze(1));
            return res.squeeze(res.ndim() - 1);
        }
        if a_nd == 1 {
            let res = self.unsqueeze(0).matmul(other);
            return res.squeeze(res.ndim() - 2);
        }

        // General N-D >= 2 case: [...a_batch, M, K] @ [...b_batch, K, N]
        let a_shape = self.shape().to_vec();
        let b_shape = other.shape().to_vec();
        let m = a_shape[a_nd - 2];
        let k = a_shape[a_nd - 1];
        let k_b = b_shape[b_nd - 2];
        let n = b_shape[b_nd - 1];
        assert_eq!(
            k, k_b,
            "matmul inner dim mismatch: lhs {:?} @ rhs {:?}",
            a_shape, b_shape
        );

        let a_batch = a_shape[..a_nd - 2].to_vec();
        let b_batch = b_shape[..b_nd - 2].to_vec();
        let out_batch = broadcast_shape(&a_batch, &b_batch);
        let mut out_shape = out_batch.clone();
        out_shape.push(m);
        out_shape.push(n);

        let out_n = numel(&out_shape);
        let mut out = vec![0.0f32; out_n];
        let a_mat = m * k;
        let b_mat = k * n;
        let c_mat = m * n;

        let a_data = self.data_read();
        let b_data = other.data_read();
        for_each_batch(&a_batch, &b_batch, &out_batch, |io, ia, ib| {
            gemm_nn_add(
                &a_data[ia * a_mat..(ia + 1) * a_mat],
                &b_data[ib * b_mat..(ib + 1) * b_mat],
                &mut out[io * c_mat..(io + 1) * c_mat],
                m,
                k,
                n,
            );
        });
        drop(a_data);
        drop(b_data);

        if !Self::should_record(&[self, other]) {
            return Self::new_leaf(out, out_shape, false);
        }

        let a_req = self.requires_grad();
        let b_req = other.requires_grad();
        let a_saved = if b_req { Some(self.to_vec()) } else { None };
        let b_saved = if a_req { Some(other.to_vec()) } else { None };

        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let ga = if a_req {
                let bv = b_saved.as_ref().unwrap();
                let mut grad_a = vec![0.0f32; numel(&a_shape)];
                for_each_batch(&a_batch, &b_batch, &out_batch, |io, ia, ib| {
                    // grad_a[ia] (M x K) += g[io] (M x N) @ B[ib] (K x N)^T
                    gemm_nt_add(
                        &g[io * c_mat..(io + 1) * c_mat],
                        &bv[ib * b_mat..(ib + 1) * b_mat],
                        &mut grad_a[ia * a_mat..(ia + 1) * a_mat],
                        m,
                        n,
                        k,
                    );
                });
                Some(Tensor::from_vec(grad_a, &a_shape))
            } else {
                None
            };

            let gb = if b_req {
                let av = a_saved.as_ref().unwrap();
                let mut grad_b = vec![0.0f32; numel(&b_shape)];
                for_each_batch(&a_batch, &b_batch, &out_batch, |io, ia, ib| {
                    // grad_b[ib] (K x N) += A[ia] (M x K)^T @ g[io] (M x N)
                    gemm_tn_add(
                        &av[ia * a_mat..(ia + 1) * a_mat],
                        &g[io * c_mat..(io + 1) * c_mat],
                        &mut grad_b[ib * b_mat..(ib + 1) * b_mat],
                        k,
                        m,
                        n,
                    );
                });
                Some(Tensor::from_vec(grad_b, &b_shape))
            } else {
                None
            };

            vec![ga, gb]
        });

        Self::from_op(
            out,
            out_shape,
            vec![self.clone(), other.clone()],
            backward_fn,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{no_grad, Rng};

    fn naive_nn(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += f64::from(a[i * k + kk]) * f64::from(b[kk * n + j]);
                }
                c[i * n + j] = acc as f32;
            }
        }
        c
    }

    fn naive_nt(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += f64::from(a[i * k + kk]) * f64::from(b[j * k + kk]);
                }
                c[i * n + j] = acc as f32;
            }
        }
        c
    }

    fn naive_tn(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += f64::from(a[kk * m + i]) * f64::from(b[kk * n + j]);
                }
                c[i * n + j] = acc as f32;
            }
        }
        c
    }

    #[test]
    fn test_blocked_gemm_odd_shapes_and_multithread_parity() {
        let prev_threads = cpu_num_threads();
        assert!(prev_threads >= 1);

        let mut rng = Rng::new(7771);
        // Odd/non-multiple shapes exercising 4x8, 4x4, 1x8, 1x4, scalar tails, and >64 tiles
        let shapes = [
            (1, 1, 1),
            (3, 5, 7),
            (4, 13, 4),
            (5, 17, 13),
            (19, 65, 29),
            (67, 71, 69),
            (73, 69, 61), // m*n*k = 307_257 >= 262_144 (triggers parallel path when threads > 1)
        ];

        for &(m, k, n) in &shapes {
            let a: Vec<f32> = (0..m * k).map(|_| rng.next_normal() * 0.2).collect();
            let b_nn: Vec<f32> = (0..k * n).map(|_| rng.next_normal() * 0.2).collect();
            let b_nt: Vec<f32> = (0..n * k).map(|_| rng.next_normal() * 0.2).collect();
            let a_tn: Vec<f32> = (0..k * m).map(|_| rng.next_normal() * 0.2).collect();

            set_cpu_num_threads(1);
            let mut c_nn_1 = vec![0.0f32; m * n];
            let mut c_nt_1 = vec![0.0f32; m * n];
            let mut c_tn_1 = vec![0.0f32; m * n];
            gemm_nn_add(&a, &b_nn, &mut c_nn_1, m, k, n);
            gemm_nt_add(&a, &b_nt, &mut c_nt_1, m, k, n);
            gemm_tn_add(&a_tn, &b_nn, &mut c_tn_1, m, k, n);

            let ref_nn = naive_nn(&a, &b_nn, m, k, n);
            let ref_nt = naive_nt(&a, &b_nt, m, k, n);
            let ref_tn = naive_tn(&a_tn, &b_nn, m, k, n);

            for (label, got, exp) in [
                ("nn", &c_nn_1, &ref_nn),
                ("nt", &c_nt_1, &ref_nt),
                ("tn", &c_tn_1, &ref_tn),
            ] {
                let max_err = got
                    .iter()
                    .zip(exp.iter())
                    .map(|(&x, &y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-5,
                    "gemm_{label} ({m}x{k}x{n}) max_err={max_err} >= 1e-5"
                );
            }

            // Verify bit-exact determinism with multi-threaded row slabs
            set_cpu_num_threads(2);
            let mut c_nn_2 = vec![0.0f32; m * n];
            let mut c_nt_2 = vec![0.0f32; m * n];
            let mut c_tn_2 = vec![0.0f32; m * n];
            gemm_nn_add(&a, &b_nn, &mut c_nn_2, m, k, n);
            gemm_nt_add(&a, &b_nt, &mut c_nt_2, m, k, n);
            gemm_tn_add(&a_tn, &b_nn, &mut c_tn_2, m, k, n);
            assert_eq!(
                c_nn_1, c_nn_2,
                "MT gemm_nn not bit-identical on {m}x{k}x{n}"
            );
            assert_eq!(
                c_nt_1, c_nt_2,
                "MT gemm_nt not bit-identical on {m}x{k}x{n}"
            );
            assert_eq!(
                c_tn_1, c_tn_2,
                "MT gemm_tn not bit-identical on {m}x{k}x{n}"
            );
        }

        // Restore thread count so other tests stay single-threaded
        set_cpu_num_threads(prev_threads);
    }

    #[test]
    fn test_matmul_backward_gradcheck_odd_shape() {
        let mut rng = Rng::new(9012);
        let a = rng.uniform(&[5, 13], -0.8, 0.8).with_requires_grad(true);
        let b = rng.uniform(&[13, 12], -0.8, 0.8).with_requires_grad(true);
        let w = rng.uniform(&[5, 12], -1.0, 1.0);

        let loss = a.matmul(&b).mul(&w).sum();
        loss.backward();
        let ga = a.grad().unwrap().to_vec();
        let gb = b.grad().unwrap().to_vec();

        let h = 1e-3f32;
        for (tensor, ana) in [(&a, &ga), (&b, &gb)] {
            let orig = tensor.to_vec();
            for i in 0..orig.len() {
                let mut plus = orig.clone();
                plus[i] += h;
                let mut minus = orig.clone();
                minus[i] -= h;
                let fp = no_grad(|| {
                    tensor.copy_from_slice_no_grad(&plus);
                    a.matmul(&b).mul(&w).sum().item()
                });
                let fm = no_grad(|| {
                    tensor.copy_from_slice_no_grad(&minus);
                    a.matmul(&b).mul(&w).sum().item()
                });
                tensor.copy_from_slice_no_grad(&orig);
                let num = (fp - fm) / (2.0 * h);
                let diff = (ana[i] - num).abs();
                assert!(
                    diff < 5e-3,
                    "matmul gradcheck mismatch at idx {i}: ana={} num={num} diff={diff}",
                    ana[i]
                );
            }
        }
    }
}
