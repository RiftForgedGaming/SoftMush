//! Pure-Rust CPU reference implementation of [`ComputeBackend`] backed by `softmush-core`,
//! and `softmush-softmax`.

use softmush_core::Fp8E4M3;
use softmush_softmax::{log_softmax_f32, softmax_f32};

use crate::types::{
    ActivationKind, BackendDeviceInfo, BackendKind, BinaryOpKind, ComputeBackend, Device, GpuError,
    GpuResult,
};

/// Pure-Rust CPU reference compute backend.
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuBackend;

impl CpuBackend {
    /// Creates a new CPU reference backend.
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

#[inline]
fn sigmoid_f32_stable(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

fn check_positive(name: &str, v: usize) -> GpuResult<()> {
    if v == 0 {
        return Err(GpuError::InvalidArgument(format!("{name} must be > 0")));
    }
    Ok(())
}

fn check_len(name: &str, got: usize, expected: usize) -> GpuResult<()> {
    if got != expected {
        return Err(GpuError::InvalidArgument(format!(
            "{name} length mismatch: got {got}, expected {expected}"
        )));
    }
    Ok(())
}

impl ComputeBackend for CpuBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn device(&self) -> Device {
        Device::Cpu
    }

    fn device_info(&self) -> GpuResult<BackendDeviceInfo> {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get() as i32)
            .ok();
        Ok(BackendDeviceInfo {
            kind: BackendKind::Cpu,
            device_index: 0,
            device_count: 1,
            name: format!(
                "SoftMush Pure-Rust CPU ({}/{})",
                std::env::consts::ARCH,
                std::env::consts::OS
            ),
            vram_bytes: 0,
            free_vram_bytes: None,
            compute_capability: None,
            multiprocessor_count: threads,
            api_version: None,
            vendor_id: None,
            device_id: None,
            subgroup_size: None,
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
        check_positive("m", m)?;
        check_positive("k", k)?;
        check_positive("n", n)?;
        check_len("a", a.len(), m * k)?;
        check_len("b", b.len(), k * n)?;
        check_len("c", c.len(), m * n)?;

        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    let av = if !trans_a {
                        a[i * k + kk]
                    } else {
                        a[kk * m + i]
                    };
                    let bv = if !trans_b {
                        b[kk * n + j]
                    } else {
                        b[j * k + kk]
                    };
                    acc += av * bv;
                }
                let dst = &mut c[i * n + j];
                *dst = if beta == 0.0 {
                    alpha * acc
                } else {
                    alpha * acc + beta * (*dst)
                };
            }
        }
        Ok(())
    }

    fn softmax_f32(&self, x: &[f32], out: &mut [f32], rows: usize, cols: usize) -> GpuResult<()> {
        check_positive("rows", rows)?;
        check_positive("cols", cols)?;
        let total = rows * cols;
        check_len("x", x.len(), total)?;
        check_len("out", out.len(), total)?;

        for r in 0..rows {
            let off = r * cols;
            softmax_f32(&x[off..off + cols], &mut out[off..off + cols]);
        }
        Ok(())
    }

    fn log_softmax_f32(
        &self,
        x: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
    ) -> GpuResult<()> {
        check_positive("rows", rows)?;
        check_positive("cols", cols)?;
        let total = rows * cols;
        check_len("x", x.len(), total)?;
        check_len("out", out.len(), total)?;

        for r in 0..rows {
            let off = r * cols;
            log_softmax_f32(&x[off..off + cols], &mut out[off..off + cols]);
        }
        Ok(())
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
        check_positive("rows", rows)?;
        check_positive("d", d)?;
        if !eps.is_finite() || eps < 0.0 {
            return Err(GpuError::InvalidArgument(format!(
                "layernorm eps must be finite and >= 0, got {eps}"
            )));
        }
        let total = rows * d;
        check_len("x", x.len(), total)?;
        check_len("out", out.len(), total)?;
        if let Some(ws) = w {
            check_len("w", ws.len(), d)?;
        }
        if let Some(bs) = b {
            check_len("b", bs.len(), d)?;
        }

        let inv_d = 1.0f64 / (d as f64);
        for r in 0..rows {
            let x_row = &x[r * d..(r + 1) * d];
            let o_row = &mut out[r * d..(r + 1) * d];
            let mean = x_row.iter().map(|&v| v as f64).sum::<f64>() * inv_d;
            let var = x_row
                .iter()
                .map(|&v| {
                    let diff = (v as f64) - mean;
                    diff * diff
                })
                .sum::<f64>()
                * inv_d;
            let inv_std = 1.0f64 / (var + eps as f64).sqrt();
            for j in 0..d {
                let mut norm = (((x_row[j] as f64) - mean) * inv_std) as f32;
                if let Some(ws) = w {
                    norm *= ws[j];
                }
                if let Some(bs) = b {
                    norm += bs[j];
                }
                o_row[j] = norm;
            }
        }
        Ok(())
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
        check_positive("rows", rows)?;
        check_positive("d", d)?;
        if !eps.is_finite() || eps < 0.0 {
            return Err(GpuError::InvalidArgument(format!(
                "rmsnorm eps must be finite and >= 0, got {eps}"
            )));
        }
        let total = rows * d;
        check_len("x", x.len(), total)?;
        check_len("out", out.len(), total)?;
        if let Some(ws) = w {
            check_len("w", ws.len(), d)?;
        }

        let inv_d = 1.0f64 / (d as f64);
        for r in 0..rows {
            let x_row = &x[r * d..(r + 1) * d];
            let o_row = &mut out[r * d..(r + 1) * d];
            let mean_sq = x_row
                .iter()
                .map(|&v| {
                    let vf = v as f64;
                    vf * vf
                })
                .sum::<f64>()
                * inv_d;
            let inv_rms = 1.0f64 / (mean_sq + eps as f64).sqrt();
            for j in 0..d {
                let mut norm = ((x_row[j] as f64) * inv_rms) as f32;
                if let Some(ws) = w {
                    norm *= ws[j];
                }
                o_row[j] = norm;
            }
        }
        Ok(())
    }

    fn activation_f32(&self, x: &[f32], out: &mut [f32], kind: ActivationKind) -> GpuResult<()> {
        check_positive("n", x.len())?;
        check_len("out", out.len(), x.len())?;

        const SQRT_2_OVER_PI: f32 = 0.797_884_6;
        const GELU_COEFF: f32 = 0.044_715;

        match kind {
            ActivationKind::ReLU => {
                for (&v, dst) in x.iter().zip(out.iter_mut()) {
                    *dst = v.max(0.0);
                }
            }
            ActivationKind::GeluTanh => {
                for (&v, dst) in x.iter().zip(out.iter_mut()) {
                    let u = SQRT_2_OVER_PI * (v + GELU_COEFF * v * v * v);
                    *dst = 0.5 * v * (1.0 + u.tanh());
                }
            }
            ActivationKind::SiLU => {
                for (&v, dst) in x.iter().zip(out.iter_mut()) {
                    *dst = v * sigmoid_f32_stable(v);
                }
            }
            ActivationKind::Sigmoid => {
                for (&v, dst) in x.iter().zip(out.iter_mut()) {
                    *dst = sigmoid_f32_stable(v);
                }
            }
            ActivationKind::Tanh => {
                for (&v, dst) in x.iter().zip(out.iter_mut()) {
                    *dst = v.tanh();
                }
            }
        }
        Ok(())
    }

    fn binary_op_f32(
        &self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        kind: BinaryOpKind,
    ) -> GpuResult<()> {
        check_positive("n", a.len())?;
        check_len("b", b.len(), a.len())?;
        check_len("out", out.len(), a.len())?;

        match kind {
            BinaryOpKind::Add => {
                for ((&av, &bv), dst) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
                    *dst = av + bv;
                }
            }
            BinaryOpKind::Sub => {
                for ((&av, &bv), dst) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
                    *dst = av - bv;
                }
            }
            BinaryOpKind::Mul => {
                for ((&av, &bv), dst) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
                    *dst = av * bv;
                }
            }
            BinaryOpKind::Div => {
                for ((&av, &bv), dst) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
                    *dst = av / bv;
                }
            }
        }
        Ok(())
    }

    fn fp8_quant_dequant_f32(&self, x: &[f32], out: &mut [f32], scale: f32) -> GpuResult<()> {
        check_positive("n", x.len())?;
        check_len("out", out.len(), x.len())?;
        if !scale.is_finite() || scale < 0.0 {
            return Err(GpuError::InvalidArgument(format!(
                "fp8 scale must be finite and >= 0, got {scale}"
            )));
        }
        let eff_scale = if scale == 0.0 { 1.0 } else { scale };
        let inv_scale = 1.0 / eff_scale;
        for (&v, dst) in x.iter().zip(out.iter_mut()) {
            *dst = Fp8E4M3::from_f32(v * inv_scale).to_f32() * eff_scale;
        }
        Ok(())
    }
}
