//! Exact OCP `float8_e4m3fn` (`f32 <-> u8`) round-to-nearest-even codec and compact `1 B/param`
//! per-tensor scaled [`Fp8Vec`] storage.
//!
//! Format specification (OCP FP8 E4M3FN — finite, no infinities):
//! - `1` sign bit (bit 7), `4` exponent bits (bits 6..=3, bias `7`), `3` mantissa bits (bits 2..=0).
//! - Max finite normal: `0x7E` (`+448.0`), `0xFE` (`-448.0`), since `(1 + 6/8) * 2^(15 - 7) = 448`.
//! - Min positive normal: `0x08` (`2^-6 = 1/64 = 0.015625`).
//! - Min positive subnormal: `0x01` (`2^-9 = 1/512 = 0.001953125`).
//! - NaN: `0x7F` (`+NaN`) and `0xFF` (`-NaN`); no infinities (overflows saturate to `±448.0`).

/// Maximum finite representable magnitude in OCP `float8_e4m3fn` (`448.0`).
pub const FP8_E4M3_MAX: f32 = 448.0;

/// Minimum positive representable subnormal value in OCP `float8_e4m3fn` (`2^-9 = 1/512`).
pub const FP8_E4M3_MIN_SUBNORMAL: f32 = 1.0 / 512.0;

/// Precomputed 256-entry exact `Fp8E4M3 -> f32` bit-pattern lookup table (MSRV 1.75 compatible).
const FP8_E4M3_TO_F32_BITS_LUT: [u32; 256] = {
    let mut lut = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let sign = ((b & 0x80) as u32) << 24;
        let exp = (b >> 3) & 0x0F;
        let mant = b & 0x07;
        lut[i] = if exp == 0x0F && mant == 0x07 {
            sign | 0x7FC0_0000
        } else if exp == 0 {
            if mant == 0 {
                sign
            } else {
                // Subnormal: (-1)^s * mant * 2^-9
                let mut m = mant as u32;
                let mut e: u32 = 127 - 9;
                while (m & 0x08) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                let f32_exp = (e + 3) << 23;
                let f32_mant = (m & 0x07) << 20;
                sign | f32_exp | f32_mant
            }
        } else {
            let f32_exp = ((exp as u32) + 120) << 23;
            let f32_mant = (mant as u32) << 20;
            sign | f32_exp | f32_mant
        };
        i += 1;
    }
    lut
};

/// An 8-bit OCP `float8_e4m3fn` floating-point value (`1` sign, `4` exponent bias 7, `3` mantissa,
/// no infinities, `0x7F`/`0xFF` = NaN, max finite `448.0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
#[repr(transparent)]
pub struct Fp8E4M3(pub u8);

impl Fp8E4M3 {
    /// Positive zero (`0x00`).
    pub const ZERO: Self = Self(0x00);
    /// Maximum finite positive value (`448.0`, `0x7E`).
    pub const MAX: Self = Self(0x7E);
    /// Quiet positive NaN (`0x7F`).
    pub const NAN: Self = Self(0x7F);

    /// Converts an `f32` to OCP `float8_e4m3fn` using exact round-to-nearest-even (RNE) and
    /// saturating overflow (`±448.0`).
    #[inline]
    pub fn from_f32(val: f32) -> Self {
        let bits = val.to_bits();
        let sign = ((bits >> 24) & 0x80) as u8;
        let abs_bits = bits & 0x7FFF_FFFF;

        // NaN -> preserve sign in 0x7F / 0xFF
        if abs_bits > 0x7F80_0000 {
            return Self(sign | 0x7F);
        }
        // Exact zero -> preserve sign (+0.0 / -0.0)
        if abs_bits == 0 {
            return Self(sign);
        }
        // Saturate |val| >= 448.0 (including ±inf) to ±448.0 (0x7E / 0xFE)
        // 448.0f32 = 0x43E0_0000
        if abs_bits >= 0x43E0_0000 {
            return Self(sign | 0x7E);
        }

        let f32_exp = (abs_bits >> 23) & 0xFF;

        if f32_exp >= 121 {
            // Normal E4M3 range: |val| in [2^-6, 448.0)
            // Exact RNE rounding on the 20 dropped mantissa bits:
            let lsb = (abs_bits >> 20) & 1;
            let rounded = abs_bits + 0x0007_FFFF + lsb;
            let r_exp = ((rounded >> 23) & 0xFF) - 120;
            let r_mant = (rounded >> 20) & 0x07;
            Self(sign | ((r_exp as u8) << 3) | (r_mant as u8))
        } else if f32_exp >= 117 {
            // Subnormal E4M3 range (plus boundary rounding up to min normal 2^-6):
            // |val| in [2^-10, 2^-6). Represent as k * 2^-9 with RNE.
            let sig = (abs_bits & 0x007F_FFFF) | 0x0080_0000;
            let shift = 141 - f32_exp; // in 21..=24
            let q = sig >> shift; // in 0..=7
            let mask = (1u32 << shift) - 1;
            let rem = sig & mask;
            let half = 1u32 << (shift - 1);
            let round_up = u32::from(rem > half || (rem == half && (q & 1) == 1));
            // Note: q + round_up == 8 yields 0x08 (exp=1, mant=0 = 2^-6), the exact min normal!
            Self(sign | ((q + round_up) as u8))
        } else {
            // |val| < 2^-10 = half of min subnormal -> rounds strictly to signed zero.
            Self(sign)
        }
    }

    /// Converts this `Fp8E4M3` losslessly back to `f32` via an exact 256-entry LUT.
    #[inline]
    pub fn to_f32(self) -> f32 {
        f32::from_bits(FP8_E4M3_TO_F32_BITS_LUT[self.0 as usize])
    }

    /// Returns the raw `u8` bit representation.
    #[inline]
    pub const fn to_bits(self) -> u8 {
        self.0
    }

    /// Constructs an `Fp8E4M3` from raw `u8` bits.
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }

    /// Returns `true` if this value is `NaN` (`0x7F` or `0xFF`).
    #[inline]
    pub const fn is_nan(self) -> bool {
        (self.0 & 0x7F) == 0x7F
    }
}

/// Compact per-tensor scaled OCP `float8_e4m3fn` vector (`1 byte/param` + 4-byte `f32` scale).
///
/// Uses dynamic absmax scaling `scale = (absmax / 448.0).max(1e-12)` so arbitrary-magnitude
/// optimizer momentum buffers and model weights utilize the full E4M3 dynamic range without
/// underflow or saturation.
#[derive(Debug, Clone, PartialEq)]
pub struct Fp8Vec {
    data: Vec<u8>,
    scale: f32,
}

impl Default for Fp8Vec {
    fn default() -> Self {
        Self {
            data: Vec::new(),
            scale: 1e-12,
        }
    }
}

impl Fp8Vec {
    /// Allocates a zero-initialized `Fp8Vec` of length `n`.
    pub fn zeros(n: usize) -> Self {
        Self {
            data: vec![0u8; n],
            scale: 1e-12,
        }
    }

    /// Quantizes an `f32` slice into a dynamically scaled `Fp8Vec` (`scale = (absmax / 448.0).max(1e-12)`).
    pub fn from_f32_slice(src: &[f32]) -> Self {
        let mut out = Self {
            data: vec![0u8; src.len()],
            scale: 1e-12,
        };
        out.copy_from_f32(src);
        out
    }

    /// Constructs an `Fp8Vec` directly from raw `u8` E4M3 bit patterns and a positive scale.
    pub fn from_raw_u8(data: Vec<u8>, scale: f32) -> Self {
        Self {
            data,
            scale: scale.max(1e-12),
        }
    }

    /// Returns the underlying raw `u8` E4M3 bit slice.
    #[inline]
    pub fn as_raw_u8(&self) -> &[u8] {
        &self.data
    }

    /// Overwrites this buffer in place from an `f32` slice of the same length, recomputing the
    /// per-tensor absmax scale (`(absmax / 448.0).max(1e-12)`).
    ///
    /// # Panics
    /// Panics if `src.len() != self.len()`.
    pub fn copy_from_f32(&mut self, src: &[f32]) {
        assert_eq!(
            self.data.len(),
            src.len(),
            "Fp8Vec::copy_from_f32 length mismatch: {} vs {}",
            self.data.len(),
            src.len()
        );
        let mut absmax = 0.0f32;
        for &v in src {
            let a = v.abs();
            if a > absmax {
                absmax = a;
            }
        }
        let scale = (absmax / FP8_E4M3_MAX).max(1e-12);
        let inv_scale = 1.0 / scale;
        self.scale = scale;
        for (dst, &v) in self.data.iter_mut().zip(src.iter()) {
            *dst = Fp8E4M3::from_f32(v * inv_scale).0;
        }
    }

    /// Decodes all elements into a new `Vec<f32>` by applying the per-tensor scale.
    pub fn to_f32_vec(&self) -> Vec<f32> {
        let sc = self.scale;
        self.data
            .iter()
            .map(|&b| f32::from_bits(FP8_E4M3_TO_F32_BITS_LUT[b as usize]) * sc)
            .collect()
    }

    /// Number of stored elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Exact storage size in bytes (`data.len() + 4`).
    #[inline]
    pub fn nbytes(&self) -> usize {
        self.data.len() + 4
    }

    /// Returns the per-tensor scale factor (`absmax / 448.0`, clamped `>= 1e-12`).
    #[inline]
    pub fn scale(&self) -> f32 {
        self.scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fp8_e4m3_special_values_and_exhaustive_roundtrip() {
        // Exact zeros (including sign bit preservation)
        assert_eq!(Fp8E4M3::from_f32(0.0).to_bits(), 0x00);
        assert_eq!(
            Fp8E4M3::from_bits(0x00).to_f32().to_bits(),
            0.0f32.to_bits()
        );
        assert_eq!(Fp8E4M3::from_f32(-0.0).to_bits(), 0x80);
        assert_eq!(
            Fp8E4M3::from_bits(0x80).to_f32().to_bits(),
            (-0.0f32).to_bits()
        );

        // Max normal +/-448.0
        assert_eq!(Fp8E4M3::from_f32(448.0).to_bits(), 0x7E);
        assert_eq!(Fp8E4M3::from_bits(0x7E).to_f32(), 448.0);
        assert_eq!(Fp8E4M3::from_f32(-448.0).to_bits(), 0xFE);
        assert_eq!(Fp8E4M3::from_bits(0xFE).to_f32(), -448.0);

        // Overflow & Inf saturate cleanly to +/-448.0 (never NaN)
        assert_eq!(Fp8E4M3::from_f32(1000.0).to_bits(), 0x7E);
        assert_eq!(Fp8E4M3::from_f32(f32::INFINITY).to_bits(), 0x7E);
        assert_eq!(Fp8E4M3::from_f32(-1000.0).to_bits(), 0xFE);
        assert_eq!(Fp8E4M3::from_f32(f32::NEG_INFINITY).to_bits(), 0xFE);

        // Min positive subnormal 2^-9 = 1/512
        assert_eq!(Fp8E4M3::from_f32(1.0 / 512.0).to_bits(), 0x01);
        assert_eq!(Fp8E4M3::from_bits(0x01).to_f32(), 1.0 / 512.0);
        assert_eq!(Fp8E4M3::from_f32(-1.0 / 512.0).to_bits(), 0x81);
        assert_eq!(Fp8E4M3::from_bits(0x81).to_f32(), -1.0 / 512.0);

        // Min normal 2^-6 = 1/64
        assert_eq!(Fp8E4M3::from_f32(1.0 / 64.0).to_bits(), 0x08);
        assert_eq!(Fp8E4M3::from_bits(0x08).to_f32(), 1.0 / 64.0);

        // NaN (0x7F and 0xFF)
        assert!(Fp8E4M3::from_bits(0x7F).to_f32().is_nan());
        assert!(Fp8E4M3::from_bits(0xFF).to_f32().is_nan());
        assert!(Fp8E4M3::from_bits(0x7F).is_nan());
        assert!(Fp8E4M3::from_bits(0xFF).is_nan());
        assert_eq!(Fp8E4M3::from_f32(f32::NAN).to_bits() & 0x7F, 0x7F);

        // Round-to-nearest-even checks (subnormal + normal midpoints)
        // 0.5 / 512 -> even 0 (0x00)
        assert_eq!(Fp8E4M3::from_f32(0.5 / 512.0).to_bits(), 0x00);
        // 1.5 / 512 -> even 2 (0x02)
        assert_eq!(Fp8E4M3::from_f32(1.5 / 512.0).to_bits(), 0x02);
        // 2.5 / 512 -> even 2 (0x02)
        assert_eq!(Fp8E4M3::from_f32(2.5 / 512.0).to_bits(), 0x02);
        // 7.5 / 512 -> even 8 = min normal (0x08)
        assert_eq!(Fp8E4M3::from_f32(7.5 / 512.0).to_bits(), 0x08);
        // Normal midpoint: 1.0 (0x38, mant=0 even) vs 1.125 (0x39, mant=1 odd)
        assert_eq!(Fp8E4M3::from_f32(1.0625).to_bits(), 0x38);
        // 1.125 (mant=1 odd) vs 1.25 (mant=2 even) -> midpoint 1.1875 rounds to 1.25 (0x3A)
        assert_eq!(Fp8E4M3::from_f32(1.1875).to_bits(), 0x3A);

        // Exhaustive 256-codepoint round-trip test
        for bits in 0u8..=255 {
            let x = Fp8E4M3::from_bits(bits);
            let f = x.to_f32();
            if x.is_nan() {
                assert!(f.is_nan(), "expected NaN for bits {bits:#04x}");
                assert!(Fp8E4M3::from_f32(f).is_nan());
            } else {
                assert!(f.is_finite(), "expected finite for bits {bits:#04x}");
                let rt = Fp8E4M3::from_f32(f);
                assert_eq!(
                    rt.to_bits(),
                    bits,
                    "round-trip mismatch at {bits:#04x}: f32={f}, got {:#04x}",
                    rt.to_bits()
                );
            }
        }
    }

    #[test]
    fn test_fp8_vec_scaling_and_nbytes() {
        let src: Vec<f32> = (-50..=50).map(|i| (i as f32) * 1.37e-3).collect();
        let v = Fp8Vec::from_f32_slice(&src);
        assert_eq!(v.len(), src.len());
        assert!(!v.is_empty());
        assert_eq!(v.nbytes(), src.len() + 4);
        let expected_scale = (50.0 * 1.37e-3) / 448.0;
        assert!((v.scale() - expected_scale).abs() < 1e-8);

        let dec = v.to_f32_vec();
        let mut max_rel = 0.0f32;
        for (&a, &b) in src.iter().zip(dec.iter()) {
            if a.abs() > 1e-4 {
                let rel = (a - b).abs() / a.abs();
                if rel > max_rel {
                    max_rel = rel;
                }
            }
        }
        // E4M3 has 3 mantissa bits -> max relative rounding error <= 1/16 = 6.25%
        assert!(max_rel <= 0.065, "max relative error too large: {max_rel}");

        let z = Fp8Vec::zeros(16);
        assert_eq!(z.len(), 16);
        assert_eq!(z.nbytes(), 20);
        assert!(z.to_f32_vec().iter().all(|&x| x == 0.0));
    }
}
