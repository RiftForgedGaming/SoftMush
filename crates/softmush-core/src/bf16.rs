//! Bit-exact IEEE-754 `bfloat16` (`f32 <-> u16`) round-to-nearest-even conversion and storage.

/// A 16-bit brain floating-point value (`1` sign bit, `8` exponent bits, `7` mantissa bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
#[repr(transparent)]
pub struct Bf16(pub u16);

impl Bf16 {
    /// Converts an `f32` to `Bf16` using exact IEEE-754 round-to-nearest-even (RNE).
    #[inline]
    pub fn from_f32(val: f32) -> Self {
        let bits = val.to_bits();
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            // Preserve quiet NaN (never round NaN to infinity).
            return Self(((bits >> 16) as u16) | 0x0040);
        }
        let lsb = (bits >> 16) & 1;
        let rounding_bias = 0x7FFF + lsb;
        Self((bits.wrapping_add(rounding_bias) >> 16) as u16)
    }

    /// Converts this `Bf16` losslessly back to `f32`.
    #[inline]
    pub fn to_f32(self) -> f32 {
        f32::from_bits((self.0 as u32) << 16)
    }

    /// Returns the raw `u16` bit representation.
    #[inline]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Constructs a `Bf16` from raw `u16` bits.
    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }
}

/// Compact contiguous `bfloat16` storage vector (2 bytes per element) for low-memory optimizer
/// momentum buffers and checkpointing.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Bf16Vec {
    data: Vec<u16>,
}

impl Bf16Vec {
    /// Allocates a zero-initialized `Bf16Vec` of length `len`.
    pub fn zeros(len: usize) -> Self {
        Self {
            data: vec![0u16; len],
        }
    }

    /// Quantizes a slice of `f32` values into a `Bf16Vec` via exact RNE rounding.
    pub fn from_f32_slice(src: &[f32]) -> Self {
        let data = src.iter().map(|&v| Bf16::from_f32(v).0).collect();
        Self { data }
    }

    /// Constructs a `Bf16Vec` directly from raw `u16` bit patterns.
    pub fn from_raw_u16(data: Vec<u16>) -> Self {
        Self { data }
    }

    /// Returns the underlying raw `u16` slice.
    #[inline]
    pub fn as_raw_u16(&self) -> &[u16] {
        &self.data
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

    /// Exact storage size in bytes (`2 * len()`).
    #[inline]
    pub fn nbytes(&self) -> usize {
        self.data.len() * 2
    }

    /// Decodes all elements into a new `Vec<f32>`.
    pub fn to_f32_vec(&self) -> Vec<f32> {
        self.data.iter().map(|&b| Bf16(b).to_f32()).collect()
    }

    /// Overwrites this buffer in place from an `f32` slice of the same length.
    ///
    /// # Panics
    /// Panics if `src.len() != self.len()`.
    pub fn copy_from_f32(&mut self, src: &[f32]) {
        assert_eq!(
            self.data.len(),
            src.len(),
            "Bf16Vec::copy_from_f32 length mismatch: {} vs {}",
            self.data.len(),
            src.len()
        );
        for (dst, &v) in self.data.iter_mut().zip(src.iter()) {
            *dst = Bf16::from_f32(v).0;
        }
    }
}
