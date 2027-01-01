//! Deterministic SplitMix64 + Xoshiro256++ PRNG for reproducible initialization, sampling, and tests.

use crate::Tensor;

/// Deterministic pseudorandom number generator (SplitMix64 seeder + Xoshiro256++ core).
#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
    spare_normal: Option<f32>,
}

impl Rng {
    /// Creates a new deterministic PRNG seeded via SplitMix64.
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut next_sm = || -> u64 {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        let s = [next_sm(), next_sm(), next_sm(), next_sm()];
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Returns the next uniformly distributed `u64` from Xoshiro256++.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Returns a uniform `f32` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0f32 / (1u32 << 24) as f32)
    }

    /// Returns a uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0f64 / (1u64 << 53) as f64)
    }

    /// Returns a standard normal `N(0, 1)` sample via the Box-Muller transform.
    #[inline]
    pub fn next_normal(&mut self) -> f32 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        let u1 = (1.0 - self.next_f64()).max(1e-300);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        let z0 = (r * theta.cos()) as f32;
        let z1 = (r * theta.sin()) as f32;
        self.spare_normal = Some(z1);
        z0
    }

    /// Generates a tensor of shape `shape` with i.i.d. `N(0, 1)` entries.
    pub fn randn(&mut self, shape: &[usize]) -> Tensor {
        let n = crate::shape::numel(shape);
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            data.push(self.next_normal());
        }
        Tensor::from_vec(data, shape)
    }

    /// Generates a tensor of shape `shape` with i.i.d. uniform `[0, 1)` entries.
    pub fn rand(&mut self, shape: &[usize]) -> Tensor {
        let n = crate::shape::numel(shape);
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            data.push(self.next_f32());
        }
        Tensor::from_vec(data, shape)
    }

    /// Generates a tensor of shape `shape` with i.i.d. uniform `[low, high)` entries.
    pub fn uniform(&mut self, shape: &[usize], low: f32, high: f32) -> Tensor {
        let span = high - low;
        let n = crate::shape::numel(shape);
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            data.push(low + self.next_f32() * span);
        }
        Tensor::from_vec(data, shape)
    }

    /// Returns a uniformly distributed integer in `[low, high)`.
    ///
    /// # Panics
    /// Panics if `low >= high`.
    pub fn randint(&mut self, low: i64, high: i64) -> i64 {
        assert!(
            low < high,
            "randint requires low < high, got [{low}, {high})"
        );
        let span = (high as i128 - low as i128) as u128;
        if span == 1 {
            return low;
        }
        if span <= u64::MAX as u128 {
            let range = span as u64;
            let limit = u64::MAX - (u64::MAX % range);
            loop {
                let v = self.next_u64();
                if v < limit {
                    return (low as i128 + (v % range) as i128) as i64;
                }
            }
        } else {
            let limit = u128::MAX - (u128::MAX % span);
            loop {
                let v = ((self.next_u64() as u128) << 64) | (self.next_u64() as u128);
                if v < limit {
                    return (low as i128 + (v % span) as i128) as i64;
                }
            }
        }
    }

    /// Returns a random permutation of `0..n` using Fisher-Yates shuffle.
    pub fn randperm(&mut self, n: usize) -> Vec<usize> {
        let mut p: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = self.randint(0, (i + 1) as i64) as usize;
            p.swap(i, j);
        }
        p
    }
}
