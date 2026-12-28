use serde::{Deserialize, Serialize};
use glam::Vec3;
use std::f32::consts::{PI, TAU, FRAC_PI_2};

/// A deterministic pseudo-random number generator seeded by the GGRS tick.
/// Uses a splitmix64-style step to initialize the state deterministically.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    /// Creates a new deterministic pseudo-random number generator.
    pub fn new(tick: u32, salt: u64) -> Self {
        let mut seed = (tick as u64).wrapping_add(salt);
        seed = (seed ^ (seed >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        seed = (seed ^ (seed >> 27)).wrapping_mul(0x94d049bb133111eb);
        seed = seed ^ (seed >> 31);
        Self { state: seed }
    }

    /// Generates the next pseudo-random unsigned 32-bit integer.
    pub fn next_u32(&mut self) -> u32 {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.state >> 32) as u32
    }

    /// Generates a deterministic float in the range [0.0, 1.0).
    pub fn next_f32(&mut self) -> f32 {
        let val = self.next_u32();
        let precision_bits = val >> 9;
        (precision_bits as f32) * (1.0 / 8388608.0)
    }

    /// Generates a deterministic float in the range [min, max).
    pub fn next_f32_range(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_f32()
    }
}

/// Computes a platform-independent, deterministic square root using Newton-Raphson approximation.
/// This avoids the architecture-specific hardware implementations of standard f32::sqrt.
pub fn deterministic_sqrt(val: f32) -> f32 {
    if val <= 0.0 {
        return 0.0;
    }

    let mut i = val.to_bits();
    i = 0x1fbd1df5 + (i >> 1);
    let mut x = f32::from_bits(i);

    // Three Newton-Raphson refinement iterations to achieve high-precision convergence
    x = 0.5 * (x + val / x);
    x = 0.5 * (x + val / x);
    x = 0.5 * (x + val / x);

    x
}

/// Computes a high-precision deterministic sine approximation using an 11th-degree Taylor expansion.
/// Inputs are normalized to the range [-PI, PI] to prevent precision loss.
pub fn deterministic_sin(mut x: f32) -> f32 {
    let raw_div = x / TAU;
    let rounded = raw_div as i32;
    x -= (rounded as f32) * TAU;

    if x > PI {
        x -= TAU;
    } else if x < -PI {
        x += TAU;
    }

    let x2 = x * x;
    let x3 = x2 * x;
    let x5 = x3 * x2;
    let x7 = x5 * x2;
    let x9 = x7 * x2;
    let x11 = x9 * x2;
    let x13 = x11 * x2;
    let x15 = x13 * x2;

    // Terms through x^15 keep the truncation error below ~3e-6 even at the
    // worst case (|x| = PI). The previous x^11 version was only accurate to
    // ~4e-4 there, which shifted camera-relative movement by ~0.03 degrees.
    x - (x3 * (1.0 / 6.0))
      + (x5 * (1.0 / 120.0))
      - (x7 * (1.0 / 5040.0))
      + (x9 * (1.0 / 362880.0))
      - (x11 * (1.0 / 39916800.0))
      + (x13 * (1.0 / 6227020800.0))
      - (x15 * (1.0 / 1307674368000.0))
}

/// Computes a deterministic cosine approximation using the high-precision deterministic_sin implementation.
pub fn deterministic_cos(x: f32) -> f32 {
    deterministic_sin(x + FRAC_PI_2)
}

/// Computes the deterministic squared length of a 3D vector.
pub fn deterministic_len_sq(v: Vec3) -> f32 {
    v.x * v.x + v.y * v.y + v.z * v.z
}

/// Computes the deterministic length of a 3D vector.
pub fn deterministic_len(v: Vec3) -> f32 {
    deterministic_sqrt(deterministic_len_sq(v))
}

/// Performs a deterministic normalization of a 3D vector.
pub fn deterministic_normalize(v: Vec3) -> Vec3 {
    let len_sq = deterministic_len_sq(v);
    if len_sq < 1e-8 {
        Vec3::ZERO
    } else {
        v / deterministic_sqrt(len_sq)
    }
}