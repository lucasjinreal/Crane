// SPDX-License-Identifier: MIT

//! MT19937-64 + the reference engine's [`Draws`] (Box-Muller normals and
//! exponential draws), reproducing `minitts::NativeDraws` from the NeuTTS
//! runtime bit-for-bit for a given seed.

/// Standard MT19937-64, identical to C++ `std::mt19937_64`.
#[derive(Clone)]
pub struct Mt19937_64 {
    mt: [u64; 312],
    idx: usize,
}

const MATRIX_A: u64 = 0xB502_6F5A_A966_19E9;
const UPPER_MASK: u64 = 0xFFFF_FFFF_8000_0000;
const LOWER_MASK: u64 = 0x7FFF_FFFF;

impl Mt19937_64 {
    pub fn new(seed: u64) -> Self {
        let mut mt = [0u64; 312];
        mt[0] = seed;
        for i in 1..312 {
            mt[i] = 6364136223846793005u64
                .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 62))
                .wrapping_add(i as u64);
        }
        Self { mt, idx: 312 }
    }

    fn twist(&mut self) {
        for i in 0..312 {
            let x = (self.mt[i] & UPPER_MASK) | (self.mt[(i + 1) % 312] & LOWER_MASK);
            let mut xa = x >> 1;
            if x & 1 != 0 {
                xa ^= MATRIX_A;
            }
            self.mt[i] = self.mt[(i + 156) % 312] ^ xa;
        }
        self.idx = 0;
    }

    pub fn next_u64(&mut self) -> u64 {
        if self.idx >= 312 {
            self.twist();
        }
        let mut x = self.mt[self.idx];
        self.idx += 1;
        // libstdc++ `std::mt19937_64` tempering (mersenne_twister_engine
        // parameters u=29 d=0x5555… s=17 b=0x71d6… t=37 c=0xfff7… l=43).
        x ^= (x >> 29) & 0x5555555555555555;
        x ^= (x << 17) & 0x71D67FFFEDA60000;
        x ^= (x << 37) & 0xFFF7EEE000000000;
        x ^= x >> 43;
        x
    }

    /// `unit(g)` from the reference: `(float) g() / 2^64` — note the u64→f32
    /// cast happens *before* the division, exactly as in C++.
    #[inline]
    fn unit(&mut self) -> f32 {
        (self.next_u64() as f32) / 1.8446744073709552e19f32
    }
}

/// The reference sampler: `eps` draws standard normals (Box-Muller, from the
/// first generator), `q` draws exponentials (from the second, seeded with
/// `seed ^ 0x9E3779B97F4A7C15`).
pub struct Draws {
    g: Mt19937_64,
    gc: Mt19937_64,
}

impl Draws {
    pub fn new(seed: u64) -> Self {
        Self {
            g: Mt19937_64::new(seed),
            gc: Mt19937_64::new(seed ^ 0x9E3779B9_7F4A_7C15),
        }
    }

    /// Box-Muller normals, in pairs, rejection-sampled from the unit disc.
    /// `out` must be even-length in practice (the model uses 96).
    pub fn eps(&mut self, out: &mut [f32]) {
        let mut i = 0;
        while i < out.len() {
            loop {
                let u = 2.0 * self.g.unit() - 1.0;
                let v = 2.0 * self.g.unit() - 1.0;
                let s = u * u + v * v;
                if s <= 1.0 && s != 0.0 {
                    let f = (-2.0 * (s as f64).ln() / s as f64).sqrt() as f32;
                    out[i] = u * f;
                    if i + 1 < out.len() {
                        out[i + 1] = v * f;
                    }
                    break;
                }
            }
            i += 2;
        }
    }

    /// Exponential(1) draws: `-log(1 - u)`, retried while not > 0.
    pub fn q(&mut self, out: &mut [f32]) {
        for v in out.iter_mut() {
            loop {
                let x = -(1.0 - self.gc.unit()).ln();
                if x > 0.0 {
                    *v = x;
                    break;
                }
            }
        }
    }

    /// `refgap_q` is `q` with the step index ignored.
    pub fn refgap_q(&mut self, out: &mut [f32]) {
        self.q(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mt19937_64_matches_cpp_std_seed42() {
        // First five u64s of std::mt19937_64(42), verified against g++ -O2.
        let mut g = Mt19937_64::new(42);
        let v: Vec<u64> = (0..5).map(|_| g.next_u64()).collect();
        assert_eq!(
            v,
            vec![
                13930160852258120406,
                11788048577503494824,
                13874630024467741450,
                2513787319205155662,
                16662371453428439381
            ],
            "got {v:?}"
        );
    }

    #[test]
    fn draws_match_cpp_reference_seed42() {
        // Box-Muller eps(96) and exponential q(4) exactly as the reference
        // computes them for seed 42 (g++ reference values).
        let mut d = Draws::new(42);
        let mut eps = [0f32; 96];
        d.eps(&mut eps);
        assert!((eps[0] - 1.2938205).abs() < 1e-6, "eps0={}", eps[0]);
        assert!((eps[1] - 0.70498848).abs() < 1e-6, "eps1={}", eps[1]);
        assert!((eps[2] - 0.397977352).abs() < 1e-6, "eps2={}", eps[2]);
        assert!((eps[3] - (-0.574094832)).abs() < 1e-6, "eps3={}", eps[3]);
        let mut q = [0f32; 4];
        d.q(&mut q);
        assert!((q[0] - 1.3782016).abs() < 1e-6, "q0={}", q[0]);
        assert!((q[1] - 0.0963176712).abs() < 1e-6, "q1={}", q[1]);
        assert!((q[2] - 0.285791844).abs() < 1e-6, "q2={}", q[2]);
        assert!((q[3] - 2.0258615).abs() < 1e-6, "q3={}", q[3]);
    }

    #[test]
    fn unit_in_range() {
        let mut g = Mt19937_64::new(42);
        for _ in 0..1000 {
            let u = g.unit();
            assert!((0.0..=1.0).contains(&u));
        }
    }
}