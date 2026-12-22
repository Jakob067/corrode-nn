//! A small, dependency-free pseudo-random number generator.
//!
//! [`Rng`] is SplitMix64 (Steele, Lea & Flood, 2014): a 64-bit state advanced
//! by a Weyl sequence and scrambled by a fixed mixing function. It passes
//! the `BigCrush` test battery, is fast, and, most importantly here, its output for a given seed
//! is fixed forever, so every experiment in this crate is reproducible
//! regardless of dependency versions.
//!
//! ```
//! use corrode_nn::rng::Rng;
//!
//! let mut a = Rng::new(42);
//! let mut b = Rng::new(42);
//! assert_eq!(a.next_u64(), b.next_u64());
//! ```

/// SplitMix64 pseudo-random number generator. Not cryptographically secure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Creates a generator from a seed. Every seed, including 0, is valid.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Next 64 uniformly distributed bits.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[0, 1)` with 53 random mantissa bits.
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform `f64` in `[lo, hi)`.
    pub fn uniform_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }

    /// Standard normal sample via the Box–Muller transform.
    ///
    /// With `u1 ∈ (0, 1]` and `u2 ∈ [0, 1)`,
    /// `sqrt(−2 ln u1) · cos(2π u2)` is `N(0, 1)`. Using `1 − uniform()` for
    /// `u1` keeps `ln` away from 0. The paired sine sample is discarded to keep
    /// the generator state a single `u64`.
    pub fn normal(&mut self) -> f64 {
        let u1 = 1.0 - self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Normal sample with the given mean and standard deviation.
    pub fn normal_with(&mut self, mean: f64, std: f64) -> f64 {
        mean + std * self.normal()
    }

    /// Uniform integer in `0..n` using Lemire's multiply-shift.
    ///
    /// The bias is at most `n / 2^64`, which is irrelevant for shuffling data.
    ///
    /// # Panics
    ///
    /// Panics if `n == 0`.
    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0, "below(0) has no valid output");
        ((u128::from(self.next_u64()) * n as u128) >> 64) as usize
    }

    /// Index drawn with probability proportional to its weight.
    ///
    /// ```
    /// use corrode_nn::rng::Rng;
    ///
    /// assert_eq!(Rng::new(0).weighted(&[0.0, 2.0, 0.0]), 1);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics unless the weights are non-negative with a positive, finite sum.
    pub fn weighted(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().sum();
        assert!(
            total > 0.0 && total.is_finite() && weights.iter().all(|&w| w >= 0.0),
            "weights must be non-negative with a positive, finite sum"
        );
        let mut left = self.uniform() * total;
        let mut last = 0;
        for (i, &w) in weights.iter().enumerate().filter(|&(_, &w)| w > 0.0) {
            if left < w {
                return i;
            }
            left -= w;
            last = i;
        }
        // Only reachable through rounding: fall back to the last candidate.
        last
    }

    /// Shuffles a slice in place (Fisher–Yates).
    pub fn shuffle<T>(&mut self, xs: &mut [T]) {
        for i in (1..xs.len()).rev() {
            let j = self.below(i + 1);
            xs.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_reference_splitmix64_output() {
        // First outputs of the reference C implementation for seed 0.
        let mut r = Rng::new(0);
        assert_eq!(r.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(r.next_u64(), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(r.next_u64(), 0x06C4_5D18_8009_454F);
    }

    #[test]
    fn different_seeds_diverge() {
        assert_ne!(Rng::new(1).next_u64(), Rng::new(2).next_u64());
    }

    #[test]
    fn uniform_stays_in_range_and_has_mean_one_half() {
        let mut r = Rng::new(7);
        let n = 100_000;
        let mut sum = 0.0;
        for _ in 0..n {
            let u = r.uniform();
            assert!((0.0..1.0).contains(&u));
            sum += u;
        }
        // Standard error of the mean is sqrt(1/12 / n) ≈ 0.0009.
        assert!((sum / f64::from(n) - 0.5).abs() < 0.005);
    }

    #[test]
    fn uniform_range_respects_bounds() {
        let mut r = Rng::new(3);
        for _ in 0..1000 {
            let x = r.uniform_range(-2.0, 5.0);
            assert!((-2.0..5.0).contains(&x));
        }
    }

    #[test]
    fn normal_has_zero_mean_and_unit_variance() {
        let mut r = Rng::new(11);
        let n = 200_000;
        let xs: Vec<f64> = (0..n).map(|_| r.normal()).collect();
        let mean = xs.iter().sum::<f64>() / f64::from(n);
        let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / f64::from(n - 1);
        assert!(mean.abs() < 0.01, "mean {mean}");
        assert!((var - 1.0).abs() < 0.02, "var {var}");
        assert!(xs.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn shuffle_is_a_seeded_permutation() {
        let mut xs: Vec<u32> = (0..50).collect();
        let mut ys = xs.clone();
        Rng::new(5).shuffle(&mut xs);
        Rng::new(5).shuffle(&mut ys);
        assert_eq!(xs, ys);
        assert_ne!(xs, (0..50).collect::<Vec<_>>());
        let mut sorted = xs.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..50).collect::<Vec<_>>());
    }

    #[test]
    fn weighted_matches_the_weights() {
        let mut r = Rng::new(13);
        let mut counts = [0; 4];
        for _ in 0..100_000 {
            counts[r.weighted(&[1.0, 0.0, 3.0, 6.0])] += 1;
        }
        assert_eq!(counts[1], 0);
        for (i, p) in [(0, 0.1), (2, 0.3), (3, 0.6)] {
            assert!((f64::from(counts[i]) / 1e5 - p).abs() < 0.01, "{counts:?}");
        }
    }

    #[test]
    fn below_covers_every_value() {
        let mut r = Rng::new(9);
        let mut seen = [false; 7];
        for _ in 0..1000 {
            seen[r.below(7)] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }
}
