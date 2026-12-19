//! Weight initialisation schemes.
//!
//! Both schemes choose the weight variance so that the variance of
//! activations (forward) and of gradients (backward) stays roughly constant
//! from layer to layer, which keeps deep networks from exploding or vanishing
//! at the start of training.

use crate::rng::Rng;

/// Xavier/Glorot uniform: `U(−a, a)` with `a = sqrt(6 / (fan_in + fan_out))`.
///
/// Gives `Var(w) = 2 / (fan_in + fan_out)`, a compromise between preserving
/// forward and backward variance for symmetric activations such as `tanh`
/// (Glorot & Bengio, 2010).
pub fn xavier_uniform(rng: &mut Rng, fan_in: usize, fan_out: usize) -> f64 {
    let a = (6.0 / (fan_in + fan_out) as f64).sqrt();
    rng.uniform_range(-a, a)
}

/// He/Kaiming normal: `N(0, 2 / fan_in)`.
///
/// `ReLU` zeroes half of its inputs, halving the activation variance; the
/// extra factor 2 compensates (He et al., 2015).
pub fn he_normal(rng: &mut Rng, fan_in: usize) -> f64 {
    rng.normal_with(0.0, (2.0 / fan_in as f64).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn variance(xs: &[f64]) -> f64 {
        let mean = xs.iter().sum::<f64>() / xs.len() as f64;
        xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (xs.len() - 1) as f64
    }

    #[test]
    fn xavier_has_expected_variance_and_bounds() {
        let mut rng = Rng::new(1);
        let (fi, fo) = (64, 32);
        let ws: Vec<f64> = (0..100_000).map(|_| xavier_uniform(&mut rng, fi, fo)).collect();
        let bound = (6.0 / 96.0_f64).sqrt();
        assert!(ws.iter().all(|w| w.abs() <= bound));
        let expected = 2.0 / 96.0;
        assert!((variance(&ws) / expected - 1.0).abs() < 0.02);
    }

    #[test]
    fn he_has_expected_variance() {
        let mut rng = Rng::new(2);
        let ws: Vec<f64> = (0..100_000).map(|_| he_normal(&mut rng, 50)).collect();
        assert!((variance(&ws) / (2.0 / 50.0) - 1.0).abs() < 0.02);
    }
}
