//! Fully connected (dense) layer for the tensor engine.

use crate::nn::init::{he_normal, xavier_uniform};
use crate::rng::Rng;
use crate::tensor::{Tensor, Var};

/// Weight initialisation scheme (see `docs/design.md` §5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Init {
    /// `N(0, 2 / fan_in)`, for layers followed by `relu`.
    He,
    /// `U(±sqrt(6 / (fan_in + fan_out)))`, for `tanh` and output layers.
    Xavier,
}

/// `y = x·W + b` with `W: [in, out]` and `b: [out]`.
///
/// Storing `W` as `[in, out]` means a batch `[B, in]` needs one matmul and no
/// transpose.
#[derive(Debug, Clone, PartialEq)]
pub struct Linear {
    /// Weights, `[in, out]`.
    pub weight: Tensor,
    /// Biases, `[out]`, initialised to zero.
    pub bias: Tensor,
}

impl Linear {
    /// A layer with freshly initialised weights and zero biases.
    pub fn new(fan_in: usize, fan_out: usize, init: Init, rng: &mut Rng) -> Self {
        let data = (0..fan_in * fan_out)
            .map(|_| match init {
                Init::He => he_normal(rng, fan_in),
                Init::Xavier => xavier_uniform(rng, fan_in, fan_out),
            })
            .collect();
        Self { weight: Tensor::new(data, &[fan_in, fan_out]), bias: Tensor::zeros(&[fan_out]) }
    }

    /// Input width.
    pub fn in_features(&self) -> usize {
        self.weight.shape()[0]
    }

    /// Output width.
    pub fn out_features(&self) -> usize {
        self.weight.shape()[1]
    }

    /// The differentiable forward pass `x·W + b`, given the layer's weight and
    /// bias bound to a tape.
    pub fn apply<'t>(x: Var<'t>, weight: Var<'t>, bias: Var<'t>) -> Var<'t> {
        x.matmul(weight) + bias
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::gradcheck::assert_gradients;

    #[test]
    fn shapes_and_zero_bias() {
        let l = Linear::new(4, 3, Init::Xavier, &mut Rng::new(0));
        assert_eq!((l.in_features(), l.out_features()), (4, 3));
        assert_eq!(l.bias, Tensor::zeros(&[3]));
    }

    #[test]
    fn he_init_has_variance_two_over_fan_in() {
        let l = Linear::new(256, 256, Init::He, &mut Rng::new(1));
        let w = l.weight.data();
        let var = w.iter().map(|x| x * x).sum::<f64>() / w.len() as f64;
        assert!((var / (2.0 / 256.0) - 1.0).abs() < 0.02, "var {var}");
    }

    #[test]
    fn apply_gradcheck() {
        let mut rng = Rng::new(2);
        let inputs = [
            Tensor::randn(&[3, 4], &mut rng),
            Tensor::randn(&[4, 2], &mut rng),
            Tensor::randn(&[2], &mut rng),
        ];
        assert_gradients(|_, v| Linear::apply(v[0], v[1], v[2]).tanh().sum(), &inputs);
    }
}
