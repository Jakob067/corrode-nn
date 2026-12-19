//! Multi-layer perceptron with a flat parameter buffer.

use crate::nn::init::{he_normal, xavier_uniform};
use crate::rng::Rng;
use crate::scalar::{Tape, Var};

/// Nonlinearity applied after every hidden layer. The output layer is linear
/// (it produces logits or regression values).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// `max(x, 0)`; hidden weights use He initialisation.
    Relu,
    /// `tanh(x)`; hidden weights use Xavier initialisation.
    Tanh,
}

impl Activation {
    fn apply(self, v: Var<'_>) -> Var<'_> {
        match self {
            Activation::Relu => v.relu(),
            Activation::Tanh => v.tanh(),
        }
    }

    fn apply_f64(self, x: f64) -> f64 {
        match self {
            Activation::Relu => x.max(0.0),
            Activation::Tanh => x.tanh(),
        }
    }
}

/// Where one dense layer's parameters live in the flat buffer.
///
/// Weights are stored row-major (`out × in`) starting at `offset`, followed
/// by `out` biases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LayerShape {
    inputs: usize,
    outputs: usize,
    offset: usize,
}

impl LayerShape {
    fn weight(self, o: usize, i: usize) -> usize {
        self.offset + o * self.inputs + i
    }

    fn bias(self, o: usize) -> usize {
        self.offset + self.outputs * self.inputs + o
    }

    fn len(self) -> usize {
        self.outputs * (self.inputs + 1)
    }
}

/// A fully connected feed-forward network.
///
/// All parameters live in one contiguous `Vec<f64>` so that optimisers can
/// treat them as a single vector.
///
/// ```
/// use corrode_nn::nn::mlp::{Activation, Mlp};
/// use corrode_nn::rng::Rng;
///
/// let mlp = Mlp::new(&[2, 4, 1], Activation::Tanh, &mut Rng::new(0));
/// assert_eq!(mlp.num_params(), (2 * 4 + 4) + (4 * 1 + 1));
/// assert_eq!(mlp.predict(&[0.5, -0.5]).len(), 1);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Mlp {
    params: Vec<f64>,
    layers: Vec<LayerShape>,
    activation: Activation,
}

impl Mlp {
    /// Builds a network with layer widths `sizes` (input first, output last).
    ///
    /// Hidden weights use He init for `Relu` and Xavier for `Tanh`; output
    /// weights use Xavier; all biases start at zero.
    ///
    /// # Panics
    ///
    /// Panics if fewer than two sizes are given or any size is zero.
    pub fn new(sizes: &[usize], activation: Activation, rng: &mut Rng) -> Self {
        assert!(sizes.len() >= 2, "an MLP needs at least an input and an output size");
        assert!(sizes.iter().all(|&s| s > 0), "layer sizes must be positive");
        let mut layers = Vec::with_capacity(sizes.len() - 1);
        let mut offset = 0;
        for w in sizes.windows(2) {
            let shape = LayerShape { inputs: w[0], outputs: w[1], offset };
            offset += shape.len();
            layers.push(shape);
        }
        let mut params = vec![0.0; offset];
        let last = layers.len() - 1;
        for (l, shape) in layers.iter().enumerate() {
            for o in 0..shape.outputs {
                for i in 0..shape.inputs {
                    params[shape.weight(o, i)] = if l < last && activation == Activation::Relu {
                        he_normal(rng, shape.inputs)
                    } else {
                        xavier_uniform(rng, shape.inputs, shape.outputs)
                    };
                }
            }
        }
        Self { params, layers, activation }
    }

    /// Total number of trainable scalars.
    pub fn num_params(&self) -> usize {
        self.params.len()
    }

    /// Number of inputs the network expects.
    pub fn input_size(&self) -> usize {
        self.layers[0].inputs
    }

    /// Number of outputs the network produces.
    pub fn output_size(&self) -> usize {
        self.layers[self.layers.len() - 1].outputs
    }

    /// All parameters, layer by layer (weights row-major, then biases).
    pub fn params(&self) -> &[f64] {
        &self.params
    }

    /// Records every parameter on `tape` as a leaf, in buffer order.
    ///
    /// Pass the result to [`Mlp::forward`]; after `backward`, the gradient of
    /// parameter `k` is `grads.wrt(bound[k])`.
    pub fn bind<'t>(&self, tape: &'t Tape) -> Vec<Var<'t>> {
        self.params.iter().map(|&p| tape.var(p)).collect()
    }

    /// Differentiable forward pass using bound parameters.
    ///
    /// `params` usually comes from [`Mlp::bind`], but any variables work,
    /// which lets tests differentiate with respect to weights and inputs at
    /// once.
    ///
    /// # Panics
    ///
    /// Panics if `params` or `x` have the wrong length.
    pub fn forward<'t>(&self, params: &[Var<'t>], x: &[Var<'t>]) -> Vec<Var<'t>> {
        assert_eq!(params.len(), self.num_params(), "wrong number of parameters");
        assert_eq!(x.len(), self.input_size(), "wrong input size");
        let last = self.layers.len() - 1;
        let mut h = x.to_vec();
        for (l, &shape) in self.layers.iter().enumerate() {
            h = (0..shape.outputs)
                .map(|o| {
                    let z = (0..shape.inputs).fold(params[shape.bias(o)], |acc, i| {
                        acc + params[shape.weight(o, i)] * h[i]
                    });
                    if l < last { self.activation.apply(z) } else { z }
                })
                .collect();
        }
        h
    }

    /// Plain `f64` inference without recording a tape.
    ///
    /// # Panics
    ///
    /// Panics if `x` has the wrong length.
    pub fn predict(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.input_size(), "wrong input size");
        let last = self.layers.len() - 1;
        let mut h = x.to_vec();
        for (l, &shape) in self.layers.iter().enumerate() {
            h = (0..shape.outputs)
                .map(|o| {
                    let z = (0..shape.inputs).fold(self.params[shape.bias(o)], |acc, i| {
                        acc + self.params[shape.weight(o, i)] * h[i]
                    });
                    if l < last { self.activation.apply_f64(z) } else { z }
                })
                .collect();
        }
        h
    }

    /// Mutable access to all parameters, for optimisers.
    pub fn params_mut(&mut self) -> &mut [f64] {
        &mut self.params
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::gradcheck::assert_gradients;

    #[test]
    fn parameter_count_and_layout() {
        let mlp = Mlp::new(&[3, 5, 2], Activation::Relu, &mut Rng::new(0));
        assert_eq!(mlp.num_params(), 3 * 5 + 5 + 5 * 2 + 2);
        assert_eq!((mlp.input_size(), mlp.output_size()), (3, 2));
        // Biases start at zero; weights do not.
        let first = mlp.layers[0];
        assert!((0..5).all(|o| mlp.params[first.bias(o)] == 0.0));
        assert!(mlp.params[first.weight(0, 0)] != 0.0);
    }

    #[test]
    fn same_seed_gives_same_weights() {
        let a = Mlp::new(&[2, 8, 1], Activation::Tanh, &mut Rng::new(42));
        let b = Mlp::new(&[2, 8, 1], Activation::Tanh, &mut Rng::new(42));
        assert_eq!(a, b);
    }

    #[test]
    fn forward_matches_predict() {
        let mlp = Mlp::new(&[3, 6, 4, 2], Activation::Relu, &mut Rng::new(7));
        let x = [0.3, -1.2, 0.8];
        let tape = Tape::new();
        let p = mlp.bind(&tape);
        let xv: Vec<_> = x.iter().map(|&v| tape.var(v)).collect();
        let out: Vec<f64> = mlp.forward(&p, &xv).iter().map(|v| v.value()).collect();
        assert_eq!(out, mlp.predict(&x));
    }

    #[test]
    fn gradcheck_wrt_weights_and_inputs() {
        // Tanh keeps the function smooth everywhere, so finite differences
        // are valid at any point.
        let mlp = Mlp::new(&[2, 3, 2], Activation::Tanh, &mut Rng::new(3));
        let n = mlp.num_params();
        let mut point = mlp.params().to_vec();
        // Non-zero biases so their gradients are exercised at a generic point.
        point.iter_mut().enumerate().for_each(|(k, p)| *p += 0.01 * k as f64);
        point.extend([0.4, -0.9]);
        assert_gradients(
            |t, v| {
                let out = mlp.forward(&v[..n], &v[n..]);
                t.sum(out.iter().map(|&o| o * o))
            },
            &point,
        );
    }
}
