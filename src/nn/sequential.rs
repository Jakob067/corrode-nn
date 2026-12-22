//! A stack of layers applied one after another (tensor engine).

use crate::nn::linear::{Init, Linear};
use crate::nn::mlp::Activation;
use crate::rng::Rng;
use crate::tensor::{Tape, Tensor, Var};

/// One stage of a [`Sequential`] model.
#[derive(Debug, Clone, PartialEq)]
pub enum Layer {
    /// A dense layer with a weight and a bias parameter.
    Linear(Linear),
    /// A parameter-free elementwise nonlinearity.
    Activation(Activation),
}

/// Layers applied in order. The model owns its parameters as plain
/// tensors; each training step binds them to a fresh tape.
///
/// Parameter order (for [`Sequential::params`], [`Sequential::bind`] and
/// optimisers) is weight then bias for each `Linear` layer, front to back.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Sequential {
    layers: Vec<Layer>,
}

impl Sequential {
    /// A model from explicit layers.
    pub fn new(layers: Vec<Layer>) -> Self {
        Self { layers }
    }

    /// A multi-layer perceptron with widths `sizes` (input first, logits
    /// last) and `activation` between dense layers.
    ///
    /// Hidden layers feeding `relu` use He init; those feeding `tanh`, and
    /// the output layer, use Xavier.
    ///
    /// ```
    /// use corrode_nn::nn::mlp::Activation;
    /// use corrode_nn::nn::sequential::Sequential;
    /// use corrode_nn::rng::Rng;
    ///
    /// let m = Sequential::mlp(&[784, 128, 10], Activation::Relu, &mut Rng::new(0));
    /// assert_eq!(m.num_params(), 784 * 128 + 128 + 128 * 10 + 10);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if fewer than two sizes are given.
    pub fn mlp(sizes: &[usize], activation: Activation, rng: &mut Rng) -> Self {
        assert!(sizes.len() >= 2, "an MLP needs at least an input and an output size");
        let last = sizes.len() - 2;
        let mut layers = Vec::new();
        for (l, w) in sizes.windows(2).enumerate() {
            let init =
                if l < last && activation == Activation::Relu { Init::He } else { Init::Xavier };
            layers.push(Layer::Linear(Linear::new(w[0], w[1], init, rng)));
            if l < last {
                layers.push(Layer::Activation(activation));
            }
        }
        Self { layers }
    }

    /// The layers, front to back.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// All parameters in binding order.
    pub fn params(&self) -> Vec<&Tensor> {
        self.layers
            .iter()
            .flat_map(|l| match l {
                Layer::Linear(lin) => vec![&lin.weight, &lin.bias],
                Layer::Activation(_) => vec![],
            })
            .collect()
    }

    /// Mutable access to all parameters in binding order, for optimisers.
    pub fn params_mut(&mut self) -> Vec<&mut Tensor> {
        self.layers
            .iter_mut()
            .flat_map(|l| match l {
                Layer::Linear(lin) => vec![&mut lin.weight, &mut lin.bias],
                Layer::Activation(_) => vec![],
            })
            .collect()
    }

    /// Total number of trainable scalars.
    pub fn num_params(&self) -> usize {
        self.params().iter().map(|p| p.numel()).sum()
    }

    /// Records every parameter on `tape` as a leaf, in binding order.
    pub fn bind<'t>(&self, tape: &'t Tape) -> Vec<Var<'t>> {
        self.params().into_iter().map(|p| tape.var(p.clone())).collect()
    }

    /// Differentiable forward pass using parameters from [`Sequential::bind`].
    ///
    /// # Panics
    ///
    /// Panics if `params` does not match the model's parameter count.
    pub fn forward<'t>(&self, params: &[Var<'t>], x: Var<'t>) -> Var<'t> {
        assert_eq!(params.len(), self.params().len(), "wrong number of bound parameters");
        let mut p = params.iter().copied();
        let mut h = x;
        for layer in &self.layers {
            h = match layer {
                Layer::Linear(_) => match (p.next(), p.next()) {
                    (Some(w), Some(b)) => Linear::apply(h, w, b),
                    _ => unreachable!("parameter count checked above"),
                },
                Layer::Activation(Activation::Relu) => h.relu(),
                Layer::Activation(Activation::Tanh) => h.tanh(),
            };
        }
        h
    }
}

impl Sequential {
    /// Inference without keeping gradients: runs the forward pass on a
    /// throwaway tape and returns the output (logits for a classifier).
    ///
    /// # Panics
    ///
    /// Panics if `x` does not fit the first layer.
    pub fn predict(&self, x: &Tensor) -> Tensor {
        let tape = Tape::new();
        let params = self.bind(&tape);
        self.forward(&params, tape.constant(x.clone())).value()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::linear::Init;
    use crate::rng::Rng;
    use crate::tensor::gradcheck::assert_gradients;

    fn small(rng: &mut Rng) -> Sequential {
        Sequential::new(vec![
            Layer::Linear(Linear::new(3, 4, Init::Xavier, rng)),
            Layer::Activation(Activation::Tanh),
            Layer::Linear(Linear::new(4, 2, Init::Xavier, rng)),
        ])
    }

    #[test]
    fn parameters_in_binding_order() {
        let m = small(&mut Rng::new(0));
        let shapes: Vec<_> = m.params().iter().map(|p| p.shape().to_vec()).collect();
        assert_eq!(shapes, vec![vec![3, 4], vec![4], vec![4, 2], vec![2]]);
        assert_eq!(m.num_params(), 12 + 4 + 8 + 2);
    }

    #[test]
    fn forward_gradcheck_wrt_params_and_input() {
        let mut rng = Rng::new(1);
        let m = small(&mut rng);
        let mut inputs: Vec<Tensor> = m.params().into_iter().cloned().collect();
        // Generic, non-zero biases.
        inputs[1] = Tensor::randn(&[4], &mut rng);
        inputs.push(Tensor::randn(&[5, 3], &mut rng));
        assert_gradients(|_, v| m.forward(&v[..4], v[4]).cross_entropy(&[0, 1, 1, 0, 1]), &inputs);
    }

    #[test]
    fn mlp_builder_layout_and_init_choice() {
        let m = Sequential::mlp(&[2, 8, 8, 3], Activation::Relu, &mut Rng::new(3));
        let kinds: Vec<&str> = m
            .layers()
            .iter()
            .map(|l| match l {
                Layer::Linear(_) => "linear",
                Layer::Activation(_) => "act",
            })
            .collect();
        assert_eq!(kinds, ["linear", "act", "linear", "act", "linear"]);
        let same = Sequential::mlp(&[2, 8, 8, 3], Activation::Relu, &mut Rng::new(3));
        assert_eq!(m, same);
    }

    #[test]
    fn predict_matches_forward() {
        let mut rng = Rng::new(4);
        let m = small(&mut rng);
        let x = Tensor::randn(&[2, 3], &mut rng);
        let tape = Tape::new();
        let p = m.bind(&tape);
        assert_eq!(m.forward(&p, tape.var(x.clone())).value(), m.predict(&x));
    }
}
