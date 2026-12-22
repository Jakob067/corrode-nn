//! A small decoder-only Transformer language model (GPT-style).
//!
//! Pre-norm blocks of causal multi-head self-attention and a `relu` MLP, with
//! learned position embeddings. `docs/design.md` §8 explains each part.

use crate::nn::linear::Linear;
use crate::rng::Rng;
use crate::tensor::{Tape, Tensor, Var};

/// Standard deviation of the initial weights, as in GPT-2.
const INIT_STD: f64 = 0.02;
/// Added to the variance in layer normalisation.
const NORM_EPS: f64 = 1e-5;
/// Parameters per block: two norms (gain, bias), the joint query/key/value
/// layer, the attention output layer and two MLP layers (weight, bias each).
const BLOCK_PARAMS: usize = 12;

/// Sizes of a [`Transformer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    /// Number of distinct tokens.
    pub vocab: usize,
    /// Longest sequence the model can look at.
    pub context: usize,
    /// Width of the residual stream.
    pub width: usize,
    /// Attention heads per block; must divide `width`.
    pub heads: usize,
    /// Number of blocks.
    pub layers: usize,
}

/// A character- or token-level Transformer language model.
///
/// Like [`Sequential`](crate::nn::sequential::Sequential), the model owns
/// plain tensors and binds them to a fresh tape at each step.
///
/// ```
/// use corrode_nn::nn::transformer::{Config, Transformer};
/// use corrode_nn::rng::Rng;
///
/// let config = Config { vocab: 10, context: 8, width: 16, heads: 2, layers: 1 };
/// let model = Transformer::new(config, &mut Rng::new(0));
/// // Two sequences of three tokens: one row of logits per position.
/// let logits = model.predict(&[1, 2, 3, 4, 5, 6], 2);
/// assert_eq!(logits.shape(), &[6, 10]);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Transformer {
    config: Config,
    /// Token table, position table, blocks, final norm, output layer.
    params: Vec<Tensor>,
}

/// `(x − mean) / sqrt(var + ε) · gain + bias` over the last axis.
fn layer_norm<'t>(x: Var<'t>, gain: Var<'t>, bias: Var<'t>) -> Var<'t> {
    let last = x.shape().len() - 1;
    let centred = x - x.mean_axis(last, true);
    let var = (centred * centred).mean_axis(last, true);
    centred * (var + NORM_EPS).powf(-0.5) * gain + bias
}

/// A `[len, len]` matrix with 0 on and below the diagonal and `−∞` above.
/// Added to attention scores, it gives future positions zero weight.
fn causal_mask(len: usize) -> Tensor {
    let data =
        (0..len * len).map(|i| if i % len > i / len { f64::NEG_INFINITY } else { 0.0 }).collect();
    Tensor::new(data, &[len, len])
}

impl Transformer {
    /// A model with freshly initialised parameters.
    ///
    /// # Panics
    ///
    /// Panics if a size is zero or `heads` does not divide `width`.
    pub fn new(config: Config, rng: &mut Rng) -> Self {
        let Config { vocab, context, width, heads, layers } = config;
        assert!(vocab * context * width * heads * layers > 0, "sizes must be positive: {config:?}");
        assert_eq!(width % heads, 0, "heads must divide width: {config:?}");
        let mut normal = |shape: &[usize], std: f64| Tensor::randn(shape, rng).map(|x| std * x);
        // Each block adds two terms to the residual stream; scaling their
        // output layers keeps its variance independent of the depth.
        let residual_std = INIT_STD / (2.0 * layers as f64).sqrt();
        let ones = Tensor::full(&[width], 1.0);
        let zeros = |n| Tensor::zeros(&[n]);

        let mut params =
            vec![normal(&[vocab, width], INIT_STD), normal(&[context, width], INIT_STD)];
        for _ in 0..layers {
            params.extend([
                ones.clone(),
                zeros(width),
                normal(&[width, 3 * width], INIT_STD),
                zeros(3 * width),
                normal(&[width, width], residual_std),
                zeros(width),
                ones.clone(),
                zeros(width),
                normal(&[width, 4 * width], INIT_STD),
                zeros(4 * width),
                normal(&[4 * width, width], residual_std),
                zeros(width),
            ]);
        }
        params.extend([ones, zeros(width), normal(&[width, vocab], INIT_STD), zeros(vocab)]);
        Self { config, params }
    }

    /// The model's sizes.
    pub fn config(&self) -> Config {
        self.config
    }

    /// All parameters in binding order.
    pub fn params(&self) -> Vec<&Tensor> {
        self.params.iter().collect()
    }

    /// Mutable access to all parameters in binding order, for optimisers.
    pub fn params_mut(&mut self) -> Vec<&mut Tensor> {
        self.params.iter_mut().collect()
    }

    /// Total number of trainable scalars.
    pub fn num_params(&self) -> usize {
        self.params.iter().map(Tensor::numel).sum()
    }

    /// Records every parameter on `tape` as a leaf, in binding order.
    pub fn bind<'t>(&self, tape: &'t Tape) -> Vec<Var<'t>> {
        self.params.iter().map(|p| tape.var(p.clone())).collect()
    }

    /// Causal multi-head self-attention on `x: [B, T, D]`, given the bound
    /// weights and biases of its two dense layers.
    fn attention<'t>(&self, x: Var<'t>, p: &[Var<'t>], mask: Var<'t>) -> Var<'t> {
        let (b, t) = (x.shape()[0], x.shape()[1]);
        let (d, h) = (self.config.width, self.config.heads);
        // One dense layer computes q, k and v; splitting them off as the
        // first axis gives [3, B, H, T, D/H].
        let qkv =
            Linear::apply(x, p[0], p[1]).reshape(&[b, t, 3, h, d / h]).permute(&[2, 0, 3, 1, 4]);
        let part = |i| qkv.select_rows(&[i]).reshape(&[b, h, t, d / h]);
        let (q, k, v) = (part(0), part(1), part(2));
        let scores = q.matmul(k.transpose()) * (1.0 / ((d / h) as f64).sqrt());
        let mixed = (scores + mask).softmax().matmul(v);
        Linear::apply(mixed.permute(&[0, 2, 1, 3]).reshape(&[b, t, d]), p[2], p[3])
    }

    /// Next-token logits for every position of `batch` equally long
    /// sequences, given as one flat slice. The result has shape
    /// `[tokens.len(), vocab]`, ready for [`Var::cross_entropy`].
    ///
    /// The logits at a position depend on that position and earlier ones only.
    ///
    /// # Panics
    ///
    /// Panics if `params` does not come from [`Transformer::bind`], if
    /// `tokens` does not divide evenly into `batch` non-empty sequences of at
    /// most `context` tokens, or if a token is outside the vocabulary.
    pub fn forward<'t>(&self, params: &[Var<'t>], tokens: &[usize], batch: usize) -> Var<'t> {
        let Config { context, width, layers, .. } = self.config;
        assert_eq!(params.len(), self.params.len(), "wrong number of bound parameters");
        assert!(
            batch > 0 && !tokens.is_empty() && tokens.len() % batch == 0,
            "{} tokens do not form {batch} sequences",
            tokens.len()
        );
        let len = tokens.len() / batch;
        assert!(len <= context, "sequence length {len} exceeds the context {context}");

        let positions: Vec<usize> = (0..len).collect();
        let mask = params[0].tape().constant(causal_mask(len));
        let mut x = params[0].select_rows(tokens).reshape(&[batch, len, width])
            + params[1].select_rows(&positions);
        let (blocks, head) = params[2..].split_at(BLOCK_PARAMS * layers);
        for p in blocks.chunks_exact(BLOCK_PARAMS) {
            x = x + self.attention(layer_norm(x, p[0], p[1]), &p[2..6], mask);
            let hidden = Linear::apply(layer_norm(x, p[6], p[7]), p[8], p[9]).relu();
            x = x + Linear::apply(hidden, p[10], p[11]);
        }
        let x = layer_norm(x, head[0], head[1]).reshape(&[batch * len, width]);
        Linear::apply(x, head[2], head[3])
    }

    /// Logits as in [`Transformer::forward`], without gradients.
    ///
    /// # Panics
    ///
    /// As [`Transformer::forward`].
    pub fn predict(&self, tokens: &[usize], batch: usize) -> Tensor {
        let tape = Tape::new();
        let params: Vec<_> = self.params.iter().map(|p| tape.constant(p.clone())).collect();
        self.forward(&params, tokens, batch).value()
    }

    /// Extends `prompt` by `count` sampled tokens and returns only those.
    ///
    /// Logits are divided by `temperature` before the softmax: values below 1
    /// favour likely tokens, and 0 always takes the most likely one. Prompts
    /// longer than the context are cut to their last `context` tokens.
    ///
    /// # Panics
    ///
    /// Panics if `prompt` is empty, `temperature` is negative, or a token is
    /// outside the vocabulary.
    pub fn generate(
        &self,
        prompt: &[usize],
        count: usize,
        temperature: f64,
        rng: &mut Rng,
    ) -> Vec<usize> {
        assert!(temperature >= 0.0, "temperature must not be negative");
        let mut tokens = prompt.to_vec();
        for _ in 0..count {
            let window = &tokens[tokens.len().saturating_sub(self.config.context)..];
            let last = self.predict(window, 1).select_rows(&[window.len() - 1]);
            tokens.push(if temperature == 0.0 {
                last.argmax_rows()[0]
            } else {
                rng.weighted(last.map(|z| z / temperature).softmax().data())
            });
        }
        tokens.split_off(prompt.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::gradcheck::assert_gradients;

    const TINY: Config = Config { vocab: 5, context: 4, width: 4, heads: 2, layers: 2 };

    #[test]
    fn layer_norm_standardises_each_row() {
        let tape = Tape::new();
        let x = tape.var(Tensor::randn(&[3, 64], &mut Rng::new(0)).map(|v| 7.0 * v + 3.0));
        let y = layer_norm(x, tape.scalar(1.0), tape.scalar(0.0)).value();
        for row in y.data().chunks_exact(64) {
            let mean = row.iter().sum::<f64>() / 64.0;
            let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 64.0;
            assert!(mean.abs() < 1e-12 && (var - 1.0).abs() < 1e-5, "{mean} {var}");
        }
    }

    #[test]
    fn gradients_match_finite_differences() {
        let model = Transformer::new(TINY, &mut Rng::new(1));
        // Weights of ordinary size, so that no gradient is tiny.
        let mut rng = Rng::new(2);
        let inputs: Vec<Tensor> = model
            .params()
            .iter()
            .map(|p| p.zip_with(&Tensor::randn(p.shape(), &mut rng), |p, r| p + 0.3 * r))
            .collect();
        let (tokens, targets) = ([0, 1, 2, 3, 4, 0], [1, 2, 3, 4, 0, 1]);
        assert_gradients(|_, p| model.forward(p, &tokens, 2).cross_entropy(&targets), &inputs);
    }

    #[test]
    fn parameter_count() {
        let Config { vocab: v, context: c, width: d, layers: l, .. } = TINY;
        let norm = 2 * d;
        let block = 2 * norm + (d + 1) * 3 * d + (d + 1) * d + (d + 1) * 4 * d + (4 * d + 1) * d;
        let model = Transformer::new(TINY, &mut Rng::new(0));
        assert_eq!(model.num_params(), v * d + c * d + l * block + norm + (d + 1) * v);
    }

    #[test]
    fn logits_do_not_depend_on_later_tokens() {
        let model = Transformer::new(TINY, &mut Rng::new(3));
        let (a, b) = (model.predict(&[1, 2, 3, 4], 1), model.predict(&[1, 2, 0, 0], 1));
        assert_eq!(a.select_rows(&[0, 1]), b.select_rows(&[0, 1]));
        assert_ne!(a.select_rows(&[2]), b.select_rows(&[2]));
    }

    #[test]
    fn sequences_in_a_batch_are_independent() {
        let model = Transformer::new(TINY, &mut Rng::new(4));
        let both = model.predict(&[1, 2, 3, 4, 0, 1], 2);
        assert!(both.select_rows(&[0, 1, 2]).approx_eq(&model.predict(&[1, 2, 3], 1), 1e-12));
        assert!(both.select_rows(&[3, 4, 5]).approx_eq(&model.predict(&[4, 0, 1], 1), 1e-12));
    }

    #[test]
    fn untrained_model_predicts_almost_uniformly() {
        let model = Transformer::new(TINY, &mut Rng::new(5));
        let tape = Tape::new();
        let params = model.bind(&tape);
        let loss = model.forward(&params, &[0, 1, 2, 3], 1).cross_entropy(&[1, 2, 3, 4]).item();
        assert!((loss - 5f64.ln()).abs() < 0.05, "loss {loss}");
    }

    #[test]
    fn generation_is_seeded_and_outgrows_the_context() {
        let model = Transformer::new(TINY, &mut Rng::new(6));
        let run = |seed| model.generate(&[1], 12, 1.0, &mut Rng::new(seed));
        assert_eq!(run(0).len(), 12);
        assert_eq!(run(0), run(0));
        let greedy = |seed| model.generate(&[1], 5, 0.0, &mut Rng::new(seed));
        assert_eq!(greedy(0), greedy(1));
    }

    #[test]
    #[should_panic(expected = "exceeds the context")]
    fn rejects_sequences_beyond_the_context() {
        let _ = Transformer::new(TINY, &mut Rng::new(0)).predict(&[0; 5], 1);
    }
}
