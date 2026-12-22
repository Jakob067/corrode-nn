//! The Transformer must learn a task that is impossible without attention:
//! in a random sequence that is repeated once, predict the second half.
//!
//! Every token is drawn uniformly, so knowing the current token says nothing
//! about the next one. Only looking back at the first copy does.

use corrode_nn::nn::optim::{Adam, Optimizer, clip_grad_norm};
use corrode_nn::nn::transformer::{Config, Transformer};
use corrode_nn::rng::Rng;
use corrode_nn::tensor::{Tape, Tensor};

const VOCAB: usize = 6;
const HALF: usize = 5;
const BATCH: usize = 16;

/// Inputs of length `2·HALF − 1`, and targets shifted by one.
fn batch(rng: &mut Rng) -> (Vec<usize>, Vec<usize>) {
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for _ in 0..BATCH {
        let half: Vec<usize> = (0..HALF).map(|_| rng.below(VOCAB)).collect();
        let full = [half.clone(), half].concat();
        x.extend(&full[..2 * HALF - 1]);
        y.extend(&full[1..]);
    }
    (x, y)
}

/// Fraction of correct predictions in the second half.
fn copy_accuracy(model: &Transformer, rng: &mut Rng) -> f64 {
    let (x, y) = batch(rng);
    let predicted = model.predict(&x, BATCH).argmax_rows();
    let len = 2 * HALF - 1;
    let copied: Vec<bool> =
        (0..y.len()).filter(|i| i % len >= HALF - 1).map(|i| predicted[i] == y[i]).collect();
    copied.iter().filter(|&&c| c).count() as f64 / copied.len() as f64
}

#[test]
fn transformer_learns_to_copy() {
    let config = Config { vocab: VOCAB, context: 2 * HALF - 1, width: 24, heads: 2, layers: 2 };
    let mut rng = Rng::new(0);
    let mut model = Transformer::new(config, &mut rng);
    let before = copy_accuracy(&model, &mut Rng::new(99));
    let mut opt = Adam::new(0.005);
    for _ in 0..300 {
        let (x, y) = batch(&mut rng);
        let tape = Tape::new();
        let params = model.bind(&tape);
        let grads = model.forward(&params, &x, BATCH).cross_entropy(&y).backward();
        let mut g: Vec<Tensor> = params.iter().map(|&p| grads.wrt(p)).collect();
        clip_grad_norm(&mut g, 1.0);
        opt.step(&mut model.params_mut(), &g);
    }
    let after = copy_accuracy(&model, &mut Rng::new(99));
    assert!(before < 0.5 && after > 0.95, "copy accuracy {before} -> {after}");
}
