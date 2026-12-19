//! End-to-end check: scalar autograd + MLP + BCE + SGD learns a nonlinear
//! decision boundary, and training is bit-for-bit deterministic.

use corrode_nn::datasets::two_moons;
use corrode_nn::nn::loss::mean_bce_with_logits;
use corrode_nn::nn::mlp::{Activation, Mlp};
use corrode_nn::nn::optim::sgd_step;
use corrode_nn::rng::Rng;
use corrode_nn::scalar::Tape;

/// Trains for `epochs` full-batch steps and returns the model and the loss
/// history.
fn train(seed: u64, epochs: usize) -> (Mlp, Vec<f64>, Vec<[f64; 2]>, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let (xs, ys) = two_moons(50, 0.1, &mut rng);
    let mut mlp = Mlp::new(&[2, 16, 16, 1], Activation::Tanh, &mut rng);
    let mut losses = Vec::with_capacity(epochs);
    for _ in 0..epochs {
        let tape = Tape::new();
        let params = mlp.bind(&tape);
        let logits: Vec<_> =
            xs.iter().map(|x| mlp.forward(&params, &[tape.var(x[0]), tape.var(x[1])])[0]).collect();
        let loss = mean_bce_with_logits(&tape, &logits, &ys);
        let grads = loss.backward();
        let g: Vec<f64> = params.iter().map(|&p| grads.wrt(p)).collect();
        losses.push(loss.value());
        sgd_step(mlp.params_mut(), &g, 0.5);
    }
    (mlp, losses, xs, ys)
}

#[test]
fn mlp_learns_two_moons() {
    let (mlp, losses, xs, ys) = train(1337, 300);
    let first = losses[0];
    let last = *losses.last().unwrap();
    assert!(last < 0.1 * first, "loss only went from {first} to {last}");
    let correct = xs.iter().zip(&ys).filter(|&(x, &y)| (mlp.predict(x)[0] > 0.0) == (y == 1.0));
    let acc = correct.count() as f64 / xs.len() as f64;
    assert!(acc >= 0.97, "train accuracy {acc}");
}

#[test]
fn training_is_deterministic() {
    let (a, la, ..) = train(7, 20);
    let (b, lb, ..) = train(7, 20);
    assert_eq!(la, lb);
    assert_eq!(a.params(), b.params());
}
