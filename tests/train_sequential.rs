//! End-to-end check of the milestone 3 pipeline without external data:
//! mini-batches, a `Sequential` MLP on the tensor engine, cross-entropy and
//! SGD learn two moons, and training is bit-for-bit deterministic.

use corrode_nn::datasets::{Batches, two_moons};
use corrode_nn::nn::metrics::accuracy;
use corrode_nn::nn::mlp::Activation;
use corrode_nn::nn::optim::sgd_step_tensors;
use corrode_nn::nn::sequential::Sequential;
use corrode_nn::rng::Rng;
use corrode_nn::tensor::{Tape, Tensor};

fn dataset(seed: u64) -> (Tensor, Vec<usize>) {
    let (xs, ys) = two_moons(100, 0.1, &mut Rng::new(seed));
    let x = Tensor::new(xs.iter().flatten().copied().collect(), &[xs.len(), 2]);
    (x, ys.iter().map(|&y| y as usize).collect())
}

fn train(seed: u64, epochs: u64) -> (Sequential, Vec<f64>) {
    let (x, y) = dataset(seed);
    let mut model = Sequential::mlp(&[2, 16, 16, 2], Activation::Tanh, &mut Rng::new(seed));
    let mut losses = Vec::new();
    for epoch in 0..epochs {
        let mut rng = Rng::new(seed.wrapping_add(epoch));
        for (xb, yb) in Batches::shuffled(&x, &y, 32, &mut rng) {
            let tape = Tape::new();
            let params = model.bind(&tape);
            let loss = model.forward(&params, tape.constant(xb)).cross_entropy(&yb);
            let grads = loss.backward();
            let g: Vec<Tensor> = params.iter().map(|&p| grads.wrt(p)).collect();
            sgd_step_tensors(&mut model.params_mut(), &g, 0.3);
            losses.push(loss.item());
        }
    }
    (model, losses)
}

#[test]
fn sequential_mlp_learns_two_moons_with_minibatches() {
    let (model, losses) = train(5, 100);
    let (x, y) = dataset(5);
    let acc = accuracy(&model.predict(&x), &y);
    assert!(acc >= 0.97, "train accuracy {acc}");
    let first: f64 = losses[..7].iter().sum::<f64>() / 7.0;
    let last: f64 = losses[losses.len() - 7..].iter().sum::<f64>() / 7.0;
    assert!(last < 0.2 * first, "loss {first} -> {last}");
}

#[test]
fn minibatch_training_is_deterministic() {
    let (a, la) = train(9, 3);
    let (b, lb) = train(9, 3);
    assert_eq!(la, lb);
    assert_eq!(a, b);
}
