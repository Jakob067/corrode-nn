//! Train a small MLP on the two-moons dataset with scalar autograd.
//!
//! ```bash
//! cargo run --release --example moons
//! ```
//!
//! Every training step is define-by-run: a fresh tape, parameters bound as
//! leaves, forward pass, mean BCE-from-logits loss, backward, gradient step.

use std::time::Instant;

use corrode_nn::datasets::two_moons;
use corrode_nn::nn::loss::mean_bce_with_logits;
use corrode_nn::nn::mlp::{Activation, Mlp};
use corrode_nn::nn::optim::sgd_step;
use corrode_nn::rng::Rng;
use corrode_nn::scalar::Tape;

const SEED: u64 = 1337;
const EPOCHS: usize = 300;
const LEARNING_RATE: f64 = 0.5;

fn accuracy(mlp: &Mlp, xs: &[[f64; 2]], ys: &[f64]) -> f64 {
    let correct =
        xs.iter().zip(ys).filter(|&(x, &y)| (mlp.predict(x)[0] > 0.0) == (y == 1.0)).count();
    correct as f64 / xs.len() as f64
}

fn main() {
    let mut rng = Rng::new(SEED);
    let (train_x, train_y) = two_moons(100, 0.1, &mut rng);
    let (test_x, test_y) = two_moons(250, 0.1, &mut rng);
    let mut mlp = Mlp::new(&[2, 16, 16, 1], Activation::Tanh, &mut rng);
    println!(
        "MLP 2-16-16-1 (tanh), {} parameters, {} training points",
        mlp.num_params(),
        train_x.len()
    );

    let start = Instant::now();
    for epoch in 0..=EPOCHS {
        let tape = Tape::new();
        let params = mlp.bind(&tape);
        let logits: Vec<_> = train_x
            .iter()
            .map(|x| {
                let xv = [tape.var(x[0]), tape.var(x[1])];
                mlp.forward(&params, &xv)[0]
            })
            .collect();
        let loss = mean_bce_with_logits(&tape, &logits, &train_y);
        let grads = loss.backward();
        let g: Vec<f64> = params.iter().map(|&p| grads.wrt(p)).collect();

        if epoch % 25 == 0 {
            println!(
                "epoch {epoch:>4}  loss {:.5}  train acc {:.3}  tape nodes {}",
                loss.value(),
                accuracy(&mlp, &train_x, &train_y),
                tape.len()
            );
        }
        if epoch < EPOCHS {
            sgd_step(mlp.params_mut(), &g, LEARNING_RATE);
        }
    }
    println!(
        "done in {:.2?}; test accuracy {:.3} on {} held-out points",
        start.elapsed(),
        accuracy(&mlp, &test_x, &test_y),
        test_x.len()
    );
}
