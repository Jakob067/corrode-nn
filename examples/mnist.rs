//! Train a 784-128-10 `ReLU` MLP on MNIST with a choice of optimiser.
//!
//! ```bash
//! scripts/fetch_mnist.sh
//! cargo run --release --example mnist                  # 10 epochs of plain SGD
//! cargo run --release --example mnist -- 3 adam        # sgd | momentum | adam
//! MNIST_DIR=/path/to/idx cargo run --release --example mnist
//! ```

use std::error::Error;
use std::time::Instant;

use corrode_nn::datasets::Batches;
use corrode_nn::datasets::mnist::{CLASSES, IMAGE_PIXELS, Mnist};
use corrode_nn::nn::metrics::accuracy;
use corrode_nn::nn::mlp::Activation;
use corrode_nn::nn::optim::{Adam, Optimizer, Sgd};
use corrode_nn::nn::sequential::Sequential;
use corrode_nn::rng::Rng;
use corrode_nn::tensor::{Tape, Tensor};

const SEED: u64 = 42;
const HIDDEN: usize = 128;
const BATCH: usize = 64;
const DEFAULT_EPOCHS: u64 = 10;

/// The optimiser called `name`, with a common default learning rate for it.
fn optimizer(name: &str) -> Result<Box<dyn Optimizer>, String> {
    match name {
        "sgd" => Ok(Box::new(Sgd::new(0.1, 0.0))),
        // Momentum 0.9 multiplies the effective step by 10, so lr is 10x lower.
        "momentum" => Ok(Box::new(Sgd::new(0.01, 0.9))),
        "adam" => Ok(Box::new(Adam::new(0.001))),
        _ => Err(format!("unknown optimiser {name:?}: use sgd, momentum or adam")),
    }
}

/// One pass over the training set; returns the mean loss per example.
fn train_epoch(
    model: &mut Sequential,
    opt: &mut dyn Optimizer,
    data: &Mnist,
    rng: &mut Rng,
) -> f64 {
    let mut total = 0.0;
    for (x, y) in Batches::shuffled(&data.train_images, &data.train_labels, BATCH, rng) {
        let tape = Tape::new();
        let params = model.bind(&tape);
        let loss = model.forward(&params, tape.constant(x)).cross_entropy(&y);
        let grads = loss.backward();
        let g: Vec<Tensor> = params.iter().map(|&p| grads.wrt(p)).collect();
        opt.step(&mut model.params_mut(), &g);
        total += loss.item() * y.len() as f64;
    }
    total / data.train_labels.len() as f64
}

fn main() -> Result<(), Box<dyn Error>> {
    let epochs = std::env::args().nth(1).map_or(Ok(DEFAULT_EPOCHS), |a| a.parse())?;
    let name = std::env::args().nth(2).unwrap_or_else(|| "sgd".into());
    let mut opt = optimizer(&name)?;
    let dir = std::env::var("MNIST_DIR").unwrap_or_else(|_| "data/mnist".into());
    let data = Mnist::load(&dir)
        .map_err(|e| format!("cannot load MNIST from {dir}: {e} (run scripts/fetch_mnist.sh)"))?;

    let mut model =
        Sequential::mlp(&[IMAGE_PIXELS, HIDDEN, CLASSES], Activation::Relu, &mut Rng::new(SEED));
    println!(
        "MLP {IMAGE_PIXELS}-{HIDDEN}-{CLASSES} (relu), {} parameters; batch {BATCH}, {name}, lr {}",
        model.num_params(),
        opt.learning_rate()
    );

    let start = Instant::now();
    for epoch in 0..epochs {
        let loss = train_epoch(&mut model, opt.as_mut(), &data, &mut Rng::new(SEED + epoch));
        let acc = accuracy(&model.predict(&data.test_images), &data.test_labels);
        println!(
            "epoch {:>2}  train loss {loss:.4}  test acc {:.2}%  {:.1?}",
            epoch + 1,
            100.0 * acc,
            start.elapsed()
        );
    }
    Ok(())
}
