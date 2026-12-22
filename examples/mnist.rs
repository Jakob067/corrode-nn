//! Train a 784-128-10 `ReLU` MLP on MNIST with mini-batch SGD.
//!
//! ```bash
//! scripts/fetch_mnist.sh
//! cargo run --release --example mnist             # 10 epochs
//! cargo run --release --example mnist -- 3        # fewer epochs
//! MNIST_DIR=/path/to/idx cargo run --release --example mnist
//! ```

use std::error::Error;
use std::time::Instant;

use corrode_nn::datasets::Batches;
use corrode_nn::datasets::mnist::{CLASSES, IMAGE_PIXELS, Mnist};
use corrode_nn::nn::metrics::accuracy;
use corrode_nn::nn::mlp::Activation;
use corrode_nn::nn::optim::sgd_step_tensors;
use corrode_nn::nn::sequential::Sequential;
use corrode_nn::rng::Rng;
use corrode_nn::tensor::{Tape, Tensor};

const SEED: u64 = 42;
const HIDDEN: usize = 128;
const BATCH: usize = 64;
const LEARNING_RATE: f64 = 0.1;
const DEFAULT_EPOCHS: u64 = 10;

/// One pass over the training set; returns the mean loss per example.
fn train_epoch(model: &mut Sequential, data: &Mnist, rng: &mut Rng) -> f64 {
    let mut total = 0.0;
    for (x, y) in Batches::shuffled(&data.train_images, &data.train_labels, BATCH, rng) {
        let tape = Tape::new();
        let params = model.bind(&tape);
        let loss = model.forward(&params, tape.var(x)).cross_entropy(&y);
        let grads = loss.backward();
        let g: Vec<Tensor> = params.iter().map(|&p| grads.wrt(p)).collect();
        sgd_step_tensors(&mut model.params_mut(), &g, LEARNING_RATE);
        total += loss.item() * y.len() as f64;
    }
    total / data.train_labels.len() as f64
}

fn main() -> Result<(), Box<dyn Error>> {
    let epochs = std::env::args().nth(1).map_or(Ok(DEFAULT_EPOCHS), |a| a.parse())?;
    let dir = std::env::var("MNIST_DIR").unwrap_or_else(|_| "data/mnist".into());
    let data = Mnist::load(&dir)
        .map_err(|e| format!("cannot load MNIST from {dir}: {e} (run scripts/fetch_mnist.sh)"))?;

    let mut model =
        Sequential::mlp(&[IMAGE_PIXELS, HIDDEN, CLASSES], Activation::Relu, &mut Rng::new(SEED));
    println!(
        "MLP {IMAGE_PIXELS}-{HIDDEN}-{CLASSES} (relu), {} parameters; batch {BATCH}, lr {LEARNING_RATE}",
        model.num_params()
    );

    let start = Instant::now();
    for epoch in 0..epochs {
        let loss = train_epoch(&mut model, &data, &mut Rng::new(SEED + epoch));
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
