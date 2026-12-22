//! Train a small character-level Transformer and let it write text.
//!
//! By default it reads this crate's own source code, so it needs no download.
//! Any UTF-8 text file works:
//!
//! ```bash
//! cargo run --release --example char_transformer                  # 1500 steps
//! cargo run --release --example char_transformer -- 300           # fewer steps
//! cargo run --release --example char_transformer -- 3000 book.txt
//! ```

use std::error::Error;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

use corrode_nn::datasets::text::{CharVocab, random_windows, windows};
use corrode_nn::nn::optim::{Adam, Optimizer, clip_grad_norm, warmup_cosine};
use corrode_nn::nn::transformer::{Config, Transformer};
use corrode_nn::rng::Rng;
use corrode_nn::tensor::{Tape, Tensor};

const SEED: u64 = 42;
const BATCH: usize = 32;
const CONTEXT: usize = 64;
const MAX_LR: f64 = 3e-3;
const DEFAULT_STEPS: usize = 1500;
/// Windows in the fixed validation set.
const VAL_WINDOWS: usize = 128;

/// All `.rs` files below `dir`, sorted so that the corpus is reproducible.
fn rust_files(dir: &Path) -> io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            files.extend(rust_files(&path)?);
        } else if path.extension().is_some_and(|e| e == "rs") {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

fn own_source() -> io::Result<String> {
    rust_files(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"))?
        .into_iter()
        .map(fs::read_to_string)
        .collect()
}

/// Mean loss (nats per character) on evenly spaced validation windows.
fn validation_loss(model: &Transformer, val: &[usize]) -> f64 {
    let last = val.len() - CONTEXT - 1;
    let starts: Vec<usize> = (0..VAL_WINDOWS).map(|i| i * last / (VAL_WINDOWS - 1)).collect();
    let (x, y) = windows(val, &starts, CONTEXT);
    let tape = Tape::new();
    tape.constant(model.predict(&x, VAL_WINDOWS)).cross_entropy(&y).item()
}

fn train_step(model: &mut Transformer, opt: &mut Adam, x: &[usize], y: &[usize]) -> f64 {
    let tape = Tape::new();
    let params = model.bind(&tape);
    let loss = model.forward(&params, x, BATCH).cross_entropy(y);
    let grads = loss.backward();
    let mut g: Vec<Tensor> = params.iter().map(|&p| grads.wrt(p)).collect();
    clip_grad_norm(&mut g, 1.0);
    opt.step(&mut model.params_mut(), &g);
    loss.item()
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let steps = args.next().map_or(Ok(DEFAULT_STEPS), |a| a.parse())?;
    let text = args.next().map_or_else(own_source, fs::read_to_string)?;

    let vocab = CharVocab::new(&text);
    let tokens = vocab.encode(&text).ok_or("the vocabulary covers its own text")?;
    // The last tenth is held out. It is a contiguous piece, so no training
    // window overlaps it.
    let (train, val) = tokens.split_at(tokens.len() / 10 * 9);
    if val.len() <= CONTEXT + 1 {
        return Err("the text is too short".into());
    }

    let config = Config { vocab: vocab.len(), context: CONTEXT, width: 96, heads: 4, layers: 3 };
    let mut rng = Rng::new(SEED);
    let mut model = Transformer::new(config, &mut rng);
    println!(
        "{} characters ({} distinct); {config:?}, {} parameters",
        tokens.len(),
        vocab.len(),
        model.num_params()
    );

    let mut opt = Adam::new(MAX_LR).weight_decay(0.01);
    let start = Instant::now();
    let report = |step: usize, train_loss: f64, model: &Transformer| {
        let val_loss = validation_loss(model, val);
        println!(
            "step {step:>5}  train {train_loss:.3}  val {val_loss:.3}  {:.1?}",
            start.elapsed()
        );
    };
    let every = (steps / 10).max(1);
    let mut recent = 0.0;
    for step in 0..steps {
        let (x, y) = random_windows(train, BATCH, CONTEXT, &mut rng);
        opt.set_learning_rate(warmup_cosine(step, steps / 20, steps, MAX_LR));
        recent += train_step(&mut model, &mut opt, &x, &y);
        if (step + 1) % every == 0 {
            report(step + 1, recent / every as f64, &model);
            recent = 0.0;
        }
    }

    // Start from the first characters of the held-out text.
    let prompt = &val[..CONTEXT];
    let sample = model.generate(prompt, 400, 0.7, &mut rng);
    println!("--- prompt ---\n{}", vocab.decode(prompt));
    println!("--- continuation (temperature 0.7) ---\n{}", vocab.decode(&sample));
    Ok(())
}
