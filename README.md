# corrode-nn

A neural network library built from scratch in Rust: tensors, reverse-mode
automatic differentiation, and training — with no ML frameworks underneath
(no `tch`, `candle`, `burn` or `ndarray` in the core).

The goal is to learn, and to show, how deep learning actually works: every
operation has a hand-written forward and backward pass, and every backward
pass is checked against finite differences.

## Roadmap

| # | Milestone | Status |
|---|-----------|--------|
| 1 | Scalar autograd (micrograd-style) | done |
| 2 | Tensor autograd (n-d tensors, broadcasting, matmul) | done |
| 3 | MLP + MNIST | done |
| 4 | Optimizers: SGD (momentum), Adam | done |
| 5 | Performance: rayon, blocked matmul, benchmarks | done |
| 6 | Tiny char-level Transformer | done |
| 7 | Optional: matmul on the GPU with wgpu | done (kernel only) |

## Quick look

```rust
use corrode_nn::scalar::Tape;

let tape = Tape::new();
let x = tape.var(2.0);
let y = tape.var(-3.0);
let z = (x * y + x.tanh()).sigmoid();
let grads = z.backward();
println!("dz/dx = {}, dz/dy = {}", grads.wrt(x), grads.wrt(y));
```

Train a small MLP on the two-moons toy problem (about 0.2 s, 99% test
accuracy):

```bash
cargo run --release --example moons
```

Train an MLP on MNIST (98.0% test accuracy after 10 epochs, about 5 s on an
M5 Pro):

```bash
scripts/fetch_mnist.sh
cargo run --release --example mnist
```

Train a character-level Transformer on this crate's own source code and let it
write some more (about 80 s, no download needed):

```bash
cargo run --release --example char_transformer
```

## What's inside (milestone 1)

* `scalar` – tape-based reverse-mode autograd over `f64`: `+ − × ÷`, negation,
  `powf`, `exp`, `ln`, `tanh`, `relu`, and numerically stable `sigmoid` and
  `softplus`. Each one has a finite-difference gradient check.
* `scalar::gradcheck` – central-difference gradient checker.
* `nn` – Xavier/He initialisation, an MLP with a flat parameter buffer,
  BCE-from-logits and MSE losses, and a gradient-descent step.
* `rng` – SplitMix64 + Box–Muller, so seeded runs are reproducible forever.
* Property tests (proptest) differentiate random expression trees, and
  criterion benchmarks track performance.

## What's inside (milestone 2)

* `tensor::Tensor` – a dense row-major `f64` array with NumPy broadcasting,
  per-axis reductions, transpose, matmul, and stable softmax/log-softmax
  kernels.
* `tensor::{Tape, Var}` – reverse-mode autograd over tensors: `+ − × ÷`
  with broadcasting, `exp`, `ln`, `tanh`, `relu`, `sigmoid`, `powf`, `sum`,
  `sum_axis`, `mean`, `reshape`, `transpose`, `matmul`, `softmax`,
  `log_softmax`, `pick`, and `cross_entropy` from logits. Each op is
  gradient-checked.
* Property tests over random broadcastable shapes, plus a cross-check that
  the tensor and scalar engines produce identical MLP gradients.

```rust
use corrode_nn::rng::Rng;
use corrode_nn::tensor::{Tape, Tensor};

let mut rng = Rng::new(0);
let tape = Tape::new();
let x = tape.var(Tensor::randn(&[4, 3], &mut rng));
let w = tape.var(Tensor::randn(&[3, 5], &mut rng));
let b = tape.var(Tensor::zeros(&[5]));
let loss = (x.matmul(w) + b).cross_entropy(&[0, 4, 2, 1]);
let grads = loss.backward();
let dw = grads.wrt(w); // shape [3, 5]
```

## What's inside (milestone 3)

* `datasets` – an IDX parser, an MNIST loader that standardises with
  training-set statistics only, and a seeded mini-batch iterator.
* `nn::linear`, `nn::sequential` – dense layers and layer stacks on the
  tensor engine; `nn::metrics` – classification accuracy.

## What's inside (milestone 4)

* `nn::optim` – SGD with momentum and Adam/AdamW behind one `Optimizer` trait,
  plus gradient clipping by global norm. Try them with
  `cargo run --release --example mnist -- 10 adam`.

## What's inside (milestone 5)

* A packed, cache-blocked and multi-threaded matmul in safe Rust: about
  56 GFLOP/s (`f64`) on one M5 Pro core and 370 on all 18, up from 19.
  Results are bit-for-bit identical for any number of threads.
* `Tape::constant` – leaves without gradients, so that no work is spent on the
  gradient of the training data.

## What's inside (milestone 6)

* `nn::transformer` – a GPT-style decoder: causal multi-head attention,
  layer norm, learned positions, and sampling with a temperature.
* `tensor` – batched matmul, `permute` and `select_rows` (embedding lookup).
* `datasets::text` – character vocabulary and training windows.
* `nn::optim::warmup_cosine` – learning-rate schedule.

## What's inside (milestone 7)

* `crates/corrode-wgpu` – a stand-alone `f32` matmul on the GPU. It is not
  connected to autograd; [`docs/design.md`](docs/design.md) §9 explains why.
  Compare it with the CPU: `cargo run --release -p corrode-wgpu --example compare`.

## Design

See [`docs/design.md`](docs/design.md) for how the autograd graph is stored and
why, and [`docs/benchmarks.md`](docs/benchmarks.md) for recorded performance
numbers. Training runs are in [`docs/experiments.md`](docs/experiments.md).

## Development

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

All experiments use fixed seeds and a self-contained PRNG, so results are
reproducible bit-for-bit on the same platform.

## License

MIT — see [LICENSE](LICENSE).
