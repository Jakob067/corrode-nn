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
| 2 | Tensor autograd (n-d tensors, broadcasting, matmul) | planned |
| 3 | MLP + MNIST | planned |
| 4 | Optimizers: SGD (momentum), Adam | planned |
| 5 | Performance: rayon, blocked matmul, benchmarks | planned |
| 6 | Tiny char-level Transformer | planned |
| 7 | Optional wgpu backend | maybe |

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

## Design

See [`docs/design.md`](docs/design.md) for how the autograd graph is stored and
why, and [`docs/benchmarks.md`](docs/benchmarks.md) for recorded performance
numbers.

## Development

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

All experiments use fixed seeds and a self-contained PRNG, so results are
reproducible bit-for-bit on the same platform.

## License

MIT — see [LICENSE](LICENSE).
