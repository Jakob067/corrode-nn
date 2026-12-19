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
| 1 | Scalar autograd (micrograd-style) | in progress |
| 2 | Tensor autograd (n-d tensors, broadcasting, matmul) | planned |
| 3 | MLP + MNIST | planned |
| 4 | Optimizers: SGD (momentum), Adam | planned |
| 5 | Performance: rayon, blocked matmul, benchmarks | planned |
| 6 | Tiny char-level Transformer | planned |
| 7 | Optional wgpu backend | maybe |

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
