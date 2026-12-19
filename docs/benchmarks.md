# Benchmarks

Recorded with `cargo bench --bench <name>` (criterion, default settings).
Every optimisation commit adds a row *before* and *after* here.

## Machine

| | |
|---|---|
| CPU | Apple M5 Pro, 18 cores (benchmarks are single-threaded) |
| RAM | 24 GiB |
| OS | macOS 26.7.3 |
| Rust | 1.100.1 stable, `--release` (default bench profile) |

## Milestone 1: scalar autograd baseline (2026-12-19)

Benchmark: `benches/scalar.rs`. Times are criterion medians.

| Benchmark | Work | Time | Per node |
|---|---|---|---|
| `tape_chain/forward` | 30 000 nodes (`tanh(y·a + b)` × 10 000) | 189.0 µs | 6.3 ns |
| `tape_chain/forward_backward` | same, plus reverse sweep | 248.0 µs | 8.3 ns |
| `mlp_2-16-16-1_batch100_step` | ~65 000 nodes: forward + BCE + backward | 256.6 µs | ~3.9 ns |

Observations:

* The reverse sweep costs about 2 ns per node (248 − 189 µs over 30 000
  nodes): one `match`, one multiply-add, and a bounds-checked index.
* Forward recording dominates. Every `push` and every `Var::value()` takes a
  `RefCell` borrow, and every node stores a 24-byte `Op` next to its value.
  These are known overheads of scalar autograd. The real speed-up comes from
  milestone 2 (tensor ops: one node per matrix multiply, not per scalar).
* The full two-moons training run (200 points, 301 steps) takes about 190 ms
  in `--release` (`cargo run --release --example moons`).
