# Benchmarks

Recorded with `cargo bench --bench <name>` (criterion, default settings).
Every optimisation commit adds a row *before* and *after* here.

## Machine

| | |
|---|---|
| CPU | Apple M5 Pro, 18 cores (single-threaded unless noted) |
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

## Milestone 2: tensor autograd baseline (2026-12-19)

Benchmark: `benches/tensor.rs`. Same machine; times are criterion medians.

### Matmul kernel (forward only, i-k-j loop order, `f64`, single thread)

| Size | Time | Throughput |
|---|---|---|
| 64 × 64 · 64 × 64 | 26.6 µs | 19.7 GFLOP/s |
| 128 × 128 · 128 × 128 | 195.2 µs | 21.5 GFLOP/s |
| 256 × 256 · 256 × 256 | 1.92 ms | 17.5 GFLOP/s |

The compiler auto-vectorises the contiguous inner loop well. The drop at 256
(each matrix is 512 KiB) is where the lack of cache blocking starts to
show. That is the first target for milestone 5.

### Training steps (forward + loss + backward)

| Benchmark | Time |
|---|---|
| `tensor_mlp_2-16-16-1_batch100_step` (MSE) | 46.0 µs |
| scalar engine, same network and batch (BCE, milestone 1) | 256.6 µs |
| `tensor_mlp_784-128-10_batch64_step` (relu, cross-entropy) | 2.35 ms |

On the small network the tensor engine is about **5.6× faster** than the
scalar engine. The comparison is not exact, because the losses differ
(MSE vs BCE), but the loss is under 1% of the nodes either way. Most of the
gain comes from collapsing roughly 65 000 scalar nodes into about 15 tensor
nodes. For this tiny model the remaining time is dominated by small
allocations: every op allocates a fresh output tensor, and backward allocates
gradients and transposes.

The MNIST-sized step does about 3 matmuls of 64 × 784 × 128 (forward, and
both backward products), roughly 38.5 MFLOP, in 2.35 ms. That is about
16.4 GFLOP/s overall, close to the kernel's throughput, so at this size the
matmul kernel is the bottleneck, as expected.

## Milestone 3: MNIST training baseline (2026-12-22)

`cargo run --release --example mnist`: 784-128-10, batch 64, 10 epochs of
60 000 images, including a full test-set evaluation per epoch.

| | Time |
|---|---|
| 10 epochs | 21.3 s |
| per epoch | 2.13 s |
| per step (938 steps per epoch) | ~2.27 ms |

This agrees with the 2.35 ms measured by the isolated step benchmark, so
batching and evaluation add little on top of the matmuls.

## Milestone 5: packed, parallel matmul (2026-12-22)

`benches/tensor.rs`, run with `-- --warm-up-time 0.5 --measurement-time 2`.
"Before" was measured again on the same day, right before the change. One
thread means `RAYON_NUM_THREADS=1`. Design: `design.md` §7.

### Matmul kernel

| Size | Before (i-k-j) | Packed, 1 thread | Packed, 18 threads | Speed-up |
|---|---|---|---|---|
| 16 × 16 · 16 × 16 | 695 ns | 502 ns | 492 ns | 1.4× |
| 64 × 64 · 64 × 64 | 25.2 µs | 13.3 µs | 13.1 µs | 1.9× |
| 128 × 128 · 128 × 128 | 186 µs | 88.1 µs | 87.5 µs | 2.1× |
| 256 × 256 · 256 × 256 | 1.80 ms | 636 µs | 280 µs | 6.4× |
| 512 × 512 · 512 × 512 | 14.4 ms | 4.78 ms | 726 µs | 19.8× |
| 64 × 784 · 784 × 128 | 704 µs | 296 µs | 156 µs | 4.5× |

At 512 that is 18.6 → 56 GFLOP/s on one core and 370 GFLOP/s on all of them.
Products up to 128 × 128 stay on one thread by design.

### Training steps

| Benchmark | Before | + packed kernel | + skip constants | + threads |
|---|---|---|---|---|
| `tensor_mlp_2-16-16-1_batch100_step` | 43.2 µs | 31.3 µs | 30.0 µs | 31.6 µs |
| `tensor_mlp_784-128-10_batch64_step` | 2.20 ms | 910 µs | 647 µs | 497 µs |

Packing all of `B` up front, which the threaded version needs, costs one
thread about 10% on the MNIST step (647 → 705 µs).

### MNIST end to end

| | Before | 1 thread | 18 threads |
|---|---|---|---|
| per epoch | 2.13 s | 0.70 s | 0.49 s |
| 10 epochs | 21.3 s | – | **4.9 s** |

Losses and accuracies match the milestone 3 run to every printed digit. Threads
help less here than at 512 × 512 because the batch is small. The rest of the
step is copying parameters onto the tape, elementwise ops and the update.

## Milestone 6: Transformer step (2026-12-22)

`cargo run --release --example char_transformer -- 40` (batch 32 × 64
characters, 366 946 parameters), 18 threads, wall time including ten
validation passes.

| | 40 steps |
|---|---|
| per-element broadcasting | 5.5 s |
| broadcasting by runs | 3.7 s |

A profile showed about 30% of the time in the broadcasting loop, which called
a closure per element. Handling the last axis as one tight loop lets it
vectorise. Forward values and gradients are unchanged.

## Milestone 7: GPU matmul (2026-12-22)

`cargo run --release -p corrode-wgpu --example compare`. Medians in ms for one
n × n product. The CPU column is the milestone 5 kernel on 18 threads.

| n | CPU, `f64` | GPU, `f32` | GPU with upload and download |
|---|---|---|---|
| 64 | 0.013 | 1.360 | 1.501 |
| 128 | 0.087 | 1.356 | 1.584 |
| 256 | 0.282 | 1.353 | 1.910 |
| 512 | 0.702 | 1.325 | 3.909 |
| 1024 | 3.997 | 2.614 | 6.487 |
| 2048 | 26.838 | 10.186 | 20.794 |

The precisions differ, so this compares two options and not two equal
computations: an `f32` CPU kernel would be up to twice as fast. Below n = 512
the GPU column is pure submission latency. At 2048 it reaches 1.7 TFLOP/s
(`f32`), against 0.64 TFLOP/s (`f64`) on the CPU.
