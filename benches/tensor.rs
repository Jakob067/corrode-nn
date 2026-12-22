//! Benchmarks for tensor autograd (milestones 2 and 5).
//!
//! Results are recorded in `docs/benchmarks.md`. Run with
//! `cargo bench --bench tensor`.

use std::hint::black_box;

use corrode_nn::rng::Rng;
use corrode_nn::tensor::{Tape, Tensor};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

/// Forward matmul kernel on square matrices.
fn matmul(c: &mut Criterion) {
    let mut g = c.benchmark_group("matmul_square");
    for n in [16usize, 64, 128, 256, 512] {
        let mut rng = Rng::new(0);
        let a = Tensor::randn(&[n, n], &mut rng);
        let b = Tensor::randn(&[n, n], &mut rng);
        g.throughput(Throughput::Elements((2 * n * n * n) as u64)); // FLOPs
        g.bench_with_input(BenchmarkId::from_parameter(n), &n, |bch, _| {
            bch.iter(|| black_box(a.matmul(&b)));
        });
    }
    g.finish();
}

/// The first layer of the MNIST MLP: a wide, non-square product.
fn matmul_mnist(c: &mut Criterion) {
    let mut rng = Rng::new(0);
    let a = Tensor::randn(&[64, 784], &mut rng);
    let b = Tensor::randn(&[784, 128], &mut rng);
    let mut g = c.benchmark_group("matmul_rect");
    g.throughput(Throughput::Elements(2 * 64 * 784 * 128));
    g.bench_function("64x784x128", |bch| bch.iter(|| black_box(a.matmul(&b))));
    g.finish();
}

/// The two-moons step from `benches/scalar.rs` (2-16-16-1 tanh, batch 100,
/// BCE replaced by MSE since the tensor engine has no softplus yet): a
/// like-for-like comparison of the two engines.
fn mlp_small_step(c: &mut Criterion) {
    let mut rng = Rng::new(0);
    let x = Tensor::randn(&[100, 2], &mut rng);
    let y = Tensor::randn(&[100, 1], &mut rng);
    let shapes = [(16, 2), (16, 16), (1, 16)];
    let params: Vec<(Tensor, Tensor)> = shapes
        .iter()
        .map(|&(o, i)| (Tensor::randn(&[o, i], &mut rng), Tensor::zeros(&[o])))
        .collect();
    c.bench_function("tensor_mlp_2-16-16-1_batch100_step", |bch| {
        bch.iter(|| {
            let t = Tape::new();
            let ps: Vec<_> =
                params.iter().map(|(w, b)| (t.var(w.clone()), t.var(b.clone()))).collect();
            let mut h = t.constant(x.clone());
            for (l, &(w, b)) in ps.iter().enumerate() {
                h = h.matmul(w.transpose()) + b;
                if l + 1 < ps.len() {
                    h = h.tanh();
                }
            }
            let d = h - t.constant(y.clone());
            let grads = (d * d).mean().backward();
            black_box(ps.iter().map(|&(w, _)| grads.wrt(w).sum_all()).sum::<f64>())
        });
    });
}

/// An MNIST-sized classifier step: 784-128-10 with relu, batch 64, cross-entropy.
fn mlp_mnist_step(c: &mut Criterion) {
    let mut rng = Rng::new(1);
    let x = Tensor::randn(&[64, 784], &mut rng);
    let targets: Vec<usize> = (0..64).map(|i| i % 10).collect();
    let w1 = Tensor::randn(&[784, 128], &mut rng).map(|v| v * 0.05);
    let b1 = Tensor::zeros(&[128]);
    let w2 = Tensor::randn(&[128, 10], &mut rng).map(|v| v * 0.1);
    let b2 = Tensor::zeros(&[10]);
    c.bench_function("tensor_mlp_784-128-10_batch64_step", |bch| {
        bch.iter(|| {
            let t = Tape::new();
            let (vw1, vb1, vw2, vb2) =
                (t.var(w1.clone()), t.var(b1.clone()), t.var(w2.clone()), t.var(b2.clone()));
            let logits = (t.constant(x.clone()).matmul(vw1) + vb1).relu().matmul(vw2) + vb2;
            let grads = logits.cross_entropy(&targets).backward();
            black_box(grads.wrt(vw1).sum_all() + grads.wrt(vw2).sum_all())
        });
    });
}

criterion_group!(benches, matmul, matmul_mnist, mlp_small_step, mlp_mnist_step);
criterion_main!(benches);
