//! Baseline benchmarks for scalar autograd (milestone 1).
//!
//! Results are recorded in `docs/benchmarks.md`. Run with
//! `cargo bench --bench scalar`.

use std::hint::black_box;

use corrode_nn::nn::loss::mean_bce_with_logits;
use corrode_nn::nn::mlp::{Activation, Mlp};
use corrode_nn::rng::Rng;
use corrode_nn::scalar::{Tape, Var};
use criterion::{Criterion, Throughput, criterion_group, criterion_main};

const CHAIN: usize = 10_000;

/// A long chain `y ← tanh(y * a + b)`: three nodes per step, so the tape
/// cost per node dominates.
fn build_chain(tape: &Tape) -> Var<'_> {
    let a = tape.var(0.9);
    let b = tape.var(0.1);
    let mut y = tape.var(0.5);
    for _ in 0..CHAIN {
        y = (y * a + b).tanh();
    }
    y
}

fn chain(c: &mut Criterion) {
    let mut g = c.benchmark_group("tape_chain");
    g.throughput(Throughput::Elements((3 * CHAIN) as u64));
    g.bench_function("forward", |bch| {
        bch.iter(|| {
            let tape = Tape::new();
            black_box(build_chain(&tape).value())
        });
    });
    g.bench_function("forward_backward", |bch| {
        bch.iter(|| {
            let tape = Tape::new();
            black_box(build_chain(&tape).backward())
        });
    });
    g.finish();
}

/// One full-batch training step of the two-moons MLP (2-16-16-1, 100 points).
fn mlp_step(c: &mut Criterion) {
    let mut rng = Rng::new(0);
    let mlp = Mlp::new(&[2, 16, 16, 1], Activation::Tanh, &mut rng);
    let xs: Vec<[f64; 2]> = (0..100).map(|_| [rng.normal(), rng.normal()]).collect();
    let ys: Vec<f64> = (0..100).map(|i| f64::from(i % 2)).collect();
    c.bench_function("mlp_2-16-16-1_batch100_step", |bch| {
        bch.iter(|| {
            let tape = Tape::new();
            let params = mlp.bind(&tape);
            let logits: Vec<_> = xs
                .iter()
                .map(|x| mlp.forward(&params, &[tape.var(x[0]), tape.var(x[1])])[0])
                .collect();
            let loss = mean_bce_with_logits(&tape, &logits, &ys);
            let grads = loss.backward();
            black_box(params.iter().map(|&p| grads.wrt(p)).sum::<f64>())
        });
    });
}

criterion_group!(benches, chain, mlp_step);
criterion_main!(benches);
