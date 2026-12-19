//! Property tests for tensor autograd over random shapes.
//!
//! Proptest runs with a fixed seed so CI is deterministic.

use corrode_nn::rng::Rng;
use corrode_nn::tensor::gradcheck::{DEFAULT_STEP, check};
use corrode_nn::tensor::{Tape, Tensor, Var};
use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed};

fn config() -> Config {
    Config {
        cases: 128,
        rng_seed: RngSeed::Fixed(0x7E45_0125),
        failure_persistence: None,
        ..Config::default()
    }
}

/// An output shape plus two operand shapes that broadcast to it: each
/// operand may drop leading axes and set any remaining axis to 1.
fn broadcast_pair() -> impl Strategy<Value = (Vec<usize>, Vec<usize>)> {
    proptest::collection::vec(1..4usize, 0..=3).prop_flat_map(|out| {
        let n = out.len();
        let operand = (0..=n, proptest::collection::vec(any::<bool>(), n)).prop_map({
            let out = out.clone();
            move |(drop, ones)| {
                out[drop..]
                    .iter()
                    .zip(&ones[drop..])
                    .map(|(&d, &one)| if one { 1 } else { d })
                    .collect::<Vec<_>>()
            }
        });
        (operand.clone(), operand)
    })
}

/// `Σ (v ⊙ W)` with a fixed random weight, so every output element matters
/// differently.
fn wsum(v: Var<'_>) -> Var<'_> {
    let w = v.tape().var(Tensor::randn(&v.shape(), &mut Rng::new(42)));
    (v * w).sum()
}

fn randn(shape: &[usize], seed: u64) -> Tensor {
    Tensor::randn(shape, &mut Rng::new(seed))
}

proptest! {
    #![proptest_config(config())]

    #[test]
    fn broadcasting_binary_ops_match_finite_differences(
        (sa, sb) in broadcast_pair(), seed in 0..1000u64, op in 0..4usize
    ) {
        let a = randn(&sa, seed);
        // Denominators stay in [0.5, 2) so division is well conditioned.
        let b = if op == 3 {
            Tensor::rand_uniform(&sb, 0.5, 2.0, &mut Rng::new(seed + 1))
        } else {
            randn(&sb, seed + 1)
        };
        let r = check(
            |_, x| {
                let y = match op {
                    0 => x[0] + x[1],
                    1 => x[0] - x[1],
                    2 => x[0] * x[1],
                    _ => x[0] / x[1],
                };
                wsum(y)
            },
            &[a, b],
            DEFAULT_STEP,
        );
        prop_assert!(r.max_error < 1e-6, "{sa:?} {sb:?} op {op}: {r:?}");
    }

    #[test]
    fn sum_to_shape_is_adjoint_of_broadcast((small, _) in broadcast_pair(), seed in 0..1000u64) {
        // Any operand shape broadcasts to itself padded; use a fixed big shape.
        let big: Vec<usize> = {
            let mut s = vec![2; 3usize.saturating_sub(small.len())];
            s.extend(small.iter().map(|&d| if d == 1 { 3 } else { d }));
            s
        };
        let x = randn(&small, seed);
        let y = randn(&big, seed + 1);
        let dot = |p: &Tensor, q: &Tensor| p.data().iter().zip(q.data()).map(|(a, b)| a * b).sum::<f64>();
        let lhs = dot(&x.broadcast_to(&big), &y);
        let rhs = dot(&x, &y.sum_to_shape(&small));
        prop_assert!((lhs - rhs).abs() <= 1e-10 * (1.0 + lhs.abs()));
    }

    #[test]
    fn matmul_matches_finite_differences(m in 1..5usize, k in 1..5usize, n in 1..5usize, seed in 0..1000u64) {
        let r = check(|_, x| wsum(x[0].matmul(x[1])), &[randn(&[m, k], seed), randn(&[k, n], seed + 1)], DEFAULT_STEP);
        prop_assert!(r.max_error < 1e-6, "{r:?}");
    }

    #[test]
    fn softmax_is_a_shift_invariant_distribution(
        rows in 1..4usize, cols in 1..6usize, shift in -50.0..50.0f64, seed in 0..1000u64
    ) {
        let x = randn(&[rows, cols], seed);
        let s = x.softmax();
        for row in s.data().chunks_exact(cols) {
            prop_assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            prop_assert!(row.iter().all(|&p| (0.0..=1.0).contains(&p)));
        }
        prop_assert!(x.map(|v| v + shift).softmax().approx_eq(&s, 1e-12));
    }

    #[test]
    fn cross_entropy_gradient_is_softmax_minus_onehot(
        rows in 1..5usize, cols in 2..6usize, seed in 0..1000u64
    ) {
        let z = randn(&[rows, cols], seed).map(|v| 5.0 * v);
        let mut rng = Rng::new(seed);
        let targets: Vec<usize> = (0..rows).map(|_| rng.below(cols)).collect();
        let tape = Tape::new();
        let zv = tape.var(z.clone());
        let g = zv.cross_entropy(&targets).backward().wrt(zv);
        let mut expected = z.softmax();
        for (r, &c) in targets.iter().enumerate() {
            expected.data_mut()[r * cols + c] -= 1.0;
        }
        let expected = expected.map(|v| v / rows as f64);
        prop_assert!(g.approx_eq(&expected, 1e-12));
    }

    #[test]
    fn two_layer_network_matches_finite_differences(
        batch in 1..4usize, din in 1..4usize, hidden in 1..5usize, classes in 2..4usize, seed in 0..1000u64
    ) {
        let mut rng = Rng::new(seed);
        let targets: Vec<usize> = (0..batch).map(|_| rng.below(classes)).collect();
        let inputs = [
            randn(&[batch, din], seed),
            randn(&[din, hidden], seed + 1),
            randn(&[hidden], seed + 2),
            randn(&[hidden, classes], seed + 3),
        ];
        let r = check(
            |_, v| (v[0].matmul(v[1]) + v[2]).tanh().matmul(v[3]).cross_entropy(&targets),
            &inputs,
            DEFAULT_STEP,
        );
        prop_assert!(r.max_error < 1e-6, "{r:?}");
    }
}
