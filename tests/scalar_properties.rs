//! Property tests for scalar autograd.
//!
//! The main property: for randomly generated expression trees, the gradient
//! from the reverse sweep matches central finite differences. The trees only
//! use operations that are smooth and well-defined everywhere (division and
//! log are wrapped so their arguments stay ≥ 1), so a failure always means a
//! wrong backward rule, never a domain problem.
//!
//! Proptest runs with a fixed seed so CI is deterministic.

use corrode_nn::scalar::gradcheck::{DEFAULT_STEP, check};
use corrode_nn::scalar::{Tape, Var};
use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed};

const N_INPUTS: usize = 3;

#[derive(Debug, Clone)]
enum Expr {
    Input(usize),
    Const(f64),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    /// `a / (1 + softplus(b))`: denominator ≥ 1.
    SafeDiv(Box<Expr>, Box<Expr>),
    /// `ln(1 + softplus(a))`: argument ≥ 1.
    SafeLn(Box<Expr>),
    /// `exp(tanh(a))`: bounded, cannot overflow.
    ExpTanh(Box<Expr>),
    Tanh(Box<Expr>),
    Sigmoid(Box<Expr>),
    Softplus(Box<Expr>),
    Neg(Box<Expr>),
}

fn build<'t>(e: &Expr, tape: &'t Tape, xs: &[Var<'t>]) -> Var<'t> {
    let go = |e: &Expr| build(e, tape, xs);
    match e {
        Expr::Input(i) => xs[*i],
        Expr::Const(c) => tape.var(*c),
        Expr::Add(a, b) => go(a) + go(b),
        Expr::Sub(a, b) => go(a) - go(b),
        Expr::Mul(a, b) => go(a) * go(b),
        Expr::SafeDiv(a, b) => go(a) / (go(b).softplus() + 1.0),
        Expr::SafeLn(a) => (go(a).softplus() + 1.0).ln(),
        Expr::ExpTanh(a) => go(a).tanh().exp(),
        Expr::Tanh(a) => go(a).tanh(),
        Expr::Sigmoid(a) => go(a).sigmoid(),
        Expr::Softplus(a) => go(a).softplus(),
        Expr::Neg(a) => -go(a),
    }
}

fn expr() -> impl Strategy<Value = Expr> {
    let leaf =
        prop_oneof![(0..N_INPUTS).prop_map(Expr::Input), (-2.0..2.0f64).prop_map(Expr::Const)];
    leaf.prop_recursive(4, 24, 2, |inner| {
        let b = |f: fn(Box<Expr>, Box<Expr>) -> Expr| {
            (inner.clone(), inner.clone()).prop_map(move |(a, b)| f(Box::new(a), Box::new(b)))
        };
        let u = |f: fn(Box<Expr>) -> Expr| inner.clone().prop_map(move |a| f(Box::new(a)));
        prop_oneof![
            b(Expr::Add),
            b(Expr::Sub),
            b(Expr::Mul),
            b(Expr::SafeDiv),
            u(Expr::SafeLn),
            u(Expr::ExpTanh),
            u(Expr::Tanh),
            u(Expr::Sigmoid),
            u(Expr::Softplus),
            u(Expr::Neg),
        ]
    })
}

fn inputs() -> impl Strategy<Value = Vec<f64>> {
    proptest::collection::vec(-2.0..2.0f64, N_INPUTS)
}

fn config() -> Config {
    Config {
        cases: 512,
        rng_seed: RngSeed::Fixed(0xC0DE_5EED),
        failure_persistence: None,
        ..Config::default()
    }
}

proptest! {
    #![proptest_config(config())]

    #[test]
    fn random_expressions_match_finite_differences(e in expr(), xs in inputs()) {
        let r = check(|t, v| build(&e, t, v), &xs, DEFAULT_STEP);
        prop_assert!(r.max_error < 1e-6, "{r:?}");
    }

    #[test]
    fn gradient_is_linear(e1 in expr(), e2 in expr(), xs in inputs(),
                          a in -3.0..3.0f64, b in -3.0..3.0f64) {
        let tape = Tape::new();
        let v: Vec<_> = xs.iter().map(|&x| tape.var(x)).collect();
        let f = build(&e1, &tape, &v);
        let g = build(&e2, &tape, &v);
        let combo = f * a + g * b;
        let (gf, gg, gc) = (f.backward(), g.backward(), combo.backward());
        for &x in &v {
            let expected = a * gf.wrt(x) + b * gg.wrt(x);
            let scale = 1.0f64.max(expected.abs());
            prop_assert!((gc.wrt(x) - expected).abs() <= 1e-12 * scale);
        }
    }

    #[test]
    fn product_rule_is_exact(x in -10.0..10.0f64, y in -10.0..10.0f64) {
        let t = Tape::new();
        let (vx, vy) = (t.var(x), t.var(y));
        let g = (vx * vy).backward();
        prop_assert_eq!(g.wrt(vx), y);
        prop_assert_eq!(g.wrt(vy), x);
    }

    #[test]
    fn tanh_matches_its_sigmoid_identity(x in -5.0..5.0f64) {
        // tanh(x) = 2σ(2x) − 1, so both paths must agree in value and slope.
        let t = Tape::new();
        let v = t.var(x);
        let lhs = v.tanh();
        let rhs = (v * 2.0).sigmoid() * 2.0 - 1.0;
        prop_assert!((lhs.value() - rhs.value()).abs() < 1e-12);
        prop_assert!((lhs.backward().wrt(v) - rhs.backward().wrt(v)).abs() < 1e-12);
    }

    #[test]
    fn softplus_difference_is_identity(x in -30.0..30.0f64) {
        // softplus(x) − softplus(−x) = x, with derivative σ(x) + σ(−x) = 1.
        let t = Tape::new();
        let v = t.var(x);
        let y = v.softplus() - (-v).softplus();
        prop_assert!((y.value() - x).abs() < 1e-12);
        prop_assert!((y.backward().wrt(v) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn backward_is_repeatable(e in expr(), xs in inputs()) {
        let tape = Tape::new();
        let v: Vec<_> = xs.iter().map(|&x| tape.var(x)).collect();
        let y = build(&e, &tape, &v);
        prop_assert_eq!(y.backward(), y.backward());
    }
}
