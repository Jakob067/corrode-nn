//! Numerical gradient checking with central finite differences.
//!
//! For each input `x_i` the derivative is estimated as
//! `(f(x + h·e_i) − f(x − h·e_i)) / 2h`, whose error is `O(h²)` from
//! truncation plus `O(ε/h)` from floating-point round-off. With `f64` and the
//! default `h = 1e-5`, both terms are around `1e-10`.
//!
//! ```
//! use corrode_nn::scalar::gradcheck::assert_gradients;
//!
//! // d/dx of the identity is 1 everywhere.
//! assert_gradients(|_, x| x[0], &[0.3]);
//! ```

use super::{Tape, Var};

/// Default finite-difference step.
pub const DEFAULT_STEP: f64 = 1e-5;

/// Default tolerance on the mixed absolute/relative error.
pub const DEFAULT_TOLERANCE: f64 = 1e-6;

/// Result of comparing analytic and numerical gradients.
#[derive(Debug, Clone, PartialEq)]
pub struct GradCheck {
    /// Gradients computed by [`Var::backward`].
    pub analytic: Vec<f64>,
    /// Gradients estimated with central finite differences.
    pub numeric: Vec<f64>,
    /// Largest `|a − n| / max(1, |a|, |n|)` over all inputs.
    pub max_error: f64,
}

/// Mixed error: relative for large magnitudes, absolute for small ones.
fn mixed_error(a: f64, n: f64) -> f64 {
    (a - n).abs() / 1.0_f64.max(a.abs()).max(n.abs())
}

fn eval<F>(f: &F, xs: &[f64]) -> f64
where
    F: for<'t> Fn(&'t Tape, &[Var<'t>]) -> Var<'t>,
{
    let tape = Tape::new();
    let vars: Vec<_> = xs.iter().map(|&x| tape.var(x)).collect();
    f(&tape, &vars).value()
}

/// Compares the gradient of `f` at `inputs` with a finite-difference
/// estimate using step `h`.
///
/// `f` receives a fresh tape and one leaf variable per input, and returns the
/// scalar output.
pub fn check<F>(f: F, inputs: &[f64], h: f64) -> GradCheck
where
    F: for<'t> Fn(&'t Tape, &[Var<'t>]) -> Var<'t>,
{
    let tape = Tape::new();
    let vars: Vec<_> = inputs.iter().map(|&x| tape.var(x)).collect();
    let grads = f(&tape, &vars).backward();
    let analytic: Vec<f64> = vars.iter().map(|&v| grads.wrt(v)).collect();

    let mut xs = inputs.to_vec();
    let numeric: Vec<f64> = (0..inputs.len())
        .map(|i| {
            xs[i] = inputs[i] + h;
            let plus = eval(&f, &xs);
            xs[i] = inputs[i] - h;
            let minus = eval(&f, &xs);
            xs[i] = inputs[i];
            (plus - minus) / (2.0 * h)
        })
        .collect();

    let max_error =
        analytic.iter().zip(&numeric).map(|(&a, &n)| mixed_error(a, n)).fold(0.0, f64::max);
    GradCheck { analytic, numeric, max_error }
}

/// Asserts that the analytic gradient of `f` matches finite differences at
/// `inputs`, using [`DEFAULT_STEP`] and [`DEFAULT_TOLERANCE`].
///
/// # Panics
///
/// Panics with both gradient vectors if the error exceeds the tolerance or
/// is not finite.
pub fn assert_gradients<F>(f: F, inputs: &[f64])
where
    F: for<'t> Fn(&'t Tape, &[Var<'t>]) -> Var<'t>,
{
    let r = check(f, inputs, DEFAULT_STEP);
    assert!(
        r.max_error <= DEFAULT_TOLERANCE,
        "gradient check failed at {inputs:?}: max error {:e}\n  analytic: {:?}\n  numeric:  {:?}",
        r.max_error,
        r.analytic,
        r.numeric
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_passes() {
        let r = check(|_, x| x[0], &[1.7], DEFAULT_STEP);
        assert_eq!(r.analytic, vec![1.0]);
        assert!(r.max_error < 1e-9, "{r:?}");
    }

    #[test]
    fn unused_input_has_zero_gradient() {
        let r = check(|_, x| x[1], &[3.0, -1.0], DEFAULT_STEP);
        assert_eq!(r.analytic, vec![0.0, 1.0]);
        assert_eq!(r.numeric[0], 0.0);
    }

    #[test]
    fn mixed_error_is_relative_for_large_values() {
        assert!((mixed_error(1000.0, 1001.0) - 1.0 / 1001.0).abs() < 1e-15);
        assert_eq!(mixed_error(0.25, 0.5), 0.25);
    }
}
