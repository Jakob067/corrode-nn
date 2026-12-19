//! Finite-difference gradient checking for tensor functions.
//!
//! Every element of every input is perturbed by `±h` and the central
//! difference `(f(x + h) − f(x − h)) / 2h` is compared with the analytic
//! gradient. See [`crate::scalar::gradcheck`] for the error analysis; the
//! same step and tolerance apply.

use super::{Tape, Tensor, Var};
pub use crate::scalar::gradcheck::{DEFAULT_STEP, DEFAULT_TOLERANCE};

/// Analytic and numerical gradients of a tensor function.
#[derive(Debug, Clone)]
pub struct GradCheck {
    /// Gradients from the reverse sweep, one per input.
    pub analytic: Vec<Tensor>,
    /// Central-difference estimates, one per input.
    pub numeric: Vec<Tensor>,
    /// Largest `|a − n| / max(1, |a|, |n|)` over all elements.
    pub max_error: f64,
}

fn eval<F>(f: &F, inputs: &[Tensor]) -> f64
where
    F: for<'t> Fn(&'t Tape, &[Var<'t>]) -> Var<'t>,
{
    let tape = Tape::new();
    let vars: Vec<_> = inputs.iter().map(|x| tape.var(x.clone())).collect();
    f(&tape, &vars).item()
}

/// Compares the gradient of `f` (which must return a one-element tensor)
/// with central differences at `inputs`.
pub fn check<F>(f: F, inputs: &[Tensor], h: f64) -> GradCheck
where
    F: for<'t> Fn(&'t Tape, &[Var<'t>]) -> Var<'t>,
{
    let tape = Tape::new();
    let vars: Vec<_> = inputs.iter().map(|x| tape.var(x.clone())).collect();
    let grads = f(&tape, &vars).backward();
    let analytic: Vec<Tensor> = vars.iter().map(|&v| grads.wrt(v)).collect();

    let mut xs = inputs.to_vec();
    let mut numeric = Vec::with_capacity(inputs.len());
    for k in 0..inputs.len() {
        let mut est = Tensor::zeros(inputs[k].shape());
        for e in 0..inputs[k].numel() {
            let orig = inputs[k].data()[e];
            xs[k].data_mut()[e] = orig + h;
            let plus = eval(&f, &xs);
            xs[k].data_mut()[e] = orig - h;
            let minus = eval(&f, &xs);
            xs[k].data_mut()[e] = orig;
            est.data_mut()[e] = (plus - minus) / (2.0 * h);
        }
        numeric.push(est);
    }

    let max_error = analytic
        .iter()
        .zip(&numeric)
        .flat_map(|(a, n)| a.data().iter().zip(n.data()))
        .map(|(&a, &n)| (a - n).abs() / 1.0_f64.max(a.abs()).max(n.abs()))
        .fold(0.0, f64::max);
    GradCheck { analytic, numeric, max_error }
}

/// Asserts that `f`'s gradient matches finite differences at `inputs`.
///
/// ```
/// use corrode_nn::tensor::Tensor;
/// use corrode_nn::tensor::gradcheck::assert_gradients;
///
/// // d/dx of the identity on a one-element tensor is 1.
/// assert_gradients(|_, x| x[0], &[Tensor::scalar(0.3)]);
/// ```
///
/// # Panics
///
/// Panics with both gradients if the error exceeds [`DEFAULT_TOLERANCE`].
pub fn assert_gradients<F>(f: F, inputs: &[Tensor])
where
    F: for<'t> Fn(&'t Tape, &[Var<'t>]) -> Var<'t>,
{
    let r = check(f, inputs, DEFAULT_STEP);
    assert!(
        r.max_error <= DEFAULT_TOLERANCE,
        "tensor gradient check failed: max error {:e}\n  analytic: {:?}\n  numeric:  {:?}",
        r.max_error,
        r.analytic,
        r.numeric
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_on_scalar_tensor() {
        let r = check(|_, x| x[0], &[Tensor::scalar(2.0)], DEFAULT_STEP);
        assert_eq!(r.analytic[0].item(), 1.0);
        assert!(r.max_error < 1e-9);
    }

    #[test]
    fn unused_tensor_input_has_zero_gradient() {
        let inputs = [Tensor::full(&[2, 2], 1.0), Tensor::scalar(5.0)];
        let r = check(|_, x| x[1], &inputs, DEFAULT_STEP);
        assert_eq!(r.analytic[0], Tensor::zeros(&[2, 2]));
        assert_eq!(r.numeric[0], Tensor::zeros(&[2, 2]));
    }
}
