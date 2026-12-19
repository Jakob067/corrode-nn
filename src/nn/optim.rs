//! Parameter update rules.
//!
//! Milestone 1 only needs plain gradient descent; stateful optimisers
//! (momentum, Adam) arrive in milestone 4.

use crate::tensor::Tensor;

/// One step of plain gradient descent: `θ ← θ − lr · ∇θ`.
///
/// ```
/// use corrode_nn::nn::optim::sgd_step;
///
/// let mut params = [1.0, -2.0];
/// sgd_step(&mut params, &[0.5, -1.0], 0.1);
/// assert_eq!(params, [0.95, -1.9]);
/// ```
///
/// # Panics
///
/// Panics if `params` and `grads` differ in length.
pub fn sgd_step(params: &mut [f64], grads: &[f64], lr: f64) {
    assert_eq!(params.len(), grads.len(), "one gradient per parameter");
    for (p, g) in params.iter_mut().zip(grads) {
        *p -= lr * g;
    }
}

/// [`sgd_step`] applied to every tensor parameter, e.g. from
/// `Sequential::params_mut`.
///
/// # Panics
///
/// Panics if the counts or shapes of `params` and `grads` differ.
pub fn sgd_step_tensors(params: &mut [&mut Tensor], grads: &[Tensor], lr: f64) {
    assert_eq!(params.len(), grads.len(), "one gradient per parameter");
    for (p, g) in params.iter_mut().zip(grads) {
        assert_eq!(p.shape(), g.shape(), "gradient shape must match its parameter");
        sgd_step(p.data_mut(), g.data(), lr);
    }
}
