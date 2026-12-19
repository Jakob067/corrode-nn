//! Evaluation metrics.

use crate::tensor::Tensor;

/// Fraction of rows whose arg-max logit equals the label.
///
/// ```
/// use corrode_nn::nn::metrics::accuracy;
/// use corrode_nn::tensor::Tensor;
///
/// let logits = Tensor::new(vec![2.0, 1.0, 0.0, 3.0], &[2, 2]);
/// assert_eq!(accuracy(&logits, &[0, 0]), 0.5);
/// ```
///
/// # Panics
///
/// Panics if there is not exactly one label per row.
pub fn accuracy(logits: &Tensor, labels: &[usize]) -> f64 {
    let preds = logits.argmax_rows();
    assert_eq!(preds.len(), labels.len(), "one label per row");
    let correct = preds.iter().zip(labels).filter(|(p, l)| p == l).count();
    correct as f64 / labels.len().max(1) as f64
}
