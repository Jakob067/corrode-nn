//! Loss functions.

use crate::scalar::{Tape, Var};

/// Binary cross-entropy computed directly from a logit `z`, for a target
/// `y ∈ [0, 1]`.
///
/// Mathematically `−[y·ln σ(z) + (1−y)·ln(1−σ(z))]`. Using
/// `ln σ(z) = −softplus(−z)` and `ln(1−σ(z)) = −softplus(z)`, this simplifies to
/// `softplus(z) − y·z`, which never evaluates `ln(0)` and stays finite for any
/// logit. Its gradient is `σ(z) − y`.
///
/// ```
/// use corrode_nn::nn::loss::bce_with_logits;
/// use corrode_nn::scalar::Tape;
///
/// let t = Tape::new();
/// let z = t.var(1000.0); // a naive σ then ln would give ln(0) for y = 0
/// assert_eq!(bce_with_logits(z, 0.0).value(), 1000.0);
/// ```
pub fn bce_with_logits(z: Var<'_>, y: f64) -> Var<'_> {
    z.softplus() - z * y
}

/// Mean of [`bce_with_logits`] over a batch.
///
/// # Panics
///
/// Panics if the slices differ in length or are empty.
pub fn mean_bce_with_logits<'t>(tape: &'t Tape, logits: &[Var<'t>], targets: &[f64]) -> Var<'t> {
    assert_eq!(logits.len(), targets.len(), "one target per logit");
    assert!(!logits.is_empty(), "empty batch");
    let total = tape.sum(logits.iter().zip(targets).map(|(&z, &y)| bce_with_logits(z, y)));
    total / logits.len() as f64
}

/// Mean squared error `mean((p − y)²)`.
///
/// # Panics
///
/// Panics if the slices differ in length or are empty.
pub fn mse<'t>(tape: &'t Tape, preds: &[Var<'t>], targets: &[f64]) -> Var<'t> {
    assert_eq!(preds.len(), targets.len(), "one target per prediction");
    assert!(!preds.is_empty(), "empty batch");
    let total = tape.sum(preds.iter().zip(targets).map(|(&p, &y)| {
        let d = p - y;
        d * d
    }));
    total / preds.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::gradcheck::assert_gradients;

    #[test]
    fn bce_matches_naive_formula_in_safe_range() {
        let t = Tape::new();
        for (z, y) in [(-2.0, 0.0), (0.3, 1.0), (1.5, 0.25)] {
            let s = 1.0 / (1.0 + f64::exp(-z));
            let naive = -(y * s.ln() + (1.0 - y) * (1.0 - s).ln());
            let got = bce_with_logits(t.var(z), y).value();
            assert!((got - naive).abs() < 1e-12, "z={z} y={y}: {got} vs {naive}");
        }
    }

    #[test]
    fn bce_gradient_is_sigmoid_minus_target() {
        let t = Tape::new();
        let z = t.var(0.7);
        let g = bce_with_logits(z, 1.0).backward().wrt(z);
        let s = 1.0 / (1.0 + f64::exp(-0.7));
        assert!((g - (s - 1.0)).abs() < 1e-15);
    }

    #[test]
    fn bce_is_finite_for_extreme_logits() {
        let t = Tape::new();
        for z in [-1e4, 1e4] {
            let zv = t.var(z);
            for y in [0.0, 1.0] {
                let l = bce_with_logits(zv, y);
                assert!(l.value().is_finite() && l.value() >= 0.0);
                assert!(l.backward().wrt(zv).is_finite());
            }
        }
    }

    #[test]
    fn mean_losses_gradcheck() {
        let ys = [1.0, 0.0, 1.0];
        assert_gradients(|t, v| mean_bce_with_logits(t, v, &ys), &[0.2, -1.5, 3.0]);
        assert_gradients(|t, v| mse(t, v, &ys), &[0.2, -1.5, 3.0]);
    }
}
