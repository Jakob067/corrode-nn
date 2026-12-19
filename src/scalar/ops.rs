//! Differentiable operations on [`Var`].
//!
//! Each operation computes its forward value eagerly and records an [`Op`]
//! on the tape; the matching backward rule lives in `tape.rs`.

use std::ops::{Add, Div, Mul, Neg, Sub};

use super::Var;
use super::tape::Op;

/// Logistic sigmoid evaluated without overflow.
///
/// For `x ≥ 0`, `1 / (1 + e^-x)` only exponentiates non-positive numbers.
/// For `x < 0` the algebraically equal `e^x / (1 + e^x)` does the same, so
/// `e^800` is never formed.
pub(crate) fn stable_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

impl<'t> Add for Var<'t> {
    type Output = Var<'t>;

    /// `a + b`; local derivatives `∂/∂a = 1`, `∂/∂b = 1`.
    fn add(self, rhs: Var<'t>) -> Var<'t> {
        self.assert_same_tape(rhs);
        self.tape.push(self.value() + rhs.value(), Op::Add(self.idx, rhs.idx))
    }
}

impl<'t> Sub for Var<'t> {
    type Output = Var<'t>;

    /// `a - b`; local derivatives `∂/∂a = 1`, `∂/∂b = -1`.
    fn sub(self, rhs: Var<'t>) -> Var<'t> {
        self.assert_same_tape(rhs);
        self.tape.push(self.value() - rhs.value(), Op::Sub(self.idx, rhs.idx))
    }
}

impl<'t> Mul for Var<'t> {
    type Output = Var<'t>;

    /// `a * b`; local derivatives `∂/∂a = b`, `∂/∂b = a`.
    fn mul(self, rhs: Var<'t>) -> Var<'t> {
        self.assert_same_tape(rhs);
        self.tape.push(self.value() * rhs.value(), Op::Mul(self.idx, rhs.idx))
    }
}

impl<'t> Div for Var<'t> {
    type Output = Var<'t>;

    /// `a / b`; local derivatives `∂/∂a = 1/b`, `∂/∂b = -a/b²`.
    ///
    /// Division by zero follows IEEE 754 (±inf or NaN), as for `f64`.
    fn div(self, rhs: Var<'t>) -> Var<'t> {
        self.assert_same_tape(rhs);
        self.tape.push(self.value() / rhs.value(), Op::Div(self.idx, rhs.idx))
    }
}

impl<'t> Neg for Var<'t> {
    type Output = Var<'t>;

    /// `-a`; local derivative `-1`.
    fn neg(self) -> Var<'t> {
        self.tape.push(-self.value(), Op::Neg(self.idx))
    }
}

/// Implements `Var ∘ f64` and `f64 ∘ Var` by recording the plain number as a
/// constant leaf and reusing the `Var ∘ Var` rule. The constant's gradient is
/// computed but never read.
macro_rules! impl_scalar_operands {
    ($($trait:ident :: $method:ident),* $(,)?) => {$(
        impl<'t> $trait<f64> for Var<'t> {
            type Output = Var<'t>;

            fn $method(self, rhs: f64) -> Var<'t> {
                $trait::$method(self, self.tape.var(rhs))
            }
        }

        impl<'t> $trait<Var<'t>> for f64 {
            type Output = Var<'t>;

            fn $method(self, rhs: Var<'t>) -> Var<'t> {
                $trait::$method(rhs.tape.var(self), rhs)
            }
        }
    )*};
}

impl_scalar_operands!(Add::add, Sub::sub, Mul::mul, Div::div);

impl<'t> Var<'t> {
    /// `a^p` for a constant exponent; local derivative `p·a^(p−1)`.
    ///
    /// Follows `f64::powf`: a negative base with a non-integer exponent gives
    /// NaN, and `p < 1` at `a = 0` gives an infinite derivative.
    ///
    /// ```
    /// use corrode_nn::scalar::Tape;
    ///
    /// let t = Tape::new();
    /// let x = t.var(3.0);
    /// let y = x.powf(2.0);
    /// assert_eq!(y.value(), 9.0);
    /// assert_eq!(y.backward().wrt(x), 6.0);
    /// ```
    pub fn powf(self, p: f64) -> Var<'t> {
        self.tape.push(self.value().powf(p), Op::Powf(self.idx, p))
    }

    /// `e^a`; local derivative `e^a`, which is the forward value itself.
    pub fn exp(self) -> Var<'t> {
        self.tape.push(self.value().exp(), Op::Exp(self.idx))
    }

    /// Natural logarithm; local derivative `1/a`.
    ///
    /// `ln(0) = -inf` and negative inputs give NaN, as for `f64::ln`.
    pub fn ln(self) -> Var<'t> {
        self.tape.push(self.value().ln(), Op::Ln(self.idx))
    }

    /// Hyperbolic tangent; local derivative `1 − tanh²(a)`.
    pub fn tanh(self) -> Var<'t> {
        self.tape.push(self.value().tanh(), Op::Tanh(self.idx))
    }

    /// Rectified linear unit `max(a, 0)`.
    ///
    /// The local derivative is 1 for `a > 0` and 0 otherwise; at exactly 0 we
    /// pick the subgradient 0, matching PyTorch.
    pub fn relu(self) -> Var<'t> {
        self.tape.push(self.value().max(0.0), Op::Relu(self.idx))
    }

    /// Logistic sigmoid `σ(a) = 1 / (1 + e^-a)`; local derivative `σ(1 − σ)`.
    ///
    /// Evaluated in a numerically stable form that never overflows.
    pub fn sigmoid(self) -> Var<'t> {
        self.tape.push(stable_sigmoid(self.value()), Op::Sigmoid(self.idx))
    }

    /// Softplus `ln(1 + e^a)`, a smooth relu; local derivative `σ(a)`.
    ///
    /// Computed as `max(a, 0) + ln(1 + e^-|a|)`, which neither overflows for
    /// large `a` nor loses all precision for very negative `a`. This is the
    /// building block for binary cross-entropy computed from logits.
    pub fn softplus(self) -> Var<'t> {
        let x = self.value();
        let y = x.max(0.0) + (-x.abs()).exp().ln_1p();
        self.tape.push(y, Op::Softplus(self.idx))
    }
}

#[cfg(test)]
mod tests {
    use crate::scalar::Tape;
    use crate::scalar::gradcheck::assert_gradients;

    #[test]
    fn add_forward() {
        let t = Tape::new();
        assert_eq!((t.var(1.5) + t.var(2.25)).value(), 3.75);
    }

    #[test]
    fn add_gradcheck() {
        assert_gradients(|_, x| x[0] + x[1], &[0.7, -1.3]);
    }

    #[test]
    fn reusing_a_variable_accumulates_gradient() {
        let t = Tape::new();
        let x = t.var(3.0);
        let y = x + x + x;
        assert_eq!(y.backward().wrt(x), 3.0);
    }

    #[test]
    #[should_panic(expected = "different tapes")]
    fn mixing_tapes_panics() {
        let t1 = Tape::new();
        let t2 = Tape::new();
        let _ = t1.var(1.0) + t2.var(2.0);
    }

    #[test]
    fn sub_forward() {
        let t = Tape::new();
        assert_eq!((t.var(1.5) - t.var(2.25)).value(), -0.75);
    }

    #[test]
    fn sub_gradcheck() {
        assert_gradients(|_, x| x[0] - x[1], &[0.7, -1.3]);
    }

    #[test]
    fn self_subtraction_has_zero_gradient() {
        let t = Tape::new();
        let x = t.var(3.0);
        assert_eq!((x - x).backward().wrt(x), 0.0);
    }

    #[test]
    fn mul_forward() {
        let t = Tape::new();
        assert_eq!((t.var(1.5) * t.var(-2.0)).value(), -3.0);
    }

    #[test]
    fn mul_gradcheck() {
        assert_gradients(|_, x| x[0] * x[1], &[0.7, -1.3]);
    }

    #[test]
    fn square_via_mul_has_gradient_two_x() {
        // Both parents are the same node, so both contributions must land.
        let t = Tape::new();
        let x = t.var(3.0);
        assert_eq!((x * x).backward().wrt(x), 6.0);
    }

    #[test]
    fn product_rule_through_shared_subexpression() {
        assert_gradients(|_, x| (x[0] + x[1]) * (x[0] * x[1]), &[0.4, 2.1]);
    }

    #[test]
    fn div_forward() {
        let t = Tape::new();
        assert_eq!((t.var(3.0) / t.var(-2.0)).value(), -1.5);
    }

    #[test]
    fn div_gradcheck() {
        assert_gradients(|_, x| x[0] / x[1], &[0.7, -1.3]);
        assert_gradients(|_, x| x[0] / x[1], &[-4.0, 0.25]);
    }

    #[test]
    fn neg_forward_and_gradcheck() {
        let t = Tape::new();
        assert_eq!((-t.var(2.5)).value(), -2.5);
        assert_gradients(|_, x| -x[0], &[0.7]);
        assert_gradients(|_, x| -(x[0] * x[1]), &[0.7, 3.0]);
    }

    #[test]
    fn powf_gradcheck() {
        for p in [2.0, 3.0, 0.5, -1.0, -2.5] {
            assert_gradients(|_, x| x[0].powf(p), &[1.7]);
        }
        // Integer powers are defined for negative bases.
        assert_gradients(|_, x| x[0].powf(3.0), &[-1.2]);
    }

    #[test]
    fn exp_gradcheck() {
        for x in [-3.0, 0.0, 0.5, 4.0] {
            assert_gradients(|_, v| v[0].exp(), &[x]);
        }
    }

    #[test]
    fn ln_gradcheck() {
        for x in [0.1, 1.0, 2.5, 100.0] {
            assert_gradients(|_, v| v[0].ln(), &[x]);
        }
        assert_gradients(|_, v| v[0].exp().ln(), &[0.3]);
    }

    #[test]
    fn tanh_gradcheck() {
        for x in [-2.0, -0.3, 0.0, 0.8, 3.0] {
            assert_gradients(|_, v| v[0].tanh(), &[x]);
        }
    }

    #[test]
    fn tanh_saturates_without_nan() {
        let t = Tape::new();
        let x = t.var(50.0);
        let y = x.tanh();
        assert_eq!(y.value(), 1.0);
        assert_eq!(y.backward().wrt(x), 0.0);
    }

    #[test]
    fn relu_gradcheck_away_from_zero() {
        for x in [-2.0, -0.1, 0.1, 3.0] {
            assert_gradients(|_, v| v[0].relu(), &[x]);
        }
    }

    #[test]
    fn relu_subgradient_at_zero_is_zero() {
        let t = Tape::new();
        let x = t.var(0.0);
        assert_eq!(x.relu().backward().wrt(x), 0.0);
    }

    #[test]
    fn sigmoid_gradcheck() {
        for x in [-4.0, -0.5, 0.0, 0.5, 4.0] {
            assert_gradients(|_, v| v[0].sigmoid(), &[x]);
        }
    }

    #[test]
    fn sigmoid_is_stable_at_extremes() {
        let t = Tape::new();
        let lo = t.var(-800.0).sigmoid();
        let hi = t.var(800.0).sigmoid();
        assert_eq!(lo.value(), 0.0);
        assert_eq!(hi.value(), 1.0);
        assert!(lo.backward().as_slice().iter().all(|g| g.is_finite()));
    }

    #[test]
    fn softplus_gradcheck() {
        for x in [-6.0, -1.0, 0.0, 1.0, 6.0] {
            assert_gradients(|_, v| v[0].softplus(), &[x]);
        }
    }

    #[test]
    fn softplus_is_stable_at_extremes() {
        let t = Tape::new();
        assert_eq!(t.var(1000.0).softplus().value(), 1000.0);
        let tiny = t.var(-50.0).softplus().value();
        // ln(1 + e^-50) ≈ e^-50, a naive ln(1 + x) would round to 0.
        assert!((tiny - (-50.0_f64).exp()).abs() < 1e-30, "{tiny}");
    }

    #[test]
    fn scalar_operands_on_either_side() {
        let t = Tape::new();
        let x = t.var(4.0);
        assert_eq!((x + 1.0).value(), 5.0);
        assert_eq!((1.0 - x).value(), -3.0);
        assert_eq!((x * 0.5).value(), 2.0);
        assert_eq!((2.0 / x).value(), 0.5);
        assert_gradients(|_, v| 3.0 * v[0] * v[0] - 2.0 / v[0] + 1.0, &[1.3]);
        assert_gradients(|_, v| (v[0] - 0.5) / 4.0, &[-0.7]);
    }

    #[test]
    fn unrelated_infinite_derivative_does_not_poison_gradients() {
        // ln(0) has derivative +inf. It shares input x with the output but
        // does not feed it, so its upstream gradient is 0 and must be skipped
        // rather than producing 0 * inf = NaN.
        let t = Tape::new();
        let x = t.var(0.0);
        let _dead = x.ln();
        let y = x * 2.0;
        assert_eq!(y.backward().wrt(x), 2.0);
    }
}
