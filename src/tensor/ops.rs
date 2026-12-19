//! Differentiable tensor operations on [`Var`].
//!
//! Forward values are computed eagerly with the [`Tensor`] kernels; each
//! operation records an [`Op`] whose backward rule lives in `tape.rs`.

use std::ops::Add;

use super::tape::Op;
use super::{Tensor, Var};

impl<'t> Var<'t> {
    /// Applies a broadcasting elementwise kernel and records `op`.
    fn binary(self, rhs: Var<'t>, op: Op, f: impl Fn(f64, f64) -> f64) -> Var<'t> {
        self.assert_same_tape(rhs);
        let value =
            self.tape.with_value(self.idx, |a| self.tape.with_value(rhs.idx, |b| a.zip_with(b, f)));
        self.tape.push(value, op)
    }
}

impl<'t> Add for Var<'t> {
    type Output = Var<'t>;

    /// `a + b` with broadcasting.
    ///
    /// Backward: each operand receives the upstream gradient summed down to
    /// its own shape (see `Tensor::sum_to_shape`).
    fn add(self, rhs: Var<'t>) -> Var<'t> {
        self.binary(rhs, Op::Add(self.idx, rhs.idx), |a, b| a + b)
    }
}

impl<'t> Var<'t> {
    /// Sum of all elements, as a 0-dimensional tensor.
    ///
    /// Backward: every input element receives the upstream gradient.
    ///
    /// ```
    /// use corrode_nn::tensor::{Tape, Tensor};
    ///
    /// let tape = Tape::new();
    /// let x = tape.var(Tensor::new(vec![1.0, 2.0, 3.0], &[3]));
    /// let s = x.sum();
    /// assert_eq!(s.item(), 6.0);
    /// assert_eq!(s.backward().wrt(x).data(), &[1.0, 1.0, 1.0]);
    /// ```
    pub fn sum(self) -> Var<'t> {
        let total = self.tape.with_value(self.idx, Tensor::sum_all);
        self.tape.push(Tensor::scalar(total), Op::Sum(self.idx))
    }
}

#[cfg(test)]
mod tests {
    use crate::rng::Rng;
    use crate::tensor::gradcheck::assert_gradients;
    use crate::tensor::{Tape, Tensor, Var};

    fn randn(shape: &[usize], seed: u64) -> Tensor {
        Tensor::randn(shape, &mut Rng::new(seed))
    }

    #[test]
    fn sum_gradcheck() {
        assert_gradients(|_, x| x[0].sum(), &[randn(&[2, 3], 1)]);
    }

    #[test]
    fn sum_of_scalar_is_identity() {
        let t = Tape::new();
        assert_eq!(t.scalar(4.0).sum().item(), 4.0);
    }

    #[test]
    fn add_gradcheck_with_broadcasting() {
        fn f<'t>(_: &'t Tape, x: &[Var<'t>]) -> Var<'t> {
            (x[0] + x[1]).sum()
        }
        assert_gradients(f, &[randn(&[2, 3], 1), randn(&[2, 3], 2)]);
        assert_gradients(f, &[randn(&[2, 3], 1), randn(&[3], 2)]);
        assert_gradients(f, &[randn(&[2, 1], 1), randn(&[1, 3], 2)]);
        assert_gradients(f, &[Tensor::scalar(0.5), randn(&[4, 2], 3)]);
    }

    #[test]
    fn bias_gradient_sums_over_the_batch() {
        let t = Tape::new();
        let x = t.var(Tensor::zeros(&[4, 3]));
        let b = t.var(Tensor::zeros(&[3]));
        let g = (x + b).sum().backward();
        assert_eq!(g.wrt(b).data(), &[4.0, 4.0, 4.0]);
    }

    #[test]
    #[should_panic(expected = "different tapes")]
    fn mixing_tapes_panics() {
        let (t1, t2) = (Tape::new(), Tape::new());
        let _ = t1.scalar(1.0) + t2.scalar(1.0);
    }
}
