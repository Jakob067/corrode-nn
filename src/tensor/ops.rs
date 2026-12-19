//! Differentiable tensor operations on [`Var`].
//!
//! Forward values are computed eagerly with the [`Tensor`] kernels; each
//! operation records an [`Op`] whose backward rule lives in `tape.rs`.

use super::tape::Op;
use super::{Tensor, Var};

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
    use crate::tensor::{Tape, Tensor};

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
}
