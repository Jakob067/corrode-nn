//! Differentiable tensor operations on [`Var`].
//!
//! Forward values are computed eagerly with the [`Tensor`] kernels; each
//! operation records an [`Op`] whose backward rule lives in `tape.rs`.

use std::ops::{Add, Div, Mul, Neg, Sub};

use super::tape::Op;
use super::{Tensor, Var};
use crate::scalar::ops::stable_sigmoid;

/// Backward of log-softmax along the last axis: `dx = g − s · Σ_row g` with
/// `s = exp(y)` recovered from the forward output `y`.
pub(crate) fn log_softmax_backward(y: &Tensor, g: &Tensor) -> Tensor {
    let n = y.shape().last().copied().unwrap_or(1);
    let mut dx = g.clone();
    for (d, yr) in dx.data_mut().chunks_exact_mut(n).zip(y.data().chunks_exact(n)) {
        let gsum: f64 = d.iter().sum();
        for (di, &yi) in d.iter_mut().zip(yr) {
            *di -= yi.exp() * gsum;
        }
    }
    dx
}

/// Backward of softmax along the last axis: `dx = s ⊙ (g − Σ_row g ⊙ s)`.
pub(crate) fn softmax_backward(s: &Tensor, g: &Tensor) -> Tensor {
    let n = s.shape().last().copied().unwrap_or(1);
    let mut dx = g.clone();
    for (d, sr) in dx.data_mut().chunks_exact_mut(n).zip(s.data().chunks_exact(n)) {
        let dot: f64 = d.iter().zip(sr).map(|(gi, si)| gi * si).sum();
        for (di, &si) in d.iter_mut().zip(sr) {
            *di = si * (*di - dot);
        }
    }
    dx
}

impl<'t> Var<'t> {
    /// Applies a broadcasting elementwise kernel and records `op`.
    fn binary(self, rhs: Var<'t>, op: Op, f: impl Fn(f64, f64) -> f64) -> Var<'t> {
        self.assert_same_tape(rhs);
        let value =
            self.tape.with_value(self.idx, |a| self.tape.with_value(rhs.idx, |b| a.zip_with(b, f)));
        self.tape.push(value, op)
    }

    /// Applies an elementwise kernel and records `op`.
    fn unary(self, op: Op, f: impl Fn(f64) -> f64) -> Var<'t> {
        let value = self.tape.with_value(self.idx, |a| a.map(f));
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

impl<'t> Mul for Var<'t> {
    type Output = Var<'t>;

    /// Elementwise `a ⊙ b` with broadcasting.
    ///
    /// Backward: `∂/∂a = g ⊙ b` and `∂/∂b = g ⊙ a`, each summed down to the
    /// operand's shape.
    fn mul(self, rhs: Var<'t>) -> Var<'t> {
        self.binary(rhs, Op::Mul(self.idx, rhs.idx), |a, b| a * b)
    }
}

impl<'t> Sub for Var<'t> {
    type Output = Var<'t>;

    /// `a - b` with broadcasting; backward `g` and `-g`, unbroadcast.
    fn sub(self, rhs: Var<'t>) -> Var<'t> {
        self.binary(rhs, Op::Sub(self.idx, rhs.idx), |a, b| a - b)
    }
}

impl<'t> Div for Var<'t> {
    type Output = Var<'t>;

    /// Elementwise `a / b` with broadcasting.
    ///
    /// Backward: `∂/∂a = g / b`, `∂/∂b = −g · a / b² = −g · out / b`.
    fn div(self, rhs: Var<'t>) -> Var<'t> {
        self.binary(rhs, Op::Div(self.idx, rhs.idx), |a, b| a / b)
    }
}

impl<'t> Neg for Var<'t> {
    type Output = Var<'t>;

    /// Elementwise `-a`; backward `-g`.
    fn neg(self) -> Var<'t> {
        self.unary(Op::Neg(self.idx), |a| -a)
    }
}

/// `Var ∘ f64` and `f64 ∘ Var`: the number becomes a 0-d constant leaf and
/// broadcasting does the rest.
macro_rules! impl_scalar_operands {
    ($($trait:ident :: $method:ident),* $(,)?) => {$(
        impl<'t> $trait<f64> for Var<'t> {
            type Output = Var<'t>;

            fn $method(self, rhs: f64) -> Var<'t> {
                $trait::$method(self, self.tape.constant(Tensor::scalar(rhs)))
            }
        }

        impl<'t> $trait<Var<'t>> for f64 {
            type Output = Var<'t>;

            fn $method(self, rhs: Var<'t>) -> Var<'t> {
                $trait::$method(rhs.tape.constant(Tensor::scalar(self)), rhs)
            }
        }
    )*};
}

impl_scalar_operands!(Add::add, Sub::sub, Mul::mul, Div::div);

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

    /// Elementwise `e^a`; backward `g ⊙ e^a`, reusing the forward value.
    pub fn exp(self) -> Var<'t> {
        self.unary(Op::Exp(self.idx), f64::exp)
    }

    /// Elementwise natural log; backward `g / a`.
    ///
    /// Non-positive inputs give `-inf` or NaN, as for `f64::ln`.
    pub fn ln(self) -> Var<'t> {
        self.unary(Op::Ln(self.idx), f64::ln)
    }

    /// Elementwise `tanh`; backward `g ⊙ (1 − tanh²)`.
    pub fn tanh(self) -> Var<'t> {
        self.unary(Op::Tanh(self.idx), f64::tanh)
    }

    /// Elementwise `max(a, 0)`; backward passes `g` where `a > 0` (subgradient 0
    /// at exactly 0, as in PyTorch).
    pub fn relu(self) -> Var<'t> {
        self.unary(Op::Relu(self.idx), |x| x.max(0.0))
    }

    /// Elementwise logistic sigmoid in overflow-free form; backward
    /// `g ⊙ σ(1 − σ)`.
    pub fn sigmoid(self) -> Var<'t> {
        self.unary(Op::Sigmoid(self.idx), stable_sigmoid)
    }

    /// Elementwise `a^p` for a constant `p`; backward `g ⊙ p·a^(p−1)`.
    pub fn powf(self, p: f64) -> Var<'t> {
        self.unary(Op::Powf(self.idx, p), |x| x.powf(p))
    }

    /// Sum along `axis`; with `keepdim` the axis stays with size 1.
    ///
    /// Backward: the upstream gradient is broadcast back along `axis`.
    ///
    /// # Panics
    ///
    /// Panics if `axis` is out of range.
    pub fn sum_axis(self, axis: usize, keepdim: bool) -> Var<'t> {
        let value = self.tape.with_value(self.idx, |a| a.sum_axis(axis, keepdim));
        self.tape.push(value, Op::SumAxis(self.idx, axis))
    }

    /// Mean of all elements: `sum() / n`, built from existing ops.
    pub fn mean(self) -> Var<'t> {
        let n = self.tape.with_value(self.idx, Tensor::numel);
        self.sum() * (1.0 / n as f64)
    }

    /// Mean along `axis`: `sum_axis / n`, built from existing ops.
    ///
    /// # Panics
    ///
    /// Panics if `axis` is out of range.
    pub fn mean_axis(self, axis: usize, keepdim: bool) -> Var<'t> {
        let n = self.shape()[axis];
        self.sum_axis(axis, keepdim) * (1.0 / n as f64)
    }

    /// The same elements with a new shape; backward reshapes the gradient
    /// back.
    ///
    /// # Panics
    ///
    /// Panics if the element counts differ.
    pub fn reshape(self, shape: &[usize]) -> Var<'t> {
        let value = self.tape.with_value(self.idx, |a| a.clone().reshape(shape));
        self.tape.push(value, Op::Reshape(self.idx))
    }

    /// Swaps the last two axes; backward transposes the gradient back.
    ///
    /// # Panics
    ///
    /// Panics if there are fewer than two axes.
    pub fn transpose(self) -> Var<'t> {
        let value = self.tape.with_value(self.idx, Tensor::transpose);
        self.tape.push(value, Op::Transpose(self.idx))
    }

    /// Reorders the axes, as [`Tensor::permute`]; backward applies the inverse
    /// permutation.
    ///
    /// # Panics
    ///
    /// Panics if `axes` is not a permutation of the axes.
    pub fn permute(self, axes: &[usize]) -> Var<'t> {
        let value = self.tape.with_value(self.idx, |a| a.permute(axes));
        self.tape.push(value, Op::Permute(self.idx, axes.to_vec()))
    }

    /// Picks rows along the first axis, as [`Tensor::select_rows`]. On a
    /// `[vocabulary, width]` table this is an embedding lookup.
    ///
    /// Backward: each row's gradient is added to the row it came from.
    ///
    /// ```
    /// use corrode_nn::tensor::{Tape, Tensor};
    ///
    /// let t = Tape::new();
    /// let table = t.var(Tensor::new(vec![1.0, 2.0, 3.0], &[3, 1]));
    /// let picked = table.select_rows(&[2, 0, 2]);
    /// assert_eq!(picked.value().data(), &[3.0, 1.0, 3.0]);
    /// assert_eq!(picked.sum().backward().wrt(table).data(), &[1.0, 0.0, 2.0]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics on a 0-d tensor or an out-of-range index.
    pub fn select_rows(self, rows: &[usize]) -> Var<'t> {
        let value = self.tape.with_value(self.idx, |a| a.select_rows(rows));
        self.tape.push(value, Op::SelectRows(self.idx, rows.to_vec()))
    }

    /// Matrix product `[M, K] · [K, N] → [M, N]`, batched over leading axes as
    /// in [`Tensor::matmul`].
    ///
    /// Backward: `∂L/∂A = G·Bᵀ` and `∂L/∂B = Aᵀ·G`.
    ///
    /// ```
    /// use corrode_nn::tensor::{Tape, Tensor};
    ///
    /// let t = Tape::new();
    /// let a = t.var(Tensor::new(vec![1.0, 2.0], &[1, 2]));
    /// let b = t.var(Tensor::new(vec![3.0, 4.0], &[2, 1]));
    /// let c = a.matmul(b);
    /// assert_eq!(c.item(), 11.0);
    /// assert_eq!(c.backward().wrt(a).data(), &[3.0, 4.0]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if the shapes do not fit.
    pub fn matmul(self, rhs: Var<'t>) -> Var<'t> {
        self.assert_same_tape(rhs);
        let value =
            self.tape.with_value(self.idx, |a| self.tape.with_value(rhs.idx, |b| a.matmul(b)));
        self.tape.push(value, Op::MatMul(self.idx, rhs.idx))
    }

    /// Log-softmax along the last axis, computed stably.
    ///
    /// Backward: `dx = g − softmax(x) · Σ_row g` (docs/design.md §4).
    ///
    /// # Panics
    ///
    /// Panics on a 0-d tensor or an empty last axis.
    pub fn log_softmax(self) -> Var<'t> {
        let value = self.tape.with_value(self.idx, Tensor::log_softmax);
        self.tape.push(value, Op::LogSoftmax(self.idx))
    }

    /// Softmax along the last axis, computed stably.
    ///
    /// Backward: `dx = s ⊙ (g − Σ_row g ⊙ s)`.
    ///
    /// # Panics
    ///
    /// Panics on a 0-d tensor or an empty last axis.
    pub fn softmax(self) -> Var<'t> {
        let value = self.tape.with_value(self.idx, Tensor::softmax);
        self.tape.push(value, Op::Softmax(self.idx))
    }

    /// For a `[N, C]` tensor, picks column `cols[n]` from each row `n`,
    /// giving shape `[N]`. With log-probabilities this selects the log
    /// likelihood of each target class.
    ///
    /// Backward: each row's gradient goes back to the column it came from.
    ///
    /// ```
    /// use corrode_nn::tensor::{Tape, Tensor};
    ///
    /// let t = Tape::new();
    /// let x = t.var(Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]));
    /// assert_eq!(x.pick(&[1, 0]).value().data(), &[2.0, 3.0]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics unless the tensor is 2-D, `cols` has one entry per row, and
    /// every entry is a valid column.
    pub fn pick(self, cols: &[usize]) -> Var<'t> {
        let value = self.tape.with_value(self.idx, |a| {
            assert!(a.ndim() == 2, "pick needs a 2-D tensor, shape is {:?}", a.shape());
            let (rows, c) = (a.shape()[0], a.shape()[1]);
            assert_eq!(cols.len(), rows, "pick needs one column index per row");
            let data = cols
                .iter()
                .enumerate()
                .map(|(r, &col)| {
                    assert!(col < c, "column {col} out of range for {c} columns");
                    a.data()[r * c + col]
                })
                .collect();
            Tensor::new(data, &[rows])
        });
        self.tape.push(value, Op::Pick(self.idx, cols.to_vec()))
    }

    /// Mean cross-entropy between `[N, C]` logits and integer class targets:
    /// `−mean_n log_softmax(z_n)[t_n]`.
    ///
    /// Composed from [`Var::log_softmax`], [`Var::pick`] and [`Var::mean`],
    /// with no fused kernel: the autograd engine derives the gradient
    /// `(softmax(z) − onehot(t)) / N` by itself, and the tests check that.
    /// Working from logits means huge logits never produce `ln(0)`.
    ///
    /// ```
    /// use corrode_nn::tensor::{Tape, Tensor};
    ///
    /// let t = Tape::new();
    /// let logits = t.var(Tensor::zeros(&[2, 4]));
    /// // Uniform predictions over 4 classes cost ln 4.
    /// assert!((logits.cross_entropy(&[0, 3]).item() - 4f64.ln()).abs() < 1e-12);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics under the same conditions as [`Var::pick`].
    pub fn cross_entropy(self, targets: &[usize]) -> Var<'t> {
        -self.log_softmax().pick(targets).mean()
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

    /// `Σ (v ⊙ W)` for a fixed random `W`. Plain `sum()` gives every output
    /// element the same upstream gradient, which can hide index mix-ups; a
    /// random weighting cannot.
    fn wsum(v: Var<'_>) -> Var<'_> {
        let w = v.tape().var(randn(&v.shape(), 99));
        (v * w).sum()
    }

    /// Operand shape pairs covering no broadcast, trailing-axis broadcast,
    /// broadcast on both sides, and a 0-d scalar.
    const BCAST: [(&[usize], &[usize]); 4] =
        [(&[2, 3], &[2, 3]), (&[2, 3], &[3]), (&[2, 1], &[1, 3]), (&[], &[4, 2])];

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

    #[test]
    fn mul_gradcheck_with_broadcasting() {
        for (sa, sb) in BCAST {
            assert_gradients(|_, x| wsum(x[0] * x[1]), &[randn(sa, 1), randn(sb, 2)]);
        }
    }

    #[test]
    fn square_via_mul_accumulates_both_paths() {
        let t = Tape::new();
        let x = t.var(Tensor::new(vec![1.0, -2.0], &[2]));
        assert_eq!((x * x).sum().backward().wrt(x).data(), &[2.0, -4.0]);
    }

    #[test]
    fn permute_gradcheck() {
        // Not its own inverse, so confusing the two directions would show.
        assert_gradients(|_, x| wsum(x[0].permute(&[2, 0, 1])), &[randn(&[2, 3, 4], 1)]);
    }

    #[test]
    fn select_rows_gradcheck_with_repeats() {
        assert_gradients(|_, x| wsum(x[0].select_rows(&[3, 1, 1, 0])), &[randn(&[4, 2], 1)]);
    }

    #[test]
    fn batched_matmul_gradcheck() {
        fn f<'t>(_: &'t Tape, x: &[Var<'t>]) -> Var<'t> {
            wsum(x[0].matmul(x[1]))
        }
        assert_gradients(f, &[randn(&[2, 3, 4], 1), randn(&[2, 4, 2], 2)]);
        assert_gradients(f, &[randn(&[2, 2, 3, 4], 3), randn(&[4, 2], 4)]);
    }

    #[test]
    fn sub_gradcheck_with_broadcasting() {
        for (sa, sb) in BCAST {
            assert_gradients(|_, x| wsum(x[0] - x[1]), &[randn(sa, 1), randn(sb, 2)]);
        }
    }

    #[test]
    fn div_gradcheck_with_broadcasting() {
        for (sa, sb) in BCAST {
            // Keep the denominator away from zero.
            let den = Tensor::rand_uniform(sb, 0.5, 2.0, &mut Rng::new(2));
            assert_gradients(|_, x| wsum(x[0] / x[1]), &[randn(sa, 1), den]);
        }
    }

    #[test]
    fn neg_gradcheck() {
        assert_gradients(|_, x| wsum(-x[0]), &[randn(&[3, 2], 1)]);
    }

    #[test]
    fn plain_numbers_broadcast_as_constants() {
        let t = Tape::new();
        let x = t.var(Tensor::new(vec![1.0, 2.0], &[2]));
        assert_eq!((x * 2.0 + 1.0).value().data(), &[3.0, 5.0]);
        assert_eq!((1.0 / x).value().data(), &[1.0, 0.5]);
        assert_eq!((3.0 - x).value().data(), &[2.0, 1.0]);
        let pos = Tensor::rand_uniform(&[2, 2], 0.5, 2.0, &mut Rng::new(1));
        assert_gradients(|_, v| wsum(3.0 * v[0] - 2.0 / v[0] + 1.0), &[pos]);
    }

    #[test]
    fn exp_gradcheck() {
        assert_gradients(|_, x| wsum(x[0].exp()), &[randn(&[2, 3], 1)]);
    }

    #[test]
    fn ln_gradcheck() {
        assert_gradients(
            |_, x| wsum(x[0].ln()),
            &[Tensor::rand_uniform(&[2, 3], 0.2, 3.0, &mut Rng::new(1))],
        );
    }

    #[test]
    fn tanh_gradcheck() {
        assert_gradients(|_, x| wsum(x[0].tanh()), &[randn(&[2, 3], 1)]);
    }

    #[test]
    fn relu_gradcheck() {
        assert_gradients(|_, x| wsum(x[0].relu()), &[randn(&[3, 4], 1)]);
    }

    #[test]
    fn sigmoid_gradcheck() {
        assert_gradients(|_, x| wsum(x[0].sigmoid()), &[randn(&[2, 3], 1).map(|x| 4.0 * x)]);
    }

    #[test]
    fn sigmoid_is_stable_at_extremes() {
        let t = Tape::new();
        let x = t.var(Tensor::new(vec![-800.0, 800.0], &[2]));
        let s = x.sigmoid();
        assert_eq!(s.value().data(), &[0.0, 1.0]);
        assert!(s.sum().backward().wrt(x).data().iter().all(|g| g.is_finite()));
    }

    #[test]
    fn powf_gradcheck() {
        let base = Tensor::rand_uniform(&[2, 3], 0.5, 2.0, &mut Rng::new(1));
        for p in [2.0, 0.5, -1.5] {
            assert_gradients(|_, x| wsum(x[0].powf(p)), std::slice::from_ref(&base));
        }
    }

    #[test]
    fn sum_axis_gradcheck() {
        for axis in 0..3 {
            for keepdim in [false, true] {
                assert_gradients(
                    |_, x| wsum(x[0].sum_axis(axis, keepdim)),
                    &[randn(&[2, 3, 4], 1)],
                );
            }
        }
    }

    #[test]
    fn mean_values_and_gradcheck() {
        let t = Tape::new();
        let x = t.var(Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]));
        assert_eq!(x.mean().item(), 3.5);
        assert_eq!(x.mean_axis(1, false).value().data(), &[2.0, 5.0]);
        assert_gradients(|_, v| v[0].mean(), &[randn(&[3, 2], 1)]);
        assert_gradients(|_, v| wsum(v[0].mean_axis(0, true)), &[randn(&[3, 2], 1)]);
    }

    #[test]
    fn reshape_gradcheck() {
        assert_gradients(|_, x| wsum(x[0].reshape(&[3, 2])), &[randn(&[2, 3], 1)]);
        assert_gradients(|_, x| wsum(x[0].reshape(&[6])), &[randn(&[2, 3], 1)]);
    }

    #[test]
    fn transpose_gradcheck() {
        assert_gradients(|_, x| wsum(x[0].transpose()), &[randn(&[2, 3], 1)]);
        assert_gradients(|_, x| wsum(x[0].transpose()), &[randn(&[2, 3, 4], 1)]);
    }

    #[test]
    fn matmul_gradcheck() {
        assert_gradients(|_, x| wsum(x[0].matmul(x[1])), &[randn(&[3, 4], 1), randn(&[4, 2], 2)]);
        assert_gradients(|_, x| wsum(x[0].matmul(x[1])), &[randn(&[1, 5], 1), randn(&[5, 1], 2)]);
    }

    #[test]
    fn dense_layer_gradcheck() {
        // y = x·Wᵀ + b, the building block of an MLP.
        let inputs = [randn(&[4, 3], 1), randn(&[2, 3], 2), randn(&[2], 3)];
        assert_gradients(|_, v| wsum(v[0].matmul(v[1].transpose()) + v[2]), &inputs);
    }

    #[test]
    fn log_softmax_gradcheck() {
        assert_gradients(|_, x| wsum(x[0].log_softmax()), &[randn(&[3, 4], 1)]);
        assert_gradients(|_, x| wsum(x[0].log_softmax()), &[randn(&[5], 2)]);
    }

    #[test]
    fn softmax_gradcheck() {
        assert_gradients(|_, x| wsum(x[0].softmax()), &[randn(&[3, 4], 1)]);
    }

    #[test]
    fn softmax_gradient_matches_exp_of_log_softmax() {
        let t = Tape::new();
        let x = t.var(randn(&[2, 5], 3));
        let a = wsum(x.softmax()).backward().wrt(x);
        let b = wsum(x.log_softmax().exp()).backward().wrt(x);
        assert!(a.approx_eq(&b, 1e-12));
    }

    #[test]
    fn pick_gradcheck() {
        assert_gradients(|_, x| wsum(x[0].pick(&[2, 0, 2])), &[randn(&[3, 4], 1)]);
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn pick_rejects_bad_column() {
        let t = Tape::new();
        let _ = t.var(Tensor::zeros(&[2, 3])).pick(&[0, 3]);
    }

    #[test]
    fn cross_entropy_gradient_is_softmax_minus_onehot() {
        let t = Tape::new();
        let z = randn(&[4, 3], 7);
        let targets = [0, 2, 1, 2];
        let zv = t.var(z.clone());
        let g = zv.cross_entropy(&targets).backward().wrt(zv);
        let mut expected = z.softmax();
        for (r, &c) in targets.iter().enumerate() {
            expected.data_mut()[r * 3 + c] -= 1.0;
        }
        let expected = expected.map(|v| v / 4.0);
        assert!(g.approx_eq(&expected, 1e-12), "{g:?} vs {expected:?}");
    }

    #[test]
    fn cross_entropy_gradcheck() {
        assert_gradients(|_, x| x[0].cross_entropy(&[1, 0, 3]), &[randn(&[3, 4], 2)]);
    }

    #[test]
    fn cross_entropy_is_finite_for_huge_logits() {
        let t = Tape::new();
        let z = t.var(Tensor::new(vec![1e4, 0.0, 0.0, 1e4], &[2, 2]));
        let loss = z.cross_entropy(&[1, 1]);
        // Row 0 is confidently wrong (loss 1e4), row 1 confidently right (0).
        assert!((loss.item() - 5e3).abs() < 1e-9);
        assert!(loss.backward().wrt(z).data().iter().all(|g| g.is_finite()));
    }

    #[test]
    fn unused_branch_does_not_poison_gradients() {
        // ln(0) has an infinite derivative. The branch shares x with the
        // output but does not feed it, so it must be skipped instead of
        // contributing 0 * inf = NaN.
        let t = Tape::new();
        let x = t.var(Tensor::new(vec![0.0, 1.0], &[2]));
        let _dead = x.ln();
        let y = (x * 2.0).sum();
        assert_eq!(y.backward().wrt(x).data(), &[2.0, 2.0]);
    }
}
