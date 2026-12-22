//! The dense [`Tensor`] value type and its (non-differentiable) kernels.

use rayon::prelude::*;

use super::gemm::{GRAIN, MatRef, gemm};
use super::shape::{broadcast_shapes, broadcast_strides, numel, runs, strides};
use crate::rng::Rng;

/// A row-major matrix, read as its transpose if `transpose` is set.
fn view(data: &[f64], rows: usize, cols: usize, transpose: bool) -> MatRef<'_> {
    let x = MatRef::new(data, rows, cols);
    if transpose { x.t() } else { x }
}

/// A dense n-dimensional array of `f64` in contiguous row-major order.
///
/// `Tensor` has no autograd of its own; it is the value stored in each node
/// of the tensor tape and the buffer that gradients accumulate into.
///
/// ```
/// use corrode_nn::tensor::Tensor;
///
/// let t = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
/// assert_eq!(t.shape(), &[2, 3]);
/// assert_eq!(t.get(&[1, 0]), 4.0);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[must_use]
pub struct Tensor {
    shape: Vec<usize>,
    data: Vec<f64>,
}

impl Tensor {
    /// Wraps row-major `data` with the given shape.
    ///
    /// # Panics
    ///
    /// Panics if `data.len()` does not match the shape.
    pub fn new(data: Vec<f64>, shape: &[usize]) -> Self {
        assert_eq!(data.len(), numel(shape), "{} values do not fit shape {shape:?}", data.len());
        Self { shape: shape.to_vec(), data }
    }

    /// A tensor filled with `value`.
    pub fn full(shape: &[usize], value: f64) -> Self {
        Self { shape: shape.to_vec(), data: vec![value; numel(shape)] }
    }

    /// A tensor of zeros.
    pub fn zeros(shape: &[usize]) -> Self {
        Self::full(shape, 0.0)
    }

    /// A 0-dimensional tensor (shape `[]`) holding one value.
    pub fn scalar(value: f64) -> Self {
        Self { shape: Vec::new(), data: vec![value] }
    }

    /// Standard-normal samples.
    pub fn randn(shape: &[usize], rng: &mut Rng) -> Self {
        Self { shape: shape.to_vec(), data: (0..numel(shape)).map(|_| rng.normal()).collect() }
    }

    /// Uniform samples in `[lo, hi)`.
    pub fn rand_uniform(shape: &[usize], lo: f64, hi: f64, rng: &mut Rng) -> Self {
        let data = (0..numel(shape)).map(|_| rng.uniform_range(lo, hi)).collect();
        Self { shape: shape.to_vec(), data }
    }

    /// The shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Number of axes.
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.data.len()
    }

    /// The elements in row-major order.
    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// Mutable access to the elements in row-major order.
    pub fn data_mut(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Consumes the tensor and returns its elements.
    pub fn into_data(self) -> Vec<f64> {
        self.data
    }

    /// The single value of a one-element tensor.
    ///
    /// # Panics
    ///
    /// Panics if the tensor does not have exactly one element.
    pub fn item(&self) -> f64 {
        assert_eq!(self.numel(), 1, "item() needs exactly one element, shape is {:?}", self.shape);
        self.data[0]
    }

    /// The element at a multi-index.
    ///
    /// # Panics
    ///
    /// Panics if the index has the wrong length or is out of bounds.
    pub fn get(&self, index: &[usize]) -> f64 {
        assert_eq!(index.len(), self.ndim(), "index {index:?} for shape {:?}", self.shape);
        let mut flat = 0;
        for (&i, &n) in index.iter().zip(&self.shape) {
            assert!(i < n, "index {index:?} out of bounds for shape {:?}", self.shape);
            flat = flat * n + i;
        }
        self.data[flat]
    }

    /// The same elements with a new shape (no copy).
    ///
    /// # Panics
    ///
    /// Panics if the element counts differ.
    pub fn reshape(self, shape: &[usize]) -> Tensor {
        Tensor::new(self.data, shape)
    }

    /// Applies `f` to every element.
    pub fn map(&self, f: impl Fn(f64) -> f64) -> Tensor {
        Tensor { shape: self.shape.clone(), data: self.data.iter().map(|&x| f(x)).collect() }
    }

    /// Combines two tensors elementwise with NumPy broadcasting.
    ///
    /// ```
    /// use corrode_nn::tensor::Tensor;
    ///
    /// let x = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
    /// let col = Tensor::new(vec![10.0, 20.0], &[2, 1]);
    /// let y = x.zip_with(&col, |a, b| a + b);
    /// assert_eq!(y.data(), &[11.0, 12.0, 23.0, 24.0]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if the shapes cannot be broadcast together.
    pub fn zip_with(&self, other: &Tensor, f: impl Fn(f64, f64) -> f64) -> Tensor {
        if self.shape == other.shape {
            let data = self.data.iter().zip(&other.data).map(|(&a, &b)| f(a, b)).collect();
            return Tensor { shape: self.shape.clone(), data };
        }
        let shape = broadcast_shapes(&self.shape, &other.shape).unwrap_or_else(|| {
            panic!("cannot broadcast shapes {:?} and {:?}", self.shape, other.shape)
        });
        let sa = broadcast_strides(&self.shape, &shape);
        let sb = broadcast_strides(&other.shape, &shape);
        let mut data = Vec::with_capacity(numel(&shape));
        let n = shape.last().copied().unwrap_or(1);
        runs(&shape, [&sa, &sb], |[i, j], steps| {
            let (a, b) = (&self.data[i..], &other.data[j..]);
            match steps {
                [1, 1] => data.extend(a[..n].iter().zip(&b[..n]).map(|(&a, &b)| f(a, b))),
                [1, 0] => data.extend(a[..n].iter().map(|&a| f(a, b[0]))),
                [0, 1] => data.extend(b[..n].iter().map(|&b| f(a[0], b))),
                [p, q] => data.extend((0..n).map(|e| f(a[e * p], b[e * q]))),
            }
        });
        Tensor { shape, data }
    }

    /// Copies the tensor out to a larger, broadcast-compatible shape.
    ///
    /// # Panics
    ///
    /// Panics if `self` does not broadcast to `shape`.
    pub fn broadcast_to(&self, shape: &[usize]) -> Tensor {
        assert_eq!(
            broadcast_shapes(&self.shape, shape).as_deref(),
            Some(shape),
            "cannot broadcast {:?} to {shape:?}",
            self.shape
        );
        let s = broadcast_strides(&self.shape, shape);
        let mut data = Vec::with_capacity(numel(shape));
        let n = shape.last().copied().unwrap_or(1);
        runs(shape, [&s], |[i], [step]| {
            if step == 0 {
                data.extend(std::iter::repeat_n(self.data[i], n));
            } else {
                data.extend_from_slice(&self.data[i..i + n]);
            }
        });
        Tensor { shape: shape.to_vec(), data }
    }

    /// Sums the tensor down to a shape it was broadcast from: the adjoint of
    /// [`Tensor::broadcast_to`], and the "unbroadcast" step of every
    /// broadcasting backward pass.
    ///
    /// Sums over leading axes that `shape` lacks and over axes where `shape`
    /// has size 1.
    ///
    /// ```
    /// use corrode_nn::tensor::Tensor;
    ///
    /// let g = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    /// assert_eq!(g.sum_to_shape(&[3]).data(), &[5.0, 7.0, 9.0]);
    /// assert_eq!(g.sum_to_shape(&[2, 1]).data(), &[6.0, 15.0]);
    /// assert_eq!(g.sum_to_shape(&[]).item(), 21.0);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `shape` does not broadcast to `self`'s shape.
    pub fn sum_to_shape(&self, shape: &[usize]) -> Tensor {
        if self.shape == shape {
            return self.clone();
        }
        assert_eq!(
            broadcast_shapes(shape, &self.shape).as_deref(),
            Some(&self.shape[..]),
            "cannot sum {:?} down to {shape:?}",
            self.shape
        );
        let s = broadcast_strides(shape, &self.shape);
        let mut out = vec![0.0; numel(shape)];
        let n = self.shape.last().copied().unwrap_or(1);
        let mut src = self.data.chunks_exact(n.max(1));
        runs(&self.shape, [&s], |[t], [step]| {
            let run = src.next().unwrap_or_default();
            if step == 0 {
                out[t] += run.iter().sum::<f64>();
            } else {
                for (o, x) in out[t..t + n].iter_mut().zip(run) {
                    *o += x;
                }
            }
        });
        Tensor { shape: shape.to_vec(), data: out }
    }

    /// Sum of all elements.
    pub fn sum_all(&self) -> f64 {
        self.data.iter().sum()
    }

    /// Sums along one axis. With `keepdim` the axis stays with size 1, which
    /// keeps the result broadcastable against the input.
    ///
    /// ```
    /// use corrode_nn::tensor::Tensor;
    ///
    /// let t = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    /// assert_eq!(t.sum_axis(0, false).data(), &[5.0, 7.0, 9.0]);
    /// assert_eq!(t.sum_axis(1, true).shape(), &[2, 1]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `axis` is out of range.
    pub fn sum_axis(&self, axis: usize, keepdim: bool) -> Tensor {
        assert!(axis < self.ndim(), "axis {axis} out of range for shape {:?}", self.shape);
        let outer = numel(&self.shape[..axis]);
        let n = self.shape[axis];
        let inner = numel(&self.shape[axis + 1..]);
        let mut data = vec![0.0; outer * inner];
        for o in 0..outer {
            let dst = &mut data[o * inner..(o + 1) * inner];
            for j in 0..n {
                let base = (o * n + j) * inner;
                for (d, s) in dst.iter_mut().zip(&self.data[base..base + inner]) {
                    *d += s;
                }
            }
        }
        let mut shape = self.shape.clone();
        if keepdim {
            shape[axis] = 1;
        } else {
            shape.remove(axis);
        }
        Tensor { shape, data }
    }

    /// Swaps the last two axes (a matrix transpose, batched over any leading
    /// axes). Copies, since tensors are always contiguous.
    ///
    /// # Panics
    ///
    /// Panics if the tensor has fewer than two axes.
    pub fn transpose(&self) -> Tensor {
        let nd = self.ndim();
        assert!(nd >= 2, "transpose needs at least 2 axes, shape is {:?}", self.shape);
        let (r, c) = (self.shape[nd - 2], self.shape[nd - 1]);
        let mut data = vec![0.0; self.numel()];
        for (dst, src) in data.chunks_exact_mut(r * c).zip(self.data.chunks_exact(r * c)) {
            for i in 0..r {
                for j in 0..c {
                    dst[j * r + i] = src[i * c + j];
                }
            }
        }
        let mut shape = self.shape.clone();
        shape.swap(nd - 2, nd - 1);
        Tensor { shape, data }
    }

    /// Reorders the axes: axis `d` of the result is axis `axes[d]` of `self`.
    ///
    /// ```
    /// use corrode_nn::tensor::Tensor;
    ///
    /// let t = Tensor::zeros(&[2, 3, 4]);
    /// assert_eq!(t.permute(&[1, 2, 0]).shape(), &[3, 4, 2]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `axes` is not a permutation of `0..ndim`.
    pub fn permute(&self, axes: &[usize]) -> Tensor {
        let mut sorted = axes.to_vec();
        sorted.sort_unstable();
        assert!(
            sorted.iter().copied().eq(0..self.ndim()),
            "{axes:?} is not a permutation of the axes of shape {:?}",
            self.shape
        );
        let s = strides(&self.shape);
        let shape: Vec<usize> = axes.iter().map(|&a| self.shape[a]).collect();
        let from: Vec<usize> = axes.iter().map(|&a| s[a]).collect();
        let mut data = Vec::with_capacity(self.numel());
        let n = shape.last().copied().unwrap_or(1);
        runs(&shape, [&from], |[i], [step]| {
            if step == 1 {
                data.extend_from_slice(&self.data[i..i + n]);
            } else {
                data.extend((0..n).map(|e| self.data[i + e * step]));
            }
        });
        Tensor { shape, data }
    }

    /// Matrix product: `[M, K] · [K, N] → [M, N]`, batched over leading axes.
    ///
    /// Either both operands have the same leading axes
    /// (`[.., M, K] · [.., K, N]`, one product per batch entry), or the right
    /// one is a single matrix applied to every entry (`[.., M, K] · [K, N]`).
    ///
    /// Uses a cache-blocked kernel with packing (`docs/design.md` §7).
    ///
    /// ```
    /// use corrode_nn::tensor::Tensor;
    ///
    /// let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
    /// let b = Tensor::new(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]);
    /// assert_eq!(a.matmul(&b).data(), &[19.0, 22.0, 43.0, 50.0]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if the shapes do not fit either form.
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        self.matmul_op(false, other, false)
    }

    /// Splits a shape into leading axes, rows and columns.
    fn matrix_dims(&self) -> (&[usize], usize, usize) {
        match &self.shape[..] {
            [lead @ .., r, c] => (lead, *r, *c),
            _ => panic!("matmul shape mismatch: {:?} has fewer than 2 axes", self.shape),
        }
    }

    /// `op(self) · op(other)`, where `op` swaps the last two axes if its flag
    /// is set. The kernel reads transposed operands in place, so the backward
    /// pass of matmul needs no transposed copies.
    pub(crate) fn matmul_op(&self, t_self: bool, other: &Tensor, t_other: bool) -> Tensor {
        let (lead_a, ra, ca) = self.matrix_dims();
        let (lead_b, rb, cb) = other.matrix_dims();
        let (m, k) = if t_self { (ca, ra) } else { (ra, ca) };
        let (k2, n) = if t_other { (cb, rb) } else { (rb, cb) };
        // A single right-hand matrix sees the batch as one tall matrix.
        let shared = lead_b.is_empty() && !t_self;
        assert!(
            k == k2 && (shared || lead_a == lead_b),
            "matmul shape mismatch: {:?} · {:?}",
            self.shape,
            other.shape
        );
        let batch = numel(lead_a);
        let mut out = vec![0.0; batch * m * n];
        if shared {
            let a = MatRef::new(&self.data, batch * ra, ca);
            gemm(a, view(&other.data, rb, cb, t_other), &mut out);
        } else if !out.is_empty() && k > 0 {
            let one = |((c, a), b): ((&mut [f64], &[f64]), &[f64])| {
                gemm(view(a, ra, ca, t_self), view(b, rb, cb, t_other), c);
            };
            // One task per GRAIN of work, as inside a single large product.
            let min = (GRAIN / (m * k * n)).max(1);
            out.par_chunks_exact_mut(m * n)
                .zip(self.data.par_chunks_exact(ra * ca))
                .zip(other.data.par_chunks_exact(rb * cb))
                .with_min_len(min)
                .for_each(one);
        }
        let mut shape = lead_a.to_vec();
        shape.extend([m, n]);
        Tensor { shape, data: out }
    }

    /// Gradient of `self · other` with respect to `other`, given the upstream
    /// gradient `g`: `Aᵀ·G`, summed over the batch if `other` was shared.
    pub(crate) fn matmul_rhs_grad(&self, other: &Tensor, g: &Tensor) -> Tensor {
        if other.ndim() > 2 || self.ndim() == 2 {
            return self.matmul_op(true, g, false);
        }
        // Stacked as tall matrices, Aᵀ·G sums over the batch by itself.
        let (k, n) = (other.shape[0], other.shape[1]);
        let mut out = vec![0.0; k * n];
        let rows = numel(&self.shape[..self.ndim() - 1]);
        gemm(MatRef::new(&self.data, rows, k).t(), MatRef::new(&g.data, rows, n), &mut out);
        Tensor { shape: vec![k, n], data: out }
    }

    /// Adds `other` into `self` elementwise (gradient accumulation).
    ///
    /// # Panics
    ///
    /// Panics if the shapes differ.
    pub fn accumulate(&mut self, other: &Tensor) {
        assert_eq!(self.shape, other.shape, "accumulate needs equal shapes");
        for (a, b) in self.data.iter_mut().zip(&other.data) {
            *a += b;
        }
    }

    /// Length of the last axis, checked to be usable for a row-wise op.
    fn row_len(&self, op: &str) -> usize {
        let n = self.shape.last().copied().unwrap_or(0);
        assert!(n > 0, "{op} needs a non-empty last axis, shape is {:?}", self.shape);
        n
    }

    /// Log-softmax along the last axis.
    ///
    /// Computed as `x − m − ln Σ e^(x − m)` with `m` the row maximum. Every
    /// exponent is `≤ 0`, so nothing overflows, and the sum is `≥ 1`, so the
    /// log is safe.
    ///
    /// # Panics
    ///
    /// Panics on a 0-d tensor or an empty last axis.
    pub fn log_softmax(&self) -> Tensor {
        let n = self.row_len("log_softmax");
        let mut out = self.clone();
        for row in out.data.chunks_exact_mut(n) {
            let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lse = m + row.iter().map(|&x| (x - m).exp()).sum::<f64>().ln();
            for x in row.iter_mut() {
                *x -= lse;
            }
        }
        out
    }

    /// Softmax along the last axis, with the same max-subtraction as
    /// [`Tensor::log_softmax`].
    ///
    /// ```
    /// use corrode_nn::tensor::Tensor;
    ///
    /// // A naive exp(1000) would overflow to infinity.
    /// let s = Tensor::new(vec![1000.0, 1000.0], &[2]).softmax();
    /// assert_eq!(s.data(), &[0.5, 0.5]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics on a 0-d tensor or an empty last axis.
    pub fn softmax(&self) -> Tensor {
        let n = self.row_len("softmax");
        let mut out = self.clone();
        for row in out.data.chunks_exact_mut(n) {
            let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut total = 0.0;
            for x in row.iter_mut() {
                *x = (*x - m).exp();
                total += *x;
            }
            for x in row.iter_mut() {
                *x /= total;
            }
        }
        out
    }

    /// Gathers the given indices along the first axis: a mini-batch from a
    /// dataset tensor. Indices may repeat.
    ///
    /// ```
    /// use corrode_nn::tensor::Tensor;
    ///
    /// let t = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
    /// assert_eq!(t.select_rows(&[2, 0]).data(), &[5.0, 6.0, 1.0, 2.0]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics on a 0-d tensor or an out-of-range index.
    pub fn select_rows(&self, rows: &[usize]) -> Tensor {
        assert!(self.ndim() >= 1, "select_rows needs at least one axis");
        let n = self.shape[0];
        let row = numel(&self.shape[1..]);
        let mut data = Vec::with_capacity(rows.len() * row);
        for &r in rows {
            assert!(r < n, "row {r} out of range for {n} rows");
            data.extend_from_slice(&self.data[r * row..(r + 1) * row]);
        }
        let mut shape = self.shape.clone();
        shape[0] = rows.len();
        Tensor { shape, data }
    }

    /// Index of the largest element in each row (last axis); ties go to the
    /// first. Applied to logits, this is the predicted class.
    ///
    /// # Panics
    ///
    /// Panics on a 0-d tensor or an empty last axis.
    pub fn argmax_rows(&self) -> Vec<usize> {
        let n = self.row_len("argmax_rows");
        self.data
            .chunks_exact(n)
            .map(|row| {
                let mut best = 0;
                for (j, &v) in row.iter().enumerate().skip(1) {
                    if v > row[best] {
                        best = j;
                    }
                }
                best
            })
            .collect()
    }

    /// `true` if shapes match and every pair of elements differs by at most
    /// `tol` (absolutely).
    pub fn approx_eq(&self, other: &Tensor, tol: f64) -> bool {
        self.shape == other.shape
            && self.data.iter().zip(&other.data).all(|(a, b)| (a - b).abs() <= tol)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructors_and_accessors() {
        let z = Tensor::zeros(&[2, 2]);
        assert_eq!((z.ndim(), z.numel()), (2, 4));
        assert!(z.data().iter().all(|&v| v == 0.0));
        let s = Tensor::scalar(3.5);
        assert_eq!((s.shape(), s.item()), (&[][..], 3.5));
    }

    #[test]
    fn get_uses_row_major_order() {
        let t = Tensor::new((0..24).map(f64::from).collect(), &[2, 3, 4]);
        assert_eq!(t.get(&[1, 2, 3]), 23.0);
        assert_eq!(t.get(&[0, 1, 0]), 4.0);
    }

    #[test]
    fn reshape_keeps_elements() {
        let t = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).reshape(&[3, 2]);
        assert_eq!(t.get(&[2, 1]), 6.0);
    }

    #[test]
    #[should_panic(expected = "do not fit")]
    fn new_rejects_wrong_length() {
        let _ = Tensor::new(vec![1.0, 2.0], &[3]);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn get_rejects_out_of_bounds() {
        let _ = Tensor::zeros(&[2, 2]).get(&[0, 2]);
    }

    #[test]
    fn random_constructors_are_seeded() {
        let a = Tensor::randn(&[3, 4], &mut Rng::new(1));
        assert_eq!(a, Tensor::randn(&[3, 4], &mut Rng::new(1)));
        let u = Tensor::rand_uniform(&[100], -1.0, 1.0, &mut Rng::new(2));
        assert!(u.data().iter().all(|v| (-1.0..1.0).contains(v)));
    }

    #[test]
    fn zip_with_broadcasts_rows_columns_and_scalars() {
        let x = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let row = Tensor::new(vec![10.0, 20.0, 30.0], &[3]);
        assert_eq!(x.zip_with(&row, |a, b| a + b).data(), &[11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);
        let s = Tensor::scalar(2.0);
        assert_eq!(s.zip_with(&x, |a, b| a * b).data(), &[2.0, 4.0, 6.0, 8.0, 10.0, 12.0]);
        let col = Tensor::new(vec![1.0, 2.0], &[2, 1]);
        let outer = col.zip_with(&row, |a, b| a * b);
        assert_eq!(outer.shape(), &[2, 3]);
        assert_eq!(outer.data(), &[10.0, 20.0, 30.0, 20.0, 40.0, 60.0]);
    }

    #[test]
    #[should_panic(expected = "cannot broadcast")]
    fn zip_with_rejects_incompatible_shapes() {
        let _ = Tensor::zeros(&[2, 3]).zip_with(&Tensor::zeros(&[2]), |a, _| a);
    }

    #[test]
    fn sum_to_shape_is_adjoint_of_broadcast_to() {
        // <broadcast(x), y> == <x, sum_to(y)> for any x, y.
        let mut rng = Rng::new(3);
        let x = Tensor::randn(&[3, 1], &mut rng);
        let y = Tensor::randn(&[2, 3, 4], &mut rng);
        let dot =
            |a: &Tensor, b: &Tensor| a.data().iter().zip(b.data()).map(|(p, q)| p * q).sum::<f64>();
        let lhs = dot(&x.broadcast_to(&[2, 3, 4]), &y);
        let rhs = dot(&x, &y.sum_to_shape(&[3, 1]));
        assert!((lhs - rhs).abs() < 1e-12);
    }

    #[test]
    fn sum_axis_on_three_dims() {
        let t = Tensor::new((0..24).map(f64::from).collect(), &[2, 3, 4]);
        let s = t.sum_axis(1, false);
        assert_eq!(s.shape(), &[2, 4]);
        assert_eq!(s.get(&[1, 2]), 14.0 + 18.0 + 22.0);
        assert_eq!(t.sum_axis(2, true).shape(), &[2, 3, 1]);
        assert_eq!(t.sum_all(), f64::from((0..24).sum::<i32>()));
    }

    #[test]
    fn transpose_matrix_and_batch() {
        let m = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).transpose();
        assert_eq!(m.shape(), &[3, 2]);
        assert_eq!(m.data(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        let b = Tensor::randn(&[4, 2, 3], &mut Rng::new(0));
        assert_eq!(b.transpose().transpose(), b);
        assert_eq!(b.transpose().get(&[3, 2, 1]), b.get(&[3, 1, 2]));
    }

    #[test]
    fn matmul_matches_naive_triple_loop() {
        let mut rng = Rng::new(4);
        let a = Tensor::randn(&[3, 5], &mut rng);
        let b = Tensor::randn(&[5, 4], &mut rng);
        let c = a.matmul(&b);
        assert_eq!(c.shape(), &[3, 4]);
        for i in 0..3 {
            for j in 0..4 {
                let want: f64 = (0..5).map(|k| a.get(&[i, k]) * b.get(&[k, j])).sum();
                assert!((c.get(&[i, j]) - want).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn matmul_transpose_identity() {
        // (A·B)ᵀ = Bᵀ·Aᵀ
        let mut rng = Rng::new(5);
        let a = Tensor::randn(&[2, 3], &mut rng);
        let b = Tensor::randn(&[3, 4], &mut rng);
        assert!(a.matmul(&b).transpose().approx_eq(&b.transpose().matmul(&a.transpose()), 1e-12));
    }

    #[test]
    #[should_panic(expected = "matmul shape mismatch")]
    fn matmul_rejects_bad_shapes() {
        let _ = Tensor::zeros(&[2, 3]).matmul(&Tensor::zeros(&[2, 3]));
    }

    #[test]
    fn batched_matmul_is_one_product_per_entry() {
        let mut rng = Rng::new(7);
        let a = Tensor::randn(&[2, 3, 4, 5], &mut rng);
        let b = Tensor::randn(&[2, 3, 5, 6], &mut rng);
        let w = Tensor::randn(&[5, 6], &mut rng);
        let entry = |x: &Tensor, e: usize| {
            let (r, c) = (x.shape()[2], x.shape()[3]);
            Tensor::new(x.data()[e * r * c..(e + 1) * r * c].to_vec(), &[r, c])
        };
        let (ab, aw) = (a.matmul(&b), a.matmul(&w));
        assert_eq!((ab.shape(), aw.shape()), (&[2, 3, 4, 6][..], &[2, 3, 4, 6][..]));
        for e in 0..6 {
            assert!(entry(&ab, e).approx_eq(&entry(&a, e).matmul(&entry(&b, e)), 1e-12));
            assert!(entry(&aw, e).approx_eq(&entry(&a, e).matmul(&w), 1e-12));
        }
    }

    #[test]
    #[should_panic(expected = "matmul shape mismatch")]
    fn batched_matmul_rejects_different_batches() {
        let _ = Tensor::zeros(&[2, 3, 4]).matmul(&Tensor::zeros(&[3, 4, 5]));
    }

    #[test]
    fn empty_matmuls_have_the_right_shape() {
        assert_eq!(Tensor::zeros(&[0, 2, 3]).matmul(&Tensor::zeros(&[0, 3, 4])).numel(), 0);
        let z = Tensor::zeros(&[2, 2, 0]).matmul(&Tensor::zeros(&[2, 0, 3]));
        assert_eq!(z, Tensor::zeros(&[2, 2, 3]));
    }

    #[test]
    fn permute_moves_axes() {
        let t = Tensor::randn(&[2, 3, 4], &mut Rng::new(9));
        let p = t.permute(&[2, 0, 1]);
        assert_eq!(p.get(&[3, 1, 2]), t.get(&[1, 2, 3]));
        assert_eq!(t.permute(&[0, 2, 1]), t.transpose());
    }

    #[test]
    #[should_panic(expected = "not a permutation")]
    fn permute_rejects_repeated_axes() {
        let _ = Tensor::zeros(&[2, 2]).permute(&[0, 0]);
    }

    #[test]
    fn softmax_rows_sum_to_one_and_match_naive() {
        let x = Tensor::randn(&[3, 5], &mut Rng::new(6));
        let s = x.softmax();
        for row in s.data().chunks_exact(5) {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
        let naive = x.map(f64::exp).zip_with(&x.map(f64::exp).sum_axis(1, true), |e, t| e / t);
        assert!(s.approx_eq(&naive, 1e-12));
        assert!(x.log_softmax().map(f64::exp).approx_eq(&s, 1e-12));
    }

    #[test]
    fn softmax_family_is_stable_and_shift_invariant() {
        let big = Tensor::new(vec![1000.0, 1001.0, 1002.0], &[3]);
        let small = Tensor::new(vec![0.0, 1.0, 2.0], &[3]);
        assert!(big.softmax().approx_eq(&small.softmax(), 1e-15));
        assert!(big.log_softmax().approx_eq(&small.log_softmax(), 1e-12));
        let ls = Tensor::new(vec![-1e4, 0.0], &[2]).log_softmax();
        assert!(ls.data().iter().all(|v| v.is_finite()));
        assert_eq!(ls.data()[0], -1e4);
    }

    #[test]
    fn select_rows_keeps_trailing_shape() {
        let t = Tensor::new((0..12).map(f64::from).collect(), &[3, 2, 2]);
        let s = t.select_rows(&[1, 1]);
        assert_eq!(s.shape(), &[2, 2, 2]);
        assert_eq!(s.data(), &[4.0, 5.0, 6.0, 7.0, 4.0, 5.0, 6.0, 7.0]);
        assert_eq!(t.select_rows(&[]).shape(), &[0, 2, 2]);
    }

    #[test]
    fn argmax_rows_prefers_first_on_ties() {
        let t = Tensor::new(vec![0.1, 0.9, 0.0, 2.0, 2.0, -1.0], &[2, 3]);
        assert_eq!(t.argmax_rows(), vec![1, 0]);
    }
}
