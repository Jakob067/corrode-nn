//! The dense [`Tensor`] value type and its (non-differentiable) kernels.

use super::shape::{broadcast_shapes, broadcast_strides, numel, odometer};
use crate::rng::Rng;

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
        odometer(&shape, [&sa, &sb], |[i, j]| data.push(f(self.data[i], other.data[j])));
        Tensor { shape, data }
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
}
