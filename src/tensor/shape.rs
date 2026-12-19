//! Shape arithmetic: element counts, row-major strides and broadcasting.

/// Number of elements in a tensor of this shape. The empty shape `[]` is a
/// scalar with one element.
///
/// ```
/// use corrode_nn::tensor::shape::numel;
///
/// assert_eq!(numel(&[2, 3, 4]), 24);
/// assert_eq!(numel(&[]), 1);
/// ```
pub fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Row-major (C-order) strides: how far apart, in elements, neighbours along
/// each axis are.
///
/// ```
/// use corrode_nn::tensor::shape::strides;
///
/// assert_eq!(strides(&[2, 3, 4]), vec![12, 4, 1]);
/// ```
pub fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        s[d] = s[d + 1] * shape[d + 1];
    }
    s
}

/// The shape two operands broadcast to, or `None` if they are incompatible.
///
/// NumPy rules: right-align the shapes; each pair of dimensions must be equal
/// or contain a 1, and the result takes the larger. Missing leading
/// dimensions count as 1.
///
/// ```
/// use corrode_nn::tensor::shape::broadcast_shapes;
///
/// assert_eq!(broadcast_shapes(&[4, 1, 3], &[5, 1]), Some(vec![4, 5, 3]));
/// assert_eq!(broadcast_shapes(&[2, 3], &[4]), None);
/// ```
pub fn broadcast_shapes(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let n = a.len().max(b.len());
    let dim = |s: &[usize], i: usize| if i < n - s.len() { 1 } else { s[i - (n - s.len())] };
    (0..n)
        .map(|i| match (dim(a, i), dim(b, i)) {
            (x, y) if x == y => Some(x),
            (1, y) => Some(y),
            (x, 1) => Some(x),
            _ => None,
        })
        .collect()
}

/// Strides for reading a tensor of `shape` as if it had the larger shape
/// `target`, aligned to `target`'s axes.
///
/// Broadcast axes (missing or of size 1) get stride 0, so walking `target`
/// re-reads the same element along them. This is the whole trick behind
/// broadcasting without copying.
///
/// # Panics
///
/// Panics if `shape` has more axes than `target`.
pub fn broadcast_strides(shape: &[usize], target: &[usize]) -> Vec<usize> {
    assert!(shape.len() <= target.len(), "cannot broadcast {shape:?} to {target:?}");
    let s = strides(shape);
    let off = target.len() - shape.len();
    (0..target.len()).map(|i| if i < off || shape[i - off] == 1 { 0 } else { s[i - off] }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strides_of_edge_cases() {
        assert_eq!(strides(&[]), Vec::<usize>::new());
        assert_eq!(strides(&[5]), vec![1]);
        assert_eq!(strides(&[3, 1, 2]), vec![2, 2, 1]);
    }

    #[test]
    fn zero_sized_dimension_has_no_elements() {
        assert_eq!(numel(&[3, 0, 2]), 0);
    }

    #[test]
    fn broadcasting_rules() {
        assert_eq!(broadcast_shapes(&[], &[2, 3]), Some(vec![2, 3]));
        assert_eq!(broadcast_shapes(&[2, 1], &[1, 3]), Some(vec![2, 3]));
        assert_eq!(broadcast_shapes(&[3, 0], &[1]), Some(vec![3, 0]));
        assert_eq!(broadcast_shapes(&[2], &[3]), None);
    }

    #[test]
    fn broadcast_strides_zero_out_repeated_axes() {
        assert_eq!(broadcast_strides(&[3], &[2, 3]), vec![0, 1]);
        assert_eq!(broadcast_strides(&[2, 1], &[2, 3]), vec![1, 0]);
        assert_eq!(broadcast_strides(&[], &[2, 3]), vec![0, 0]);
    }
}
