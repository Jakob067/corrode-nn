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
}
