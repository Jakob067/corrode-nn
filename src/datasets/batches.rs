use crate::rng::Rng;
use crate::tensor::Tensor;

/// Iterator over mini-batches `(inputs, labels)` of a labelled dataset.
///
/// The last batch is smaller when the dataset size is not a multiple of the
/// batch size, so every example is visited exactly once per pass.
///
/// ```
/// use corrode_nn::datasets::Batches;
/// use corrode_nn::rng::Rng;
/// use corrode_nn::tensor::Tensor;
///
/// let x = Tensor::new((0..10).map(f64::from).collect(), &[5, 2]);
/// let y = [0, 1, 2, 3, 4];
/// let sizes: Vec<usize> = Batches::shuffled(&x, &y, 2, &mut Rng::new(0)).map(|(_, l)| l.len()).collect();
/// assert_eq!(sizes, vec![2, 2, 1]);
/// ```
#[derive(Debug, Clone)]
pub struct Batches<'a> {
    inputs: &'a Tensor,
    labels: &'a [usize],
    order: Vec<usize>,
    size: usize,
    pos: usize,
}

impl<'a> Batches<'a> {
    /// Batches in dataset order (for evaluation).
    ///
    /// # Panics
    ///
    /// Panics if `size == 0` or there is not one label per input row.
    pub fn sequential(inputs: &'a Tensor, labels: &'a [usize], size: usize) -> Self {
        assert!(size > 0, "batch size must be positive");
        assert_eq!(inputs.shape().first().copied(), Some(labels.len()), "one label per row");
        Self { inputs, labels, order: (0..labels.len()).collect(), size, pos: 0 }
    }

    /// Batches in an order shuffled by `rng` (for training).
    ///
    /// # Panics
    ///
    /// As [`Batches::sequential`].
    pub fn shuffled(inputs: &'a Tensor, labels: &'a [usize], size: usize, rng: &mut Rng) -> Self {
        let mut b = Self::sequential(inputs, labels, size);
        rng.shuffle(&mut b.order);
        b
    }

    /// Total number of batches in one pass.
    pub fn num_batches(&self) -> usize {
        self.order.len().div_ceil(self.size)
    }
}

impl Iterator for Batches<'_> {
    type Item = (Tensor, Vec<usize>);

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.order.len() {
            return None;
        }
        let end = (self.pos + self.size).min(self.order.len());
        let rows = &self.order[self.pos..end];
        self.pos = end;
        Some((self.inputs.select_rows(rows), rows.iter().map(|&r| self.labels[r]).collect()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shuffled_pass_visits_every_example_once() {
        let x = Tensor::new((0..7).map(f64::from).collect(), &[7, 1]);
        let y: Vec<usize> = (0..7).collect();
        let b = Batches::shuffled(&x, &y, 3, &mut Rng::new(1));
        assert_eq!(b.num_batches(), 3);
        let mut seen: Vec<usize> = Vec::new();
        for (xs, ls) in b {
            // Inputs and labels stay paired: here input value == label.
            assert_eq!(xs.data().iter().map(|&v| v as usize).collect::<Vec<_>>(), ls);
            seen.extend(ls);
        }
        assert_ne!(seen, y, "order should be shuffled");
        seen.sort_unstable();
        assert_eq!(seen, y);
    }

    #[test]
    fn sequential_keeps_dataset_order() {
        let x = Tensor::zeros(&[4, 2]);
        let y = [3, 1, 4, 1];
        let labels: Vec<usize> = Batches::sequential(&x, &y, 3).flat_map(|(_, l)| l).collect();
        assert_eq!(labels, y);
    }
}
