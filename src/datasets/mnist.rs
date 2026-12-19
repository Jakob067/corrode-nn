//! The MNIST handwritten-digit dataset.
//!
//! Download it with `scripts/fetch_mnist.sh`, which places the four IDX files
//! in `data/mnist/`, then call [`Mnist::load`].

use std::path::Path;

use super::idx::{Idx, IdxError, read_idx};
use crate::tensor::Tensor;

/// Pixels per image (28 × 28).
pub const IMAGE_PIXELS: usize = 28 * 28;

/// Number of digit classes.
pub const CLASSES: usize = 10;

/// MNIST, flattened and standardised.
///
/// Images are `[N, 784]` tensors. Pixels are first scaled to `[0, 1]`, then
/// standardised with the **training set's** mean and standard deviation,
/// which are applied to the test set as well so no test statistics leak
/// into preprocessing.
#[derive(Debug, Clone)]
pub struct Mnist {
    /// Training images, `[60000, 784]`.
    pub train_images: Tensor,
    /// Training labels in `0..10`.
    pub train_labels: Vec<usize>,
    /// Test images, `[10000, 784]`.
    pub test_images: Tensor,
    /// Test labels in `0..10`.
    pub test_labels: Vec<usize>,
    /// Mean of the `[0, 1]`-scaled training pixels.
    pub mean: f64,
    /// Standard deviation of the `[0, 1]`-scaled training pixels.
    pub std: f64,
}

fn images(idx: &Idx) -> Result<Tensor, IdxError> {
    match idx.dims[..] {
        [n, rows, cols] => {
            let data = idx.data.iter().map(|&p| f64::from(p) / 255.0).collect();
            Ok(Tensor::new(data, &[n, rows * cols]))
        }
        _ => Err(IdxError::Invalid(format!("expected 3-D image data, got dims {:?}", idx.dims))),
    }
}

fn labels(idx: &Idx, n_images: usize) -> Result<Vec<usize>, IdxError> {
    if idx.dims != [n_images] {
        return Err(IdxError::Invalid(format!(
            "expected {n_images} labels, got dims {:?}",
            idx.dims
        )));
    }
    idx.data
        .iter()
        .map(|&l| {
            if usize::from(l) < CLASSES {
                Ok(usize::from(l))
            } else {
                Err(IdxError::Invalid(format!("label {l} is not a digit")))
            }
        })
        .collect()
}

/// Population mean and standard deviation of all elements. A constant
/// tensor gets standard deviation 1 so that standardising it is harmless.
fn mean_std(t: &Tensor) -> (f64, f64) {
    let n = t.numel() as f64;
    let mean = t.sum_all() / n;
    let var = t.data().iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    let std = var.sqrt();
    (mean, if std > 0.0 { std } else { 1.0 })
}

impl Mnist {
    /// Builds the dataset from already parsed IDX files.
    ///
    /// # Errors
    ///
    /// Returns [`IdxError::Invalid`] if the files do not have MNIST's
    /// layout: 3-D image files, 1-D label files with one label per image,
    /// labels in `0..10`, and equal image sizes in both splits.
    pub fn from_idx(
        train_images: &Idx,
        train_labels: &Idx,
        test_images: &Idx,
        test_labels: &Idx,
    ) -> Result<Self, IdxError> {
        let train = images(train_images)?;
        let test = images(test_images)?;
        if train.shape()[1] != test.shape()[1] {
            return Err(IdxError::Invalid("train and test images differ in size".into()));
        }
        let train_labels = labels(train_labels, train.shape()[0])?;
        let test_labels = labels(test_labels, test.shape()[0])?;
        let (mean, std) = mean_std(&train);
        let standardise = |x: f64| (x - mean) / std;
        Ok(Self {
            train_images: train.map(standardise),
            train_labels,
            test_images: test.map(standardise),
            test_labels,
            mean,
            std,
        })
    }

    /// Loads the four standard MNIST files from `dir`.
    ///
    /// # Errors
    ///
    /// Returns an [`IdxError`] if a file is missing, malformed, or does not
    /// have MNIST's layout.
    pub fn load(dir: impl AsRef<Path>) -> Result<Self, IdxError> {
        let dir = dir.as_ref();
        Self::from_idx(
            &read_idx(dir.join("train-images-idx3-ubyte"))?,
            &read_idx(dir.join("train-labels-idx1-ubyte"))?,
            &read_idx(dir.join("t10k-images-idx3-ubyte"))?,
            &read_idx(dir.join("t10k-labels-idx1-ubyte"))?,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(n: usize, pixels: &[u8]) -> Idx {
        Idx { dims: vec![n, 1, pixels.len() / n], data: pixels.to_vec() }
    }

    fn lbl(ls: &[u8]) -> Idx {
        Idx { dims: vec![ls.len()], data: ls.to_vec() }
    }

    #[test]
    fn standardises_with_training_statistics() {
        let m = Mnist::from_idx(
            &img(2, &[0, 255, 0, 255]),
            &lbl(&[3, 9]),
            &img(1, &[255, 255]),
            &lbl(&[1]),
        )
        .unwrap();
        assert_eq!(m.train_images.shape(), &[2, 2]);
        assert_eq!((m.mean, m.std), (0.5, 0.5));
        assert_eq!(m.train_images.data(), &[-1.0, 1.0, -1.0, 1.0]);
        // The test set reuses the training statistics.
        assert_eq!(m.test_images.data(), &[1.0, 1.0]);
        assert_eq!((m.train_labels, m.test_labels), (vec![3, 9], vec![1]));
    }

    #[test]
    fn rejects_files_that_are_not_mnist_shaped() {
        let bad_label = Mnist::from_idx(&img(1, &[0]), &lbl(&[10]), &img(1, &[0]), &lbl(&[0]));
        assert!(matches!(bad_label, Err(IdxError::Invalid(_))));
        let count = Mnist::from_idx(&img(2, &[0, 0]), &lbl(&[1]), &img(1, &[0]), &lbl(&[0]));
        assert!(matches!(count, Err(IdxError::Invalid(_))));
        let flat = Idx { dims: vec![2], data: vec![0, 0] };
        let dims = Mnist::from_idx(&flat, &lbl(&[1, 2]), &img(1, &[0]), &lbl(&[0]));
        assert!(matches!(dims, Err(IdxError::Invalid(_))));
    }

    #[test]
    fn missing_directory_is_an_io_error() {
        assert!(matches!(Mnist::load("/nonexistent/mnist"), Err(IdxError::Io(_))));
    }

    /// Needs the real dataset: run `scripts/fetch_mnist.sh`, then
    /// `cargo test --release -- --ignored`.
    #[test]
    #[ignore = "needs MNIST in data/mnist (scripts/fetch_mnist.sh)"]
    fn loads_the_real_dataset() {
        let m = Mnist::load(concat!(env!("CARGO_MANIFEST_DIR"), "/data/mnist")).unwrap();
        assert_eq!(m.train_images.shape(), &[60_000, IMAGE_PIXELS]);
        assert_eq!(m.test_images.shape(), &[10_000, IMAGE_PIXELS]);
        // Well-known facts about MNIST.
        assert_eq!((m.train_labels[0], m.test_labels[0]), (5, 7));
        assert!((m.mean - 0.1307).abs() < 1e-4, "mean {}", m.mean);
        assert!((m.std - 0.3081).abs() < 1e-4, "std {}", m.std);
    }
}
