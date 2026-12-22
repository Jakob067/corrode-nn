//! Datasets: small synthetic problems, MNIST and character-level text.

mod batches;
pub mod idx;
pub mod mnist;
pub mod text;

use crate::rng::Rng;

pub use batches::Batches;

/// Two interleaving half-circles ("two moons"), a classic toy problem that a
/// linear classifier cannot solve.
///
/// Returns `n_per_class` points per class: class 0 on the upper arc
/// `(cos θ, sin θ)` and class 1 on the lower arc `(1 − cos θ, 0.5 − sin θ)`
/// with `θ ~ U[0, π)`, each perturbed by isotropic Gaussian noise of standard
/// deviation `noise`. Points alternate between classes.
///
/// ```
/// use corrode_nn::datasets::two_moons;
/// use corrode_nn::rng::Rng;
///
/// let (xs, ys) = two_moons(50, 0.1, &mut Rng::new(0));
/// assert_eq!((xs.len(), ys.len()), (100, 100));
/// assert_eq!(ys.iter().filter(|&&y| y == 1.0).count(), 50);
/// ```
pub fn two_moons(n_per_class: usize, noise: f64, rng: &mut Rng) -> (Vec<[f64; 2]>, Vec<f64>) {
    let mut xs = Vec::with_capacity(2 * n_per_class);
    let mut ys = Vec::with_capacity(2 * n_per_class);
    for _ in 0..n_per_class {
        let t = rng.uniform_range(0.0, std::f64::consts::PI);
        xs.push([t.cos() + noise * rng.normal(), t.sin() + noise * rng.normal()]);
        ys.push(0.0);
        let t = rng.uniform_range(0.0, std::f64::consts::PI);
        xs.push([1.0 - t.cos() + noise * rng.normal(), 0.5 - t.sin() + noise * rng.normal()]);
        ys.push(1.0);
    }
    (xs, ys)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noiseless_points_lie_on_their_arcs() {
        let (xs, ys) = two_moons(20, 0.0, &mut Rng::new(1));
        for (x, &y) in xs.iter().zip(&ys) {
            let (cx, cy) = if y == 0.0 { (0.0, 0.0) } else { (1.0, 0.5) };
            let r = ((x[0] - cx).powi(2) + (x[1] - cy).powi(2)).sqrt();
            assert!((r - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn is_deterministic_for_a_seed() {
        assert_eq!(two_moons(10, 0.1, &mut Rng::new(4)), two_moons(10, 0.1, &mut Rng::new(4)));
    }
}
