//! Parameter update rules.
//!
//! [`sgd_step`] and [`sgd_step_tensors`] are stateless gradient descent.
//! [`Sgd`] (with momentum) and [`Adam`] keep per-parameter state between
//! steps and share the [`Optimizer`] trait. The update rules are derived in
//! `docs/design.md` §6.

use crate::tensor::Tensor;

/// One step of plain gradient descent: `θ ← θ − lr · ∇θ`.
///
/// ```
/// use corrode_nn::nn::optim::sgd_step;
///
/// let mut params = [1.0, -2.0];
/// sgd_step(&mut params, &[0.5, -1.0], 0.1);
/// assert_eq!(params, [0.95, -1.9]);
/// ```
///
/// # Panics
///
/// Panics if `params` and `grads` differ in length.
pub fn sgd_step(params: &mut [f64], grads: &[f64], lr: f64) {
    assert_eq!(params.len(), grads.len(), "one gradient per parameter");
    for (p, g) in params.iter_mut().zip(grads) {
        *p -= lr * g;
    }
}

/// [`sgd_step`] applied to every tensor parameter, e.g. from
/// `Sequential::params_mut`.
///
/// # Panics
///
/// Panics if the counts or shapes of `params` and `grads` differ.
pub fn sgd_step_tensors(params: &mut [&mut Tensor], grads: &[Tensor], lr: f64) {
    assert_eq!(params.len(), grads.len(), "one gradient per parameter");
    for (p, g) in params.iter_mut().zip(grads) {
        assert_eq!(p.shape(), g.shape(), "gradient shape must match its parameter");
        sgd_step(p.data_mut(), g.data(), lr);
    }
}

/// An update rule that may keep state (such as momentum) between steps.
///
/// The state is matched to parameters by position, so every call must pass
/// the same parameters in the same order.
pub trait Optimizer {
    /// Updates `params` in place from their gradients.
    ///
    /// # Panics
    ///
    /// Panics if the counts or shapes of `params` and `grads` differ, or if
    /// they changed since the first step.
    fn step(&mut self, params: &mut [&mut Tensor], grads: &[Tensor]);

    /// The current learning rate.
    fn learning_rate(&self) -> f64;

    /// Changes the learning rate, for schedules.
    fn set_learning_rate(&mut self, lr: f64);
}

/// Checks a step's inputs, and creates zeroed `state` on the first step.
fn prepare(state: &mut Vec<Tensor>, params: &[&mut Tensor], grads: &[Tensor]) {
    assert_eq!(params.len(), grads.len(), "one gradient per parameter");
    if state.is_empty() {
        state.extend(params.iter().map(|p| Tensor::zeros(p.shape())));
    }
    assert_eq!(state.len(), params.len(), "the number of parameters changed between steps");
    for ((p, g), s) in params.iter().zip(grads).zip(state.iter()) {
        assert_eq!(p.shape(), g.shape(), "gradient shape must match its parameter");
        assert_eq!(p.shape(), s.shape(), "a parameter changed shape between steps");
    }
}

/// Stochastic gradient descent with classical (heavy-ball) momentum:
///
/// ```text
/// v ← μ·v + g
/// θ ← θ − lr·v
/// ```
///
/// This is PyTorch's convention: `lr` scales the whole velocity, so under a
/// constant gradient the step grows to `lr / (1 − μ)` times the gradient.
/// With `μ = 0` it is exactly [`sgd_step`].
///
/// ```
/// use corrode_nn::nn::optim::{Optimizer, Sgd};
/// use corrode_nn::tensor::Tensor;
///
/// let mut x = Tensor::scalar(1.0);
/// let mut opt = Sgd::new(0.1, 0.5);
/// opt.step(&mut [&mut x], &[Tensor::scalar(1.0)]); // v = 1
/// opt.step(&mut [&mut x], &[Tensor::scalar(1.0)]); // v = 1.5
/// assert!((x.item() - 0.75).abs() < 1e-12);
/// ```
#[derive(Debug, Clone)]
pub struct Sgd {
    lr: f64,
    momentum: f64,
    velocity: Vec<Tensor>,
}

impl Sgd {
    /// SGD with learning rate `lr` and momentum coefficient `momentum`.
    ///
    /// # Panics
    ///
    /// Panics unless `0 ≤ momentum < 1`.
    pub fn new(lr: f64, momentum: f64) -> Self {
        assert!((0.0..1.0).contains(&momentum), "momentum must be in [0, 1), got {momentum}");
        Self { lr, momentum, velocity: Vec::new() }
    }
}

impl Optimizer for Sgd {
    fn step(&mut self, params: &mut [&mut Tensor], grads: &[Tensor]) {
        prepare(&mut self.velocity, params, grads);
        for ((p, g), v) in params.iter_mut().zip(grads).zip(&mut self.velocity) {
            for ((p, &g), v) in p.data_mut().iter_mut().zip(g.data()).zip(v.data_mut()) {
                *v = self.momentum * *v + g;
                *p -= self.lr * *v;
            }
        }
    }

    fn learning_rate(&self) -> f64 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.lr = lr;
    }
}

/// Adam (Kingma & Ba, 2015), optionally with decoupled weight decay (`AdamW`,
/// Loshchilov & Hutter, 2019).
///
/// ```text
/// m ← β₁·m + (1 − β₁)·g          v ← β₂·v + (1 − β₂)·g²
/// θ ← θ − lr·wd·θ − lr · m̂ / (√v̂ + ε)
/// m̂ = m / (1 − β₁ᵗ)              v̂ = v / (1 − β₂ᵗ)
/// ```
///
/// ```
/// use corrode_nn::nn::optim::{Adam, Optimizer};
/// use corrode_nn::tensor::Tensor;
///
/// // The first step has size lr whatever the gradient's scale.
/// let mut x = Tensor::new(vec![0.0, 0.0], &[2]);
/// Adam::new(0.01).step(&mut [&mut x], &[Tensor::new(vec![1000.0, -0.001], &[2])]);
/// assert!(x.approx_eq(&Tensor::new(vec![-0.01, 0.01], &[2]), 1e-6));
/// ```
#[derive(Debug, Clone)]
pub struct Adam {
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    /// Number of steps taken, for bias correction.
    t: i32,
    m: Vec<Tensor>,
    v: Vec<Tensor>,
}

impl Adam {
    /// Adam with the paper's defaults: `β₁ = 0.9`, `β₂ = 0.999`, `ε = 1e-8`,
    /// and no weight decay.
    pub fn new(lr: f64) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            t: 0,
            m: Vec::new(),
            v: Vec::new(),
        }
    }

    /// Sets the decay rates of the first and second moment averages.
    ///
    /// # Panics
    ///
    /// Panics unless both are in `[0, 1)`.
    #[must_use]
    pub fn betas(mut self, beta1: f64, beta2: f64) -> Self {
        for b in [beta1, beta2] {
            assert!((0.0..1.0).contains(&b), "betas must be in [0, 1), got {b}");
        }
        (self.beta1, self.beta2) = (beta1, beta2);
        self
    }

    /// Sets decoupled weight decay, applied to every parameter with two or
    /// more axes. Biases and normalisation gains (0-d and 1-d) are left
    /// alone, as is usual: shrinking them does not limit model complexity.
    #[must_use]
    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }
}

impl Optimizer for Adam {
    fn step(&mut self, params: &mut [&mut Tensor], grads: &[Tensor]) {
        prepare(&mut self.m, params, grads);
        prepare(&mut self.v, params, grads);
        self.t = self.t.saturating_add(1);
        let (b1, b2) = (self.beta1, self.beta2);
        let c1 = 1.0 - b1.powi(self.t);
        let c2 = 1.0 - b2.powi(self.t);
        for (((p, g), m), v) in params.iter_mut().zip(grads).zip(&mut self.m).zip(&mut self.v) {
            let shrink = if p.ndim() >= 2 { 1.0 - self.lr * self.weight_decay } else { 1.0 };
            let moments = m.data_mut().iter_mut().zip(v.data_mut());
            for ((p, &g), (m, v)) in p.data_mut().iter_mut().zip(g.data()).zip(moments) {
                *m = b1 * *m + (1.0 - b1) * g;
                *v = b2 * *v + (1.0 - b2) * g * g;
                *p = shrink * *p - self.lr * (*m / c1) / ((*v / c2).sqrt() + self.eps);
            }
        }
    }

    fn learning_rate(&self) -> f64 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.lr = lr;
    }
}

/// Scales all gradients together so that their joint L2 norm is at most
/// `max_norm`, and returns the norm before clipping.
///
/// One common factor keeps the update direction; clipping each element
/// separately would not.
///
/// ```
/// use corrode_nn::nn::optim::clip_grad_norm;
/// use corrode_nn::tensor::Tensor;
///
/// let mut g = [Tensor::scalar(3.0), Tensor::scalar(4.0)];
/// assert_eq!(clip_grad_norm(&mut g, 1.0), 5.0);
/// assert!((g[0].item() - 0.6).abs() < 1e-12);
/// ```
pub fn clip_grad_norm(grads: &mut [Tensor], max_norm: f64) -> f64 {
    let norm = grads.iter().flat_map(Tensor::data).map(|x| x * x).sum::<f64>().sqrt();
    if norm > max_norm {
        let scale = max_norm / norm;
        for x in grads.iter_mut().flat_map(Tensor::data_mut) {
            *x *= scale;
        }
    }
    norm
}

/// Learning rate at `step` for linear warm-up over `warmup` steps, then half
/// a cosine from `max_lr` down to a tenth of it at step `total`.
///
/// ```
/// use corrode_nn::nn::optim::warmup_cosine;
///
/// assert_eq!(warmup_cosine(0, 10, 100, 1.0), 0.1);
/// assert_eq!(warmup_cosine(10, 10, 100, 1.0), 1.0);
/// assert!((warmup_cosine(100, 10, 100, 1.0) - 0.1).abs() < 1e-12);
/// ```
pub fn warmup_cosine(step: usize, warmup: usize, total: usize, max_lr: f64) -> f64 {
    if step < warmup {
        return max_lr * (step + 1) as f64 / warmup as f64;
    }
    let progress = (step - warmup) as f64 / total.saturating_sub(warmup).max(1) as f64;
    let cosine = f64::midpoint(1.0, (std::f64::consts::PI * progress.min(1.0)).cos());
    max_lr * (0.1 + 0.9 * cosine)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// `f(x) = ½ Σ cᵢ xᵢ²` with curvatures 1 and 100, whose gradient is
    /// `c ⊙ x`: a long narrow valley. Returns the final distance to 0.
    fn descend(opt: &mut dyn Optimizer, steps: usize) -> f64 {
        let curvature = Tensor::new(vec![1.0, 100.0], &[2]);
        let mut x = Tensor::new(vec![1.0, 1.0], &[2]);
        for _ in 0..steps {
            let g = x.zip_with(&curvature, |x, c| c * x);
            opt.step(&mut [&mut x], &[g]);
        }
        x.data().iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    #[test]
    fn zero_momentum_is_plain_sgd() {
        let mut rng = Rng::new(0);
        let start = Tensor::randn(&[3, 2], &mut rng);
        let (mut a, mut b) = (start.clone(), start);
        let mut opt = Sgd::new(0.1, 0.0);
        for _ in 0..3 {
            let g = [Tensor::randn(&[3, 2], &mut rng)];
            opt.step(&mut [&mut a], &g);
            sgd_step_tensors(&mut [&mut b], &g, 0.1);
        }
        assert_eq!(a, b);
    }

    #[test]
    fn momentum_speeds_up_a_narrow_valley() {
        // lr 0.01 = 1/100 is about the largest that suits the steep axis, so
        // plain SGD crawls along the flat one: 0.99^300 ≈ 0.05.
        let plain = descend(&mut Sgd::new(0.01, 0.0), 300);
        let heavy = descend(&mut Sgd::new(0.01, 0.9), 300);
        assert!((plain - 0.99_f64.powi(300)).abs() < 1e-9, "plain {plain}");
        assert!(heavy < 1e-4, "momentum {heavy}");
    }

    #[test]
    fn adam_matches_the_textbook_formulas() {
        let (lr, b1, b2, eps, wd) = (0.02, 0.8, 0.95, 1e-8, 0.1);
        let grads = [0.5, -1.5, 0.25, 3.0];
        let mut p = Tensor::new(vec![2.0], &[1, 1]);
        let mut opt = Adam::new(lr).betas(b1, b2).weight_decay(wd);
        let mut want = 2.0;
        for t in 0..grads.len() {
            opt.step(&mut [&mut p], &[Tensor::new(vec![grads[t]], &[1, 1])]);
            // Unrolled bias-corrected averages: Σ (1−β) β^(t−s) g_s / (1−β^(t+1)).
            let avg = |b: f64, f: &dyn Fn(f64) -> f64| {
                let num: f64 =
                    (0..=t).map(|s| (1.0 - b) * b.powf((t - s) as f64) * f(grads[s])).sum();
                num / (1.0 - b.powf((t + 1) as f64))
            };
            want -= lr * wd * want;
            want -= lr * avg(b1, &|g| g) / (avg(b2, &|g| g * g).sqrt() + eps);
            assert!((p.item() - want).abs() < 1e-12, "step {t}: {} vs {want}", p.item());
        }
    }

    #[test]
    fn adam_ignores_gradient_scale() {
        let run = |scale: f64| {
            let mut x = Tensor::scalar(1.0);
            let mut opt = Adam::new(0.05);
            for _ in 0..20 {
                let g = x.map(|v| scale * v);
                opt.step(&mut [&mut x], &[g]);
            }
            x.item()
        };
        assert!((run(1.0) - run(1000.0)).abs() < 1e-6);
    }

    #[test]
    fn adam_converges_in_a_narrow_valley() {
        assert!(descend(&mut Adam::new(0.05), 1000) < 1e-3);
    }

    #[test]
    fn weight_decay_skips_vectors() {
        let mut w = Tensor::full(&[2, 2], 1.0);
        let mut b = Tensor::full(&[2], 1.0);
        let zero = [Tensor::zeros(&[2, 2]), Tensor::zeros(&[2])];
        Adam::new(0.1).weight_decay(0.5).step(&mut [&mut w, &mut b], &zero);
        assert!(w.approx_eq(&Tensor::full(&[2, 2], 0.95), 1e-12));
        assert_eq!(b, Tensor::full(&[2], 1.0));
    }

    #[test]
    fn learning_rate_can_be_scheduled() {
        let mut x = Tensor::scalar(0.0);
        let mut opt = Sgd::new(1.0, 0.0);
        opt.set_learning_rate(0.25);
        opt.step(&mut [&mut x], &[Tensor::scalar(1.0)]);
        assert_eq!((opt.learning_rate(), x.item()), (0.25, -0.25));
    }

    #[test]
    fn small_gradients_are_not_clipped() {
        let mut g = [Tensor::new(vec![0.3, 0.4], &[2])];
        assert_eq!(clip_grad_norm(&mut g, 1.0), 0.5);
        assert_eq!(g[0].data(), &[0.3, 0.4]);
    }

    #[test]
    #[should_panic(expected = "number of parameters changed")]
    fn state_is_tied_to_the_parameters() {
        let (mut a, mut b) = (Tensor::scalar(0.0), Tensor::scalar(0.0));
        let g = [Tensor::scalar(1.0), Tensor::scalar(1.0)];
        let mut opt = Sgd::new(0.1, 0.9);
        opt.step(&mut [&mut a, &mut b], &g);
        opt.step(&mut [&mut a], &g[..1]);
    }
}
