//! Cross-check: the tensor engine and the scalar engine must agree.
//!
//! Both compute the same MLP regression loss with the same weights. The
//! scalar engine works one multiply-add at a time and the tensor engine uses
//! matmul, broadcasting and reductions. Agreement in the loss and in every
//! parameter gradient (to round-off) is strong evidence that the tensor
//! backward rules are right.

use corrode_nn::nn::loss::mse;
use corrode_nn::nn::mlp::{Activation, Mlp};
use corrode_nn::rng::Rng;
use corrode_nn::scalar;
use corrode_nn::tensor::{self, Tensor};

const SIZES: [usize; 4] = [3, 5, 4, 1];
const BATCH: usize = 6;

/// Splits the MLP's flat parameter buffer into per-layer `(W [out, in], b [out])`.
fn layers(params: &[f64]) -> Vec<(Tensor, Tensor)> {
    let mut off = 0;
    SIZES
        .windows(2)
        .map(|w| {
            let (i, o) = (w[0], w[1]);
            let wt = Tensor::new(params[off..off + o * i].to_vec(), &[o, i]);
            off += o * i;
            let b = Tensor::new(params[off..off + o].to_vec(), &[o]);
            off += o;
            (wt, b)
        })
        .collect()
}

#[test]
fn mlp_loss_and_gradients_agree_between_engines() {
    let mut rng = Rng::new(2024);
    let mlp = Mlp::new(&SIZES, Activation::Tanh, &mut rng);
    let x = Tensor::randn(&[BATCH, SIZES[0]], &mut rng);
    let y = Tensor::randn(&[BATCH, 1], &mut rng);

    // Scalar engine, one sample at a time.
    let st = scalar::Tape::new();
    let sp = mlp.bind(&st);
    let preds: Vec<_> = x
        .data()
        .chunks_exact(SIZES[0])
        .map(|row| {
            let xv: Vec<_> = row.iter().map(|&v| st.var(v)).collect();
            mlp.forward(&sp, &xv)[0]
        })
        .collect();
    let s_loss = mse(&st, &preds, y.data());
    let s_grads = s_loss.backward();
    let s_grad: Vec<f64> = sp.iter().map(|&p| s_grads.wrt(p)).collect();

    // Tensor engine, whole batch at once: h = tanh(h·Wᵀ + b).
    let tt = tensor::Tape::new();
    let params: Vec<_> =
        layers(mlp.params()).into_iter().map(|(w, b)| (tt.var(w), tt.var(b))).collect();
    let mut h = tt.var(x);
    for (l, &(w, b)) in params.iter().enumerate() {
        h = h.matmul(w.transpose()) + b;
        if l + 1 < params.len() {
            h = h.tanh();
        }
    }
    let diff = h - tt.var(y);
    let t_loss = (diff * diff).mean();
    let t_grads = t_loss.backward();
    let t_grad: Vec<f64> = params
        .iter()
        .flat_map(|&(w, b)| {
            let mut g = t_grads.wrt(w).into_data();
            g.extend(t_grads.wrt(b).into_data());
            g
        })
        .collect();

    assert!((s_loss.value() - t_loss.item()).abs() < 1e-12);
    assert_eq!(s_grad.len(), t_grad.len());
    for (k, (s, t)) in s_grad.iter().zip(&t_grad).enumerate() {
        assert!((s - t).abs() < 1e-12, "param {k}: scalar {s} vs tensor {t}");
    }
}
