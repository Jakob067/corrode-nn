//! Neural-network building blocks on top of [`crate::scalar`] autograd.
//!
//! Parameters are plain `f64`s owned by the model. For each training step the
//! model binds its parameters to a fresh [`Tape`](crate::scalar::Tape) as
//! leaf variables, runs the forward pass, and reads the gradients back by
//! index after [`backward`](crate::scalar::Var::backward).

pub mod init;
pub mod linear;
pub mod loss;
pub mod metrics;
pub mod mlp;
pub mod optim;
pub mod sequential;
