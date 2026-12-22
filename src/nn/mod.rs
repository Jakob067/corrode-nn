//! Neural-network building blocks on top of the autograd engines.
//!
//! [`mlp`] and [`loss`] use [`crate::scalar`]; [`linear`], [`sequential`] and
//! [`transformer`] use [`crate::tensor`].
//!
//! Parameters are plain numbers owned by the model. For each training step the
//! model binds its parameters to a fresh tape as leaf variables, runs the
//! forward pass, and reads the gradients back by handle after `backward`.

pub mod init;
pub mod linear;
pub mod loss;
pub mod metrics;
pub mod mlp;
pub mod optim;
pub mod sequential;
pub mod transformer;
