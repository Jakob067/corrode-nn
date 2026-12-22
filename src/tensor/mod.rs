//! N-dimensional tensors and reverse-mode autograd over them (milestone 2).
//!
//! [`Tensor`] is a plain value type: contiguous, row-major `f64` storage plus
//! a shape. Shape arithmetic lives in [`shape`].
//!
//! See `docs/design.md`, section 4, for the storage decisions and the
//! derivation of every backward rule.

mod data;
mod gemm;
pub mod gradcheck;
mod ops;
pub mod shape;
mod tape;

pub use data::Tensor;
pub use tape::{Grads, Tape, Var};
