//! # corrode-nn
//!
//! A neural network library built from scratch: tensors, reverse-mode
//! automatic differentiation and training, without any ML framework
//! underneath.
//!
//! The crate is built up in milestones (see the README). Every differentiable
//! operation has a hand-written forward and backward pass, and every backward
//! pass is verified against central finite differences.

pub mod datasets;
pub mod nn;
pub mod rng;
pub mod scalar;
pub mod tensor;

/// Compiles and runs the Rust code blocks in README.md as doctests, so the
/// examples there cannot silently go stale.
#[doc = include_str!("../README.md")]
#[cfg(doctest)]
pub struct ReadmeDoctests;
