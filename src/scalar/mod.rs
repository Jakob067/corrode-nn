//! Scalar reverse-mode automatic differentiation.
//!
//! This is milestone 1: every value is a single `f64`. A [`Tape`] records each
//! operation as it is executed; calling [`Var::backward`] then sweeps the tape
//! in reverse and returns the gradient of the output with respect to every
//! recorded value.
//!
//! ```
//! use corrode_nn::scalar::Tape;
//!
//! let tape = Tape::new();
//! let x = tape.var(3.0);
//! let grads = x.backward();
//! assert_eq!(grads.wrt(x), 1.0);
//! ```
//!
//! See `docs/design.md` for why the graph is an index arena rather than a web
//! of `Rc<RefCell<_>>` nodes.

pub mod gradcheck;
pub(crate) mod ops;
mod tape;

pub use tape::{Grads, Tape, Var};
