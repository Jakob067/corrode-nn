//! Differentiable operations on [`Var`].
//!
//! Each operation computes its forward value eagerly and records an [`Op`]
//! on the tape; the matching backward rule lives in `tape.rs`.

use std::ops::{Add, Sub};

use super::Var;
use super::tape::Op;

impl<'t> Add for Var<'t> {
    type Output = Var<'t>;

    /// `a + b`; local derivatives `∂/∂a = 1`, `∂/∂b = 1`.
    fn add(self, rhs: Var<'t>) -> Var<'t> {
        self.assert_same_tape(rhs);
        self.tape.push(self.value() + rhs.value(), Op::Add(self.idx, rhs.idx))
    }
}

impl<'t> Sub for Var<'t> {
    type Output = Var<'t>;

    /// `a - b`; local derivatives `∂/∂a = 1`, `∂/∂b = -1`.
    fn sub(self, rhs: Var<'t>) -> Var<'t> {
        self.assert_same_tape(rhs);
        self.tape.push(self.value() - rhs.value(), Op::Sub(self.idx, rhs.idx))
    }
}

#[cfg(test)]
mod tests {
    use crate::scalar::Tape;
    use crate::scalar::gradcheck::assert_gradients;

    #[test]
    fn add_forward() {
        let t = Tape::new();
        assert_eq!((t.var(1.5) + t.var(2.25)).value(), 3.75);
    }

    #[test]
    fn add_gradcheck() {
        assert_gradients(|_, x| x[0] + x[1], &[0.7, -1.3]);
    }

    #[test]
    fn reusing_a_variable_accumulates_gradient() {
        let t = Tape::new();
        let x = t.var(3.0);
        let y = x + x + x;
        assert_eq!(y.backward().wrt(x), 3.0);
    }

    #[test]
    #[should_panic(expected = "different tapes")]
    fn mixing_tapes_panics() {
        let t1 = Tape::new();
        let t2 = Tape::new();
        let _ = t1.var(1.0) + t2.var(2.0);
    }

    #[test]
    fn sub_forward() {
        let t = Tape::new();
        assert_eq!((t.var(1.5) - t.var(2.25)).value(), -0.75);
    }

    #[test]
    fn sub_gradcheck() {
        assert_gradients(|_, x| x[0] - x[1], &[0.7, -1.3]);
    }

    #[test]
    fn self_subtraction_has_zero_gradient() {
        let t = Tape::new();
        let x = t.var(3.0);
        assert_eq!((x - x).backward().wrt(x), 0.0);
    }
}
