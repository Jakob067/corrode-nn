use std::cell::RefCell;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use super::ops::stable_sigmoid;

/// Source of unique tape ids, used to catch `Grads` being queried with a
/// `Var` from a different tape.
static NEXT_TAPE_ID: AtomicU64 = AtomicU64::new(0);

/// The operation that produced a node, with its parents given as tape indices.
///
/// Parents always have a smaller index than the node itself, which is what
/// makes reverse index order a valid reverse topological order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Op {
    /// An input or constant; has no parents.
    Leaf,
    /// `a + b`
    Add(usize, usize),
    /// `a - b`
    Sub(usize, usize),
    /// `a * b`
    Mul(usize, usize),
    /// `a / b`
    Div(usize, usize),
    /// `-a`
    Neg(usize),
    /// `a^p` for a constant exponent `p`
    Powf(usize, f64),
    /// `e^a`
    Exp(usize),
    /// natural logarithm of `a`
    Ln(usize),
    /// `tanh(a)`
    Tanh(usize),
    /// `max(a, 0)`
    Relu(usize),
    /// logistic sigmoid `1 / (1 + e^-a)`
    Sigmoid(usize),
    /// `ln(1 + e^a)`
    Softplus(usize),
}

/// One recorded operation: its forward value and how it was produced.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Node {
    pub(crate) value: f64,
    pub(crate) op: Op,
}

/// A recording of a scalar computation.
///
/// Create inputs with [`Tape::var`], combine them with arithmetic operators and
/// the methods on [`Var`], then call [`Var::backward`] on the result.
///
/// ```
/// use corrode_nn::scalar::Tape;
///
/// let tape = Tape::new();
/// let a = tape.var(1.5);
/// assert_eq!(a.value(), 1.5);
/// assert_eq!(tape.len(), 1);
/// ```
pub struct Tape {
    id: u64,
    nodes: RefCell<Vec<Node>>,
}

impl Tape {
    /// Creates an empty tape.
    pub fn new() -> Self {
        Self { id: NEXT_TAPE_ID.fetch_add(1, Ordering::Relaxed), nodes: RefCell::new(Vec::new()) }
    }

    /// Records a new input (leaf) value and returns a handle to it.
    pub fn var(&self, value: f64) -> Var<'_> {
        self.push(value, Op::Leaf)
    }

    /// Sums any number of variables; an empty input gives a constant 0.
    ///
    /// ```
    /// use corrode_nn::scalar::Tape;
    ///
    /// let t = Tape::new();
    /// let xs = [t.var(1.0), t.var(2.0), t.var(3.0)];
    /// let s = t.sum(xs);
    /// assert_eq!(s.value(), 6.0);
    /// assert_eq!(s.backward().wrt(xs[1]), 1.0);
    /// ```
    pub fn sum<'t, I>(&'t self, vars: I) -> Var<'t>
    where
        I: IntoIterator<Item = Var<'t>>,
    {
        let mut it = vars.into_iter();
        match it.next() {
            Some(first) => it.fold(first, |acc, v| acc + v),
            None => self.var(0.0),
        }
    }

    /// Number of nodes recorded so far.
    pub fn len(&self) -> usize {
        self.nodes.borrow().len()
    }

    /// Returns `true` if nothing has been recorded yet.
    pub fn is_empty(&self) -> bool {
        self.nodes.borrow().is_empty()
    }

    /// Appends a node and returns its handle.
    pub(crate) fn push(&self, value: f64, op: Op) -> Var<'_> {
        let mut nodes = self.nodes.borrow_mut();
        let idx = nodes.len();
        nodes.push(Node { value, op });
        Var { tape: self, idx }
    }

    pub(crate) fn value_at(&self, idx: usize) -> f64 {
        self.nodes.borrow()[idx].value
    }

    /// Reverse sweep: gradient of node `out` with respect to every node at or
    /// before it.
    fn backward_from(&self, out: usize) -> Grads {
        let nodes = self.nodes.borrow();
        let mut grads = vec![0.0; out + 1];
        grads[out] = 1.0;
        for i in (0..=out).rev() {
            let g = grads[i];
            // A zero upstream gradient contributes nothing. Skipping it also
            // avoids 0 * inf = NaN from nodes that do not influence `out`
            // (see docs/design.md).
            if g == 0.0 {
                continue;
            }
            let node = nodes[i];
            match node.op {
                Op::Leaf => {}
                Op::Add(a, b) => {
                    grads[a] += g;
                    grads[b] += g;
                }
                Op::Sub(a, b) => {
                    grads[a] += g;
                    grads[b] -= g;
                }
                Op::Mul(a, b) => {
                    let (va, vb) = (nodes[a].value, nodes[b].value);
                    grads[a] += g * vb;
                    grads[b] += g * va;
                }
                Op::Div(a, b) => {
                    // d(a/b)/db = -a/b² = -out/b, reusing the forward value.
                    let vb = nodes[b].value;
                    grads[a] += g / vb;
                    grads[b] -= g * node.value / vb;
                }
                Op::Neg(a) => grads[a] -= g,
                Op::Powf(a, p) => grads[a] += g * p * nodes[a].value.powf(p - 1.0),
                Op::Exp(a) => grads[a] += g * node.value,
                Op::Ln(a) => grads[a] += g / nodes[a].value,
                Op::Tanh(a) => grads[a] += g * (1.0 - node.value * node.value),
                Op::Relu(a) => {
                    if nodes[a].value > 0.0 {
                        grads[a] += g;
                    }
                }
                Op::Sigmoid(a) => grads[a] += g * node.value * (1.0 - node.value),
                Op::Softplus(a) => grads[a] += g * stable_sigmoid(nodes[a].value),
            }
        }
        Grads { tape_id: self.id, grads }
    }
}

impl Default for Tape {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for Tape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tape").field("id", &self.id).field("nodes", &self.nodes.borrow()).finish()
    }
}

/// A handle to a value recorded on a [`Tape`].
///
/// `Var` is `Copy`: it is just a reference to the tape plus an index, so it
/// can be used freely in expressions like `x * x + x`.
#[derive(Clone, Copy)]
#[must_use = "a Var that is never used is a dead node on the tape"]
pub struct Var<'t> {
    pub(crate) tape: &'t Tape,
    pub(crate) idx: usize,
}

impl<'t> Var<'t> {
    /// The forward value of this variable.
    pub fn value(self) -> f64 {
        self.tape.value_at(self.idx)
    }

    /// Position of this variable on its tape.
    pub fn index(self) -> usize {
        self.idx
    }

    /// The tape this variable is recorded on.
    pub fn tape(self) -> &'t Tape {
        self.tape
    }

    /// Computes the gradient of `self` with respect to every variable
    /// recorded before it.
    ///
    /// ```
    /// use corrode_nn::scalar::Tape;
    ///
    /// let tape = Tape::new();
    /// let x = tape.var(2.0);
    /// let unrelated = tape.var(5.0);
    /// let grads = x.backward();
    /// assert_eq!(grads.wrt(x), 1.0);
    /// assert_eq!(grads.wrt(unrelated), 0.0);
    /// ```
    pub fn backward(self) -> Grads {
        self.tape.backward_from(self.idx)
    }

    /// Panics unless `self` and `other` live on the same tape.
    pub(crate) fn assert_same_tape(self, other: Var<'_>) {
        assert!(
            std::ptr::eq(self.tape, other.tape),
            "cannot combine variables recorded on different tapes"
        );
    }
}

impl fmt::Debug for Var<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Var").field("idx", &self.idx).field("value", &self.value()).finish()
    }
}

/// Gradients produced by [`Var::backward`].
#[derive(Debug, Clone, PartialEq)]
pub struct Grads {
    tape_id: u64,
    grads: Vec<f64>,
}

impl Grads {
    /// The gradient of the differentiated output with respect to `v`.
    ///
    /// Variables recorded *after* the output cannot influence it and get 0.
    ///
    /// # Panics
    ///
    /// Panics if `v` was recorded on a different tape.
    pub fn wrt(&self, v: Var<'_>) -> f64 {
        assert_eq!(self.tape_id, v.tape.id, "variable belongs to a different tape");
        self.grads.get(v.idx).copied().unwrap_or(0.0)
    }

    /// All gradients, indexed by tape position.
    pub fn as_slice(&self) -> &[f64] {
        &self.grads
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaves_record_values_in_order() {
        let tape = Tape::new();
        assert!(tape.is_empty());
        let a = tape.var(1.0);
        let b = tape.var(-2.0);
        assert_eq!((a.index(), b.index()), (0, 1));
        assert_eq!((a.value(), b.value()), (1.0, -2.0));
        assert_eq!(tape.len(), 2);
    }

    #[test]
    fn gradient_of_a_leaf_wrt_itself_is_one() {
        let tape = Tape::new();
        let x = tape.var(42.0);
        assert_eq!(x.backward().wrt(x), 1.0);
    }

    #[test]
    fn later_variables_get_zero_gradient() {
        let tape = Tape::new();
        let x = tape.var(1.0);
        let later = tape.var(2.0);
        assert_eq!(x.backward().wrt(later), 0.0);
    }

    #[test]
    #[should_panic(expected = "different tape")]
    fn grads_reject_variables_from_other_tapes() {
        let t1 = Tape::new();
        let t2 = Tape::new();
        let x = t1.var(1.0);
        let y = t2.var(1.0);
        let _ = x.backward().wrt(y);
    }

    #[test]
    fn sum_of_nothing_is_zero() {
        let tape = Tape::new();
        assert_eq!(tape.sum(std::iter::empty()).value(), 0.0);
    }
}
