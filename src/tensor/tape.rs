use std::cell::RefCell;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use super::Tensor;
use super::ops::{log_softmax_backward, softmax_backward};

static NEXT_TAPE_ID: AtomicU64 = AtomicU64::new(0);

/// The operation that produced a node; parents are tape indices.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Op {
    /// An input or constant.
    Leaf,
    /// Sum of all elements, giving a 0-d tensor.
    Sum(usize),
    /// `a + b` with broadcasting.
    Add(usize, usize),
    /// `a * b` (elementwise) with broadcasting.
    Mul(usize, usize),
    /// `a - b` with broadcasting.
    Sub(usize, usize),
    /// `a / b` (elementwise) with broadcasting.
    Div(usize, usize),
    /// `-a`
    Neg(usize),
    /// `e^a`
    Exp(usize),
    /// natural log of `a`
    Ln(usize),
    /// `tanh(a)`
    Tanh(usize),
    /// `max(a, 0)`
    Relu(usize),
    /// logistic sigmoid
    Sigmoid(usize),
    /// `a^p` for a constant exponent.
    Powf(usize, f64),
    /// Sum along one axis (with or without keeping it).
    SumAxis(usize, usize),
    /// Same elements, new shape.
    Reshape(usize),
    /// Swap of the last two axes.
    Transpose(usize),
    /// Axes reordered; see [`Tensor::permute`].
    Permute(usize, Vec<usize>),
    /// Rows chosen by index along the first axis.
    SelectRows(usize, Vec<usize>),
    /// Matrix product, possibly batched.
    MatMul(usize, usize),
    /// Log-softmax along the last axis.
    LogSoftmax(usize),
    /// Softmax along the last axis.
    Softmax(usize),
    /// One entry per row of a 2-D tensor, chosen by column index.
    Pick(usize, Vec<usize>),
}

impl Op {
    /// Whether any parent satisfies `f`; `false` for leaves.
    fn any_parent(&self, f: impl Fn(usize) -> bool) -> bool {
        match self {
            Op::Leaf => false,
            Op::Add(a, b) | Op::Mul(a, b) | Op::Sub(a, b) | Op::Div(a, b) | Op::MatMul(a, b) => {
                f(*a) || f(*b)
            }
            Op::Sum(a)
            | Op::Neg(a)
            | Op::Exp(a)
            | Op::Ln(a)
            | Op::Tanh(a)
            | Op::Relu(a)
            | Op::Sigmoid(a)
            | Op::Powf(a, _)
            | Op::SumAxis(a, _)
            | Op::Reshape(a)
            | Op::Transpose(a)
            | Op::Permute(a, _)
            | Op::SelectRows(a, _)
            | Op::LogSoftmax(a)
            | Op::Softmax(a)
            | Op::Pick(a, _) => f(*a),
        }
    }
}

/// One recorded operation: its forward value and how it was produced.
#[derive(Debug, Clone)]
pub(crate) struct Node {
    pub(crate) value: Tensor,
    pub(crate) op: Op,
    /// Whether any non-constant leaf influences this node.
    needs_grad: bool,
}

/// The gradient slots of a backward sweep in progress.
struct Slots<'a> {
    nodes: &'a [Node],
    grads: Vec<Option<Tensor>>,
}

impl Slots<'_> {
    /// Adds `g()` into the gradient of node `idx`, allocating it on first
    /// use. For constants `g` is not even computed.
    fn add(&mut self, idx: usize, g: impl FnOnce() -> Tensor) {
        if !self.nodes[idx].needs_grad {
            return;
        }
        match &mut self.grads[idx] {
            Some(acc) => acc.accumulate(&g()),
            slot @ None => *slot = Some(g()),
        }
    }
}

/// A recording of a tensor computation (define-by-run).
///
/// Same design as [`crate::scalar::Tape`]: nodes are appended in creation
/// order, so one reverse sweep visits them in reverse topological order.
///
/// ```
/// use corrode_nn::tensor::{Tape, Tensor};
///
/// let tape = Tape::new();
/// let x = tape.var(Tensor::new(vec![1.0, 2.0], &[2]));
/// assert_eq!(x.shape(), vec![2]);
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

    /// Records an input (leaf) tensor that gradients flow to.
    pub fn var(&self, value: Tensor) -> Var<'_> {
        self.record(value, Op::Leaf, true)
    }

    /// Records a tensor that no gradient is needed for, such as a batch of
    /// training data. The backward pass skips every node that depends on
    /// constants only, which for an MLP's input saves a full matmul.
    ///
    /// ```
    /// use corrode_nn::tensor::{Tape, Tensor};
    ///
    /// let tape = Tape::new();
    /// let x = tape.constant(Tensor::scalar(3.0));
    /// let w = tape.scalar(2.0);
    /// assert_eq!((w * x).backward().wrt(w).item(), 3.0);
    /// ```
    pub fn constant(&self, value: Tensor) -> Var<'_> {
        self.record(value, Op::Leaf, false)
    }

    /// Records a 0-dimensional input; shorthand for [`Tape::var`].
    pub fn scalar(&self, value: f64) -> Var<'_> {
        self.var(Tensor::scalar(value))
    }

    /// Number of recorded nodes.
    pub fn len(&self) -> usize {
        self.nodes.borrow().len()
    }

    /// Returns `true` if nothing has been recorded.
    pub fn is_empty(&self) -> bool {
        self.nodes.borrow().is_empty()
    }

    pub(crate) fn push(&self, value: Tensor, op: Op) -> Var<'_> {
        let needs_grad = op.any_parent(|p| self.nodes.borrow()[p].needs_grad);
        self.record(value, op, needs_grad)
    }

    fn record(&self, value: Tensor, op: Op, needs_grad: bool) -> Var<'_> {
        let mut nodes = self.nodes.borrow_mut();
        let idx = nodes.len();
        nodes.push(Node { value, op, needs_grad });
        Var { tape: self, idx }
    }

    /// Runs `f` on the value of node `idx` without cloning it.
    pub(crate) fn with_value<R>(&self, idx: usize, f: impl FnOnce(&Tensor) -> R) -> R {
        f(&self.nodes.borrow()[idx].value)
    }

    fn backward_from(&self, out: usize) -> Grads {
        let nodes = self.nodes.borrow();
        let out_value = &nodes[out].value;
        assert_eq!(
            out_value.numel(),
            1,
            "backward needs a one-element output, got shape {:?}",
            out_value.shape()
        );
        let mut slots = Slots { nodes: &nodes, grads: vec![None; out + 1] };
        slots.add(out, || Tensor::full(out_value.shape(), 1.0));
        for i in (0..=out).rev() {
            // No gradient reached this node: nothing to propagate.
            let Some(g) = slots.grads[i].take() else { continue };
            propagate(&mut slots, i, &g);
            slots.grads[i] = Some(g);
        }
        Grads { tape_id: self.id, grads: slots.grads }
    }
}

/// Applies node `i`'s backward rule: adds the gradient contributions of its
/// parents, given the upstream gradient `g`.
///
/// One arm per op keeps every derivative visible in one place, which is worth
/// more here than short functions, hence the lint allowance.
#[allow(clippy::too_many_lines)]
fn propagate(slots: &mut Slots<'_>, i: usize, g: &Tensor) {
    let nodes = slots.nodes;
    match &nodes[i].op {
        Op::Leaf => {}
        Op::Sum(a) => {
            let shape = nodes[*a].value.shape();
            slots.add(*a, || Tensor::full(shape, g.item()));
        }
        Op::Add(a, b) => {
            slots.add(*a, || g.sum_to_shape(nodes[*a].value.shape()));
            slots.add(*b, || g.sum_to_shape(nodes[*b].value.shape()));
        }
        Op::Mul(a, b) => {
            let (va, vb) = (&nodes[*a].value, &nodes[*b].value);
            slots.add(*a, || g.zip_with(vb, |gi, y| gi * y).sum_to_shape(va.shape()));
            slots.add(*b, || g.zip_with(va, |gi, x| gi * x).sum_to_shape(vb.shape()));
        }
        Op::Sub(a, b) => {
            slots.add(*a, || g.sum_to_shape(nodes[*a].value.shape()));
            slots.add(*b, || g.map(|gi| -gi).sum_to_shape(nodes[*b].value.shape()));
        }
        Op::Div(a, b) => {
            // d(a/b)/db = -a/b² = -out/b, reusing the forward value.
            let (va, vb, out) = (&nodes[*a].value, &nodes[*b].value, &nodes[i].value);
            slots.add(*a, || g.zip_with(vb, |gi, y| gi / y).sum_to_shape(va.shape()));
            let gb = g.zip_with(out, |gi, o| -gi * o).zip_with(vb, |t, y| t / y);
            slots.add(*b, || gb.sum_to_shape(vb.shape()));
        }
        Op::Neg(a) => slots.add(*a, || g.map(|gi| -gi)),
        Op::Exp(a) => {
            slots.add(*a, || g.zip_with(&nodes[i].value, |gi, y| gi * y));
        }
        Op::Ln(a) => {
            slots.add(*a, || g.zip_with(&nodes[*a].value, |gi, x| gi / x));
        }
        Op::Tanh(a) => {
            slots.add(*a, || g.zip_with(&nodes[i].value, |gi, y| gi * (1.0 - y * y)));
        }
        Op::Relu(a) => {
            slots.add(*a, || g.zip_with(&nodes[*a].value, |gi, x| if x > 0.0 { gi } else { 0.0 }));
        }
        Op::Sigmoid(a) => {
            slots.add(*a, || g.zip_with(&nodes[i].value, |gi, s| gi * s * (1.0 - s)));
        }
        Op::Powf(a, p) => {
            let p = *p;
            let ga = g.zip_with(&nodes[*a].value, |gi, x| gi * p * x.powf(p - 1.0));
            slots.add(*a, || ga);
        }
        Op::SumAxis(a, axis) => {
            // Whether or not the axis was kept, `g` has the same
            // elements as the keepdim shape; reshape, then broadcast
            // back along the summed axis.
            let shape = nodes[*a].value.shape();
            let mut kept = shape.to_vec();
            kept[*axis] = 1;
            slots.add(*a, || g.clone().reshape(&kept).broadcast_to(shape));
        }
        Op::Reshape(a) => {
            slots.add(*a, || g.clone().reshape(nodes[*a].value.shape()));
        }
        Op::Transpose(a) => slots.add(*a, || g.transpose()),
        Op::Permute(a, axes) => {
            // The inverse permutation: axis d went to position axes⁻¹[d].
            let mut inverse = vec![0; axes.len()];
            for (to, &from) in axes.iter().enumerate() {
                inverse[from] = to;
            }
            slots.add(*a, || g.permute(&inverse));
        }
        Op::SelectRows(a, rows) => slots.add(*a, || {
            // A row used several times receives the sum of its gradients.
            let mut ga = Tensor::zeros(nodes[*a].value.shape());
            let n = ga.numel() / ga.shape()[0].max(1);
            for (&r, src) in rows.iter().zip(g.data().chunks_exact(n.max(1))) {
                for (d, s) in ga.data_mut()[r * n..(r + 1) * n].iter_mut().zip(src) {
                    *d += s;
                }
            }
            ga
        }),
        Op::MatMul(a, b) => {
            // C = A·B  ⇒  dA = G·Bᵀ,  dB = Aᵀ·G  (docs/design.md §4).
            let (va, vb) = (&nodes[*a].value, &nodes[*b].value);
            slots.add(*a, || g.matmul_op(false, vb, true));
            slots.add(*b, || va.matmul_rhs_grad(vb, g));
        }
        Op::LogSoftmax(a) => slots.add(*a, || log_softmax_backward(&nodes[i].value, g)),
        Op::Softmax(a) => slots.add(*a, || softmax_backward(&nodes[i].value, g)),
        Op::Pick(a, cols) => {
            // Scatter each row's gradient back to the column it came from.
            let shape = nodes[*a].value.shape();
            let mut ga = Tensor::zeros(shape);
            let c = shape[1];
            for (r, (&col, &gr)) in cols.iter().zip(g.data()).enumerate() {
                ga.data_mut()[r * c + col] += gr;
            }
            slots.add(*a, || ga);
        }
    }
}

impl Default for Tape {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for Tape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tape")
            .field("id", &self.id)
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

/// A handle to a tensor recorded on a [`Tape`]; cheap to copy.
#[derive(Clone, Copy)]
#[must_use = "a Var that is never used is a dead node on the tape"]
pub struct Var<'t> {
    pub(crate) tape: &'t Tape,
    pub(crate) idx: usize,
}

impl<'t> Var<'t> {
    /// A copy of the forward value.
    pub fn value(self) -> Tensor {
        self.tape.with_value(self.idx, Clone::clone)
    }

    /// The shape of the forward value.
    pub fn shape(self) -> Vec<usize> {
        self.tape.with_value(self.idx, |t| t.shape().to_vec())
    }

    /// The single value of a one-element result, such as a loss.
    ///
    /// # Panics
    ///
    /// Panics if the value has more than one element.
    pub fn item(self) -> f64 {
        self.tape.with_value(self.idx, Tensor::item)
    }

    /// Position on the tape.
    pub fn index(self) -> usize {
        self.idx
    }

    /// The tape this variable lives on.
    pub fn tape(self) -> &'t Tape {
        self.tape
    }

    /// Panics unless both variables live on the same tape.
    pub(crate) fn assert_same_tape(self, other: Var<'_>) {
        assert!(
            std::ptr::eq(self.tape, other.tape),
            "cannot combine variables recorded on different tapes"
        );
    }

    /// Gradient of this one-element output with respect to every earlier
    /// node.
    ///
    /// # Panics
    ///
    /// Panics if the value has more than one element. Reduce it first, for
    /// example with a sum or a loss.
    pub fn backward(self) -> Grads {
        self.tape.backward_from(self.idx)
    }
}

impl fmt::Debug for Var<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Var").field("idx", &self.idx).field("shape", &self.shape()).finish()
    }
}

/// Gradients produced by [`Var::backward`].
#[derive(Debug, Clone)]
pub struct Grads {
    tape_id: u64,
    grads: Vec<Option<Tensor>>,
}

impl Grads {
    /// The gradient with respect to `v`, shaped like `v`. Nodes the output
    /// does not depend on get zeros.
    ///
    /// # Panics
    ///
    /// Panics if `v` belongs to a different tape, or is a
    /// [constant](Tape::constant): its gradient was never computed, and
    /// answering zero would be wrong.
    pub fn wrt(&self, v: Var<'_>) -> Tensor {
        assert_eq!(self.tape_id, v.tape.id, "variable belongs to a different tape");
        assert!(v.tape.nodes.borrow()[v.idx].needs_grad, "constants have no gradient");
        match self.grads.get(v.idx) {
            Some(Some(g)) => g.clone(),
            _ => Tensor::zeros(&v.shape()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_output_has_unit_gradient() {
        let tape = Tape::new();
        let x = tape.scalar(3.0);
        assert_eq!(x.backward().wrt(x).item(), 1.0);
    }

    #[test]
    fn unrelated_nodes_get_zero_tensors_of_their_shape() {
        let tape = Tape::new();
        let other = tape.var(Tensor::full(&[2, 3], 1.0));
        let x = tape.scalar(1.0);
        assert_eq!(x.backward().wrt(other), Tensor::zeros(&[2, 3]));
    }

    #[test]
    fn constants_do_not_change_other_gradients() {
        fn loss<'t>(x: Var<'t>, w: Var<'t>) -> Var<'t> {
            let h = (x * 2.0).matmul(w).tanh();
            (h * h).sum()
        }
        let (x, w) = (Tensor::full(&[2, 3], 0.1), Tensor::full(&[3, 2], 0.2));
        let tape = Tape::new();
        let wv = tape.var(w);
        let full = loss(tape.var(x.clone()), wv).backward().wrt(wv);
        let skipped = loss(tape.constant(x), wv).backward().wrt(wv);
        assert_eq!(full, skipped);
    }

    #[test]
    #[should_panic(expected = "constants have no gradient")]
    fn asking_for_a_constants_gradient_panics() {
        let tape = Tape::new();
        let c = tape.constant(Tensor::scalar(1.0));
        let _ = (tape.scalar(2.0) * c).backward().wrt(c);
    }

    #[test]
    #[should_panic(expected = "one-element output")]
    fn backward_rejects_non_scalar_outputs() {
        let tape = Tape::new();
        let _ = tape.var(Tensor::zeros(&[2])).backward();
    }

    #[test]
    #[should_panic(expected = "different tape")]
    fn grads_reject_foreign_variables() {
        let (t1, t2) = (Tape::new(), Tape::new());
        let x = t1.scalar(1.0);
        let y = t2.scalar(1.0);
        let _ = x.backward().wrt(y);
    }
}
