# Design notes

## 1. How the autograd graph is stored

Reverse-mode autodiff needs a record of every operation performed during the
forward pass, so that the backward pass can visit them in reverse topological
order and apply the chain rule:

```text
ḡ_y = 1
for each node i in reverse topological order:
    for each parent p of i:
        ḡ_p += ḡ_i · ∂i/∂p
```

There are two common ways to store that record in Rust.

### Option A: `Rc<RefCell<Node>>` (micrograd-style)

Each value is a reference-counted node that points at its parents.

* **+** Natural object graph; a value "owns" its history, so parameters can
  live across training steps without any extra bookkeeping.
* **−** One heap allocation plus refcount traffic per operation.
* **−** Backward needs an explicit topological sort (DFS with a visited set);
  a recursive DFS can overflow the stack on long graphs.
* **−** `RefCell` borrow errors become runtime panics, and gradients are
  stored *inside* the nodes, so zeroing grads between steps is a manual chore
  (and a classic source of bugs).

### Option B: arena / tape with indices (chosen)

A `Tape` owns a `Vec<Node>`. Every operation appends one node holding its
forward value and an `Op` that names its parents **by index**. A `Var<'t>` is a
`Copy` handle: a reference to the tape plus an index.

* **+** Nodes are appended in creation order, and a node can only reference
  nodes that already exist. Therefore *index order is a topological order* and
  the backward pass is a single reverse loop over a slice: no sort, no
  recursion, no visited set.
* **+** One contiguous allocation; cache-friendly; trivially `Clone`/`Debug`.
* **+** Gradients are returned in a fresh `Grads` buffer by `backward`, not
  stored in the graph, so there is nothing to zero and nothing to forget.
* **+** No `Rc` cycles possible; dropping the tape frees the whole graph.
* **−** The lifetime `'t` ties every `Var` to its tape, so parameters cannot
  "live inside" the graph across steps. We embrace that: parameters are plain
  numbers owned by the model, and every training step builds a fresh tape
  (define-by-run, like PyTorch rebuilding its graph each iteration).
* **−** Mixing `Var`s from two different tapes is a logic error. We check it
  with a pointer comparison and panic with a clear message.

Interior mutability: operator overloading (`a + b`) only has `&Tape`, so the
node vector sits in a `RefCell`. Borrows are short and never overlap (push one
node, release), so the dynamic borrow check cannot fail in practice.

Ops are an `enum`, not boxed closures. The backward pass is one `match`, every
derivative is visible in one place, and no allocation per node is needed.

### Skipping zero upstream gradients

A tape can contain nodes that do not influence the output being
differentiated (for example a second loss term that is computed but not used).
Their upstream gradient is exactly zero. If we still multiplied it with the
local derivative we could compute `0 · ∞ = NaN` (think `ln(0)`) and poison the
gradient of a shared input. The backward loop therefore skips nodes whose
upstream gradient is exactly `0.0`. This is also a cheap optimisation.

## 2. Gradient checking

Every op is verified against central finite differences:

```text
∂f/∂x_i ≈ (f(x + h·e_i) − f(x − h·e_i)) / 2h
```

The truncation error is `O(h²)` and the floating-point round-off error is
`O(ε/h)` (with `ε ≈ 2.2e-16` for `f64`). With `h = 1e-5` both are about
`1e-10`. We compare with the mixed error `|a − n| / max(1, |a|, |n|)`, which
is relative for large gradients and absolute for small ones, against a
tolerance of `1e-6`. Test inputs stay away from non-differentiable points
such as `relu` at 0.

## 3. Determinism

`src/rng.rs` implements SplitMix64 and Box–Muller ourselves instead of using
the `rand` crate, so that a fixed seed gives identical weights and identical
training curves no matter which dependency versions are installed.
