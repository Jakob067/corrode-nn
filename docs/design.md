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

## 4. Tensors (milestone 2)

### Storage

A `Tensor` is an owned, contiguous, row-major `Vec<f64>` plus a shape. There
are no strides and no views. Views (zero-copy transpose or slicing) save
copies, but then every kernel must handle arbitrary strides. We copy instead
and keep each kernel a simple loop over contiguous memory. Matmul is the one
exception: its kernel can read an operand as transposed (section 7).

The element type is `f64`. Finite-difference gradient checks need it: in
`f32` the round-off term `ε/h` alone is about `1e-3`, so a check could not
tell a subtly wrong backward rule from noise. PyTorch's `gradcheck` also
requires double precision. `f32` would roughly double throughput, but making
every type generic over the float would cost more clarity than that is worth
here.

### Tape

The tensor tape reuses the scalar design (section 1): an arena of nodes in
creation order, `Var<'t>` handles, and one reverse sweep. Each node holds a
`Tensor` value. Gradients are `Vec<Option<Tensor>>`, allocated only when
something flows into a node. `None` plays the role of the exact-zero skip,
so unused branches neither cost time nor produce `0 · ∞`.

### Broadcasting and its backward pass ("unbroadcast")

Binary elementwise ops follow NumPy broadcasting. Shapes are right-aligned,
and each pair of dimensions must be equal or contain a 1. A size-1 (or
missing) dimension is repeated to match.

Broadcasting copies one input element to many output positions: a fan-out.
By the multivariate chain rule, the gradients of all copies add up. So if
`a` (shape `s_a`) was broadcast to the output shape `s_y`, then

```text
∂L/∂a = sum_to_shape(∂L/∂y ⊙ ∂y/∂a, s_a)
```

where `sum_to_shape` sums over the leading axes that `a` lacked and over
every axis where `a` had size 1. For `y = x + b` with `x: [N, D]` and
`b: [D]`, this gives `∂L/∂b = Σ_n ∂L/∂y[n, :]`, the familiar bias gradient.

### Matrix multiply

For `C = A·B` with `A: [M, K]`, `B: [K, N]`, `C_ij = Σ_k A_ik B_kj`:

```text
∂L/∂A_ik = Σ_j G_ij B_kj      ⇒  ∂L/∂A = G · Bᵀ    ([M, N]·[N, K])
∂L/∂B_kj = Σ_i A_ik G_ij      ⇒  ∂L/∂B = Aᵀ · G    ([K, M]·[M, N])
```

where `G = ∂L/∂C`. Section 7 describes the kernel.

### Softmax family (along the last axis)

*Log-softmax.* `y_i = x_i − lse(x)` with
`lse(x) = m + ln Σ_j e^(x_j − m)` and `m = max_j x_j`. Subtracting `m` means
every exponent is `≤ 0`, so nothing overflows and the largest term is exactly
`1`, so the sum is `≥ 1` and the log is safe. Since `∂lse/∂x_j = s_j` (the
softmax),

```text
∂y_i/∂x_j = δ_ij − s_j   ⇒   dx_j = g_j − s_j · Σ_i g_i,   s = exp(y)
```

*Softmax.* `∂s_i/∂x_j = s_i (δ_ij − s_j)`, so
`dx_j = s_j · (g_j − Σ_i g_i s_i)`.

*Cross-entropy from logits.* `CE = −mean_n log_softmax(z_n)[t_n]` is built
from `log_softmax`, `pick` (select one entry per row) and `mean`, with no
fused kernel, so the autograd engine has to get it right on its own. The tests
check the result against the closed form `∂CE/∂z = (softmax(z) − onehot(t)) / N`.

## 5. Training on MNIST (milestone 3)

### Data

MNIST ships as four IDX files. Each starts with a big-endian header: a magic
number whose third byte is the element type (`0x08` = unsigned byte) and
whose fourth byte is the number of dimensions, then one `u32` per dimension.
The raw values follow. The parser takes `&[u8]` and returns a `Result`, so it
is tested on hand-built byte strings without touching the dataset.

Pixels are scaled to `[0, 1]` and then standardised with the **training
set's** mean and standard deviation (about 0.1307 and 0.3081). The test set
uses the training statistics too. Using the test set's own statistics would
leak information about it into preprocessing.

### Model

`Sequential` is a list of layers: `Linear` and parameter-free activations. A
`Linear` layer stores `W` as `[in, out]` and `b` as `[out]`, so a batch
`X: [B, in]` maps to `X·W + b: [B, out]` with one matmul and a broadcast,
with no transpose. As in milestone 1, the model owns its parameters as plain
`Tensor`s and binds them to a fresh tape at every step.

### Initialisation

For `z = Σ_i w_i x_i` with independent zero-mean weights,
`Var(z) = fan_in · Var(w) · E[x²]`. ReLU zeroes the negative half of a
symmetric input, so `E[relu(z)²] = Var(z) / 2`. Keeping the scale constant
from layer to layer therefore needs `Var(w) = 2 / fan_in` (He). Layers
feeding `tanh`, and the final logit layer, use Xavier
(`Var(w) = 2 / (fan_in + fan_out)`). Biases start at zero.

### Mini-batch SGD

The gradient of the mean loss over a uniformly sampled batch is an unbiased
estimate of the full-dataset gradient, with variance shrinking like `1/B`.
Each epoch shuffles the indices with `Rng::new(seed + epoch)`, so the batch
order is different every epoch but fully reproducible.

### Metrics

Accuracy uses the arg-max of the logits. Softmax is monotonic, so it would
not change which class wins and is skipped.

## 6. Optimisers (milestone 4)

An `Optimizer` owns its state (velocities, moment averages) in the order in
which the model lists its parameters. The model stays plain data, and the tape
knows nothing about optimisers.

### Momentum

`v ← μv + g`, `θ ← θ − lr·v`. The velocity is an exponentially weighted sum of
past gradients. Components that keep their sign add up, to at most `1/(1 − μ)`
times one gradient; components that flip sign cancel. In a narrow valley,
where the largest stable `lr` is set by the steepest direction, this speeds up
progress along the flat direction. When switching from plain SGD to `μ = 0.9`,
divide `lr` by about 10 to keep the same effective step.

### Adam

Adam divides a running mean of the gradient by the root of a running mean of
its square, elementwise. The step is therefore about `lr` for every parameter,
whatever the scale of its gradient.

Both averages start at zero and so are biased towards zero early on. With a
constant gradient `g`, `m_t = (1 − β₁) Σ_s β₁^(t−s) g = (1 − β₁ᵗ) g`, so
dividing by `1 − β₁ᵗ` removes the bias exactly; the same holds for `v`.

Weight decay is *decoupled* (AdamW): it shrinks `θ` directly. Adding `wd·θ` to
the gradient instead would send it through the division by `√v̂`, and
parameters with large gradients would be decayed less.

### Gradient clipping

`clip_grad_norm` rescales all gradients by one factor if their joint norm is
too large. It bounds the step after an unusual batch while keeping the
direction.

## 7. Fast matrix multiply (milestone 5)

Profiling is simple here: a training step is mostly matmul. The first version
used i-k-j loop order, whose inner loop `C[i, :] += A[i, k] · B[k, :]` is
contiguous and vectorises well, but it loads and stores a row of `C` for
every single `k`. The arithmetic waits for memory.

### Micro-kernel

`src/tensor/gemm.rs` computes `C` in tiles of 6 × 8. A whole tile is held in
vector registers while the loop runs over `k`, so `C` is touched once per
block instead of once per `k`. The tile size follows from the register file:
on AArch64, 6 × 8 doubles fill 24 of 32 registers, leaving room for one row of
`B` (4) and the broadcast elements of `A`. The kernel is ordinary safe Rust on
fixed-size arrays, which LLVM turns into fused multiply-adds.

### Packing and blocking

The kernel reads both inputs strictly in order, because they are first copied
("packed") into slivers of matching width. Packing is `O(n²)` work against
`O(n³)` arithmetic. Three things follow:

* `k` is split into blocks of `KC = 256` so that one sliver of `B` stays in L1,
  and `A` into blocks of `MC = 96` rows so that a packed block stays in L2.
* A transposed operand only changes the strides used while packing. The
  backward products `G·Bᵀ` and `Aᵀ·G` need no transposed copies.
* Tiny products skip all this and use the plain loop.

### Threads

Rows of `C` are divided among rayon tasks, which share the packed `B`. Each
element is computed by the same operations in the same order whichever thread
does it, so results are bit-for-bit identical for any thread count, and a test
checks that.

Threads are not free. The first attempt opened one parallel region per `KC`
block with as many pieces as threads, and on 18 cores it was *slower* than one
core for MNIST-sized products. Packing all of `B` first leaves a single
region per product, and every task gets at least 2²¹ multiply-adds.

### Constants

The gradient of the loss with respect to the input batch is never used, yet
computing it (`G·Wᵀ` in the first layer) was a third of all matmul work.
`Tape::constant` marks such leaves. A node needs a gradient only if one of its
parents does, and backward skips the rest. Asking for a constant's gradient
panics, because returning zero would be wrong.

## 8. A character-level Transformer (milestone 6)

`nn::transformer` is a decoder-only language model in the style of GPT-2. Given
characters `x_1 … x_T` it predicts, at every position, the next one.

```text
h = token_embedding[x] + position_embedding[0..T]
repeat `layers` times:
    h = h + attention(norm(h))
    h = h + mlp(norm(h))            mlp: D → 4D, relu, 4D → D
logits = linear(norm(h))
```

Only three new tensor ops were needed: batched matmul, `permute` and
`select_rows` (embedding lookup, whose backward adds each row's gradient to the
row it came from). Layer normalisation, attention and masking are composed from
existing ops, so autograd derives their gradients.

### Attention

Each position emits a query `q`, a key `k` and a value `v`. Its output is an
average of all values, weighted by how well its query matches their keys:

```text
attention(Q, K, V) = softmax(Q·Kᵀ / √d + mask) · V
```

*Scaling.* If the entries of `q` and `k` are independent with unit variance,
`q·k` has variance `d`. Dividing by `√d` keeps the scores near unit scale;
otherwise the softmax saturates and its gradient vanishes.

*Causality.* The mask is `−∞` where a position would look at a later one and
0 elsewhere. `e^(−∞) = 0`, so those weights are exactly zero. The diagonal is
never masked, so every row keeps a finite maximum and the stable softmax of
section 4 works unchanged. A test changes later tokens and checks that earlier
logits stay bit-for-bit the same.

*Heads.* The width is split into `H` parts that attend independently. With
`permute` and `reshape` they become one more batch axis: `[B, H, T, D/H]`.

### Keeping the signal in range

*Layer norm* standardises each position's features and then applies a learned
gain and bias. It is placed before each sub-layer ("pre-norm"), which leaves
the residual path from input to output untouched by any nonlinearity.

*Initialisation* is GPT-2's: weights `N(0, 0.02²)`, and the last layer of each
residual branch divided by `√(2·layers)`, because that many branches add up. An
untrained model therefore predicts almost uniformly, with a loss of
`ln(vocabulary)`.

### Does attention work?

Finite differences show that gradients are right, not that the model is useful.
`tests/train_transformer.rs` trains on random sequences that are repeated once.
The current token says nothing about the next, so the second half can only be
predicted by looking back. The model reaches over 95% there.

## 9. Matmul on the GPU (milestone 7)

`crates/corrode-wgpu` multiplies matrices on the GPU through wgpu. It is a
separate crate, so the core library keeps building without a graphics stack.

The shader works on 4 × 4 tiles: one invocation computes one tile of `C` and
keeps it in registers over the whole `k` loop, the same idea as the CPU
micro-kernel. Rows are stored as `vec4`s, so matrices are padded with zeros to
multiples of 4.

### Why this is not an autograd backend

WebGPU's shading language has no `f64`, and this library is `f64` throughout,
because its gradient checks need it (section 4). A real backend would need a
generic element type, a device-aware tensor, and a shader for *every* op, since
one CPU op in the middle of a step means copying back and forth.

The measurements in `benchmarks.md` say it would not pay off here either. A
submission takes about 1.3 ms however small the product is. A complete MNIST
training step takes 0.5 ms on the CPU. The GPU wins from about n = 1024, or
n = 2048 once copies are counted, and no model in this repository has matrices
of that size.
