# Experiments

End-to-end training runs, with the exact command, so every number here can be
reproduced. Machine: see [`benchmarks.md`](benchmarks.md). All runs use fixed
seeds.

## MNIST MLP with plain SGD (milestone 3, 2026-12-22)

```bash
scripts/fetch_mnist.sh
cargo run --release --example mnist
```

784-128-10, `relu`, 101 770 parameters, batch 64, learning rate 0.1, seed 42.

| Epoch | Train loss | Test accuracy | Elapsed |
|---|---|---|---|
| 1 | 0.2338 | 95.97% | 2.1 s |
| 2 | 0.1069 | 97.18% | 4.3 s |
| 3 | 0.0744 | 97.02% | 6.4 s |
| 5 | 0.0449 | 97.41% | 10.6 s |
| 10 | 0.0147 | **98.02%** | 21.3 s |

The training loss is averaged over the epoch while the weights change. From
about epoch 6 the test accuracy only moves by 0.1 to 0.2 points while the
training loss keeps halving: the network is starting to memorise. There is no
validation split, so the settings were fixed in advance and not tuned on the
test set.

## MNIST optimiser comparison (milestone 4, 2026-12-22)

```bash
cargo run --release --example mnist -- 10 sgd        # lr 0.1
cargo run --release --example mnist -- 10 momentum   # lr 0.01, momentum 0.9
cargo run --release --example mnist -- 10 adam       # lr 0.001
```

Same model, seed and batch order as above; only the update rule differs.

| Optimiser | Loss, epoch 1 | Loss, epoch 10 | Test acc, epoch 1 | Best | Epoch 10 |
|---|---|---|---|---|---|
| SGD | 0.2338 | 0.0147 | 95.97% | 98.02% | 98.02% |
| SGD + momentum | 0.2396 | 0.0147 | 95.85% | 97.81% | 97.81% |
| Adam | 0.2394 | 0.0195 | 95.67% | 97.64% | 97.32% |

On this problem the three are nearly equivalent, and the fancier rules do not
win. That is expected: the inputs are standardised, the network is shallow and
He-initialised, so the problem is well conditioned and a plain step of 0.1
already works. Momentum with `lr / 10` follows the SGD curve closely, as the
`1/(1 − μ)` argument in `design.md` §6 predicts. This is one seed with default
learning rates, so gaps of a few tenths of a point should not be read as a
ranking.

## Character-level Transformer (milestone 6, 2026-12-22)

```bash
git checkout e580078   # the corpus is src/, so the numbers belong to a commit
cargo run --release --example char_transformer
```

The corpus is this crate's own `src/`: 187 547 characters, 130 distinct. The
last tenth is held out. Width 96, 4 heads, 3 layers, context 64, 366 946
parameters. Batch 32, AdamW with peak learning rate 3e-3 (warm-up, then
cosine), weight decay 0.01, gradient norm clipped to 1, seed 42.

| Step | Train loss | Validation loss | Elapsed |
|---|---|---|---|
| 150 | 2.731 | 2.083 | 7.9 s |
| 300 | 1.814 | 1.706 | 15.8 s |
| 600 | 1.303 | 1.445 | 32.0 s |
| 900 | 1.059 | 1.291 | 48.2 s |
| 1200 | 0.890 | 1.227 | 64.1 s |
| 1500 | 0.776 | **1.192** | 80.1 s |

Losses are in nats per character. The training loss is the mean since the
previous row of the full log, so early on it lags behind the validation loss.
For comparison, on the same split:

| Model | Validation loss |
|---|---|
| uniform guess (ln 130) | 4.868 |
| character frequencies only | 3.331 |
| 3-gram (Witten–Bell smoothing) | 1.769 |
| best n-gram (n = 6) | 1.342 |
| Transformer | **1.192** |

The n-gram numbers come from a throwaway script that is not in the repository.
It scores every held-out character, while the Transformer is scored on 128
evenly spaced windows, including positions that have seen only a few characters.

A sample at temperature 0.7, after a prompt from the held-out part:

```text
    #[test]
    fn adam_atmul_gradcheck() {
        let mut as = Vec::new();
        assert_eq!(c.shape(), &[3, 11]);
        assert_eq!(t.var(3.0), Tensor::new(vec![0.0, 2.0], &[2, 3]
```

It has picked up the layout, the idioms and the test names of this crate, but
not their meaning: that vector does not fit that shape, and `as` is a
keyword. The growing gap between training and validation loss shows that
370 000 parameters start to memorise 170 000 characters.
