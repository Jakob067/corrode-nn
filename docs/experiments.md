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
