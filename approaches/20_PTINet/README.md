# PTINet

> **Illustrative re-implementation, not the official code.** It shows how PTINet is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
F. Munir, T. P. Kucner, "Context-aware multi-task learning for pedestrian intent and trajectory prediction," *Transportation Research Part C: Emerging Technologies*, vol. 178, p. 105203, 2025.

## Official code
[munirfarzeen/PTINet](https://github.com/munirfarzeen/PTINet) (no license declared)

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| B, V, OF, A | L, F | cat (lt) | RNN | multi | MT, KL | P |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- ResNet-50 and RAFT are not run; the optical-flow features are random inputs.
- The frames are small (24 × 42) for the demo; the paper uses 240 × 420. The future horizon is 15 steps (0.5 s), one of the three horizons of the paper (0.5, 1 and 1.5 s).
- The C-LSTM cells have no stride and no max-pooling between them; in the paper the kernels have a stride of 2 × 2 and each cell but the last is followed by max-pooling.
- The decoders receive the repeated context vector instead of decoding iteratively.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
