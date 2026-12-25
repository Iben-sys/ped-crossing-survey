# SF-RNN

> **Illustrative re-implementation, not the official code.** It shows how SF-RNN is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
A. Rasouli, I. Kotseruba, J. K. Tsotsos, "Pedestrian action anticipation using contextual feature fusion in stacked RNNs," *British Machine Vision Conference (BMVC)*, 2019.

## Official code
[aras62/SF-GRU](https://github.com/aras62/SF-GRU) (MIT)

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| I, C, P, B, S | F | hier (ft) | RNN | σ | CE | B |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The frozen VGG16 features of I and C are random input vectors (512 values per frame).
- Keypoints are not extracted; the pose is a random input of the right size.
- The L2 term is applied here to all weights.
- Data augmentation (horizontal flip) and undersampling of the majority class are not included.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
