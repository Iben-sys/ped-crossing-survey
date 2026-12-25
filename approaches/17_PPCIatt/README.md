# PPCIatt

> **Illustrative re-implementation, not the official code.** It shows how PPCIatt is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
A. Alofi, R. Greer, A. Gopalkrishnan, M. Trivedi, "Pedestrian safety by intent prediction: A lightweight LSTM-attention architecture and experimental evaluations with real-world datasets," *IEEE Intelligent Vehicles Symposium (IV)*, 2024, pp. 77–84.

## Official code
[afnan29alofi/Pedestrian-Intent-Prediction](https://github.com/afnan29alofi/Pedestrian-Intent-Prediction) (MIT)

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| P, B, S | F | hier (ft); att, cat (lt) | RNN | σ | CE | B |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- HRNet is not run; the keypoints are random inputs.
- The learning-rate schedule is not included.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
