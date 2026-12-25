# Crossing or Not?

> **Illustrative re-implementation, not the official code.** It shows how Crossing or Not? is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
B. Yang, W. Zhan, P. Wang, C. Chan, Y. Cai, N. Wang, "Crossing or not? Context-based recognition of pedestrian crossing intention in the urban environment," *IEEE Transactions on Intelligent Transportation Systems*, vol. 23, no. 6, pp. 5338–5349, 2022.

## Official code
Not found (no link in the paper and none found by a web search).

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| I, B, S, C | F, E | cat (lt) | TC | σ | foc | P |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The ResNet3D-34 is replaced by a small 3D-convolution stack, one per crop.
- The distance y_dis is given as an input; its exact definition is in the paper.
- The values of w_v are placeholders, and w_b is given directly (the Faster R-CNN detection is not included).
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
