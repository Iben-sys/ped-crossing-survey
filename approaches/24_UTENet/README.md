# UTENet

> **Illustrative re-implementation, not the official code.** It shows how UTENet is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
X. Chen, S. Zhang, W. Xu, D. Cheng, L. Yang, "Robust pedestrian crossing intention prediction via uncertainty-guided transformer ensemble network for autonomous driving," *IEEE Transactions on Instrumentation and Measurement*, vol. 74, pp. 1–13, 2025.

## Official code
Not found (no link in the paper and none found by a web search).

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| B, S | L | cross (ft); ens (dc) | SA | multi | unc | B+ |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The hidden size of the temporal-aggregation MLP is set to the number of frames.
- The ensemble weights ω (learned, with Σ ω_k = 1) are obtained with a softmax over learned values.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
