# GTransPDM

> **Illustrative re-implementation, not the official code.** It shows how GTransPDM is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
C. Xie, C. Lin, X. Zheng, B. Gong, A. M. López, "GTransPDM: A graph-embedded transformer with positional decoupling for pedestrian crossing intention prediction," *IEEE Signal Processing Letters*, vol. 32, pp. 2109–2113, 2025.

## Official code
Not found (no link in the paper and none found by a web search).

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| P, B, S | G, E | cat (ft) | SA | σ | CE | B |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The positions of the two reference lines (x_l, y_l) of the PDM are placeholders.
- The pose encoder is reduced to 4 residual graph convolutions averaged over the joints.
- The vehicle states used on JAAD are not handled.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
