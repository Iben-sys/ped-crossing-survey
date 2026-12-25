# PedCMT

> **Illustrative re-implementation, not the official code.** It shows how PedCMT is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
X. Chen, S. Zhang, J. Li, J. Yang, "Pedestrian crossing intention prediction based on cross-modal transformer and uncertainty-aware multi-task learning for autonomous driving," *IEEE Transactions on Intelligent Transportation Systems*, vol. 25, no. 9, pp. 12538–12549, 2024.

## Official code
[xbchen82/PedCMT](https://github.com/xbchen82/PedCMT) (no license declared)

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| B, S | L | att, cat (ft) | SA | multi | MT, unc | B+ |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The bottleneck feature fusion (7 layers in the paper) is reduced to one bottleneck layer.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
