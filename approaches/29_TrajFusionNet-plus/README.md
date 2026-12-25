# TrajFusionNet+

> **Illustrative re-implementation, not the official code.** It shows how TrajFusionNet+ is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
F. G. Landry, M. A. Akhloufi, "TrajFusionNet+: Transformer-based prediction of pedestrian crossing intention via fusion of trajectory representations and scene graphs," arXiv:2609.10806, 2026 (preprint).

## Official code
[fglandry/TrajFusionNetPlus](https://github.com/fglandry/TrajFusionNetPlus) (no license declared)

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| B, S, V, SG | Gen, G | ovl (in); cat (ft, lt) | SA | σ | wCE | B |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- SegFormer is not run; the graph nodes are random inputs.
- TokenGT is replaced by a Transformer over node and edge tokens, and each graph encoding is averaged into one token before being concatenated to the sequence.
- The VAN networks are replaced by a small CNN, and the trajectory predictor is not pre-trained.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
