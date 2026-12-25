# TrajFusionNet

> **Illustrative re-implementation, not the official code.** It shows how TrajFusionNet is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
F. G. Landry, M. A. Akhloufi, "TrajFusionNet: Pedestrian crossing intention prediction via fusion of sequential and visual trajectory representations," *Computer Modeling in Engineering & Sciences*, vol. 148, no. 3, 2026.

## Official code
[fglandry/TrajFusionNet](https://github.com/fglandry/TrajFusionNet) (no license declared)

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| B, S, V | Gen, F | ovl (in); cat (lt) | SA | σ | wCE | B |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The VAN networks are replaced by a small CNN.
- The trajectory predictor is not pre-trained here; it is only kept frozen during the forward pass.
- Only one predicted box out of 4 is drawn on the last frame in the demo.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
