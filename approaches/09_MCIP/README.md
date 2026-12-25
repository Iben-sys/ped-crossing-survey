# MCIP

> **Illustrative re-implementation, not the official code.** It shows how MCIP is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
J.-S. Ham, K. Bae, J. Moon, "MCIP: Multi-stream network for pedestrian crossing intention prediction," *Computer Vision – ECCV 2022 Workshops*, LNCS vol. 13801, Springer, 2022, pp. 663–679.

## Official code
Not found (no link in the paper and none found by a web search).

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| I, Seg, P, B, S | F | cat, att (lt) | RNN | σ | n.r. | P |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The VGG16 and DeepLabV3 features are random input vectors.
- The integration unit is implemented as linear projections of the concatenated streams followed by a modality attention; this is our reading of the paper.
- The loss is not reported in the paper; a BCE is used as a placeholder.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
