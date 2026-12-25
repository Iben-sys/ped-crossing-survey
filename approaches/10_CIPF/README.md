# CIPF

> **Illustrative re-implementation, not the official code.** It shows how CIPF is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
J.-S. Ham, D. H. Kim, N. Jung, J. Moon, "CIPF: Crossing intention prediction network based on feature fusion modules for improving pedestrian safety," *IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)*, 2023, pp. 3666–3675.

## Official code
Not found (no link in the paper and none found by a web search).

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| P, B, S, C, Seg, V | F | hier (ft); cat, att (lt) | RNN, TC | σ | n.r. | P |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The VGG19 features are random input vectors, and C3D is replaced by a small 3D-convolution stack.
- The final fusion of the three modules is implemented as a modality attention; this is our reading of the paper.
- The loss is not reported in the paper; a BCE is used as a placeholder.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
