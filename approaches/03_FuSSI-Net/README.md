# FuSSI-Net

> **Illustrative re-implementation, not the official code.** It shows how FuSSI-Net is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
F. Piccoli et al., "FuSSI-Net: Fusion of spatio-temporal skeletons for intention prediction network," *54th Asilomar Conference on Signals, Systems, and Computers*, 2020, pp. 68–72.

## Official code
Not found (no link in the paper and none found by a web search).

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| I, P | L, E | ovl (in) | TC | σ | CE | B |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The 3D DenseNet is replaced by a small 3D-convolution stack.
- Keypoints are drawn as single pixels on the crop.
- Only the early-fusion variant (coded in the survey) is implemented; the late and combined variants and the 396 skeletal features are not.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
