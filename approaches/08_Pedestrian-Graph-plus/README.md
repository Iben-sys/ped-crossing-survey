# Pedestrian Graph+

> **Illustrative re-implementation, not the official code.** It shows how Pedestrian Graph+ is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
P. R. G. Cadena, Y. Qian, C. Wang, M. Yang, "Pedestrian Graph+: A fast pedestrian crossing prediction model based on graph convolutional networks," *IEEE Transactions on Intelligent Transportation Systems*, vol. 23, no. 11, pp. 21050–21061, 2022.

## Official code
[RodrigoGantier/Pedestrian_graph_plus](https://github.com/RodrigoGantier/Pedestrian_graph_plus) (MIT)

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| P, I, Seg, S | G, Gen, F | gate (ft) | TC | σ | wCE | B+ |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The GCN that predicts the 30 future poses is replaced by a linear map over time.
- AlphaPose, the BTS depth and DeepLabV3 are not run; the keypoints (x, y, z, score) are random inputs.
- The crop and its segmentation are stacked as one 4-channel image.
- The gates are applied once, to the pooled GCN features; in the paper they weight the channels of the GC layers.
- Data augmentation and the OneCycle schedule are not included.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
