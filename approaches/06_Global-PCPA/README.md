# Global PCPA

> **Illustrative re-implementation, not the official code.** It shows how Global PCPA is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
D. Yang, H. Zhang, E. Yurtsever, K. A. Redmill, Ü. Özgüner, "Predicting pedestrian crossing intention with feature fusion and spatio-temporal attention," *IEEE Transactions on Intelligent Vehicles*, vol. 7, no. 2, pp. 221–230, 2022.

## Official code
[OSU-Haolin/Pedestrian_Crossing_Intention_Prediction](https://github.com/OSU-Haolin/Pedestrian_Crossing_Intention_Prediction) (MIT)

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| C, Seg, B, P, S | F | hier (ft); cat, att (lt) | RNN | σ | CE | B+ |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The VGG19 and DeepLabV3 features are random input vectors.
- The attention block applied after the visual / non-visual concatenation is implemented as a modality attention over the two vectors; this is our reading of the paper.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
