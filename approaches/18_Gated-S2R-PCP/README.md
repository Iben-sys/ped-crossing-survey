# Gated-S2R-PCP

> **Illustrative re-implementation, not the official code.** It shows how Gated-S2R-PCP is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
J. Bai, J. Fang, Y. Lv, C. Lv, J. Xue, Z. Li, "Gating syn-to-real knowledge for pedestrian crossing prediction in safe driving," *IEEE Transactions on Intelligent Transportation Systems*, vol. 26, no. 6, pp. 7509–7522, 2025.

## Official code
[JWFanggit/Gated-S2R-PCP](https://github.com/JWFanggit/Gated-S2R-PCP): the repository currently contains only a README.

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| B, I | F, L | att (ft) | SA, RNN | σ | CE, dist | B+ |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- TimeSformer is replaced by a Transformer on frame features given as random inputs, and the ResNet-18 of the box student is omitted.
- The normalisation of the gate weights (Norm) is implemented as a softmax over the three weights.
- The teacher produces a 100-dimensional feature here, against 64 in the paper.
- Only the feature-distillation term is shown; the style-transfer (AdaIN), style and domain-adversarial losses are not included.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
