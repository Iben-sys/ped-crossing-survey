# PIT

> **Illustrative re-implementation, not the official code.** It shows how PIT is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
Y. Zhou, G. Tan, R. Zhong, Y. Li, C. Gou, "PIT: Progressive interaction transformer for pedestrian crossing intention prediction," *IEEE Transactions on Intelligent Transportation Systems*, vol. 24, no. 12, pp. 14213–14225, 2023.

## Official code
Not found (no link in the paper and none found by a web search).

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| I, B, P, S, V | L, F | att (ft) | PU | σ | wCE | B |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The ResNet-18 features of the crop are random input vectors.
- The pose forms a separate token here; in the paper it is part of the pedestrian embedding.
- The learned lookup table of the speed is replaced by an MLP on the speed value.
- The frame patches are random inputs, and the feature size is chosen for the demo.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
