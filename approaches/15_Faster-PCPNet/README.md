# Faster-PCPNet

> **Illustrative re-implementation, not the official code.** It shows how Faster-PCPNet is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
B. Yang, J. Zhu, C. Hu, Z. Yu, H. Hu, R. Ni, "Faster pedestrian crossing intention prediction based on efficient fusion of diverse intention influencing factors," *IEEE Transactions on Transportation Electrification*, vol. 10, no. 4, pp. 9071–9087, 2024.

## Official code
The link given in the paper ([zjrcczu/Faster-PCPNet](https://github.com/zjrcczu/Faster-PCPNet)) is currently inactive.

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| P, B, S | G, E | prod (lt) | TC, RNN | σ | CE | B |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The TCGC is reduced to a graph convolution with a learned adjacency matrix. In the paper, the topology is also enriched by the correlations between pairs of keypoints and their variation over time.
- The relative variation of the quasi-polar coordinates is computed with respect to the first frame; the exact form is given in the paper.
- The feature size (64) is chosen for the demo, so the number of parameters of this sketch differs from the 0.03 M reported in the paper.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
