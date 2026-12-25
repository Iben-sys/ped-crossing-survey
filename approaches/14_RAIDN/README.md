# RAIDN

> **Illustrative re-implementation, not the official code.** It shows how RAIDN is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
B. Yang, Z. Wei, C. Hu, Y. Cai, H. Wang, H. Hu, "Real-time pedestrian crossing anticipation based on an action–interaction dual-branch network," *IEEE Transactions on Intelligent Transportation Systems*, vol. 25, no. 12, pp. 21021–21034, 2024.

## Official code
The link given in the paper ([wrysmile99/RAIG](https://github.com/wrysmile99/RAIG)) is currently inactive.

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| P, O, A | G, Gen | gate (ft) | SA, TC | σ | CE, con | B+ |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- SimCC, R-MSFM and YOLOv5 are not run; poses, objects and attributes are random inputs.
- The Multi-Scale Graph Transformer is reduced to a graph convolution followed by spatial self-attention.
- The relational GCN is replaced by a GCN on a star graph centred on the pedestrian.
- MS-TTL is reduced to one self-attention followed by 4 dilated temporal convolutions.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
