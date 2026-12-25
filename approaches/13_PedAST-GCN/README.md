# PedAST-GCN

> **Illustrative re-implementation, not the official code.** It shows how PedAST-GCN is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
Y. Ling, Z. Ma, Q. Zhang, B. Xie, X. Weng, "PedAST-GCN: Fast pedestrian crossing intention prediction using spatial–temporal attention graph convolution networks," *IEEE Transactions on Intelligent Transportation Systems*, vol. 25, no. 10, pp. 13277–13290, 2024.

## Official code
Not found (no link in the paper and none found by a web search).

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| P, B, S | G | att (lt) | TC | σ | CE | B |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The natural and uni-labeling adjacency matrices are replaced by a learned adjacency initialised with the identity.
- The channel attention of the pose stream is not included, and the temporal attention is a softmax pooling over the frames.
- The node features are random inputs, and the kernel size (9) is chosen for the demo.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
