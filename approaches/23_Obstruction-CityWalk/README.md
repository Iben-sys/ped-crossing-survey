# Obstruction-CityWalk

> **Illustrative re-implementation, not the official code.** It shows how Obstruction-CityWalk is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
Z. Liu, Y. Xue, L. Zhu, "Pedestrian crossing intention prediction in obstructed scenarios using graph-based feature reconstruction and multi-scale self-attentive encoding," *Engineering Applications of Artificial Intelligence*, vol. 159, p. 111748, 2025.

## Official code
Not found (no link in the paper and none found by a web search).

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| B, P, C, Seg | G, Gen, F | cross (ft) | RNN, SA | n.r. | n.r. | P |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The anti-occlusion tracking, YOLOv5, the keypoint extractor and DeepLab v3+ are not run; the part features and the context features are random inputs.
- The multi-scale non-uniform self-attentive encoder is replaced by a standard Transformer encoder, applied after the co-attention; in the paper the global context is encoded by an LSTM and, in a parallel pathway, by this encoder.
- The reconstruction is trained with an MSE in the demo, whereas the paper uses a cross-entropy for the graph auto-encoder.
- The decision and the intention loss are not specified in the paper; a sigmoid and a BCE are used as placeholders.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
