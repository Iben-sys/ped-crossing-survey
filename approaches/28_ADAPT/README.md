# ADAPT

> **Illustrative re-implementation, not the official code.** It shows how ADAPT is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
M. M. Rahman et al., "Adaptive cross-modal fusion with sparse attention for pedestrian crossing intention prediction," arXiv:2607.12293, 2026 (preprint).

## Official code
[imamahasane/ADAPT](https://github.com/imamahasane/ADAPT) (MIT)

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| I, D, Seg, B, P, S | F, L | cross, gate, top-k (ft) | SSM, SA | σ | wCE | B+ |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- Swin-V2-T is replaced by a small CNN, and the progressive unfreezing is not included.
- Mamba is replaced by a minimal selective state-space layer with a sequential scan.
- The hierarchical channel-spatial attention of CMGA is reduced to a cross-attention between the local and the global visual tokens, with one token per modality, and the routing gate is a single sigmoid weight.
- The top-k selection is applied over all pairs of tokens (visual and motion), not only the visual–motion pairs.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
