# PedFormer

> **Illustrative re-implementation, not the official code.** It shows how PedFormer is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
A. Rasouli, I. Kotseruba, "PedFormer: Pedestrian behavior prediction via cross-modal attention modulation and gated multitask learning," *IEEE International Conference on Robotics and Automation (ICRA)*, 2023, pp. 9844–9851.

## Official code
Not found (no link in the paper and none found by a web search).

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| B, S, Seg | L, F | cross (ft) | SA | step | MT, w | B+ |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The discrete-location task and its loss are omitted.
- The gated hybrid decoder (BiLSTM) is replaced by linear heads.
- The segmentation patches are random inputs, and the future horizon (45 steps) is a placeholder.
- In SAIM, the dynamics give one query per frame; in the paper the LSTM output is embedded into a query vector. The number of attention heads (4) is a placeholder.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
