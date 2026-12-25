# CSE

> **Illustrative re-implementation, not the official code.** It shows how CSE is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
C.-Y. Chiang, Y. Fathy, G. Slabaugh, M. Jaber, "Low-complexity pedestrian intent prediction using contextual stacked ensemble learning," *Scientific Reports*, 2026 (in press).

## Official code
Announced in the paper, but not found.

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| P, B, A | G, L | stack (dc) | RNN, TC | meta | n.r. | P |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The out-of-fold training of the base models (5 stratified folds) is not included.
- The type of the meta-classifier is not specified in the text; a linear layer is used as a placeholder.
- The attributes are random category ids.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
