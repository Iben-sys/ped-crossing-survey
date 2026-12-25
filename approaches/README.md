# Approaches: illustrative re-implementations

> **These files are not the official code of the approaches.** Each `model.py` was written for the survey from the description given in the paper. It shows how the approach is written with the five operators of the unified formulation, ŷ = g(𝒯(Φ(ψ(x)))), trained with 𝓛 + λΩ. The models do not load data, are not trained, and do not reproduce the reported results. The official code, when it exists, is linked in each folder.

## Content
- `common/operators.py`: the shared operators: fusion Φ (concat, att, gate, prod, cross), temporal models 𝒯 and decisions g.
- `common/blocks.py`: helper blocks: graph convolutions, drawing on images, small stand-ins for pre-trained extractors.
- One folder per approach, numbered in the order of Table 3 of the survey, with a `README.md` (reference, official code, coding in the survey, simplifications) and a `model.py`.
- `run_all.py`: runs the 29 models on random inputs.

## Requirements and use
Python 3 and PyTorch (tested with PyTorch 2.0.1).

```bash
python run_all.py              # all models
python 04_PCPA/model.py        # one model
```

The list of the 29 approaches, with links to their folders and to their official code, is in the [main README](../README.md).
