# PedVLM

> **Illustrative re-implementation, not the official code.** It shows how PedVLM is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
F. Munir, S. Azam, T. Mihaylova, V. Kyrki, T. P. Kucner, "Pedestrian vision language model for intentions prediction," *IEEE Open Journal of Intelligent Transportation Systems*, vol. 6, pp. 393–406, 2025.

## Official code
[munirfarzeen/Ped_VLM.](https://github.com/munirfarzeen/Ped_VLM.) (no license declared)

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| I, OF, Txt | FM | prompt (in) | SA | text | MT | P |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- CLIP-ViT and T5 are not included; a small Transformer stands in for the T5 encoder, and the visual embeddings are random inputs.
- The text-generation loss of T5 is not included; only the intention loss is computed in the demo.
- The wording of the prompt is illustrative.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
