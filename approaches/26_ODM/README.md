# ODM

> **Illustrative re-implementation, not the official code.** It shows how ODM is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
Y. Liu, Z. Liu, Z. Yang, Y.-F. Li, H. Kong, "Occlusion-aware diffusion model for pedestrian intention prediction," *IEEE Transactions on Intelligent Transportation Systems*, vol. 27, no. 3, pp. 3579–3593, 2026.

## Official code
Not found (no link in the paper and none found by a web search).

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| B, S | Gen | gate (ft) | SA, RNN | σ | MT | P |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The deformable attention and the adaptive normalisation of the denoiser are not included, and the denoiser is a single encoder instead of an encoder-decoder.
- The noise schedule is a standard linear schedule (placeholder).
- The GRU encoders are applied after the reconstruction.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
