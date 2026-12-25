# TrouSPI-Net

> **Illustrative re-implementation, not the official code.** It shows how TrouSPI-Net is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
J. Gesnouin, S. Pechberti, B. Stanciulescu, F. Moutarde, "TrouSPI-Net: Spatio-temporal attention on parallel atrous convolutions and U-GRUs for skeletal pedestrian crossing prediction," *16th IEEE International Conference on Automatic Face and Gesture Recognition (FG)*, 2021, pp. 1–7.

## Official code
Not found (no link in the paper and none found by a web search).

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| P, B, S | F, E | att (lt) | TC, RNN | σ | wCE | B |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The U-GRU is replaced by a standard GRU.
- Only the channel part of CBAM is kept, and the three dilation rates (1, 2, 4) are placeholders; the paper does not give their values in the text.
- The class weights are set to 1 in the demo; in the paper they are the inverse class frequencies.
- The Ranger optimiser is not included.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
