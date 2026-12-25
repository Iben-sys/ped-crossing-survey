# PCPA

> **Illustrative re-implementation, not the official code.** It shows how PCPA is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
I. Kotseruba, A. Rasouli, J. K. Tsotsos, "Benchmark for evaluating pedestrian action prediction," *IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*, 2021, pp. 1257–1267.

## Official code
[ykotseruba/PedestrianActionBenchmark](https://github.com/ykotseruba/PedestrianActionBenchmark) (MIT)

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| C, B, P, S | F | att (lt) | RNN, TC | σ | CE | B |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The frozen C3D is replaced by a small 3D-convolution stack, so the file runs without pre-trained weights.
- Inputs are random tensors of the right shape. Keypoints are not extracted.
- No training loop: the file only checks that the model runs and returns a probability and the modality weights α.

## Run
```bash
python model.py
```
