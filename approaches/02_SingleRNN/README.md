# SingleRNN

> **Illustrative re-implementation, not the official code.** It shows how SingleRNN is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
I. Kotseruba, A. Rasouli, J. K. Tsotsos, "Do they want to cross? Understanding pedestrian intention for behavior prediction," *IEEE Intelligent Vehicles Symposium (IV)*, 2020, pp. 1688–1693.

## Official code
[ykotseruba/PedestrianActionBenchmark](https://github.com/ykotseruba/PedestrianActionBenchmark) (MIT), implementation in the benchmark of the same authors.

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| B, S, C, Int | F | cat (ft); cat (lt) | RNN | σ | CE | B |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- The frozen VGG16 features of C are random input vectors.
- Int is a random value standing for the human-annotated intention (an oracle input).
- The trajectory decoder of the original paper is not included.
- The softsign activation of the GRU is not reproduced (the PyTorch GRU uses tanh).
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
