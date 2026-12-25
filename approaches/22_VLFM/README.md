# VLFM

> **Illustrative re-implementation, not the official code.** It shows how VLFM is written with the five operators of the survey. It does not load data, is not trained, and does not reproduce the reported results.

## Reference
M. Azarmi, M. Rezaei, H. Wang, "Pedestrian intention prediction via vision-language foundation models," *IEEE Intelligent Vehicles Symposium (IV)*, 2025, pp. 1899–1904.

## Official code
Not found (no link in the paper and none found by a web search).

## Coding in the survey (Table 3)

| Modalities | ψ | Φ (level) | 𝒯 | g | 𝓛 + Ω | Protocol |
|---|---|---|---|---|---|---|
| V, S, Txt | FM | ovl, prompt (in) | (VLM) | text | none | P |

The details of each operator are given at the top of `model.py`.

## What `model.py` simplifies
- No vision-language model is called: `query_vlm` is a stub to be replaced by a real model.
- The APE search loop is not included; only the scoring of a prompt is shown, with a placeholder α.
- The wording of the prompt is illustrative.
- Inputs are random tensors of the right shape. No training loop.

## Run
```bash
python model.py
```
