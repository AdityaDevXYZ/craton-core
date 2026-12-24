# Craton v2 Evaluation Scorecard — `v2-gen001-step000200-141c366bb28d`

- **Run ID:** `craton_v2_kaggle_gpu_v3`
- **Git Commit:** `unknown`
- **Parameters:** `8,471,108` | **Precision:** `fp16` | **Grad Checkpointing:** `True`
- **Device:** `Tesla T4` | **Seed:** `42` | **Generation / Step:** `1 / 200`
- **Suite Fingerprint:** `5c7733b38cc38fb0`

## Headline Progress

| Metric | Baseline | Promoted Best | Delta |
| --- | ---: | ---: | ---: |
| External Benchmarks Accuracy | 0.0% | 5.6% | +5.6% |
| OOD Extrapolation Accuracy | 0.0% | 12.5% | +12.5% |
| Overall Benchmark Accuracy | 0.0% | 7.3% | +7.3% |

## Per-Suite Breakdown

| Suite | Baseline Acc | Final Acc | Gain | Baseline CE | Final CE | Solved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dm_mathematics` | 0.0% | 0.0% | +0.0% | 9.178 | 1.120 | 0/24 |
| `gsm8k_symbolic` | 0.0% | 0.0% | +0.0% | 8.254 | 3.819 | 0/24 |
| `olympiad_algebra` | 0.0% | 16.7% | +16.7% | 9.294 | 0.825 | 4/24 |
| `ood_extrapolation` | 0.0% | 12.5% | +12.5% | 9.381 | 1.764 | 3/24 |
