# Craton v2 Benchmark Leaderboard (`v1.0.0`)

Every row links directly to an archived JSON scorecard inside `craton_v2/experiments/` with exact seeds, parameter counts, devices, and suite fingerprints.

## 1. External & OOD Math Suites (GPU Scale-Up)
Suite fingerprint: `5c7733b38cc38fb0` (`deterministic_canonical_seed_9042`, 24 tasks/suite, 96 total).

| Run / Checkpoint | Params | Device / Prec | External Acc | `olympiad_algebra` | `ood_extrapolation` | `dm_mathematics` CE | `gsm8k_symbolic` CE | Artifact |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline (Untrained Gen 0) | `8,471,108` | Tesla T4 / `fp16` | `0.0%` | `0.0%` (CE `9.294`) | `0.0%` (CE `9.381`) | `9.178` | `8.254` | `latest_kaggle_eval_card.json` |
| **`v2-gen001-step000200-141c366bb28d`** | **`8,471,108`** | **Tesla T4 / `fp16`** | **`5.6%`** | **`16.7%` (CE `0.825`)** | **`12.5%` (CE `1.765`)** | **`1.120`** | **`3.819`** | `latest_kaggle_eval_card.json` |

## 2. $\mathbb{Z}_5$ Sequential State-Tracking (3 Seeds: `42, 137, 2026`)
| Model | Params | ID Acc | ID CE | OOD Acc | OOD CE | Artifact |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`CratonV2 Full (All Combined)`** | **`76,580`** | **`30.55%`** | **`0.7260`** | **`32.78%`** | **`0.7507`** | `latest_shootout.json` |
| `VanillaTransformer (RoPE)` | `77,016` | `30.00%` | `0.7481` | `31.67%` | `0.7777` | `latest_shootout.json` |
| `Hyperbolic+Symplectic` | `25,880` | `26.67%` | `0.7542` | `26.67%` | `0.7845` | `latest_shootout.json` |
| `FastWeights+VSA+Tropical` | `82,460` | `28.89%` | `0.7249` | `25.00%` | `0.7662` | `latest_shootout.json` |
| `VanillaTransformer (AbsPos)` | `76,936` | `27.78%` | `0.7918` | `16.67%` | `3.8329` | `latest_shootout.json` |

## 3. Closed-Loop Wake-Sleep (Phase 2, 3 Seeds, Tiers 3–5)
| Arm | Tiers 3–5 Acc | Step Reward | Tier 5 Acc | Artifact |
| --- | ---: | ---: | ---: | --- |
| **`Sleep ON (Closed-Loop Phase 2)`** | **`22.22%`** | **`0.2449`** | **`33.33%`** | `latest_shootout.json` |
| `Sleep OFF (Equal Frontier Direct)` | `21.21%` | `0.2121` | `24.24%` | `latest_shootout.json` |
| `Sleep OFF (Tiers 1-2 Static)` | `13.13%` | `0.1313` | `21.21%` | `latest_shootout.json` |

## 4. Cross-World Continual Transfer (`Math -> Code`, 3 Seeds)
| Condition | Math Retention | Math CE | Code CE | Code Compile | Combined CE | Artifact |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`ewc_vsa_replay`** | **`100.00%`** | **`2.8472`** | `1.1298` | **`8.33%`** | **`1.9885`** | `latest_cross_world_transfer.json` |
| `naive_finetune` | `5.57%` | `5.7929` | `1.1008` | `0.00%` | `3.4469` | `latest_cross_world_transfer.json` |
| `code_scratch` (no Math pretraining) | — | — | `0.8052` | `25.00%` | — | `latest_cross_world_transfer.json` |
