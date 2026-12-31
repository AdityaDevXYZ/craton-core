# Model Card — Craton v2 (`v1.0.0`)

## Model Overview
- **Model Family:** `CratonV2Model` (Mixed-Curvature Lorentz × Spherical × Euclidean + Clifford $\mathcal{Cl}(3,0)$ + Tropical Bellman + FSAL Symplectic Leapfrog + Chunkwise WY Delta-Rule Fast Weights + FFT VSA Memory + Adaptive PonderNet Halting)
- **Version:** `v1.0.0` (Reference GPU checkpoint: `v2-gen001-step000200-141c366bb28d`)
- **Tokenizer:** `MathCharTokenizer` (`vocab_size=111`, character-level + `<M0>..<M15>` Wake-Sleep atomic macros)
- **Developer:** `AdityaDevXYZ` (`craton-core`)
- **Backbone Bridge:** Optional `Qwen/Qwen2.5-7B` 4-bit NF4 QLoRA adapter (`train_lora_kaggle.py` / `QwenLoRABackend`) paired with `HybridNeuroSymbolicCortex`

## Intended Use
- Research and experimentation on non-Euclidean/physics-inspired neural architectures, continual learning (EWC + VSA Replay), MDL program induction, and verifiable symbolic/systems reasoning.
- Educational exploration of step-by-step math grading (`SandboxedMathVerifier`), custom algebraic axiom discovery (`ConjectureEngine`), and Constitutional C11/Python code verification (`SandboxedCodeVerifier`).

## Out-of-Scope & Prohibited Uses
- Not a drop-in replacement for frontier general-purpose LLMs on open-domain chat, medical/legal advice, or production software generation without independent human review.
- Do not expose unauthenticated `/api/admin/evolve` or untrusted code execution directly to the public internet without container-level isolation (seccomp/gVisor) and `CRATON_ADMIN_TOKEN`.

## Training Data & Compute
- **World 1 (Mathematics):** Procedurally generated, AST-SymPy-verified tasks across `arith_tree`, `modular_ring`, `linear_eq`, `symbolic_calc`, `tropical_dp`, and `custom_game`.
- **World 2 (Systems & Code):** Procedurally generated C11 and Python tasks verified by `ConstitutionalValidator`, `gcc -std=c11 -O1 -Wall -Wextra -Werror -pedantic -fno-common`, AST-allowlisted `python3 -I`, POSIX `rlimit` caps, and seeded property-based tests.
- **Hybrid QLoRA Mix (`train_lora_kaggle.py`):** 40% `OpenAssistant/oasst1`, 25% `ccdv/arxiv-summarization`, 35% Craton-verified Math/Conjecture/Code traces (`stopping_strategy="all_exhausted"`).
- **Verified GPU Run (`craton_v2_kaggle_gpu_v3`):** `8,471,108` parameters (`d_model=256`, `n_heads=8`, `n_layers=6`, `symplectic_steps=6`, `max_seq_len=320`), `fp16` AMP + gradient checkpointing, `1` × NVIDIA **Tesla T4** on Kaggle, `3122.04s`, **`0` NaN skips**.

## Quantitative Evaluation Summary
| Artifact | Metric | Result |
| --- | --- | ---: |
| `latest_kaggle_eval_card.json` (T4, `8.47M`) | External Benchmarks Accuracy (`dm_math`, `gsm8k_sym`, `olympiad_alg`) | `0.0% -> 5.6%` (`olympiad_algebra`: `16.7%`) |
| `latest_kaggle_eval_card.json` (T4, `8.47M`) | OOD Extrapolation Accuracy | `0.0% -> 12.5%` (`CE 9.381 -> 1.765`) |
| `latest_kaggle_eval_card.json` (T4, `8.47M`) | Held-Out Canonical Accuracy | `0.0% -> 18.8%` (`CE=0.9917`) |
| `latest_shootout.json` (CPU, `76.6K`, 3 seeds) | $\mathbb{Z}_5$ OOD State Tracking (`CratonV2 Full` vs `Vanilla AbsPos`/`RoPE`) | `32.78%` vs `16.67%` / `31.67%` |
| `latest_shootout.json` (CPU, 3 seeds) | Phase 2 Closed-Loop Tier 5 (`Sleep ON` vs `Equal OFF` / `Static OFF`) | `33.33%` vs `24.24%` / `21.21%` |
| `latest_cross_world_transfer.json` (CPU, 3 seeds) | `Math -> Code` Retention (`EWC+VSA` vs `Naive Fine-Tune`) | `100.0%` vs `5.57%` (`Combined CE 1.989` vs `3.447`) |
| `latest_bridge_eval.json` (`deterministic_planner`) | Mixed Math + Code + Conjecture Verification | `math=4/4`, `code_safe=4/4`, `code_ok=2/4`, `conj=3/6 PROVEN` |

## Safety & Guardrails
- `ConstitutionalValidator` blocks unsafe C memory/shell/obfuscation patterns (`strcpy`, `gets`, `system`, `execve`, hex shellcode).
- `SandboxedMathVerifier` blocks arbitrary Python execution via strict AST node/call allowlists.
- `SandboxedCodeVerifier` blocks dangerous C headers/calls and Python imports/dunders/attributes with `rlimit` caps.
- `HybridNeuroSymbolicCortex` never writes unverified or rejected proposals into `EpisodicVSABank`.
- `GodelSelfUpdater` blocks self-modification candidates that fail to strictly improve verified held-out fitness.

## Limitations
- `gsm8k_symbolic` exact accuracy on the standalone `8.47M` character-level core is `0.0%` (CE reduced from `8.254` to `3.819`); longer GPU training and/or the `Qwen2.5-7B` QLoRA bridge are needed for multi-step word problems.
- Binary checkpoint files (`.pt`, `.safetensors`) are excluded from git (`checkpoints/`); reproduce directly via `kaggle_runner.py` or `craton train`.

## Reproduction
```bash
pip install -e ".[dev,persistence]"
pytest -v
craton eval --n-per-suite 4 --include-code
python -m craton_v2.experiments.cross_world_transfer
python kaggle_runner.py run --slug craton-v2-math-mega-brain-gpu --kernel-type script --machine-shape NvidiaTeslaT4 --amp fp16 --grad-checkpoint
```
