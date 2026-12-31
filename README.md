# 🧠 Craton v2 — Non-Euclidean, Symplectic, Self-Play Math Core

<p align="center">
  <img src="https://img.shields.io/badge/Core-Craton%20v2-00f0ff.svg">
  <img src="https://img.shields.io/badge/First%20World-Mathematics-blueviolet.svg">
  <img src="https://img.shields.io/badge/Verification-AST%20%2B%20SymPy-brightgreen.svg">
</p>

## Overview
Craton v2 replaces flat Euclidean static-weight Transformers with a modular, experimentally ablatable research architecture tailored for structured reasoning, continual learning, and open-ended self-play—starting with **the World of Mathematics**.

## Mathematical & Architectural Pillars (`craton_v2/`)
1. **Mixed-Curvature Product Manifold (`craton_v2/core/geometry.py`)**
   Embeds representations on $\mathcal{M} = \mathbb{H}^{d_h} \times \mathbb{S}^{d_s} \times \mathbb{R}^{d_e}$ using the numerically conditioned Lorentz (Hyperboloid) model for hierarchical expression trees, spherical geometry for cyclic/modular arithmetic, and Euclidean space for continuous magnitudes.
2. **Clifford Geometric Algebra & Tropical Semiring (`craton_v2/core/algebra.py`)**
   - $\mathcal{Cl}(3,0)$ multivector geometric product ($ab = a \cdot b + a \wedge b$) and norm-preserving Rotor sandwich transforms ($R x \tilde{R}$).
   - Smooth temperature-controlled Tropical $(\max, +)$ / $(\min, +)$ Bellman dynamic-programming layers.
3. **Symplectic Hamiltonian Dynamics + Adaptive Energy Halting (`craton_v2/core/dynamics.py`)**
   Splits state into generalized position $q$ and momentum $p$ evolved via an exactly reversible Stormer-Verlet (Leapfrog) integrator with energy-aware adaptive compute halting.
4. **Plastic Delta-Rule Fast Weights & VSA Memory (`craton_v2/core/memory.py`)**
   Test-time rank-1 delta-rule associative matrix $W_t = \lambda_t W_{t-1} - \eta_t (W_{t-1} \hat{k}_t - v_t) \hat{k}_t^\top$ paired with FFT-based Holographic Reduced Representations (`VSABindingLayer` & `EpisodicVSABank`).
5. **World of Mathematics, Wake-Sleep MDL & Gödel Proof Gate (`craton_v2/math_world/`)**
   - **6 Verifiable Families + Conjecture Discovery (`conjecture.py`)**: `arith_tree`, `modular_ring`, `linear_eq`, `symbolic_calc`, `tropical_dp`, and `custom_game` (`ConjectureEngine` invents custom algebraic operators, searches finite counterexamples, and proves algebraic laws with SymPy).
   - **AST-Sandboxed SymPy Verifier (`verifier.py`)**: Rejects unsafe constructs before parsing, expands Wake-Sleep `<M0>..<M15>` macros, and grades both final expressions and every intermediate derivation step (`verify_derivation` / `/steps`).
   - **Open-Ended MAP-Elites Curriculum**: Driven by Schmidhuber Compression Progress ($\Delta C$) and Goldilocks frontier sampling.
   - **Bidirectional DreamCoder Wake-Sleep + VSA Conditioning**: Compresses recurring symbolic AST subtrees into atomic tokenizer macros (`<Mk>`), conditions prompts with high-relevance VSA analog recall (`CTX` + `LIB`), and consolidates weights with Elastic Weight Consolidation.
   - **Gödel Proof-Gated Self-Update**: Rejects and rolls back any candidate update that fails to strictly improve verified held-out accuracy, step reward, or MDL/compute efficiency.

6. **External Math Benchmarks & Versioned Eval Cards (`craton_v2/benchmarks/`)**
   Standardized evaluation suites (`dm_mathematics`, `gsm8k_symbolic`, `olympiad_algebra`, and `ood_extrapolation`) plus SHA-1-versioned `.pt` checkpoints, `checkpoint_manifest.json`, and `EVAL_CARD.md` / `eval_card.json` scorecards (`craton_v2/experiments/latest_kaggle_eval_card.md`).
7. **World 2 — Sandboxed Systems & Algorithmic Code (`craton_v2/code_world/`)**
   Isolated C11 (`gcc -std=c11 -O1 -Wall -Wextra -Werror -pedantic`) and AST-allowlisted Python verification with `ConstitutionalValidator` firewall, stripped env, POSIX `rlimit` CPU/RAM/FSIZE/CORE caps, and seeded property-based tests across `c_arithmetic_bits`, `c_arrays_memory`, `py_algorithms`, and `py_systems_parser`.
8. **Hybrid `Qwen2.5-7B` + Craton v2 Neuro-Symbolic Bridge (`craton_v2/bridge/`)**
   `HybridNeuroSymbolicCortex` connects `QwenLoRABackend` (`train_lora_kaggle.py` / `generate_lora_kaggle.py`), `CratonCoreBackend`, or `RuleGuidedPlannerBackend` with SymPy step verification, `ConjectureEngine`, `SandboxedCodeVerifier`, self-repair feedback rounds, and verified-only `EpisodicVSABank` + MDL consolidation.

## Quick Start
```bash
# Install editable package with dev & safetensors persistence extras
pip install -e ".[dev,persistence]"

# Run lint/static security scan and all 38 tests
ruff check craton_v2 tests craton_server.py kaggle_runner.py train_craton_v2_kaggle.py train_lora_kaggle.py generate_lora_kaggle.py validator.py
pytest -v

# Unified craton CLI (v1.0.0)
craton --version
craton train --generations 4 --steps-per-gen 50
craton shootout --suite transfer
craton evolve --steps 20 --state-dir checkpoints/brain_state
craton eval --n-per-suite 4 --include-code
craton serve --host 127.0.0.1 --port 5000 --persist --state-dir checkpoints/brain_state --api-token "$CRATON_ADMIN_TOKEN"
```

## Self-Hosting & Deployment (`v1.0.0`)
```bash
# One-command Docker self-hosting with persistent brain_state volume
CRATON_ADMIN_TOKEN="$(openssl rand -hex 24)" docker compose up --build
```
Cloud deployment templates live in [`deploy/`](deploy/) (`cloudrun.yaml`, `hf_spaces/README.md`, `vercel.json`).

## Documentation & Artifacts
- **Technical Whitepaper:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Model Card:** [`MODEL_CARD.md`](MODEL_CARD.md)
- **Benchmark Leaderboard:** [`docs/LEADERBOARD.md`](docs/LEADERBOARD.md)
- **Kaggle / Colab Quickstart Notebook:** [`notebooks/craton_v2_quickstart.ipynb`](notebooks/craton_v2_quickstart.ipynb)

## Persistence & API Security
- **`BrainStateStore` (`craton_v2/persistence.py`):** Persists `EpisodicVSABank` (with restart-safe `blake2b` hypervector hashing), `SymbolicLibrary` lemmas, `EWCRegularizer` Fisher/anchor tensors, `OpenEndedMathCurriculum`, `GodelSelfUpdater` lineage, proven laws, and model weights in SQLite (WAL) + atomic `.safetensors` (or `weights_only=True` `.pt` fallback).
- **Hardened Server (`craton_server.py`):** Separates public read-only endpoints (`/healthz`, `/api/health`, `/api/status`, `/api/v1/public/status`, `/api/v1/public/benchmarks`, `/api/v1/public/memory/search`, SSE `/api/chat/stream`) from Bearer-protected admin triggers (`POST /api/admin/evolve`, `POST /api/admin/save`, `/evolve`, `/verify-code`), with request size caps (64 KiB), execution timeouts (`30s` interactive / `120s` evolve), `_evolve_lock` serialization, sliding-window rate limiting, strict CSP (`script-src 'self'`), `CORP: same-origin`, `Permissions-Policy`, and structured JSON logging.

## Cloud GPU Scaling (Kaggle)
Push, monitor, and download GPU runs on Kaggle (`NvidiaTeslaT4`) via `kaggle_runner.py` and `train_craton_v2_kaggle.py` using `fp16`/BF16-safe Lorentz/FFT/Delta-Rule numerics, gradient checkpointing, and cosine+warmup scheduling:
```bash
python kaggle_runner.py run \
  --slug craton-v2-math-mega-brain-gpu \
  --title "Craton v2 Math Mega-Brain GPU" \
  --kernel-type script \
  --machine-shape NvidiaTeslaT4 \
  --amp fp16 --grad-checkpoint
```
Latest verified Tesla T4 run (`8,471,108` params, `nan_skips=0`): External Accuracy `0.0% -> 5.6%` (`olympiad_algebra` `16.7%`), OOD Extrapolation `0.0% -> 12.5%`, Held-Out Accuracy `0.0% -> 18.8%`, `41` VSA episodes, and `17` MDL lemmas (`452.0` bits saved).

## Roadmap
See [ROADMAP.md](ROADMAP.md) for the complete roadmap—**all 6 phases completed (`v1.0.0`)**.
