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

## Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Run all 25 mathematical invariant, Phase 2, and Phase 3 GPU-scale tests
pytest -v

# Run Phase 2 closed-loop 3-seed Tiers 3-5 ablation shootout
python -m craton_v2.experiments.math_shootout --suite phase2

# Run Craton v2 Omni-Dashboard (/challenge, /verify, /steps, /conjecture, /evolve)
python craton_server.py
```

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
See [ROADMAP.md](ROADMAP.md) for the complete roadmap—Phases 1, 2 & 3 completed; Phase 4 (World 2: Systems & Code + Hybrid 7B Bridge) next up.
