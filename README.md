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
   - **6 Verifiable Families**: `arith_tree`, `modular_ring`, `linear_eq`, `symbolic_calc`, `tropical_dp`, and `custom_game` (where Craton invents new binary operators and tests commutativity/associativity axioms).
   - **AST-Sandboxed SymPy Verifier**: Rejects unsafe constructs before parsing and checks algebraic, modular, and equation equivalence.
   - **Open-Ended MAP-Elites Curriculum**: Driven by Schmidhuber Compression Progress ($\Delta C$) and Goldilocks frontier sampling.
   - **DreamCoder Wake-Sleep + Fisher EWC**: Compresses recurring symbolic AST subtrees into MDL-reducing lemmas and consolidates weights with Elastic Weight Consolidation.
   - **Gödel Proof-Gated Self-Update**: Rejects and rolls back any candidate update that fails to strictly improve verified held-out fitness.

## Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Run all mathematical invariant & safety tests
pytest -v

# Run CPU ablation, continual EWC, and open-ended self-play shootout
python -m craton_v2.experiments.math_shootout

# Launch Craton v2 Omni-Dashboard
python craton_server.py
```

## Cloud GPU Scaling (Kaggle)
Run `train_craton_v2_kaggle.py` on Kaggle T4/P100 GPUs to scale the Craton v2 Math-Physics Core (`d_model=256`, `n_layers=6`, `symplectic_steps=6`) with full Gödel checkpoint promotion.

## Roadmap
See [ROADMAP.md](ROADMAP.md) for the complete 6-phase engineering plan—from Phase 1 core calibration and length-invariance fixes to GPU scaling, Multi-World expansion, CI/CD hardening, and `v1.0.0` public release.
