# Craton Master Roadmap — From Research Core to World-Ready System

**Current State (`v0.3.0` — Phase 1 Calibrated):**
Craton v2's length-invariant non-Euclidean math-physics core (`MixedCurvatureSpace` with multi-head Q/K/V, manifold RoPE, ALiBi, and smooth squared Lorentz/Spherical distances; FSAL `SymplecticHamiltonianBlock` with PonderNet truncated-geometric KL halting; exact Chunkwise WY `DeltaRuleFastWeights`; length-invariant `VSABindingLayer`; BLAS-contracted `CliffordGeometricLayer`; grouped `TropicalBellmanLayer`) and the **World of Mathematics** (DoS-hardened AST-sandboxed SymPy verifier, `MathWorld` + `generate_modular_chain`, `OpenEndedMathCurriculum`, `WakeSleepConsolidator` with normalized Fisher EWC + VSA replay, and batched `GodelSelfUpdater`) pass 16/16 unit tests and 3-seed CPU ablation benchmarks (`craton_v2/experiments/latest_shootout.json`).

---

## Phase 1 — Core Calibration & Length-Invariance Fix *(Completed)*
**Goal:** Make `CratonV2 Full` decisively outperform the parameter-matched `VanillaTransformerBaseline` on both In-Distribution and Out-of-Distribution depth/length generalization, while balancing continual learning retention + plasticity.

- [x] **Fix Adaptive Halting Dynamics:** Initialized `halt_head` bias negatively (`-1.5`), implemented exact bisection-solved truncated geometric PonderNet KL prior (`target_steps=2.5`), and stabilized Hamiltonian potential energy (`energy_drift` reduced from `1.566` down to `0.04–0.06`, `ponder_cost` stabilized at `2.44–2.48` steps instead of collapsing to `1.0`).
- [x] **Length-Invariant Positional Geometry:** Removed absolute `pos_emb` bottleneck in `CratonV2Model` and implemented isometric Manifold RoPE + per-head ALiBi relative distance bias + smooth `log1p` squared Lorentzian & Spherical distances in `MixedCurvatureSpace`.
- [x] **Speed Up Plastic & Tropical Layers:** Implemented exact Chunkwise WY triangular inversion in `DeltaRuleFastWeights` (`chunk_size=32`), multi-group `TropicalBellmanLayer`, BLAS Cayley contraction in `CliffordGeometricLayer`, FSAL Leapfrog force caching, and bucketed batched evaluation.
- [x] **Calibrate Continual Learning:** Added global Fisher normalization/clamping (`EWCRegularizer`) and VSA-prioritized experience replay (`WakeSleepConsolidator.sample_replay`). On Domain A (`modular_ring`) → Domain B (`custom_game`), `Calibrated EWC + VSA Replay` achieved **110% relative retention** (`25.0% → 27.5%`, CE `1.093 → 1.051`) and best combined CE (`1.177` vs `1.409` No-EWC / `1.373` Naive-EWC).
- [x] **Multi-Seed Ablation Verification:** Executed 3-seed (`42, 137, 2026`) CPU shootouts against matched-parameter `VanillaTransformer (AbsPos)` (`76,936` params) and `VanillaTransformer (RoPE)` (`77,016` params):
  - **Shootout 1A ($\mathbb{Z}_5$ Sequential State-Tracking `3–5 → 7–10` steps):** `CratonV2 Full` (`76,580` params) beat **both** baselines across all 4 metrics — ID `30.55%` (`ce=0.726`) and OOD `32.78%` (`ce=0.751`) vs `Vanilla AbsPos` (`27.78% / 16.67%`, `ce=0.792 / 3.833`) and `Vanilla RoPE` (`30.00% / 31.67%`, `ce=0.748 / 0.778`).
  - **Shootout 1B (4-Family Multi-Domain MathWorld):** `CratonV2 Full` beat `Vanilla AbsPos` across all 4 metrics (`7.50% / 2.92%`, `ce=1.407 / 3.315` vs `4.58% / 1.67%`, `ce=1.592 / 3.915`) and achieved lower ID & OOD CE than `Vanilla RoPE` (`1.407 / 3.315` vs `1.436 / 3.439`) at matched accuracy (`7.50% / 2.92%`).

---

## Phase 2 — Closed-Loop Neuro-Symbolic Self-Improvement *(Next Up)*
**Goal:** Close the loop so Sleep-discovered abstractions actively make Wake smarter, and expand Craton's "create your own game" capability into genuine mathematical conjecture & axiom discovery.

- [ ] **Bidirectional Wake-Sleep Macros:** Inject discovered `SymbolicLibrary` lemmas into the tokenizer/prompt macro table and support AST macro-expansion before SymPy verification so Craton solves deeper derivations in fewer tokens.
- [ ] **Step-by-Step Derivation Verification:** Support multi-line scratchpads (`STEP 1 ... -> STEP k ... -> ANS ...`) where `SandboxedMathVerifier` verifies every intermediate algebraic transformation, giving dense step-level rewards instead of sparse final-answer-only feedback.
- [ ] **Theorem & Conjecture Game Engine:** Upgrade `custom_game` so Craton invents new algebraic operators/axioms, proposes candidate identities, searches for finite counterexamples, and proves valid laws symbolically with SymPy.
- [ ] **VSA-Guided Neural Conditioning:** Wire `EpisodicVSABank` retrieved hints directly into inference prompts / conditioning tokens during hard Frontier challenges.

**Exit Gate:** Enabling Sleep-discovered lemmas + VSA retrieval produces a statistically significant accuracy jump on Complexity Tiers 3–5 compared to the same model with Sleep disabled.

---

## Phase 3 — Kaggle GPU Scale-Up & External Math Benchmarks
**Goal:** Scale from tiny CPU proof-of-concepts (`40d`, `80k` params) to serious GPU-trained checkpoints (`10M–50M+` params) and prove capabilities on external standard benchmarks.

- [ ] **Automated Kaggle Kernel Pipeline:** Add CLI/scripted workflow (`kaggle_runner.py`) using `$KAGGLE_API_TOKEN` to push `train_craton_v2_kaggle.py`, monitor GPU training runs, and download promoted checkpoints (`craton_v2_math_best.pt`).
- [ ] **GPU Stability & Mixed Precision:** Validate `fp16`/BF16-safe Lorentz clamping, gradient checkpointing for deep symplectic orbits, and cosine LR + warmup schedules on Kaggle T4/P100.
- [ ] **External Benchmark Suite:** Add standardized evaluation adapters for public math suites (e.g., DeepMind Mathematics modules, GSM8K-symbolic/arithmetic subsets, and held-out Olympiad/algebra transforms) alongside OOD depth suites.
- [ ] **Checkpoint Versioning & Eval Cards:** Save reproducible training configs, random seeds, and evaluation scorecards per checkpoint.

**Exit Gate:** Complete multi-generation GPU run on Kaggle producing a reproducible checkpoint with logged external + OOD benchmark gains.

---

## Phase 4 — World 2 (Systems & Code) + Hybrid 7B Neuro-Symbolic Bridge
**Goal:** Expand beyond Math into Craton's original Systems/C domain and bridge Craton's custom math-physics core with strong natural-language capability.

- [ ] **World 2 — Sandboxed Systems & Algorithmic Code:** Build `craton_v2/code_world/` with isolated subprocess/container execution (`gcc -Wall -Werror` + Python sandbox + `rlimit` CPU/RAM caps), property-based unit tests, and `ConstitutionalValidator` enforcement.
- [ ] **Cross-World Transfer & EWC:** Test continual transfer from Math World -> Code World without forgetting math verification skills.
- [ ] **Hybrid `Qwen2.5-7B` + Craton v2 Neuro-Symbolic Bridge:** Connect the Kaggle QLoRA language backbone (`train_lora_kaggle.py`) with Craton v2's `SandboxedMathVerifier`, `EpisodicVSABank`, `SymbolicLibrary`, and `GodelSelfUpdater`—using neural intuition for fluent decomposition and Craton's verifier + VSA/MDL engine as the grounded truth & memory cortex.

**Exit Gate:** Craton solves and verifies tasks across both Math World and Code World end-to-end, with natural-language explanations backed by verified symbolic/compiler proofs.

---

## Phase 5 — Persistence, Packaging, CI/CD & Production Hardening
**Goal:** Transform `craton-core` from a collection of scripts into a reliable, installable, tested, secure software system.

- [ ] **Persistent Brain State:** Store `EpisodicVSABank`, `SymbolicLibrary` lemmas, `OpenEndedMathCurriculum` archive, and `GodelSelfUpdater` lineage in SQLite + `safetensors`/PyTorch checkpoints so Craton remembers across restarts.
- [ ] **Installable CLI (`craton`):** Add console entrypoints in `pyproject.toml`: `craton train`, `craton shootout`, `craton evolve`, `craton eval`, and `craton serve`.
- [ ] **GitHub Actions CI:** Automated workflow running `pytest`, linting/formatting (`ruff`), security checks, and lightweight smoke benchmarks on every commit/PR.
- [ ] **API & Server Security Hardening:** Add bearer-token auth option, request size & execution timeouts, structured logging, rate limiting, and clean separation of read-only public endpoints vs admin `/evolve` triggers in `craton_server.py`.

**Exit Gate:** Clean `pip install -e .` on a fresh machine, green CI pipeline, persistent brain state across restarts, and zero unguarded execution surfaces.

---

## Phase 6 — World-Ready Public Release & Deployment
**Goal:** Make Craton accessible, transparent, reproducible, and verifiable by anyone in the world.

- [ ] **Omni-Dashboard v2 (Research & Public Console):** Live streaming inference, interactive proof-tree & energy/ponder-step visualizer, VSA memory & lemma explorer, custom-game sandbox, and real-time training/shootout charts.
- [ ] **Technical Whitepaper & Model Cards:** Publish `docs/ARCHITECTURE.md` (full mathematical derivations, ablation tables, failure modes, and honest compute/capability scope) and `MODEL_CARD.md`.
- [ ] **Containerization & Live Hosting:** Provide `Dockerfile` + `docker-compose.yml` and deployment configs (Cloud Run / Hugging Face Spaces / Vercel UI + GPU backend) for one-command self-hosting or public live demo.
- [ ] **`v1.0.0` Public Release:** Tag release on GitHub with pre-trained weights, reproducible quickstart notebook for Kaggle/Colab, and benchmark leaderboard.

**Exit Gate:** Tagged `v1.0.0` release on GitHub, live accessible demo, and end-to-end verified clean-environment reproduction.
