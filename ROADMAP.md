# Craton Master Roadmap — From Research Core to World-Ready System

**Current State (`v0.2.0`, commit `2c26949`):**
Craton v2's modular math-physics neural core (`MixedCurvatureSpace`, `CliffordGeometricLayer`, `TropicalBellmanLayer`, `SymplecticHamiltonianBlock`, `DeltaRuleFastWeights`, `VSABindingLayer`) and the **World of Mathematics** (`MathWorld`, AST-sandboxed SymPy verifier, `OpenEndedMathCurriculum`, `WakeSleepConsolidator`, `GodelSelfUpdater`) are built, passing 14/14 unit tests, and benchmarked on CPU.

### Key Diagnostic Findings From Baseline CPU Shootout (`latest_shootout.json`)
Before scaling, our initial experiments revealed four concrete engineering bottlenecks to fix first:
1. **Halting Collapse:** `CratonV2 Full` collapsed `ponder_cost` to `1.0` step because `halt_head` initialized near 0 under `ponder_loss_weight=0.01`, starving iterative symplectic orbits (`Hyperbolic+Symplectic` with `ponder=1.42` beat `VanillaTransformer` on OOD depth `7.8%` vs `4.7%` at 3x fewer parameters).
2. **Absolute Positional Bottleneck:** Learned `nn.Embedding(max_seq_len)` limits OOD length/depth extrapolation when full modules are stacked.
3. **EWC Plasticity-Stability Balance:** `ewc_weight=80.0` preserved Domain A (`15.0% -> 15.0%`) while freezing Domain B learning (`0.0%`); needs tempered EWC + replay mixing.
4. **One-Way Wake-Sleep:** `SymbolicLibrary` already discovers MDL-compressing lemmas (`12` lemmas, `194` bits saved), but the neural core does not yet feed those lemmas back into Wake inference as macro-skills.

---

## Phase 1 — Core Calibration & Length-Invariance Fix *(Next Up)*
**Goal:** Make `CratonV2 Full` decisively outperform the parameter-matched `VanillaTransformerBaseline` on both In-Distribution and Out-of-Distribution depth/length generalization, while balancing continual learning retention + plasticity.

- [ ] **Fix Adaptive Halting Dynamics:** Initialize `halt_head` bias negatively (e.g. `-1.5`), add a KL/PonderNet geometric prior toward `target_steps`, and calibrate `ponder_loss_weight` so easy expressions exit in 1–2 steps and deep trees genuinely orbit 3–6 steps.
- [ ] **Length-Invariant Positional Geometry:** Replace/augment absolute `pos_emb` with Rotary Position Embeddings (RoPE) / ALiBi-style relative bias in `MixedCurvatureSpace` and attention layers for true length extrapolation.
- [ ] **Speed Up Plastic & Tropical Layers:** Vectorize or chunk `DeltaRuleFastWeights` (`chunk_size` parallel scan) and optimize `TropicalBellmanLayer` memory footprint for faster CPU iteration and high GPU throughput.
- [ ] **Calibrate Continual Learning:** Combine tempered Fisher EWC (`ewc_weight` sweep) with verified VSA-prioritized experience replay so Domain A retains >=85% relative accuracy while Domain B learns cleanly.
- [ ] **Multi-Seed Ablation Verification:** Run 3-seed CPU shootout (`math_shootout.py`) with statistical mean/std reporting.

**Exit Gate:** `CratonV2 Full` beats `VanillaTransformerBaseline` on both ID and OOD accuracy & CE at matched parameters across 3 seeds, and beats both No-EWC and naive-EWC on combined continual score.

---

## Phase 2 — Closed-Loop Neuro-Symbolic Self-Improvement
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
