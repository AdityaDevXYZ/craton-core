# Craton Master Roadmap — From Research Core to World-Ready System

**Current State (`v0.4.0` — Phase 2 Complete):**
Craton v2's length-invariant non-Euclidean math-physics core (`MixedCurvatureSpace`, FSAL `SymplecticHamiltonianBlock`, Chunkwise WY `DeltaRuleFastWeights`, `VSABindingLayer`, `CliffordGeometricLayer`, `TropicalBellmanLayer`) and closed-loop **World of Mathematics** (bidirectional `<M0>..<M15>` Wake-Sleep macros with AST expansion, dense step-by-step derivation verification in `SandboxedMathVerifier.verify_derivation`, `ConjectureEngine` theorem/counterexample engine, VSA-guided prompt conditioning, `GodelSelfUpdater` Proof Gate, Omni-Dashboard `/conjecture` & `/steps` routes, and Kaggle closed-loop trainer) pass 19/19 tests and 3-seed CPU ablation benchmarks (`craton_v2/experiments/latest_shootout.json`).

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

## Phase 2 — Closed-Loop Neuro-Symbolic Self-Improvement *(Completed)*
**Goal:** Close the loop so Sleep-discovered abstractions actively make Wake smarter, and expand Craton's "create your own game" capability into genuine mathematical conjecture & axiom discovery.

- [x] **Bidirectional Wake-Sleep Macros:** Extended `MathCharTokenizer` (`num_macro_tokens=16`, atomic `<M0>..<M15>` tokens at `vocab_size=111`) and `SymbolicLibrary` (`compress_expression`, nested-safe `expand_macros`, AST unification with unified signed constants and `size >= 7` composite priority, plus macro expansion inside `SandboxedMathVerifier`).
- [x] **Step-by-Step Derivation Verification:** Added `DerivationResult`, `parse_derivation`, and `SandboxedMathVerifier.verify_derivation` verifying intermediate steps (catching faulty rewrites and vacuous `0 = 0` equation tautologies, plus validating counterexample witnesses in `_verify_conjecture_step`) alongside step-by-step derivations across all `MathWorld` families and `GodelSelfUpdater` (`mean_step_reward`).
- [x] **Theorem & Conjecture Game Engine:** Built `craton_v2/math_world/conjecture.py` (`AlgebraicOperator`, `ConjectureOutcome`, `ConjectureEngine`) inventing operators, checking finite counterexamples, and proving algebraic laws (`COMMUTATIVE`, `ASSOCIATIVE`, `IDEMPOTENT`, `LEFT_DISTRIBUTIVE_ADD`, `INVOLUTION_SELF`, `LEFT_IDENTITY_EXISTS`) with SymPy; wired into `custom_game` and dashboard `/conjecture` & `/steps` endpoints.
- [x] **VSA-Guided Neural Conditioning:** Added structural-relevance-filtered `WakeSleepConsolidator.format_conditioned_prompt` (`CTX` VSA analogs with `exclude_exact=True` + `LIB` macro table) wired into `craton_server.py`, `train_craton_v2_kaggle.py`, `GodelSelfUpdater`, and `math_shootout.py`.

**Exit Gate (Verified via `--suite phase2`, 3 seeds `42, 137, 2026`, Complexity Tiers 3–5):**
- `Sleep OFF (Tiers 1–2 Static)`: `13.13% ± 3.78%` (`step_rew=0.1313`, `T5=21.21%`)
- `Sleep OFF (Equal Frontier Direct)`: `21.21% ± 7.42%` (`step_rew=0.2121`, `T5=24.24%`)
- **`Sleep ON (Closed-Loop Phase 2)`:** **`22.22% ± 6.23%`** (`step_rew=0.2449`, **`T5=33.33%`** = `+9.09%` over Equal OFF / `+12.12%` over Static OFF), **`3/3` Gödel promotions**, `24` distilled lemmas/seed (`16,152–16,284` bits MDL savings/seed), `480` VSA episodes/seed.

---

## Phase 3 — Kaggle GPU Scale-Up & External Math Benchmarks *(Completed)*
**Goal:** Scale from tiny CPU proof-of-concepts (`40d`, `80k` params) to serious GPU-trained checkpoints (`8.5M–50M+` params) and prove capabilities on external standard benchmarks.

- [x] **Automated Kaggle Kernel Pipeline:** Built zero-dependency stdlib CLI/API runner (`kaggle_runner.py` using `$KAGGLE_API_TOKEN` against `https://api.kaggle.com/v1`) to bundle `craton_v2/`, push `train_craton_v2_kaggle.py` GPU kernels (`NvidiaTeslaT4`), stream/monitor progress, and download versioned checkpoints (`craton_v2_math_best.pt`) and evaluation cards.
- [x] **GPU Stability & Mixed Precision:** Hardened Lorentz/Spherical geometry manifolds (`_safe_sinh_over_x`, smooth `sqrt(sum(v^2)+1e-12)` norms, float32 mixed-curvature wrappers), float32 FFT VSA convolution/correlation, float32 Delta-Rule/Tropical/PonderNet reductions, gradient checkpointing (`gradient_checkpointing=True` in `CratonV2Config`/`CratonV2Model` with exact gradient parity), `GradScaler`, and cosine LR + linear warmup (`nan_skips=0` over 2,000 `fp16` steps on Tesla T4).
- [x] **External Benchmark Suite:** Implemented `craton_v2/benchmarks/external_eval.py` covering deterministic canonical splits and JSONL adapters for `dm_mathematics`, `gsm8k_symbolic`, `olympiad_algebra`, and `ood_extrapolation` with SHA-256 suite fingerprinting.
- [x] **Checkpoint Versioning & Eval Cards:** Added `craton_v2/benchmarks/eval_card.py` generating SHA-1-versioned `.pt` checkpoints alongside `checkpoint_manifest.json`, `eval_card.json`, and `EVAL_CARD.md`.

**Exit Gate:** Completed 10-generation Kaggle Tesla T4 GPU run (`adityadevmahato/craton-v2-math-mega-brain-gpu`, v3, `8,471,108` parameters, `d_model=256, n_heads=8, n_layers=6, symplectic_steps=6`, `fp16` + gradient checkpointing, `3122.0s`, `0` NaN skips) producing verified checkpoint `v2-gen001-step000200-141c366bb28d` (archived scorecards in `craton_v2/experiments/latest_kaggle_eval_card.{json,md}` & `latest_kaggle_report.json`):
- **External Benchmarks (`dm_mathematics`, `gsm8k_symbolic`, `olympiad_algebra`):** `0.0% -> 5.6%` (`+5.6%`), with `olympiad_algebra` reaching `16.7%` (`4/24` solved, CE `9.294 -> 0.825`), `dm_mathematics` CE `9.178 -> 1.120`, and `gsm8k_symbolic` CE `8.254 -> 3.819`.
- **OOD Extrapolation (`ood_extrapolation`):** `0.0% -> 12.5%` (`+12.5%`, `3/24` solved, CE `9.381 -> 1.764`).
- **Held-Out Canonical Suite & Wake-Sleep:** Held-out accuracy `0.0% -> 18.8%` (`CE=0.9917`); across 10 generations Wake-Sleep expanded to `41` VSA episodes, `17` MDL lemmas (`452.0` bits saved), and `9/32` (`28.1%`) Gen-10 wake probe wins.

---

## Phase 4 — World 2 (Systems & Code) + Hybrid 7B Neuro-Symbolic Bridge *(Next Up)*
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
