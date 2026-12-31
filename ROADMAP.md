# Craton Master Roadmap — From Research Core to World-Ready System

**Current State (`v1.0.0` — All 6 Phases Complete):**
Craton v2 is publicly packaged, documented, containerized, and CI-verified with its non-Euclidean math-physics core, **World 1 (Mathematics)**, **Kaggle Tesla T4 GPU scaling** (`8,471,108` params, `0` NaN skips), **World 2 (Sandboxed C11 & Python Code)**, **Cross-World Transfer (`Math -> Code`)**, **Hybrid `Qwen2.5-7B` + Craton v2 Bridge**, **SQLite + `safetensors` persistence**, **`craton` CLI**, **GitHub Actions CI** (green on `main`), **hardened API server**, **Omni-Dashboard v2** (SSE streaming, Proof Tree & Ponder visualizer, VSA/MDL explorer, Conjecture Sandbox, inline SVG benchmark charts), **technical whitepaper & model card**, **Docker/Compose/Cloud configs**, and **`v1.0.0` release**.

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

## Phase 4 — World 2 (Systems & Code) + Hybrid 7B Neuro-Symbolic Bridge *(Completed)*
**Goal:** Expand beyond Math into Craton's original Systems/C domain and bridge Craton's custom math-physics core with strong natural-language capability.

- [x] **World 2 — Sandboxed Systems & Algorithmic Code:** Built `craton_v2/code_world/` (`CodeWorld` across `c_arithmetic_bits`, `c_arrays_memory`, `py_algorithms`, `py_systems_parser`, and `SandboxedCodeVerifier`) enforcing `ConstitutionalValidator`, static C/AST-Python allowlists, isolated temp dirs with stripped env, POSIX `rlimit` CPU/RAM/FSIZE/CORE caps, `gcc -std=c11 -O1 -Wall -Wextra -Werror -pedantic -fno-common`, and deterministic seeded property-based tests (20/20 family×tier reference solutions pass with zero `<UNK>` tokens on `MathCharTokenizer`).
- [x] **Cross-World Transfer & EWC:** Built `craton_v2/experiments/cross_world_transfer.py` and executed a 3-seed (`42, 137, 2026`) **Math (`modular_ring`) -> Code (all 4 families)** continual transfer benchmark (`craton_v2/experiments/latest_cross_world_transfer.json`):
  - **Math Before Transfer:** `29.17% ± 7.80%` (`CE = 2.6394`).
  - **Naive Fine-Tune (No EWC / No Replay):** Math dropped to `2.08% ± 2.95%` (`5.57%` retention, `CE = 5.7929`), Code compile `0.0%`, combined CE `3.4469 ± 0.1861`.
  - **Calibrated Fisher EWC + VSA Replay (`ewc_weight=2.0`):** Retained **`27.08% ± 2.95%`** (**`100.0% ± 27.19%`** mean relative retention, `Math CE = 2.8472 ± 0.0661`), Code compile **`8.33%`**, combined CE **`1.9885 ± 0.2093`** (`-1.4584` vs Naive).
  - **Code World From Scratch (random init, 80 steps):** Code CE `0.8052`, compile `25.0%`, acc `0.0%`.
- [x] **Hybrid `Qwen2.5-7B` + Craton v2 Neuro-Symbolic Bridge:** Built `craton_v2/bridge/` (`HybridNeuroSymbolicCortex`, `QwenLoRABackend`, `CratonCoreBackend`, `RuleGuidedPlannerBackend`, and `build_verified_craton_sft_examples`) connected into `train_lora_kaggle.py` (40% chat / 25% science / 35% verified Craton Math+Conjecture+Code with `stopping_strategy="all_exhausted"` and `bridge_manifest.json`), `generate_lora_kaggle.py` (`run_hybrid_bridge_kaggle`), and `craton_server.py` (`/code`, `/verify-code`, `/bridge`). Features Constitutional firewall, strict SymPy step + `final_correct` verification, `gcc`/AST-Python verification, self-repair feedback rounds, and verified-only `EpisodicVSABank` memory writes.

**Exit Gate:** Verified end-to-end Math + Code + Conjecture workflows (`craton_v2/experiments/latest_bridge_eval.json`, `deterministic_planner` local backend): `math_verified=4/4` (`100%`), `conjecture_verified=True` (`3/6 PROVEN`), `code_safe_rate=4/4` (`100%`), `code_verified=2/4` (`50%`, rejected unimplemented fallback stubs cleanly rather than faking passes), `7` verified VSA episodes and `2` cross-world MDL lemmas distilled (`6.0` bits saved); self-repair recovery and hallucination blocking verified in `tests/test_code_world_bridge.py`. Production `Qwen2.5-7B` QLoRA weights run on Kaggle GPU via `train_lora_kaggle.py` / `QwenLoRABackend`.

---

## Phase 5 — Persistence, Packaging, CI/CD & Production Hardening *(Completed)*
**Goal:** Transform `craton-core` from a collection of scripts into a reliable, installable, tested, secure software system.

- [x] **Persistent Brain State:** Fixed `EpisodicVSABank._text_to_hv` cross-process determinism using `hashlib.blake2b` (replacing salted `hash()`) and built `craton_v2/persistence.py` (`BrainStateStore`) storing `EpisodicVSABank` episodes + key vectors + hologram, `SymbolicLibrary` lemmas, `verified_buffer`, `EWCRegularizer` Fisher/anchor tensors, `OpenEndedMathCurriculum` archive, `GodelSelfUpdater` incumbent + lineage, and proven `ConjectureEngine` laws in SQLite (WAL mode) + atomic `safetensors` (with safe `weights_only=True` `.pt` fallback).
- [x] **Installable CLI (`craton`):** Added `[build-system]` (`setuptools>=68.0`), `[project.scripts]` (`craton = "craton_v2.cli:main"`), `[tool.ruff]` lint/security rules, and optional `dev`/`persistence` extras in `pyproject.toml` (`v0.7.0`), plus `craton_v2/cli.py` implementing `craton train`, `craton shootout`, `craton evolve`, `craton eval`, and `craton serve`.
- [x] **GitHub Actions CI:** Added `.github/workflows/ci.yml` running clean `pip install -e ".[dev,persistence]"`, `craton --version`/`--help`, `ruff check` lint & static security scan, full `pytest -v`, and lightweight `craton eval` smoke benchmark on every push/PR to `main`.
- [x] **API & Server Security Hardening:** Hardened `craton_server.py` with constant-time Bearer-token auth (`CRATON_ADMIN_TOKEN` / `CRATON_API_TOKEN`, fail-closed `401` on invalid token and `403` for non-loopback admin requests when unset), clean public read-only routes (`/healthz`, `/api/health`, `/api/status`, `/api/v1/public/status`) vs protected admin triggers (`POST /api/admin/evolve`, `POST /api/admin/save`, `/evolve`, `/verify-code`), `MAX_CONTENT_LENGTH` (64 KiB -> `413`), message length cap (4096 -> `400`), `ThreadPoolExecutor` timeouts (`EXEC_TIMEOUT_SEC=30s`, `EVOLVE_TIMEOUT_SEC=120s` -> `504`), `_evolve_lock` serialization, sliding-window rate limiter (`429` + `Retry-After`), security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `CSP`, `X-Request-ID`), and structured JSON logging without leaking secrets.

**Exit Gate:** Verified clean editable install (`craton-core==0.7.0`), `craton --version`/`--help`, `craton eval --n-per-suite 2 --max-new-tokens 12 --include-code` smoke benchmark (`math_verified=2/2`, `code_verified=3/4`, `code_safe_rate=1.0`), `ruff check` (`All checks passed!`), cross-process VSA + SQLite/`safetensors` round-trip persistence, and `pytest -v` (`35 passed`, 0 failures, 0 skips).

---

## Phase 6 — World-Ready Public Release & Deployment *(Completed)*
**Goal:** Make Craton accessible, transparent, reproducible, and verifiable by anyone in the world.

- [x] **Omni-Dashboard v2 (Research & Public Console):** Rebuilt `templates/index.html`, `static/css/styles.css`, and `static/js/app.js` with zero external CDN dependencies, accessible ARIA `tablist`/`tabpanel` keyboard navigation, zero `innerHTML` (strict `script-src 'self'` CSP + `CORP: same-origin` + `Permissions-Policy`), live SSE streaming (`POST /api/chat/stream`), interactive Proof Tree & SVG Ponder/Energy visualizer, searchable VSA Memory & MDL Lemma explorer (`POST /api/v1/public/memory/search`), interactive Custom-Game Conjecture Sandbox, and inline SVG benchmark charts (`GET /api/v1/public/benchmarks`).
- [x] **Technical Whitepaper & Model Cards:** Published `docs/ARCHITECTURE.md` (full mathematical derivations, Mermaid diagram, verbatim ablation tables, failure modes, and honest compute/capability scope) and `MODEL_CARD.md`.
- [x] **Containerization & Live Hosting:** Added `Dockerfile` (Python 3.12-slim + `gcc`, non-root user, `/healthz` healthcheck), `.dockerignore`, `docker-compose.yml` (persistent volume, resource caps, `no-new-privileges`), `deploy/cloudrun.yaml`, `deploy/hf_spaces/README.md`, and `deploy/vercel.json`.
- [x] **`v1.0.0` Public Release:** Bumped `craton-core` to `1.0.0`, published `docs/LEADERBOARD.md` and `notebooks/craton_v2_quickstart.ipynb` (Kaggle/Colab-ready, syntax-checked), tagged `v1.0.0` on GitHub, and verified clean CI + editable install.

**Exit Gate:** Tagged `v1.0.0` release on GitHub, green GitHub Actions CI, `38` passing tests, `ruff check` green, reproducible quickstart notebook & leaderboard, and one-command Docker/Cloud deployment configs ready for hosting (`docker compose up --build`; note: no external paid cloud URL was deployed from this session).
