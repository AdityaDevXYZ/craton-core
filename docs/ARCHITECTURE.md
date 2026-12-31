# Craton v2 Technical Architecture & Whitepaper

**Release:** `v1.0.0` | **Repository:** `AdityaDevXYZ/craton-core` | **License / Safety Gate:** `ConstitutionalValidator` + AST-Sandboxed SymPy + `gcc -Wall -Wextra -Werror` / AST-Python

## 1. Executive Summary
Craton v2 is a neuro-symbolic research architecture designed to investigate structured reasoning, length extrapolation, continual learning without catastrophic forgetting, and verified self-improvement—starting with **World 1 (Mathematics)** and expanding into **World 2 (Systems C11 & Algorithmic Python)**. Rather than relying exclusively on flat Euclidean self-attention over static weights, Craton combines non-Euclidean geometry, Clifford geometric algebra, tropical dynamic programming, symplectic Hamiltonian dynamics with adaptive halting, test-time delta-rule fast weights, holographic VSA memory, bidirectional MDL Wake-Sleep abstraction, and proof-gated self-modification.

```mermaid
flowchart LR
    U[User / API / CLI] --> R[Router + Constitutional Firewall]
    R --> N["CratonV2Model (H x S x R + Cl(3,0) + Tropical + Symplectic + DeltaRule + VSA)"]
    R --> Q["Hybrid Bridge (Qwen2.5-7B QLoRA / CratonCore / Deterministic Planner)"]
    N --> V1["SandboxedMathVerifier (AST + SymPy + Derivation Grader)"]
    N --> V2["SandboxedCodeVerifier (gcc -Wall -Werror + AST-Python + rlimit)"]
    Q --> V1
    Q --> V2
    V1 --> C["ConjectureEngine (Counterexamples + SymPy Proofs)"]
    V1 -->|Verified Only| M["EpisodicVSABank (blake2b HRR) + SymbolicLibrary (MDL)"]
    V2 -->|Verified Only| M
    C -->|Proven Laws| M
    M --> S["Wake-Sleep Consolidator + Calibrated Fisher EWC"]
    S --> G["GodelSelfUpdater Proof Gate"]
    G --> P["BrainStateStore (SQLite WAL + safetensors)"]
```

## 2. Core Mathematical Formulations (`craton_v2/core/`)

### 2.1 Mixed-Curvature Product Manifold (`geometry.py`)
Representations embed on the product manifold $\mathcal{M} = \mathbb{H}^{d_h}_c \times \mathbb{S}^{d_s}_k \times \mathbb{R}^{d_e}$:
- **Lorentz (Hyperboloid) Factor $\mathbb{H}^{d_h}_c$:** Points satisfy $\langle x, x \rangle_{\mathcal{L}} = -x_0^2 + \sum_{i=1}^{d_h} x_i^2 = -1/c$. Smooth tangent projection uses $\exp_0^c(v)$ with `sqrt(sum(v^2) + 1e-12)` norms and `fp16`-safe clamping (`u <= 10.0`, `max_n = 8.5 / sqrt(c)`), preventing `cosh` overflow on Tesla T4 GPUs.
- **Spherical Factor $\mathbb{S}^{d_s}_k$:** Embeds cyclic/modular arithmetic residues on constant positive curvature spheres.
- **Length-Invariant Relative Geometry:** Absolute positional embeddings are replaced (`use_pos_emb=False`) by isometric Manifold RoPE + per-head ALiBi distance bias, promoting `float32` inside `MixedCurvatureSpace` attention logits for `fp16`/`bf16` stability.

### 2.2 Clifford Geometric Algebra & Tropical Semiring (`algebra.py`)
- **$\mathcal{Cl}(3,0)$ Geometric Layer:** Evaluates the 8-dimensional multivector geometric product $ab = a \cdot b + a \wedge b$ using a precomputed BLAS Cayley contraction tensor and norm-preserving Rotor sandwich transforms $R x \tilde{R}$.
- **Tropical Bellman Layer:** Implements smooth LogSumExp-relaxed $(\max, +)$ and $(\min, +)$ matrix semirings in `float32` to align inductive biases with dynamic programming and shortest-path recurrences.

### 2.3 Symplectic Hamiltonian Dynamics & Adaptive Halting (`dynamics.py`)
Hidden states split into generalized position $q$ and momentum $p$ evolved via a reversible First-Same-As-Last (FSAL) Stormer-Verlet (Leapfrog) integrator:
$$p_{t+1/2} = p_t - \frac{\Delta t}{2} \nabla_q V(q_t), \quad q_{t+1} = q_t + \Delta t \, p_{t+1/2}, \quad p_{t+1} = p_{t+1/2} - \frac{\Delta t}{2} \nabla_q V(q_{t+1})$$
Halting probabilities use a negatively initialized `halt_head` bias (`-1.5`) regularized by a bisection-solved truncated geometric PonderNet KL prior (`target_ponder_steps=2.5`), stabilizing mean ponder steps near `2.44–2.48` and energy drift near `0.04–0.06` instead of collapsing to `1.0`.

### 2.4 Plastic Delta-Rule Fast Weights & VSA Memory (`memory.py`)
- **Chunkwise WY Delta-Rule:** Implements test-time associative memory $W_t = \lambda_t W_{t-1} - \eta_t (W_{t-1} \hat{k}_t - v_t) \hat{k}_t^\top$ with exact Chunkwise WY triangular inversion (`chunk_size=32`) in `float32` for GPU/CPU throughput.
- **Holographic Reduced Representations (HRR / VSA):** Uses `float32` FFT circular convolution/correlation (`VSABindingLayer`) and a persistent `EpisodicVSABank` with **process-deterministic `blake2b` trigram hashing** (replacing Python's salted `hash()` so memory remains valid across restarts).

## 3. Closed-Loop Learning, Verification & Worlds

### 3.1 World 1 — Mathematics (`craton_v2/math_world/`)
- **6 Task Families:** `arith_tree`, `modular_ring`, `linear_eq`, `symbolic_calc`, `tropical_dp`, and `custom_game`.
- **AST-Sandboxed SymPy Verifier (`verifier.py`):** Rejects unsafe Python AST constructs before parsing, expands Wake-Sleep `<M0>..<M15>` macros (`vocab_size=111`, atomic tokens), and grades both final equivalence and every intermediate derivation step (`verify_derivation`), catching vacuous `0 = 0` tautologies and faulty rewrites.
- **Conjecture Engine (`conjecture.py`):** Invents custom binary operators $g(u,v) = c_1 u v + c_2 u + c_3 v + c_4$, executes finite counterexample searches, and attempts SymPy proofs for `COMMUTATIVE`, `ASSOCIATIVE`, `IDEMPOTENT`, `LEFT_DISTRIBUTIVE_ADD`, `INVOLUTION_SELF`, and `LEFT_IDENTITY_EXISTS`.
- **Bidirectional MDL Wake-Sleep & EWC (`sleep.py`):** Compresses recurring AST subtrees into `<Mk>` macros only when $L_{\text{before}} > L(\text{macro}) + L_{\text{after}}$; consolidates Fisher diagonals with global normalization/clamping (`max_fisher=10.0`).
- **Gödel Proof Gate (`evolution.py`):** Rejects and rolls back candidate model states unless `composite_fitness()` strictly improves on held-out ground truth (`+1e-4` margin).

### 3.2 World 2 — Systems & Algorithmic Code (`craton_v2/code_world/`)
- **4 Families (`c_arithmetic_bits`, `c_arrays_memory`, `py_algorithms`, `py_systems_parser`)** designed inside `MathCharTokenizer`'s 111-token alphabet (zero `<UNK>` tokens on targets).
- **Sandboxed Execution (`verifier.py`):** Runs `ConstitutionalValidator` first, enforces C static bans (`popen`, `fork`, `exec*`, `sprintf`, `strcat`, `asm`, `syscall`, file/net headers) and a strict Python AST allowlist, isolates runs in temp dirs with stripped env and POSIX `rlimit` (`RLIMIT_CPU`, `RLIMIT_AS`, `RLIMIT_FSIZE`, `RLIMIT_CORE`), compiles C with `gcc -std=c11 -O1 -Wall -Wextra -Werror -pedantic -fno-common`, runs Python via `python3 -I`, and checks edge-case + seeded property-based tests.

### 3.3 Hybrid `Qwen2.5-7B` + Craton v2 Bridge (`craton_v2/bridge/`)
`HybridNeuroSymbolicCortex` accepts pluggable `LLMBackend` implementations (`QwenLoRABackend` for 4-bit NF4 QLoRA on Kaggle GPU, `CratonCoreBackend` for local `CratonV2Model`, or `RuleGuidedPlannerBackend` transparently tagged `deterministic_planner`), feeding failures back for self-repair and writing **only formally verified artifacts** into `EpisodicVSABank`.

## 4. Empirical Ablations & Verified Results

### 4.1 Phase 1 — $\mathbb{Z}_5$ Sequential State Tracking (3 Seeds: `42, 137, 2026`, from `latest_shootout.json`)
| Model | Params | ID Acc | ID CE | OOD Acc | OOD CE | Ponder (OOD) | Energy Drift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `VanillaTransformer (AbsPos)` | `76,936` | `27.78% ± 3.14%` | `0.7918` | `16.67% ± 8.16%` | `3.8329` | `2.000` | `0.0000` |
| `VanillaTransformer (RoPE)` | `77,016` | `30.00% ± 2.72%` | `0.7481` | `31.67% ± 4.08%` | `0.7777` | `2.000` | `0.0000` |
| `Hyperbolic+Symplectic` | `25,880` | `26.67% ± 3.60%` | `0.7542` | `26.67% ± 6.81%` | `0.7845` | `2.446` | `0.0626` |
| `FastWeights+VSA+Tropical` | `82,460` | `28.89% ± 5.50%` | `0.7249` | `25.00% ± 2.72%` | `0.7662` | `1.000` | `0.0000` |
| **`CratonV2 Full (All Combined)`** | **`76,580`** | **`30.55% ± 3.93%`** | **`0.7260`** | **`32.78% ± 6.85%`** | **`0.7507`** | **`2.468`** | **`0.0600`** |

### 4.2 Phase 2 — Closed-Loop Wake-Sleep Ablation (3 Seeds, Tiers 3–5, from `latest_shootout.json`)
| Arm | Tiers 3–5 Acc | Step Reward | Tier 5 Acc |
| --- | ---: | ---: | ---: |
| `Sleep OFF (Tiers 1-2 Static)` | `13.13% ± 3.78%` | `0.1313` | `21.21% ± 8.57%` |
| `Sleep OFF (Equal Frontier Direct)` | `21.21% ± 7.42%` | `0.2121` | `24.24% ± 8.57%` |
| **`Sleep ON (Closed-Loop Phase 2)`** | **`22.22% ± 6.23%`** | **`0.2449`** | **`33.33% ± 8.57%`** |

### 4.3 Phase 3 — Kaggle Tesla T4 GPU Run (`craton_v2_kaggle_gpu_v3`, `8,471,108` params, `fp16`, `0` NaN skips)
Source: `craton_v2/experiments/latest_kaggle_eval_card.json` (checkpoint `v2-gen001-step000200-141c366bb28d`, suite fingerprint `5c7733b38cc38fb0`, `3122.04s`):
| Suite | Baseline Acc | Final Acc | Baseline CE | Final CE | Solved |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dm_mathematics` | `0.0%` | `0.0%` | `9.1777` | `1.1200` | `0/24` |
| `gsm8k_symbolic` | `0.0%` | `0.0%` | `8.2544` | `3.8191` | `0/24` |
| `olympiad_algebra` | `0.0%` | **`16.7%`** | `9.2936` | **`0.8248`** | `4/24` |
| `ood_extrapolation` | `0.0%` | **`12.5%`** | `9.3808` | **`1.7645`** | `3/24` |

Held-out canonical accuracy reached `18.75%` (`CE=0.9917`), with `41` VSA episodes and `17` MDL lemmas (`452.0` bits saved) accumulated across 10 generations.

### 4.4 Phase 4 — Cross-World Continual Transfer (`Math -> Code`, 3 Seeds, from `latest_cross_world_transfer.json`)
| Condition | Math Acc After | Math Retention | Math CE | Code CE | Code Compile | Combined CE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before Transfer (`modular_ring`) | `29.17% ± 7.80%` | — | `2.6394` | — | — | — |
| `naive_finetune` | `2.08% ± 2.95%` | `5.57% ± 7.87%` | `5.7929` | `1.1008` | `0.00%` | `3.4469 ± 0.1861` |
| **`ewc_vsa_replay`** | **`27.08% ± 2.95%`** | **`100.00% ± 27.19%`** | **`2.8472`** | `1.1298` | **`8.33%`** | **`1.9885 ± 0.2093`** |
| `code_scratch` (80 steps) | — | — | — | `0.8052` | `25.00%` | — |

## 5. Honest Failure Modes, Compute Scope & Limitations
- **Small Neural Capacity vs Frontier LLMs:** Local CPU checkpoints (`76.6K` params) and the initial T4 run (`8.47M` params, `2,000` steps) are research architectures, not frontier general-purpose LLMs. Multi-step natural-language word problems (`gsm8k_symbolic`) remain at `0.0%` exact solve on the standalone `8.47M` character-level core (CE dropped `8.2544 -> 3.8191`).
- **Stability–Plasticity Trade-off in `Math -> Code`:** Calibrated EWC + VSA Replay preserved `100.0%` mean Math retention (`CE 2.639 -> 2.847` vs Naive `5.793`) and cut combined CE by `-1.4584`, while raw 80-step Code compile rate (`8.33%`) trailed random-init scratch training (`25.0%`).
- **Local Hybrid Bridge Backend:** End-to-end local CI/demo bridge evaluations (`latest_bridge_eval.json`) run with the explicitly labeled `deterministic_planner` backend (`math=4/4`, `code_safe=4/4`, `code_verified=2/4`, `conjecture=3/6 PROVEN`). Full `Qwen/Qwen2.5-7B` QLoRA weights require a GPU environment (`train_lora_kaggle.py`).
- **CPU Evolution Latency:** Full closed-loop `/evolve` pulses with SymPy derivation checks and EWC Fisher passes take ~36s on 4 CPU cores; server defaults serialize evolutions with `_evolve_lock` and a `120s` timeout.
- **No Unaudited Sandbox Claims:** While C11/Python sandboxing enforces static allowlists, `ConstitutionalValidator`, stripped env, temp dirs, and POSIX `rlimit` caps, public multi-tenant deployments should additionally wrap containers with gVisor/seccomp/Firecracker isolation.
