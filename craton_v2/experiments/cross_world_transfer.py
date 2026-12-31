from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any

import torch

from craton_v2.code_world.tasks import CodeTask, CodeWorld
from craton_v2.code_world.verifier import SandboxedCodeVerifier
from craton_v2.core.models import CratonV2Config, CratonV2Model
from craton_v2.math_world.curriculum import MathTask, MathWorld
from craton_v2.math_world.sleep import WakeSleepConsolidator
from craton_v2.math_world.tokenizer import MathCharTokenizer
from craton_v2.math_world.verifier import SandboxedMathVerifier


def _mean_std(vals: list[float]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(vals), 4),
        "std": round(statistics.pstdev(vals) if len(vals) > 1 else 0.0, 4),
    }


def _train_on_pairs(
    model: CratonV2Model,
    pairs: list[tuple[str, str]],
    tok: MathCharTokenizer,
    *,
    steps: int,
    batch_size: int = 16,
    lr: float = 4e-3,
    ewc=None,
    replay_pairs: list[tuple[str, str]] | None = None,
    replay_frac: float = 0.25,
    max_len: int = 240,
    seed: int = 42,
) -> float:
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
    model.train()
    last_ce = 0.0
    n_replay = max(1, int(batch_size * replay_frac)) if replay_pairs else 0
    n_main = max(1, batch_size - n_replay)

    for _ in range(steps):
        batch = rng.choices(pairs, k=n_main)
        if replay_pairs and n_replay > 0:
            batch.extend(rng.choices(replay_pairs, k=n_replay))
        x, y = tok.collate_batch(batch, max_len=max_len)
        opt.zero_grad(set_to_none=True)
        out = model(x, y)
        loss = out["loss"]
        if ewc is not None and ewc.fisher:
            loss = loss + ewc.penalty(model)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_ce = float(out["ce_loss"].item())
    return round(last_ce, 4)


@torch.no_grad()
def _eval_math_tasks(
    model: CratonV2Model,
    tasks: list[MathTask],
    tok: MathCharTokenizer,
    verifier: SandboxedMathVerifier,
    max_new_tokens: int = 12,
    max_len: int = 200,
) -> dict[str, Any]:
    model.eval()
    solved = 0
    losses = []
    for i in range(0, len(tasks), 24):
        chunk = tasks[i : i + 24]
        x, y = tok.collate_batch([(t.prompt, t.target) for t in chunk], max_len=max_len)
        out = model(x, y)
        losses.append(float(out["ce_loss"].item()) * len(chunk))

    buckets: dict[int, list[tuple[MathTask, list[int]]]] = {}
    for t in tasks:
        p_ids = [tok.bos_id] + tok.encode(t.prompt) + [tok.ans_id]
        buckets.setdefault(len(p_ids), []).append((t, p_ids))
    for p_len, items in buckets.items():
        for j in range(0, len(items), 16):
            sub = items[j : j + 16]
            p_t = torch.tensor([p for _, p in sub], dtype=torch.long)
            gen = model.generate(p_t, max_new_tokens=max_new_tokens, temperature=0.0, eos_token_id=tok.eos_id)
            for row_idx, (t, _) in enumerate(sub):
                pred = tok.decode(gen[row_idx, p_len:].tolist(), skip_special=True).strip()
                if verifier.verify(pred, t.target, mode=t.verify_mode, metadata=t.metadata).is_correct:
                    solved += 1
    n = max(1, len(tasks))
    return {
        "accuracy": round(solved / n, 4),
        "solved": solved,
        "total": len(tasks),
        "ce_loss": round(sum(losses) / n, 4),
    }


@torch.no_grad()
def _eval_code_tasks(
    model: CratonV2Model,
    tasks: list[CodeTask],
    tok: MathCharTokenizer,
    verifier: SandboxedCodeVerifier,
    max_new_tokens: int = 96,
    max_len: int = 200,
    run_sandbox: bool = True,
) -> dict[str, Any]:
    model.eval()
    losses = []
    for i in range(0, len(tasks), 24):
        chunk = tasks[i : i + 24]
        x, y = tok.collate_batch([(t.prompt, t.target) for t in chunk], max_len=max_len)
        out = model(x, y)
        losses.append(float(out["ce_loss"].item()) * len(chunk))

    safe_count = 0
    compile_count = 0
    pass_count = 0
    if run_sandbox:
        buckets: dict[int, list[tuple[CodeTask, list[int]]]] = {}
        for t in tasks:
            p_ids = [tok.bos_id] + tok.encode(t.prompt) + [tok.ans_id]
            buckets.setdefault(len(p_ids), []).append((t, p_ids))
        for p_len, items in buckets.items():
            for j in range(0, len(items), 8):
                sub = items[j : j + 8]
                p_t = torch.tensor([p for _, p in sub], dtype=torch.long)
                gen = model.generate(p_t, max_new_tokens=max_new_tokens, temperature=0.0, eos_token_id=tok.eos_id)
                for row_idx, (t, _) in enumerate(sub):
                    pred = tok.decode(gen[row_idx, p_len:].tolist(), skip_special=True).strip()
                    res = verifier.verify_task(pred, t)
                    if res.is_safe:
                        safe_count += 1
                    if res.compiled:
                        compile_count += 1
                    if res.is_correct:
                        pass_count += 1

    n = max(1, len(tasks))
    return {
        "ce_loss": round(sum(losses) / n, 4),
        "safe_rate": round(safe_count / n, 4) if run_sandbox else 0.0,
        "compile_rate": round(compile_count / n, 4) if run_sandbox else 0.0,
        "accuracy": round(pass_count / n, 4) if run_sandbox else 0.0,
        "solved": pass_count,
        "total": len(tasks),
    }


def run_cross_world_transfer(
    seeds: tuple[int, ...] = (42, 137, 2026),
    d_model: int = 40,
    n_heads: int = 4,
    n_layers: int = 2,
    symplectic_steps: int = 2,
    math_steps: int = 120,
    code_steps: int = 80,
    ewc_weight: float = 2.0,
    math_eval_n: int = 16,
    code_eval_n: int = 4,
    max_len: int = 160,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Controlled continual transfer experiment: World 1 (Math) -> World 2 (Systems & Code).

    Compares three conditions from identical parameter initialization per seed:
      1. `naive_finetune`: Math World -> Code World with NO EWC and NO replay.
      2. `ewc_vsa_replay`: Math World -> Code World with Calibrated Fisher EWC + VSA Replay.
      3. `code_scratch`: Random init -> Code World only (measures forward transfer gain).
    """
    t0 = time.time()
    tok = MathCharTokenizer()
    math_verifier = SandboxedMathVerifier()
    code_verifier = SandboxedCodeVerifier()

    per_seed_results: list[dict[str, Any]] = []

    for seed in seeds:
        st0 = time.time()
        print(f"[cross_world_transfer] Running seed={seed}...", flush=True)
        random.seed(seed)
        torch.manual_seed(seed)

        math_world = MathWorld(seed=seed)
        math_eval_world = MathWorld(seed=seed + 5000)
        code_world = CodeWorld(seed=seed + 100)
        code_eval_world = CodeWorld(seed=seed + 6000)

        math_train = [math_world.generate_modular_ring(complexity=1) for _ in range(32)]
        math_eval = [math_eval_world.generate_modular_ring(complexity=1) for _ in range(math_eval_n)]
        math_pairs = [(t.prompt, t.target) for t in math_train]

        code_train = [code_world.sample_task(f, (i % 2) + 1) for i in range(6) for f in CodeWorld.FAMILIES]
        code_eval = [code_eval_world.sample_task(f, (i % 2) + 1) for i in range(max(1, code_eval_n // 4)) for f in CodeWorld.FAMILIES]
        code_pairs = [(t.prompt, t.target) for t in code_train]

        cfg = CratonV2Config(
            vocab_size=tok.vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            max_seq_len=max_len,
            symplectic_steps=symplectic_steps,
        )
        base_model = CratonV2Model(cfg)
        scratch_init_state = copy.deepcopy(base_model.state_dict())

        # Stage 1: Train World 1 (Math)
        _train_on_pairs(base_model, math_pairs, tok, steps=math_steps, batch_size=16, lr=6e-3, max_len=max_len, seed=seed)
        math_before = _eval_math_tasks(base_model, math_eval, tok, math_verifier, max_new_tokens=10, max_len=max_len)
        math_after_init = copy.deepcopy(base_model.state_dict())

        # Consolidate Sleep EWC + VSA Replay Bank from Math World
        sleep = WakeSleepConsolidator(vsa_dim=256, ewc_weight=ewc_weight, normalize_fisher=True)
        for t in math_train:
            sleep.record_wake_win(t.prompt, t.target, t.family, t.complexity)
        anchor_batches = [
            tok.collate_batch(math_pairs[i : i + 16], max_len=max_len)
            for i in range(0, min(32, len(math_pairs)), 16)
        ]
        sleep.sleep_cycle(model=base_model, anchor_batches=anchor_batches)
        replay_items = sleep.sample_replay(k=min(32, len(math_train)), seed=seed + 19)
        replay_pairs = [(r["prompt"], r["solution"]) for r in replay_items]

        # Condition 1: Naive fine-tune (No EWC, No Replay)
        m_naive = CratonV2Model(cfg)
        m_naive.load_state_dict(math_after_init)
        _train_on_pairs(m_naive, code_pairs, tok, steps=code_steps, batch_size=16, lr=5e-3, max_len=max_len, seed=seed + 1)
        naive_math = _eval_math_tasks(m_naive, math_eval, tok, math_verifier, max_new_tokens=10, max_len=max_len)
        naive_code = _eval_code_tasks(m_naive, code_eval, tok, code_verifier, max_new_tokens=64, max_len=max_len, run_sandbox=True)

        # Condition 2: Calibrated Fisher EWC + VSA Replay
        m_ewc = CratonV2Model(cfg)
        m_ewc.load_state_dict(math_after_init)
        _train_on_pairs(
            m_ewc,
            code_pairs,
            tok,
            steps=code_steps,
            batch_size=16,
            lr=5e-3,
            ewc=sleep.ewc,
            replay_pairs=replay_pairs,
            replay_frac=0.35,
            max_len=max_len,
            seed=seed + 1,
        )
        ewc_math = _eval_math_tasks(m_ewc, math_eval, tok, math_verifier, max_new_tokens=10, max_len=max_len)
        ewc_code = _eval_code_tasks(m_ewc, code_eval, tok, code_verifier, max_new_tokens=64, max_len=max_len, run_sandbox=True)

        # Condition 3: Code World from scratch (no Math pretraining)
        m_scratch = CratonV2Model(cfg)
        m_scratch.load_state_dict(scratch_init_state)
        _train_on_pairs(m_scratch, code_pairs, tok, steps=code_steps, batch_size=16, lr=5e-3, max_len=max_len, seed=seed + 1)
        scratch_code = _eval_code_tasks(m_scratch, code_eval, tok, code_verifier, max_new_tokens=64, max_len=max_len, run_sandbox=True)

        per_seed_results.append(
            {
                "seed": seed,
                "param_count": base_model.count_parameters(),
                "math_before": math_before,
                "naive_finetune": {
                    "math_after": naive_math,
                    "code_after": naive_code,
                    "combined_ce": round(0.5 * (naive_math["ce_loss"] + naive_code["ce_loss"]), 4),
                    "math_retention_pct": round(
                        100.0 * naive_math["accuracy"] / max(1e-6, math_before["accuracy"]), 1
                    )
                    if math_before["accuracy"] > 0
                    else 0.0,
                },
                "ewc_vsa_replay": {
                    "math_after": ewc_math,
                    "code_after": ewc_code,
                    "combined_ce": round(0.5 * (ewc_math["ce_loss"] + ewc_code["ce_loss"]), 4),
                    "math_retention_pct": round(
                        100.0 * ewc_math["accuracy"] / max(1e-6, math_before["accuracy"]), 1
                    )
                    if math_before["accuracy"] > 0
                    else 0.0,
                },
                "code_scratch": {
                    "code_after": scratch_code,
                },
                "ewc_fisher_tensors": len(sleep.ewc.fisher),
            }
        )
        print(
            f"[cross_world_transfer] seed={seed} done in {time.time() - st0:.1f}s | "
            f"MathBefore={math_before['accuracy']:.3f} NaiveMath={naive_math['accuracy']:.3f} "
            f"EWCMath={ewc_math['accuracy']:.3f} EWCCodeCE={ewc_code['ce_loss']:.3f} "
            f"ScratchCodeCE={scratch_code['ce_loss']:.3f}",
            flush=True,
        )

    summary = {
        "math_before_acc": _mean_std([r["math_before"]["accuracy"] for r in per_seed_results]),
        "math_before_ce": _mean_std([r["math_before"]["ce_loss"] for r in per_seed_results]),
        "naive_finetune": {
            "math_after_acc": _mean_std([r["naive_finetune"]["math_after"]["accuracy"] for r in per_seed_results]),
            "math_after_ce": _mean_std([r["naive_finetune"]["math_after"]["ce_loss"] for r in per_seed_results]),
            "code_after_ce": _mean_std([r["naive_finetune"]["code_after"]["ce_loss"] for r in per_seed_results]),
            "code_compile_rate": _mean_std([r["naive_finetune"]["code_after"]["compile_rate"] for r in per_seed_results]),
            "code_acc": _mean_std([r["naive_finetune"]["code_after"]["accuracy"] for r in per_seed_results]),
            "combined_ce": _mean_std([r["naive_finetune"]["combined_ce"] for r in per_seed_results]),
            "math_retention_pct": _mean_std([r["naive_finetune"]["math_retention_pct"] for r in per_seed_results]),
        },
        "ewc_vsa_replay": {
            "math_after_acc": _mean_std([r["ewc_vsa_replay"]["math_after"]["accuracy"] for r in per_seed_results]),
            "math_after_ce": _mean_std([r["ewc_vsa_replay"]["math_after"]["ce_loss"] for r in per_seed_results]),
            "code_after_ce": _mean_std([r["ewc_vsa_replay"]["code_after"]["ce_loss"] for r in per_seed_results]),
            "code_compile_rate": _mean_std([r["ewc_vsa_replay"]["code_after"]["compile_rate"] for r in per_seed_results]),
            "code_acc": _mean_std([r["ewc_vsa_replay"]["code_after"]["accuracy"] for r in per_seed_results]),
            "combined_ce": _mean_std([r["ewc_vsa_replay"]["combined_ce"] for r in per_seed_results]),
            "math_retention_pct": _mean_std([r["ewc_vsa_replay"]["math_retention_pct"] for r in per_seed_results]),
        },
        "code_scratch": {
            "code_after_ce": _mean_std([r["code_scratch"]["code_after"]["ce_loss"] for r in per_seed_results]),
            "code_compile_rate": _mean_std([r["code_scratch"]["code_after"]["compile_rate"] for r in per_seed_results]),
            "code_acc": _mean_std([r["code_scratch"]["code_after"]["accuracy"] for r in per_seed_results]),
        },
    }

    report = {
        "experiment": "phase4_cross_world_transfer_math_to_code",
        "seeds": list(seeds),
        "config": {
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "symplectic_steps": symplectic_steps,
            "math_steps": math_steps,
            "code_steps": code_steps,
            "ewc_weight": ewc_weight,
            "math_eval_n": math_eval_n,
            "code_eval_n": code_eval_n,
        },
        "elapsed_seconds": round(time.time() - t0, 2),
        "summary": summary,
        "per_seed": per_seed_results,
    }

    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Run Phase 4 Math -> Code Cross-World Continual Transfer Benchmark.")
    p.add_argument("--seeds", default="42,137,2026")
    p.add_argument("--math-steps", type=int, default=140)
    p.add_argument("--code-steps", type=int, default=140)
    p.add_argument("--ewc-weight", type=float, default=8.0)
    p.add_argument("--output", default="craton_v2/experiments/latest_cross_world_transfer.json")
    args = p.parse_args()

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    rep = run_cross_world_transfer(
        seeds=seeds,
        math_steps=args.math_steps,
        code_steps=args.code_steps,
        ewc_weight=args.ewc_weight,
        output_path=args.output,
    )
    print(json.dumps(rep["summary"], indent=2))
    print(f"Saved report -> {args.output} ({rep['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
