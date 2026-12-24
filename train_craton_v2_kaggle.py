from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import torch

# Ensure repository root is importable when invoked standalone or inside Kaggle notebooks
_THIS_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from craton_v2.benchmarks.eval_card import build_eval_card, get_git_revision, save_versioned_checkpoint
from craton_v2.benchmarks.external_eval import (
    build_external_benchmark_suite,
    evaluate_external_benchmarks,
)
from craton_v2.core.models import CratonV2Config, CratonV2Model
from craton_v2.math_world.curriculum import MathTask, MathWorld, OpenEndedMathCurriculum
from craton_v2.math_world.evolution import GodelSelfUpdater, LawGenome
from craton_v2.math_world.sleep import WakeSleepConsolidator
from craton_v2.math_world.tokenizer import MathCharTokenizer
from craton_v2.math_world.verifier import SandboxedMathVerifier


def resolve_amp_dtype(amp_mode: str, device: torch.device) -> tuple[bool, torch.dtype | None]:
    """Select safe AMP precision mode for CUDA (T4/P100 fp16, Ampere+ bf16) or CPU."""
    mode = amp_mode.lower().strip()
    if mode == "off":
        return False, None
    if mode == "fp16":
        if device.type != "cuda":
            return False, None
        return True, torch.float16
    if mode == "bf16":
        return True, torch.bfloat16
    # auto
    if device.type == "cuda":
        if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            # T4/P100 lack native hardware bf16 tensor cores; prefer fp16 on sm < 80
            cap = torch.cuda.get_device_capability(device)
            if cap[0] >= 8:
                return True, torch.bfloat16
        return True, torch.float16
    return False, None


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int | None = None,
    min_lr_ratio: float = 0.08,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to min_lr_ratio * base_lr."""
    total = max(1, int(total_steps))
    warmup = warmup_steps if warmup_steps is not None else min(250, max(10, int(0.08 * total)))
    warmup = min(warmup, max(1, total - 1)) if total > 1 else 0

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if total <= warmup:
            return 1.0
        progress = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def default_output_dir() -> str:
    env_dir = os.environ.get("CRATON_OUTPUT_DIR")
    if env_dir:
        return env_dir
    if os.path.exists("/kaggle/working"):
        return "/kaggle/working"
    return str(_THIS_DIR / "checkpoints" / "craton_v2_run")


def build_generation_pool(
    world: MathWorld,
    curriculum: OpenEndedMathCurriculum,
    sleep: WakeSleepConsolidator,
    pool_size: int = 1024,
    seed: int = 42,
) -> list[tuple[str, str]]:
    """Build a diverse generation training pool combining frontier tasks, Z5 chains, and replay."""
    rng = random.Random(seed)
    frontier_count = max(32, int(pool_size * 0.72))
    z5_count = max(8, int(pool_size * 0.16))
    replay_count = max(0, pool_size - frontier_count - z5_count)

    tasks: list[MathTask] = curriculum.sample_frontier_batch(batch_size=frontier_count)
    for _ in range(z5_count):
        tasks.append(world.generate_modular_chain(complexity=rng.randint(1, 5), modulus=5))

    pairs: list[tuple[str, str]] = []
    for t in tasks:
        if sleep.vsa_bank.episodes and rng.random() < 0.25:
            p = sleep.format_conditioned_prompt(t.prompt, min_vsa_sim=0.62, exclude_exact=True)
        else:
            p = t.prompt
        pairs.append((p, t.target))

    if sleep.verified_buffer and replay_count > 0:
        replay_items = sleep.sample_replay(k=replay_count, seed=seed + 7)
        for item in replay_items:
            pairs.append((item["prompt"], item["solution"]))

    rng.shuffle(pairs)
    return pairs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Craton v2 Math Mega-Brain (GPU/AMP/EvalCard).")
    p.add_argument("--output-dir", default=default_output_dir())
    p.add_argument("--run-id", default=os.environ.get("CRATON_RUN_ID", "craton_v2_gpu_run"))
    p.add_argument("--seed", type=int, default=int(os.environ.get("CRATON_SEED", "42")))
    p.add_argument("--d-model", type=int, default=int(os.environ.get("CRATON_D_MODEL", "256")))
    p.add_argument("--n-heads", type=int, default=int(os.environ.get("CRATON_N_HEADS", "8")))
    p.add_argument("--n-layers", type=int, default=int(os.environ.get("CRATON_N_LAYERS", "6")))
    p.add_argument("--symplectic-steps", type=int, default=int(os.environ.get("CRATON_SYMPLECTIC_STEPS", "6")))
    p.add_argument("--max-seq-len", type=int, default=int(os.environ.get("CRATON_MAX_SEQ_LEN", "320")))
    p.add_argument("--generations", type=int, default=int(os.environ.get("CRATON_GENERATIONS", "16")))
    p.add_argument("--steps-per-gen", type=int, default=int(os.environ.get("CRATON_STEPS_PER_GEN", "300")))
    p.add_argument("--batch-size", type=int, default=int(os.environ.get("CRATON_BATCH_SIZE", "32")))
    p.add_argument("--pool-size", type=int, default=int(os.environ.get("CRATON_POOL_SIZE", "1024")))
    p.add_argument("--lr", type=float, default=float(os.environ.get("CRATON_LR", "1.5e-3")))
    p.add_argument("--amp", choices=("auto", "fp16", "bf16", "off"), default=os.environ.get("CRATON_AMP", "auto"))
    p.add_argument(
        "--grad-checkpoint",
        action="store_true",
        default=os.environ.get("CRATON_GRAD_CHECKPOINT", "1") == "1",
    )
    p.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
    p.add_argument("--heldout-size", type=int, default=int(os.environ.get("CRATON_HELDOUT_SIZE", "48")))
    p.add_argument("--ext-per-suite", type=int, default=int(os.environ.get("CRATON_EXT_PER_SUITE", "24")))
    p.add_argument("--ext-eval-interval", type=int, default=int(os.environ.get("CRATON_EXT_EVAL_INTERVAL", "4")))
    args, _ = p.parse_known_args(argv)
    return args


def train_craton_v2_math(args: argparse.Namespace | None = None) -> dict:
    if args is None:
        args = parse_args([])

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    use_amp, amp_dtype = resolve_amp_dtype(args.amp, device)
    precision_label = (
        "bf16" if amp_dtype == torch.bfloat16 else ("fp16" if amp_dtype == torch.float16 else "fp32")
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    git_rev = get_git_revision(_THIS_DIR)

    print("=" * 72)
    print(f"CRATON V2 GPU TRAINING | device={device_name} | precision={precision_label}")
    print(f"config: d_model={args.d_model} n_heads={args.n_heads} n_layers={args.n_layers} "
          f"symp={args.symplectic_steps} grad_ckpt={args.grad_checkpoint} seed={args.seed}")
    print("=" * 72)

    tok = MathCharTokenizer()
    verifier = SandboxedMathVerifier()
    world = MathWorld(seed=args.seed)
    curriculum = OpenEndedMathCurriculum(world, max_complexity=4, seed=args.seed + 1)
    sleep = WakeSleepConsolidator(vsa_dim=256, ewc_weight=15.0)
    godel = GodelSelfUpdater(tok, verifier)

    cfg = CratonV2Config(
        vocab_size=tok.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        max_seq_len=args.max_seq_len,
        symplectic_steps=args.symplectic_steps,
        ponder_loss_weight=0.005,
        mdl_loss_weight=1e-4,
        gradient_checkpointing=bool(args.grad_checkpoint),
    )
    model = CratonV2Model(cfg).to(device)
    n_params = model.count_parameters()
    print(f"Craton v2 initialized: {n_params:,} parameters")

    heldout_world = MathWorld(seed=args.seed + 4242)
    heldout_tasks = [heldout_world.sample_task(complexity=(i % 3) + 1) for i in range(args.heldout_size)]
    ext_suites = build_external_benchmark_suite(n_per_suite=args.ext_per_suite, seed=args.seed + 9000)

    total_steps = max(1, args.generations * args.steps_per_gen)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scheduler = build_cosine_warmup_scheduler(optimizer, total_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16 and device.type == "cuda"))

    genome = LawGenome(learning_rate=args.lr, ponder_loss_weight=0.005, mdl_loss_weight=1e-4, ewc_weight=15.0)

    t0 = time.time()
    print("Evaluating Generation 0 baseline on held-out + external benchmarks...", flush=True)
    _, boot_report = godel.try_promote(
        model, genome, heldout_tasks, library=sleep.library, sleep=sleep, max_new_tokens=48
    )
    baseline_ext_eval = evaluate_external_benchmarks(
        model, tok, verifier, suites=ext_suites, max_new_tokens=48, library=sleep.library, sleep=sleep
    )
    print(
        f"Baseline | HeldOut Acc: {boot_report.accuracy:.3f} | "
        f"Ext Acc: {baseline_ext_eval['external_accuracy']:.3f} | "
        f"OOD Acc: {baseline_ext_eval['ood_accuracy']:.3f}",
        flush=True,
    )

    history = []
    global_step = 0
    best_generation = 0
    best_step = 0
    best_ext_eval = baseline_ext_eval
    nan_skips = 0
    wake_rng = random.Random(args.seed + 555)

    for gen in range(1, args.generations + 1):
        gen_t0 = time.time()
        model.train()
        pool = build_generation_pool(world, curriculum, sleep, pool_size=args.pool_size, seed=args.seed + gen * 31)
        gen_losses = []

        for step in range(args.steps_per_gen):
            batch_pairs = [pool[(step * args.batch_size + k) % len(pool)] for k in range(args.batch_size)]
            if step % len(pool) == 0 and step > 0:
                wake_rng.shuffle(pool)

            x, y = tok.collate_batch(batch_pairs, max_len=min(200, args.max_seq_len))
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(x, y)
                loss = out["loss"]
                if sleep.ewc.fisher:
                    loss = loss + 0.005 * sleep.ewc.penalty(model)

            if not torch.isfinite(loss):
                nan_skips += 1
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1
            gen_losses.append(float(out["ce_loss"].item()))

        # Wake-Sleep self-play verification + curriculum feedback on held-out probe batch
        model.eval()
        probe_tasks = curriculum.sample_frontier_batch(batch_size=32)
        wake_wins = 0
        with torch.no_grad():
            for t in probe_tasks:
                px, py = tok.collate_batch([(t.prompt, t.target)], max_len=min(200, args.max_seq_len))
                px, py = px.to(device), py.to(device)
                pout = model(px, py)

                prompt_ids = [tok.bos_id] + tok.encode(t.prompt) + [tok.ans_id]
                p_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                gen_ids = model.generate(p_tensor, max_new_tokens=48, temperature=0.0, eos_token_id=tok.eos_id)
                pred = tok.decode(gen_ids[0, len(prompt_ids) :].tolist(), skip_special=True).strip()
                ok = verifier.verify(pred, t.target, mode=t.verify_mode, metadata=t.metadata).is_correct
                curriculum.record_outcome(t.family, t.complexity, ok, float(pout["ce_loss"].item()))
                if ok:
                    wake_wins += 1
                    sleep.record_wake_win(t.prompt, t.target, t.family, t.complexity, derivation=t.derivation)

        anchor_batches = []
        if sleep.verified_buffer:
            sample = sleep.sample_replay(k=min(16, len(sleep.verified_buffer)), seed=args.seed + gen)
            ax, ay = tok.collate_batch([(s["prompt"], s["solution"]) for s in sample], max_len=min(200, args.max_seq_len))
            anchor_batches.append((ax.to(device), ay.to(device)))
        sleep_stats = sleep.sleep_cycle(model=model, anchor_batches=anchor_batches or None)

        def _save_snapshot(gen_num: int, step_num: int, heldout_rep, ext_eval_dict):
            card = build_eval_card(
                run_id=args.run_id,
                model_name="CratonV2Model",
                config_dict=asdict(cfg),
                param_count=n_params,
                seed=args.seed,
                generation=gen_num,
                global_step=step_num,
                precision=precision_label,
                device_name=device_name,
                gradient_checkpointing=bool(args.grad_checkpoint),
                baseline_external_eval=baseline_ext_eval,
                final_external_eval=ext_eval_dict,
                heldout_eval=asdict(heldout_rep),
                sleep_stats={
                    "total_episodes": len(sleep.vsa_bank.episodes),
                    "total_lemmas": len(sleep.library.lemmas),
                    "lemma_names": [lem.name for lem in sleep.library.lemmas],
                    "total_mdl_savings_bits": round(sum(l.mdl_savings_bits for l in sleep.library.lemmas), 2),
                },
                git_commit=git_rev,
                training_seconds=time.time() - t0,
            )
            paths = save_versioned_checkpoint(
                output_dir=out_dir,
                model_state_dict=godel.incumbent_state if godel.incumbent_state is not None else model.state_dict(),
                cfg_obj=cfg,
                genome_obj=godel.incumbent_genome,
                tokenizer_vocab_size=tok.vocab_size,
                eval_card=card,
                extra_metadata={"best_generation": gen_num, "nan_skips": nan_skips},
            )
            return card, paths

        promoted, rep = godel.try_promote(
            model, genome, heldout_tasks, library=sleep.library, sleep=sleep, max_new_tokens=48
        )
        if promoted:
            best_generation = gen
            best_step = global_step

        ext_snapshot = None
        if promoted or (args.ext_eval_interval > 0 and gen % args.ext_eval_interval == 0) or gen == args.generations:
            ext_snapshot = evaluate_external_benchmarks(
                model, tok, verifier, suites=ext_suites, max_new_tokens=48, library=sleep.library, sleep=sleep
            )
            if promoted:
                best_ext_eval = ext_snapshot
                _save_snapshot(best_generation, best_step, rep, best_ext_eval)

        cur_lr = optimizer.param_groups[0]["lr"]
        rec = {
            "generation": gen,
            "global_step": global_step,
            "lr": round(cur_lr, 7),
            "mean_train_ce": round(sum(gen_losses) / max(1, len(gen_losses)), 4),
            "heldout_acc": round(rep.accuracy, 4),
            "heldout_ce": round(rep.mean_ce_loss, 4),
            "ponder": round(rep.mean_ponder_cost, 3),
            "promoted": promoted,
            "wake_wins": wake_wins,
            "episodes": sleep_stats["total_episodes"],
            "lemmas": sleep_stats["total_lemmas"],
            "nan_skips": nan_skips,
            "gen_seconds": round(time.time() - gen_t0, 2),
        }
        if ext_snapshot is not None:
            rec["external_acc"] = ext_snapshot["external_accuracy"]
            rec["ood_acc"] = ext_snapshot["ood_accuracy"]
        history.append(rec)

        ext_msg = (
            f" | Ext={ext_snapshot['external_accuracy']:.3f} OOD={ext_snapshot['ood_accuracy']:.3f}"
            if ext_snapshot is not None
            else ""
        )
        print(
            f"[Gen {gen:02d}/{args.generations}] step={global_step} lr={cur_lr:.2e} "
            f"TrainCE={rec['mean_train_ce']:.3f} HeldAcc={rep.accuracy:.3f} "
            f"Promoted={str(promoted):5s}{ext_msg} ({rec['gen_seconds']:.1f}s)",
            flush=True,
        )

    # Restore exact incumbent best state before saving final scorecard & checkpoint
    if godel.incumbent_state is not None:
        model.load_state_dict(godel.incumbent_state)

    final_heldout = godel.evaluate_suite(model, heldout_tasks, max_new_tokens=48, library=sleep.library, sleep=sleep)
    final_ext_eval = evaluate_external_benchmarks(
        model, tok, verifier, suites=ext_suites, max_new_tokens=48, library=sleep.library, sleep=sleep
    )
    elapsed = time.time() - t0

    eval_card = build_eval_card(
        run_id=args.run_id,
        model_name="CratonV2Model",
        config_dict=asdict(cfg),
        param_count=n_params,
        seed=args.seed,
        generation=best_generation,
        global_step=best_step,
        precision=precision_label,
        device_name=device_name,
        gradient_checkpointing=bool(args.grad_checkpoint),
        baseline_external_eval=baseline_ext_eval,
        final_external_eval=final_ext_eval,
        heldout_eval=asdict(final_heldout),
        sleep_stats={
            "total_episodes": len(sleep.vsa_bank.episodes),
            "total_lemmas": len(sleep.library.lemmas),
            "lemma_names": [lem.name for lem in sleep.library.lemmas],
            "total_mdl_savings_bits": round(sum(l.mdl_savings_bits for l in sleep.library.lemmas), 2),
        },
        git_commit=git_rev,
        training_seconds=elapsed,
    )

    saved_paths = save_versioned_checkpoint(
        output_dir=out_dir,
        model_state_dict=model.state_dict(),
        cfg_obj=cfg,
        genome_obj=godel.incumbent_genome,
        tokenizer_vocab_size=tok.vocab_size,
        eval_card=eval_card,
        extra_metadata={"best_generation": best_generation, "nan_skips": nan_skips},
    )

    full_report = {
        "run_id": args.run_id,
        "device": device_name,
        "precision": precision_label,
        "param_count": n_params,
        "elapsed_seconds": round(elapsed, 2),
        "nan_skips": nan_skips,
        "best_generation": best_generation,
        "best_step": best_step,
        "baseline_external_eval": baseline_ext_eval,
        "final_external_eval": final_ext_eval,
        "curriculum_summary": curriculum.summary(),
        "eval_card_summary": eval_card["summary"],
        "history": history,
    }
    report_path = out_dir / "craton_v2_report.json"
    report_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    print("=" * 72)
    print(
        f"DONE in {elapsed:.1f}s | Best Gen={best_generation} | "
        f"Ext Acc: {baseline_ext_eval['external_accuracy']:.3f} -> {final_ext_eval['external_accuracy']:.3f} | "
        f"OOD Acc: {baseline_ext_eval['ood_accuracy']:.3f} -> {final_ext_eval['ood_accuracy']:.3f}"
    )
    print(f"Saved checkpoint: {saved_paths['best_pt']}")
    print(f"Saved eval card : {saved_paths['eval_card_json']}")
    return full_report


if __name__ == "__main__":
    train_craton_v2_math(parse_args())
