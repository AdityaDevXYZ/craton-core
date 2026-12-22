import copy
import json
from pathlib import Path
import random
import time
import torch

from craton_v2.core.models import CratonV2Config, CratonV2Model, VanillaTransformerBaseline
from craton_v2.math_world.tokenizer import MathCharTokenizer
from craton_v2.math_world.verifier import SandboxedMathVerifier
from craton_v2.math_world.curriculum import MathWorld, OpenEndedMathCurriculum, MathTask
from craton_v2.math_world.sleep import WakeSleepConsolidator
from craton_v2.math_world.evolution import GodelSelfUpdater, LawGenome


def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)


def evaluate_model(
    model,
    tasks: list[MathTask],
    tok: MathCharTokenizer,
    verifier: SandboxedMathVerifier,
    max_new_tokens: int = 16,
) -> dict:
    model.eval()
    solved = 0
    losses = []
    ponders = []
    drifts = []
    with torch.no_grad():
        for t in tasks:
            x, y = tok.collate_batch([(t.prompt, t.target)], max_len=160)
            out = model(x, y)
            losses.append(float(out["ce_loss"].item()))
            ponders.append(float(out["ponder_cost"].item()))
            drifts.append(float(out["energy_drift"].item()))

            p_ids = [tok.bos_id] + tok.encode(t.prompt) + [tok.ans_id]
            p_t = torch.tensor([p_ids], dtype=torch.long)
            gen = model.generate(p_t, max_new_tokens=max_new_tokens, temperature=0.0, eos_token_id=tok.eos_id)
            pred = tok.decode(gen[0, len(p_ids) :].tolist(), skip_special=True).strip()
            ver = verifier.verify(pred, t.target, mode=t.verify_mode, metadata=t.metadata)
            if ver.is_correct:
                solved += 1
    n = max(1, len(tasks))
    return {
        "accuracy": round(solved / n, 4),
        "solved": solved,
        "total": len(tasks),
        "ce_loss": round(sum(losses) / n, 4),
        "ponder_cost": round(sum(ponders) / n, 3),
        "energy_drift": round(sum(drifts) / n, 5),
    }


def train_steps(
    model,
    tasks: list[MathTask],
    tok: MathCharTokenizer,
    steps: int = 120,
    batch_size: int = 16,
    lr: float = 3e-3,
    ewc=None,
) -> float:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    model.train()
    last_loss = 0.0
    for step in range(steps):
        batch = random.choices(tasks, k=batch_size)
        x, y = tok.collate_batch([(t.prompt, t.target) for t in batch], max_len=160)
        opt.zero_grad(set_to_none=True)
        out = model(x, y)
        loss = out["loss"]
        if ewc is not None:
            loss = loss + ewc.penalty(model)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(out["ce_loss"].item())
    return round(last_loss, 4)


def run_ablation_shootout(steps: int = 140) -> list[dict]:
    print("\n=== SHOOTOUT 1: Architecture Ablation & OOD Depth Extrapolation ===")
    set_seed(42)
    tok = MathCharTokenizer()
    verifier = SandboxedMathVerifier()
    world_train = MathWorld(seed=101)
    world_eval = MathWorld(seed=999)

    fams = ("arith_tree", "modular_ring", "tropical_dp", "custom_game")
    train_tasks = [world_train.sample_task(f, c) for f in fams for c in (1, 2) for _ in range(30)]
    eval_id = [world_eval.sample_task(f, c) for f in fams for c in (1, 2) for _ in range(8)]
    eval_ood = [world_eval.sample_task(f, c) for f in fams for c in (3, 4) for _ in range(8)]

    variants = [
        (
            "VanillaTransformer (Matched)",
            lambda: VanillaTransformerBaseline(
                CratonV2Config(vocab_size=tok.vocab_size, d_model=40, n_heads=4, n_layers=2, max_seq_len=160),
                d_ff=304,
            ),
        ),
        (
            "Hyperbolic+Symplectic",
            lambda: CratonV2Model(
                CratonV2Config(
                    vocab_size=tok.vocab_size,
                    d_model=40,
                    n_heads=4,
                    n_layers=2,
                    max_seq_len=160,
                    use_hyperbolic=True,
                    use_symplectic=True,
                    use_clifford=False,
                    use_tropical=False,
                    use_fast_weights=False,
                    use_vsa=False,
                    symplectic_steps=3,
                )
            ),
        ),
        (
            "FastWeights+VSA+Tropical",
            lambda: CratonV2Model(
                CratonV2Config(
                    vocab_size=tok.vocab_size,
                    d_model=40,
                    n_heads=4,
                    n_layers=2,
                    max_seq_len=160,
                    use_hyperbolic=False,
                    use_symplectic=False,
                    use_clifford=False,
                    use_tropical=True,
                    use_fast_weights=True,
                    use_vsa=True,
                )
            ),
        ),
        (
            "CratonV2 Full (All Combined)",
            lambda: CratonV2Model(
                CratonV2Config(
                    vocab_size=tok.vocab_size,
                    d_model=40,
                    n_heads=4,
                    n_layers=2,
                    max_seq_len=160,
                    use_hyperbolic=True,
                    use_symplectic=True,
                    use_clifford=True,
                    use_tropical=True,
                    use_fast_weights=True,
                    use_vsa=True,
                    use_adaptive_halting=True,
                    symplectic_steps=3,
                )
            ),
        ),
    ]

    results = []
    for name, builder in variants:
        set_seed(42)
        t0 = time.time()
        model = builder()
        params = model.count_parameters()
        final_train_ce = train_steps(model, train_tasks, tok, steps=steps, batch_size=12, lr=4e-3)
        id_metrics = evaluate_model(model, eval_id, tok, verifier, max_new_tokens=10)
        ood_metrics = evaluate_model(model, eval_ood, tok, verifier, max_new_tokens=10)
        elapsed = round(time.time() - t0, 2)
        row = {
            "model": name,
            "params": params,
            "train_ce": final_train_ce,
            "id": id_metrics,
            "ood": ood_metrics,
            "seconds": elapsed,
        }
        results.append(row)
        print(
            f"[{name}] params={params:,} | train_ce={final_train_ce:.3f} | "
            f"ID acc={id_metrics['accuracy']*100:.1f}% (ce={id_metrics['ce_loss']:.3f}) | "
            f"OOD acc={ood_metrics['accuracy']*100:.1f}% (ce={ood_metrics['ce_loss']:.3f}) | "
            f"ponder={id_metrics['ponder_cost']} | {elapsed}s",
            flush=True,
        )
    return results


def run_continual_ewc_shootout() -> dict:
    print("\n=== SHOOTOUT 2: Continual Math Learning (Domain A -> Domain B) & EWC Retention ===", flush=True)
    set_seed(123)
    tok = MathCharTokenizer()
    verifier = SandboxedMathVerifier()
    world = MathWorld(seed=321)

    domain_a_train = [world.generate_modular_ring(1) for _ in range(96)]
    domain_a_eval = [world.generate_modular_ring(1) for _ in range(20)]
    domain_b_train = [world.generate_custom_game(1) for _ in range(96)]
    domain_b_eval = [world.generate_custom_game(1) for _ in range(20)]

    cfg = CratonV2Config(
        vocab_size=tok.vocab_size,
        d_model=40,
        n_heads=4,
        n_layers=2,
        max_seq_len=128,
        symplectic_steps=3,
    )
    base_model = CratonV2Model(cfg)
    train_steps(base_model, domain_a_train, tok, steps=90, batch_size=12, lr=4e-3)
    a_before = evaluate_model(base_model, domain_a_eval, tok, verifier, max_new_tokens=10)

    # Branch 1: Without EWC
    model_no_ewc = copy.deepcopy(base_model)
    train_steps(model_no_ewc, domain_b_train, tok, steps=80, batch_size=12, lr=4e-3, ewc=None)
    a_after_no_ewc = evaluate_model(model_no_ewc, domain_a_eval, tok, verifier, max_new_tokens=10)
    b_after_no_ewc = evaluate_model(model_no_ewc, domain_b_eval, tok, verifier, max_new_tokens=10)

    # Branch 2: With Wake-Sleep Fisher EWC consolidation
    model_ewc = copy.deepcopy(base_model)
    sleep = WakeSleepConsolidator(vsa_dim=128, ewc_weight=80.0)
    anchor_batches = [
        tok.collate_batch([(t.prompt, t.target) for t in domain_a_train[i : i + 12]], max_len=128)
        for i in range(0, 48, 12)
    ]
    sleep.sleep_cycle(model=model_ewc, anchor_batches=anchor_batches)
    train_steps(model_ewc, domain_b_train, tok, steps=80, batch_size=12, lr=4e-3, ewc=sleep.ewc)
    a_after_ewc = evaluate_model(model_ewc, domain_a_eval, tok, verifier, max_new_tokens=10)
    b_after_ewc = evaluate_model(model_ewc, domain_b_eval, tok, verifier, max_new_tokens=10)

    print(
        f"Domain A before B: acc={a_before['accuracy']*100:.1f}%, ce={a_before['ce_loss']:.3f}\n"
        f"No-EWC -> Domain A retention: acc={a_after_no_ewc['accuracy']*100:.1f}%, ce={a_after_no_ewc['ce_loss']:.3f} | "
        f"Domain B: acc={b_after_no_ewc['accuracy']*100:.1f}%, ce={b_after_no_ewc['ce_loss']:.3f}\n"
        f"With EWC -> Domain A retention: acc={a_after_ewc['accuracy']*100:.1f}%, ce={a_after_ewc['ce_loss']:.3f} | "
        f"Domain B: acc={b_after_ewc['accuracy']*100:.1f}%, ce={b_after_ewc['ce_loss']:.3f}",
        flush=True,
    )
    return {
        "domain_a_before": a_before,
        "no_ewc": {"domain_a": a_after_no_ewc, "domain_b": b_after_no_ewc},
        "with_ewc": {"domain_a": a_after_ewc, "domain_b": b_after_ewc},
    }


def run_open_ended_self_play(generations: int = 3) -> dict:
    print("\n=== SHOOTOUT 3: Open-Ended Math Self-Play + Wake-Sleep MDL + Godel Proof Gate ===", flush=True)
    set_seed(777)
    tok = MathCharTokenizer()
    verifier = SandboxedMathVerifier()
    world = MathWorld(seed=777)
    eval_world = MathWorld(seed=888)

    curriculum = OpenEndedMathCurriculum(world, max_complexity=4, seed=777)
    sleep = WakeSleepConsolidator(vsa_dim=256, ewc_weight=35.0)
    updater = GodelSelfUpdater(tok, verifier)

    heldout_suite = [eval_world.sample_task(f, c) for f in world.FAMILIES for c in (1, 2) for _ in range(2)]
    cfg = CratonV2Config(
        vocab_size=tok.vocab_size,
        d_model=40,
        n_heads=4,
        n_layers=2,
        max_seq_len=160,
        symplectic_steps=3,
    )
    model = CratonV2Model(cfg)
    genome = LawGenome(learning_rate=3e-3, ponder_loss_weight=0.01, mdl_loss_weight=1e-4)

    # Bootstrap incumbent
    ok0, rep0 = updater.try_promote(model, genome, heldout_suite)
    print(f"Gen 0 (Untrained): acc={rep0.accuracy*100:.1f}% ce={rep0.mean_ce_loss:.3f} promoted={ok0}")

    gen_logs = []
    for gen in range(1, generations + 1):
        # 1. Wake Phase: sample frontier tasks via Compression Progress + train
        frontier_tasks = curriculum.sample_frontier_batch(batch_size=64)
        replay_tasks = [
            MathTask(family=item["family"], complexity=item["complexity"], prompt=item["prompt"], target=item["solution"])
            for item in sleep.verified_buffer[-32:]
        ]
        train_pool = frontier_tasks + replay_tasks

        # Record pre-update losses per task, train, then measure compression progress
        model.eval()
        pre_losses = []
        with torch.no_grad():
            for t in frontier_tasks[:16]:
                x, y = tok.collate_batch([(t.prompt, t.target)], max_len=160)
                pre_losses.append(float(model(x, y)["ce_loss"].item()))

        train_steps(model, train_pool, tok, steps=60, batch_size=16, lr=genome.learning_rate, ewc=sleep.ewc)

        model.eval()
        with torch.no_grad():
            for t in frontier_tasks[:16]:
                x, y = tok.collate_batch([(t.prompt, t.target)], max_len=160)
                post_loss = float(model(x, y)["ce_loss"].item())
                p_ids = [tok.bos_id] + tok.encode(t.prompt) + [tok.ans_id]
                gen_out = model.generate(
                    torch.tensor([p_ids], dtype=torch.long),
                    max_new_tokens=16,
                    temperature=0.0,
                    eos_token_id=tok.eos_id,
                )
                pred = tok.decode(gen_out[0, len(p_ids) :].tolist(), skip_special=True).strip()
                ver = verifier.verify(pred, t.target, mode=t.verify_mode, metadata=t.metadata)
                curriculum.record_outcome(t.family, t.complexity, ver.is_correct, post_loss)
                if ver.is_correct:
                    sleep.record_wake_win(t.prompt, t.target, t.family, t.complexity)
                elif len(sleep.verified_buffer) < 20:
                    # Also seed Sleep library from verified ground-truth derivations of explored frontier tasks
                    sleep.record_wake_win(t.prompt, t.target, t.family, t.complexity)

        # 2. Sleep Phase: MDL symbolic library compression + Fisher EWC consolidation
        anchor_batches = [
            tok.collate_batch([(t.prompt, t.target) for t in frontier_tasks[i : i + 8]], max_len=160)
            for i in range(0, 24, 8)
        ]
        sleep_stats = sleep.sleep_cycle(model=model, anchor_batches=anchor_batches)

        # 3. Godel Proof Gate: promote ONLY if strictly better on fixed held-out suite
        promoted, rep = updater.try_promote(model, genome, heldout_suite)
        log = {
            "generation": gen,
            "promoted": promoted,
            "heldout_acc": round(rep.accuracy, 4),
            "heldout_ce": round(rep.mean_ce_loss, 4),
            "ponder_cost": round(rep.mean_ponder_cost, 3),
            "sleep": sleep_stats,
        }
        gen_logs.append(log)
        print(
            f"Gen {gen}: acc={rep.accuracy*100:.1f}% ce={rep.mean_ce_loss:.3f} | "
            f"lemmas={sleep_stats['total_lemmas']} (MDL saved {sleep_stats['total_mdl_savings_bits']} bits) | "
            f"promoted={promoted}"
        )

    return {
        "generations": gen_logs,
        "curriculum_summary": curriculum.summary(),
        "learned_lemmas": [
            {"name": l.name, "pattern": l.pattern, "occurrences": l.occurrences, "mdl_savings_bits": l.mdl_savings_bits}
            for l in sleep.library.lemmas[:10]
        ],
    }


def main():
    ablation = run_ablation_shootout(steps=140)
    continual = run_continual_ewc_shootout()
    self_play = run_open_ended_self_play(generations=4)

    report = {
        "ablation_shootout": ablation,
        "continual_ewc": continual,
        "open_ended_self_play": self_play,
    }
    out_path = Path(__file__).resolve().parent / "latest_shootout.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full experimental report to {out_path}")


if __name__ == "__main__":
    main()
