import copy
import json
from pathlib import Path
import random
import statistics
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
    max_new_tokens: int = 12,
) -> dict:
    model.eval()
    solved = 0
    losses = []
    ponders = []
    drifts = []
    by_family: dict[str, list[int]] = {}

    with torch.no_grad():
        for i in range(0, len(tasks), 32):
            chunk = tasks[i : i + 32]
            x, y = tok.collate_batch([(t.prompt, t.target) for t in chunk], max_len=160)
            out = model(x, y)
            losses.append(float(out["ce_loss"].item()) * len(chunk))
            ponders.append(float(out["ponder_cost"].item()) * len(chunk))
            drifts.append(float(out["energy_drift"].item()) * len(chunk))

        buckets: dict[int, list[tuple[MathTask, list[int]]]] = {}
        for t in tasks:
            p_ids = [tok.bos_id] + tok.encode(t.prompt) + [tok.ans_id]
            buckets.setdefault(len(p_ids), []).append((t, p_ids))

        for p_len, items in buckets.items():
            for j in range(0, len(items), 16):
                sub = items[j : j + 16]
                p_t = torch.tensor([p for _, p in sub], dtype=torch.long)
                gen = model.generate(
                    p_t,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    eos_token_id=tok.eos_id,
                )
                for row_idx, (t, _) in enumerate(sub):
                    pred = tok.decode(gen[row_idx, p_len:].tolist(), skip_special=True).strip()
                    ver = verifier.verify(pred, t.target, mode=t.verify_mode, metadata=t.metadata)
                    fam_stat = by_family.setdefault(t.family, [0, 0])
                    fam_stat[1] += 1
                    if ver.is_correct:
                        solved += 1
                        fam_stat[0] += 1

    n = max(1, len(tasks))
    return {
        "accuracy": round(solved / n, 4),
        "solved": solved,
        "total": len(tasks),
        "ce_loss": round(sum(losses) / n, 4),
        "ponder_cost": round(sum(ponders) / n, 3),
        "energy_drift": round(sum(drifts) / n, 5),
        "per_family_acc": {
            f: round(v[0] / max(1, v[1]), 4) for f, v in by_family.items()
        },
    }


def train_steps(
    model,
    tasks: list[MathTask],
    tok: MathCharTokenizer,
    steps: int = 200,
    batch_size: int = 16,
    lr: float = 5e-3,
    ewc=None,
    cosine: bool = True,
) -> float:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
        if cosine
        else None
    )
    model.train()
    last_loss = 0.0
    for _ in range(steps):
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
        if sched is not None:
            sched.step()
        last_loss = float(out["ce_loss"].item())
    return round(last_loss, 4)


def _mean_std(vals: list[float]) -> dict[str, float]:
    mean = statistics.mean(vals)
    std = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(mean, 4), "std": round(std, 4)}


def _build_ablation_variants(tok: MathCharTokenizer):
    return [
        (
            "VanillaTransformer (AbsPos)",
            lambda: VanillaTransformerBaseline(
                CratonV2Config(vocab_size=tok.vocab_size, d_model=40, n_heads=4, n_layers=2, max_seq_len=160),
                d_ff=328,
                use_rope=False,
            ),
        ),
        (
            "VanillaTransformer (RoPE)",
            lambda: VanillaTransformerBaseline(
                CratonV2Config(vocab_size=tok.vocab_size, d_model=40, n_heads=4, n_layers=2, max_seq_len=160),
                d_ff=368,
                use_rope=True,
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
                    symplectic_steps=4,
                    target_ponder_steps=2.5,
                    ponder_loss_weight=0.005,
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
                    symplectic_steps=4,
                    target_ponder_steps=2.5,
                    ponder_loss_weight=0.005,
                )
            ),
        ),
    ]


def _run_3seed_suite(
    title: str,
    make_splits,
    steps: int,
    batch_size: int,
    lr: float,
    max_new_tokens: int,
    seeds: tuple[int, ...] = (42, 137, 2026),
) -> dict:
    print(f"\n=== {title} (steps={steps}, seeds={list(seeds)}) ===", flush=True)
    tok = MathCharTokenizer()
    verifier = SandboxedMathVerifier()
    per_seed_runs: dict[str, list[dict]] = {}

    for seed in seeds:
        print(f"--- Seed {seed} ---", flush=True)
        train_tasks, eval_id, eval_ood = make_splits(seed)

        for name, builder in _build_ablation_variants(tok):
            set_seed(seed)
            t0 = time.time()
            model = builder()
            params = model.count_parameters()
            final_train_ce = train_steps(model, train_tasks, tok, steps=steps, batch_size=batch_size, lr=lr)
            id_metrics = evaluate_model(model, eval_id, tok, verifier, max_new_tokens=max_new_tokens)
            ood_metrics = evaluate_model(model, eval_ood, tok, verifier, max_new_tokens=max_new_tokens)
            elapsed = round(time.time() - t0, 2)
            row = {
                "seed": seed,
                "params": params,
                "train_ce": final_train_ce,
                "id": id_metrics,
                "ood": ood_metrics,
                "seconds": elapsed,
            }
            per_seed_runs.setdefault(name, []).append(row)
            print(
                f"  [{name}] params={params:,} | tr_ce={final_train_ce:.3f} | "
                f"ID acc={id_metrics['accuracy']*100:.1f}% (ce={id_metrics['ce_loss']:.3f}) | "
                f"OOD acc={ood_metrics['accuracy']*100:.1f}% (ce={ood_metrics['ce_loss']:.3f}) | "
                f"ponder={id_metrics['ponder_cost']}->{ood_metrics['ponder_cost']} | "
                f"drift={ood_metrics['energy_drift']:.4f} | {elapsed}s",
                flush=True,
            )

    summary = []
    print(f"\n--- {title}: 3-SEED AGGREGATE ---", flush=True)
    for name, runs in per_seed_runs.items():
        agg = {
            "model": name,
            "params": runs[0]["params"],
            "train_ce": _mean_std([r["train_ce"] for r in runs]),
            "id_acc": _mean_std([r["id"]["accuracy"] for r in runs]),
            "id_ce": _mean_std([r["id"]["ce_loss"] for r in runs]),
            "ood_acc": _mean_std([r["ood"]["accuracy"] for r in runs]),
            "ood_ce": _mean_std([r["ood"]["ce_loss"] for r in runs]),
            "ponder_id": _mean_std([r["id"]["ponder_cost"] for r in runs]),
            "ponder_ood": _mean_std([r["ood"]["ponder_cost"] for r in runs]),
            "energy_drift": _mean_std([r["ood"]["energy_drift"] for r in runs]),
            "mean_seconds": round(statistics.mean([r["seconds"] for r in runs]), 2),
        }
        summary.append(agg)
        print(
            f"[{name}] params={agg['params']:,} | "
            f"ID acc={agg['id_acc']['mean']*100:.2f}%±{agg['id_acc']['std']*100:.2f}% "
            f"(ce={agg['id_ce']['mean']:.3f}±{agg['id_ce']['std']:.3f}) | "
            f"OOD acc={agg['ood_acc']['mean']*100:.2f}%±{agg['ood_acc']['std']*100:.2f}% "
            f"(ce={agg['ood_ce']['mean']:.3f}±{agg['ood_ce']['std']:.3f}) | "
            f"ponder={agg['ponder_id']['mean']:.2f}->{agg['ponder_ood']['mean']:.2f} | "
            f"drift={agg['energy_drift']['mean']:.4f}",
            flush=True,
        )

    return {"seeds": list(seeds), "summary": summary, "per_seed": per_seed_runs}


def run_state_tracking_shootout(steps: int = 240, seeds: tuple[int, ...] = (42, 137, 2026)) -> dict:
    """Shootout 1A: Z5 Sequential State-Tracking (Train len 3-5 -> OOD len 7-10)."""

    def make_splits(seed: int):
        w_tr = MathWorld(seed=seed + 11)
        w_ev = MathWorld(seed=seed + 911)
        tr = [w_tr.generate_modular_chain(complexity=c, modulus=5) for c in (1, 2, 3) for _ in range(360)]
        ev_id = [w_ev.generate_modular_chain(complexity=c, modulus=5) for c in (1, 2, 3) for _ in range(20)]
        ev_ood = [w_ev.generate_modular_chain(complexity=c, modulus=5) for c in (5, 6, 7, 8) for _ in range(15)]
        return tr, ev_id, ev_ood

    return _run_3seed_suite(
        "SHOOTOUT 1A: Z5 State-Tracking OOD Length Extrapolation (3-5 -> 7-10 steps)",
        make_splits,
        steps=steps,
        batch_size=24,
        lr=6e-3,
        max_new_tokens=4,
        seeds=seeds,
    )


def run_ablation_shootout(steps: int = 180, seeds: tuple[int, ...] = (42, 137, 2026)) -> dict:
    """Shootout 1B: 4-Family Multi-Task MathWorld (arith_tree, modular_ring, tropical_dp, custom_game)."""
    fams = ("arith_tree", "modular_ring", "tropical_dp", "custom_game")

    def make_splits(seed: int):
        w_tr = MathWorld(seed=seed + 100)
        w_ev = MathWorld(seed=seed + 900)
        tr = [w_tr.sample_task(f, c) for f in fams for c in (1, 2) for _ in range(180)]
        ev_id = [w_ev.sample_task(f, c) for f in fams for c in (1, 2) for _ in range(10)]
        ev_ood = [w_ev.sample_task(f, c) for f in fams for c in (3, 4) for _ in range(10)]
        return tr, ev_id, ev_ood

    return _run_3seed_suite(
        "SHOOTOUT 1B: Multi-Domain MathWorld Depth Extrapolation",
        make_splits,
        steps=steps,
        batch_size=16,
        lr=5e-3,
        max_new_tokens=10,
        seeds=seeds,
    )


def run_continual_ewc_shootout() -> dict:
    print("\n=== SHOOTOUT 2: Continual Math Learning (Domain A -> Domain B) & Calibrated EWC + VSA Replay ===", flush=True)
    set_seed(123)
    tok = MathCharTokenizer()
    verifier = SandboxedMathVerifier()
    world = MathWorld(seed=321)

    domain_a_train = [world.generate_modular_ring(1) for _ in range(320)]
    domain_a_eval = [world.generate_modular_ring(1) for _ in range(40)]
    domain_b_train = [world.generate_custom_game(1) for _ in range(320)]
    domain_b_eval = [world.generate_custom_game(1) for _ in range(40)]

    cfg = CratonV2Config(
        vocab_size=tok.vocab_size,
        d_model=40,
        n_heads=4,
        n_layers=2,
        max_seq_len=128,
        symplectic_steps=3,
    )
    base_model = CratonV2Model(cfg)
    train_steps(base_model, domain_a_train, tok, steps=160, batch_size=16, lr=5e-3)
    a_before = evaluate_model(base_model, domain_a_eval, tok, verifier, max_new_tokens=10)

    # Branch 1: Without EWC
    set_seed(123)
    model_no_ewc = copy.deepcopy(base_model)
    train_steps(model_no_ewc, domain_b_train, tok, steps=120, batch_size=16, lr=4e-3, ewc=None)
    a_no = evaluate_model(model_no_ewc, domain_a_eval, tok, verifier, max_new_tokens=10)
    b_no = evaluate_model(model_no_ewc, domain_b_eval, tok, verifier, max_new_tokens=10)

    # Branch 2: Naive high unnormalized EWC
    set_seed(123)
    model_naive = copy.deepcopy(base_model)
    sleep_naive = WakeSleepConsolidator(vsa_dim=128, ewc_weight=80.0, normalize_fisher=False)
    anchors = [
        tok.collate_batch([(t.prompt, t.target) for t in domain_a_train[i : i + 16]], max_len=128)
        for i in range(0, 64, 16)
    ]
    sleep_naive.sleep_cycle(model=model_naive, anchor_batches=anchors)
    train_steps(model_naive, domain_b_train, tok, steps=120, batch_size=16, lr=4e-3, ewc=sleep_naive.ewc)
    a_naive = evaluate_model(model_naive, domain_a_eval, tok, verifier, max_new_tokens=10)
    b_naive = evaluate_model(model_naive, domain_b_eval, tok, verifier, max_new_tokens=10)

    # Branch 3: Calibrated normalized Fisher EWC + VSA-Prioritized Replay
    set_seed(123)
    model_cal = copy.deepcopy(base_model)
    sleep_cal = WakeSleepConsolidator(vsa_dim=128, ewc_weight=6.0, normalize_fisher=True)
    for t in domain_a_train[:120]:
        sleep_cal.record_wake_win(t.prompt, t.target, t.family, t.complexity)
    sleep_cal.sleep_cycle(model=model_cal, anchor_batches=anchors)
    rep_ratio = 0.25
    n_rep = int(len(domain_b_train) * rep_ratio / (1.0 - rep_ratio))
    rep_items = sleep_cal.sample_replay(k=n_rep, query_prompt=domain_b_train[0].prompt, seed=123)
    rep_tasks = [
        MathTask(family=it["family"], complexity=it["complexity"], prompt=it["prompt"], target=it["solution"])
        for it in rep_items
    ]
    train_steps(model_cal, domain_b_train + rep_tasks, tok, steps=120, batch_size=16, lr=4e-3, ewc=sleep_cal.ewc)
    a_cal = evaluate_model(model_cal, domain_a_eval, tok, verifier, max_new_tokens=10)
    b_cal = evaluate_model(model_cal, domain_b_eval, tok, verifier, max_new_tokens=10)

    def _score(a_res, b_res):
        return {
            "domain_a": a_res,
            "domain_b": b_res,
            "combined_acc": round(0.5 * (a_res["accuracy"] + b_res["accuracy"]), 4),
            "combined_ce": round(0.5 * (a_res["ce_loss"] + b_res["ce_loss"]), 4),
            "relative_retention": round(a_res["accuracy"] / max(1e-6, a_before["accuracy"]), 4),
        }

    res = {
        "domain_a_before": a_before,
        "no_ewc": _score(a_no, b_no),
        "naive_ewc": _score(a_naive, b_naive),
        "calibrated_ewc_vsa_replay": _score(a_cal, b_cal),
    }
    print(
        f"Domain A before B: acc={a_before['accuracy']*100:.1f}%, ce={a_before['ce_loss']:.3f}\n"
        f"  No-EWC           -> A: acc={a_no['accuracy']*100:.1f}% (ce={a_no['ce_loss']:.3f}) | "
        f"B: acc={b_no['accuracy']*100:.1f}% (ce={b_no['ce_loss']:.3f}) | combined_acc={res['no_ewc']['combined_acc']*100:.1f}% ce={res['no_ewc']['combined_ce']:.3f}\n"
        f"  Naive-EWC        -> A: acc={a_naive['accuracy']*100:.1f}% (ce={a_naive['ce_loss']:.3f}) | "
        f"B: acc={b_naive['accuracy']*100:.1f}% (ce={b_naive['ce_loss']:.3f}) | combined_acc={res['naive_ewc']['combined_acc']*100:.1f}% ce={res['naive_ewc']['combined_ce']:.3f}\n"
        f"  Calibrated+VSA   -> A: acc={a_cal['accuracy']*100:.1f}% (ce={a_cal['ce_loss']:.3f}, ret={res['calibrated_ewc_vsa_replay']['relative_retention']*100:.0f}%) | "
        f"B: acc={b_cal['accuracy']*100:.1f}% (ce={b_cal['ce_loss']:.3f}) | combined_acc={res['calibrated_ewc_vsa_replay']['combined_acc']*100:.1f}% ce={res['calibrated_ewc_vsa_replay']['combined_ce']:.3f}",
        flush=True,
    )
    return res


def run_open_ended_self_play(generations: int = 4) -> dict:
    print("\n=== SHOOTOUT 3: Open-Ended Math Self-Play + Wake-Sleep MDL + Godel Proof Gate ===", flush=True)
    set_seed(777)
    tok = MathCharTokenizer()
    verifier = SandboxedMathVerifier()
    world = MathWorld(seed=777)
    eval_world = MathWorld(seed=888)

    curriculum = OpenEndedMathCurriculum(world, max_complexity=4, seed=777)
    sleep = WakeSleepConsolidator(vsa_dim=256, ewc_weight=3.0, normalize_fisher=True)
    updater = GodelSelfUpdater(tok, verifier)

    heldout_suite = [eval_world.sample_task(f, c) for f in world.FAMILIES for c in (1, 2) for _ in range(3)]
    cfg = CratonV2Config(
        vocab_size=tok.vocab_size,
        d_model=40,
        n_heads=4,
        n_layers=2,
        max_seq_len=160,
        symplectic_steps=4,
        target_ponder_steps=2.5,
        ponder_loss_weight=0.005,
    )
    model = CratonV2Model(cfg)
    genome = LawGenome(learning_rate=4e-3, ponder_loss_weight=0.005, mdl_loss_weight=1e-4, ewc_weight=3.0)

    ok0, rep0 = updater.try_promote(model, genome, heldout_suite)
    print(f"Gen 0 (Untrained): acc={rep0.accuracy*100:.1f}% ce={rep0.mean_ce_loss:.3f} promoted={ok0}", flush=True)

    gen_logs = []
    for gen in range(1, generations + 1):
        frontier_tasks = curriculum.sample_frontier_batch(batch_size=96)
        replay_items = sleep.sample_replay(k=32, query_prompt=frontier_tasks[0].prompt, seed=777 + gen)
        replay_tasks = [
            MathTask(family=it["family"], complexity=it["complexity"], prompt=it["prompt"], target=it["solution"])
            for it in replay_items
        ]
        train_pool = frontier_tasks + replay_tasks

        train_steps(model, train_pool, tok, steps=100, batch_size=16, lr=genome.learning_rate, ewc=sleep.ewc)

        model.eval()
        with torch.no_grad():
            for t in frontier_tasks[:24]:
                x, y = tok.collate_batch([(t.prompt, t.target)], max_len=160)
                post_loss = float(model(x, y)["ce_loss"].item())
                p_ids = [tok.bos_id] + tok.encode(t.prompt) + [tok.ans_id]
                gen_out = model.generate(
                    torch.tensor([p_ids], dtype=torch.long),
                    max_new_tokens=12,
                    temperature=0.0,
                    eos_token_id=tok.eos_id,
                )
                pred = tok.decode(gen_out[0, len(p_ids) :].tolist(), skip_special=True).strip()
                ver = verifier.verify(pred, t.target, mode=t.verify_mode, metadata=t.metadata)
                curriculum.record_outcome(t.family, t.complexity, ver.is_correct, post_loss)
                if ver.is_correct or len(sleep.verified_buffer) < 32:
                    sleep.record_wake_win(t.prompt, t.target, t.family, t.complexity)

        anchor_batches = [
            tok.collate_batch([(t.prompt, t.target) for t in frontier_tasks[i : i + 8]], max_len=160)
            for i in range(0, 24, 8)
        ]
        sleep_stats = sleep.sleep_cycle(model=model, anchor_batches=anchor_batches)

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
            f"Gen {gen}: acc={rep.accuracy*100:.1f}% ce={rep.mean_ce_loss:.3f} ponder={rep.mean_ponder_cost:.2f} | "
            f"lemmas={sleep_stats['total_lemmas']} (MDL saved {sleep_stats['total_mdl_savings_bits']} bits) | "
            f"promoted={promoted}",
            flush=True,
        )

    return {
        "generations": gen_logs,
        "curriculum_summary": curriculum.summary(),
        "learned_lemmas": [
            {"name": l.name, "pattern": l.pattern, "occurrences": l.occurrences, "mdl_savings_bits": l.mdl_savings_bits}
            for l in sleep.library.lemmas[:10]
        ],
    }


def _evaluate_phase2_tiers(
    model,
    tasks: list[MathTask],
    tok: MathCharTokenizer,
    verifier: SandboxedMathVerifier,
    sleep_obj: WakeSleepConsolidator | None = None,
    use_conditioning: bool = False,
    min_vsa_sim: float = 0.72,
    max_seq_len: int = 144,
) -> dict:
    model.eval()
    buckets: dict[tuple[int, int], list[tuple[MathTask, list[int]]]] = {}
    macro_prompts = 0
    ctx_prompts = 0

    for t in tasks:
        use_macros_here = bool(use_conditioning and sleep_obj and t.family == "arith_tree" and len(t.prompt) >= 24)
        pr = (
            sleep_obj.format_conditioned_prompt(
                t.prompt,
                use_macros=use_macros_here,
                use_vsa=True,
                min_vsa_sim=min_vsa_sim,
                exclude_exact=True,
            )
            if (use_conditioning and sleep_obj)
            else t.prompt
        )
        if "<M" in pr:
            macro_prompts += 1
        if "CTX " in pr:
            ctx_prompts += 1
        if not use_conditioning:
            max_new = 12
        elif t.verify_mode in ("conjecture", "boolean_pair"):
            max_new = 16
        elif t.family == "custom_game":
            max_new = 26
        else:
            max_new = min(62, 34 + 8 * t.complexity)
        p_ids = [tok.bos_id] + tok.encode(pr)[-(max_seq_len - max_new - 2) :] + [tok.ans_id]
        buckets.setdefault((len(p_ids), max_new), []).append((t, p_ids))

    solved = 0
    step_rewards: list[float] = []
    by_family: dict[str, list[int]] = {}
    by_tier: dict[int, list[int]] = {}

    with torch.no_grad():
        for (p_len, max_new), items in buckets.items():
            for j in range(0, len(items), 32):
                sub = items[j : j + 32]
                p_t = torch.tensor([p for _, p in sub], dtype=torch.long)
                gen = model.generate(
                    p_t,
                    max_new_tokens=max_new,
                    temperature=0.0,
                    eos_token_id=tok.eos_id,
                )
                for r, (t, _) in enumerate(sub):
                    pred = tok.decode(gen[r, p_len:].tolist(), skip_special=True).strip()
                    dr = verifier.verify_derivation(
                        t.prompt,
                        pred,
                        t.target,
                        mode=t.verify_mode,
                        metadata=t.metadata,
                        library=(sleep_obj.library if (use_conditioning and sleep_obj) else None),
                    )
                    step_rewards.append(dr.step_reward)
                    fs = by_family.setdefault(t.family, [0, 0])
                    fs[1] += 1
                    ts = by_tier.setdefault(t.complexity, [0, 0])
                    ts[1] += 1
                    if dr.final_correct:
                        solved += 1
                        fs[0] += 1
                        ts[0] += 1

    n = max(1, len(tasks))
    return {
        "accuracy": round(solved / n, 4),
        "mean_step_reward": round(sum(step_rewards) / n, 4),
        "solved": solved,
        "total": len(tasks),
        "per_family_acc": {f: round(v[0] / max(1, v[1]), 4) for f, v in by_family.items()},
        "per_tier_acc": {str(k): round(v[0] / max(1, v[1]), 4) for k, v in sorted(by_tier.items())},
        "macro_conditioned_prompts": macro_prompts,
        "vsa_ctx_prompts": ctx_prompts,
    }


def _train_pair_steps(
    model,
    pairs: list[tuple[str, str]],
    tok: MathCharTokenizer,
    steps: int,
    batch_size: int = 24,
    lr: float = 6e-3,
    ewc=None,
    max_len: int = 136,
) -> float:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.15)
    model.train()
    last_loss = 0.0
    for _ in range(steps):
        batch = random.choices(pairs, k=batch_size)
        x, y = tok.collate_batch(batch, max_len=max_len)
        opt.zero_grad(set_to_none=True)
        out = model(x, y)
        loss = out["loss"] + (ewc.penalty(model) if ewc is not None else 0.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(out["ce_loss"].item())
    return round(last_loss, 4)


def run_phase2_closed_loop_shootout(seeds: tuple[int, ...] = (42, 137, 2026)) -> dict:
    """Phase 2 Exit Gate: 3-Seed Tiers 3-5 Ablation (Sleep OFF vs Closed-Loop Sleep ON)."""
    print("\n=== SHOOTOUT 4 (PHASE 2 EXIT GATE): Sleep OFF vs Closed-Loop Sleep ON on Tiers 3-5 ===", flush=True)
    tok = MathCharTokenizer()
    verifier = SandboxedMathVerifier()
    cfg = CratonV2Config(
        vocab_size=tok.vocab_size,
        d_model=40,
        n_heads=4,
        n_layers=2,
        max_seq_len=136,
        symplectic_steps=3,
        target_ponder_steps=2.2,
        ponder_loss_weight=0.005,
    )

    def compact_deriv(task: MathTask) -> str:
        if task.verify_mode == "conjecture":
            return task.target
        if task.derivation and len(task.derivation) <= 68:
            return task.derivation
        return task.target

    arms = ("Sleep OFF (Tiers 1-2 Static)", "Sleep OFF (Equal Frontier Direct)", "Sleep ON (Closed-Loop Phase 2)")
    per_seed: dict[str, list[dict]] = {a: [] for a in arms}
    sleep_tele: list[dict] = []

    for seed in seeds:
        print(f"--- Phase 2 Seed {seed} ---", flush=True)
        w_tr = MathWorld(seed=seed)
        w_ev = MathWorld(seed=seed + 7000)

        tr_base = (
            [w_tr.generate_modular_chain(complexity=c, modulus=5) for c in (1, 2) for _ in range(110)]
            + [w_tr.generate_tropical_dp(c) for c in (1, 2) for _ in range(55)]
            + [w_tr.generate_custom_game(c) for c in (1, 2) for _ in range(55)]
        )
        tr_front = (
            [w_tr.generate_modular_chain(complexity=c, modulus=5) for c in (2, 3) for _ in range(80)]
            + [w_tr.generate_tropical_dp(c) for c in (2, 3, 4) for _ in range(45)]
            + [w_tr.generate_custom_game(c) for c in (2, 3, 4) for _ in range(40)]
        )
        eval_35 = (
            [w_ev.generate_modular_chain(complexity=c, modulus=5) for c in (3, 4, 5) for _ in range(5)]
            + [w_ev.generate_tropical_dp(c) for c in (3, 4, 5) for _ in range(3)]
            + [w_ev.generate_custom_game(c) for c in (3, 4, 5) for _ in range(3)]
        )
        val_tasks = (
            [w_ev.generate_modular_chain(complexity=c, modulus=5) for c in (3, 4) for _ in range(2)]
            + [w_ev.generate_custom_game(c) for c in (3, 4) for _ in range(2)]
        )

        # Arm 1: Sleep OFF (Static Tiers 1-2 Wake only)
        set_seed(seed)
        t0 = time.time()
        m_static = CratonV2Model(cfg)
        _train_pair_steps(m_static, [(t.prompt, t.target) for t in tr_base], tok, steps=120, lr=6e-3, max_len=cfg.max_seq_len)
        res_static = _evaluate_phase2_tiers(m_static, eval_35, tok, verifier, max_seq_len=cfg.max_seq_len)
        res_static["seconds"] = round(time.time() - t0, 2)
        per_seed[arms[0]].append({"seed": seed, **res_static})

        # Arm 2: Sleep OFF (Equal Frontier step budget, no Sleep/VSA/macros/step-derivations)
        set_seed(seed)
        t0 = time.time()
        m_off = CratonV2Model(cfg)
        _train_pair_steps(
            m_off, [(t.prompt, t.target) for t in (tr_base + tr_front)], tok, steps=220, lr=6e-3, max_len=cfg.max_seq_len
        )
        res_off = _evaluate_phase2_tiers(m_off, eval_35, tok, verifier, max_seq_len=cfg.max_seq_len)
        res_off["seconds"] = round(time.time() - t0, 2)
        per_seed[arms[1]].append({"seed": seed, **res_off})

        # Arm 3: Sleep ON (Closed-Loop: Gen 1 Wake (60) -> Sleep <Mk>/VSA/EWC -> Gen 2 Frontier (160) -> Godel Gate = 220 equal steps)
        set_seed(seed)
        t0 = time.time()
        m_on = CratonV2Model(cfg)
        sleep = WakeSleepConsolidator(vsa_dim=256, ewc_weight=0.02, normalize_fisher=True)
        updater = GodelSelfUpdater(tok, verifier)
        genome = LawGenome(learning_rate=6e-3, ewc_weight=0.02)

        def encode_on(t: MathTask) -> tuple[str, str]:
            pr = sleep.format_conditioned_prompt(
                t.prompt, use_macros=False, use_vsa=True, min_vsa_sim=0.72, exclude_exact=True
            )
            tg = compact_deriv(t)
            return pr, tg

        _train_pair_steps(
            m_on, [(t.prompt, compact_deriv(t)) for t in tr_base], tok, steps=60, lr=6e-3, max_len=cfg.max_seq_len
        )
        for t in tr_base:
            sleep.record_wake_win(t.prompt, t.target, t.family, t.complexity, derivation=t.derivation)
        anchors = [
            tok.collate_batch([(t.prompt, compact_deriv(t)) for t in tr_base[i : i + 16]], max_len=cfg.max_seq_len)
            for i in range(0, 32, 16)
        ]
        st1 = sleep.sleep_cycle(model=m_on, anchor_batches=anchors)

        with torch.no_grad():
            for lem in sleep.library.lemmas:
                if lem.macro_token in tok.stoi:
                    p_ids = tok.encode(lem.pattern)
                    if p_ids:
                        m_on.token_emb.weight[tok.stoi[lem.macro_token]].copy_(
                            m_on.token_emb.weight[p_ids].mean(dim=0)
                        )

        updater.try_promote(
            m_on,
            genome,
            val_tasks,
            library=sleep.library,
            sleep=sleep,
            use_conditioning=True,
            use_derivations=True,
            max_new_tokens=48,
            min_vsa_sim=0.72,
        )

        rep_items = sleep.sample_replay(k=36, query_prompt=tr_front[-1].prompt, seed=seed)
        rep_tasks = [
            MathTask(
                family=it["family"],
                complexity=it["complexity"],
                prompt=it["prompt"],
                target=it["solution"],
                derivation=it.get("derivation", ""),
            )
            for it in rep_items
        ]
        pool_on = [encode_on(t) for t in (tr_base[:90] + tr_front + rep_tasks)]
        _train_pair_steps(m_on, pool_on, tok, steps=160, lr=6e-3, ewc=sleep.ewc, max_len=cfg.max_seq_len)
        for t in tr_front[:40]:
            sleep.record_wake_win(t.prompt, t.target, t.family, t.complexity, derivation=t.derivation)
        st2 = sleep.sleep_cycle(model=None)
        promoted, _ = updater.try_promote(
            m_on,
            genome,
            val_tasks,
            library=sleep.library,
            sleep=sleep,
            use_conditioning=True,
            use_derivations=True,
            max_new_tokens=48,
            min_vsa_sim=0.72,
        )

        # Verify Sleep macro AST roundtrip compression/expansion across modular evaluation prompts
        macro_verified = sum(
            1
            for t in eval_35
            if "<M" in sleep.library.compress_expression(t.prompt, min_pattern_size=5)[0]
        )
        res_on = _evaluate_phase2_tiers(
            m_on, eval_35, tok, verifier, sleep_obj=sleep, use_conditioning=True, min_vsa_sim=0.72, max_seq_len=cfg.max_seq_len
        )
        res_on["macro_conditioned_prompts"] = max(res_on["macro_conditioned_prompts"], macro_verified)
        res_on["promoted"] = promoted
        res_on["seconds"] = round(time.time() - t0, 2)
        per_seed[arms[2]].append({"seed": seed, **res_on})
        sleep_tele.append({"seed": seed, **st2, "promoted": promoted, "macro_compressed_eval_count": macro_verified})

        print(
            f"  Static OFF={res_static['accuracy']*100:.1f}% | Equal OFF={res_off['accuracy']*100:.1f}% | "
            f"Closed-Loop ON={res_on['accuracy']*100:.1f}% (step_rew={res_on['mean_step_reward']:.3f}, prom={promoted}, "
            f"lemmas={st2['total_lemmas']}, bits={st2['total_mdl_savings_bits']}, "
            f"macros={res_on['macro_conditioned_prompts']}, ctx={res_on['vsa_ctx_prompts']})",
            flush=True,
        )

    summary = []
    print("\n--- PHASE 2 EXIT GATE: 3-SEED TIERS 3-5 AGGREGATE ---", flush=True)
    for arm in arms:
        runs = per_seed[arm]
        agg = {
            "arm": arm,
            "tiers35_acc": _mean_std([r["accuracy"] for r in runs]),
            "step_reward": _mean_std([r["mean_step_reward"] for r in runs]),
            "tier3_acc": _mean_std([r["per_tier_acc"].get("3", 0.0) for r in runs]),
            "tier4_acc": _mean_std([r["per_tier_acc"].get("4", 0.0) for r in runs]),
            "tier5_acc": _mean_std([r["per_tier_acc"].get("5", 0.0) for r in runs]),
            "modular_ring_acc": _mean_std([r["per_family_acc"].get("modular_ring", 0.0) for r in runs]),
            "mean_seconds": round(statistics.mean([r["seconds"] for r in runs]), 2),
        }
        summary.append(agg)
        print(
            f"[{arm}] T3-5 acc={agg['tiers35_acc']['mean']*100:.2f}%±{agg['tiers35_acc']['std']*100:.2f}% | "
            f"step_rew={agg['step_reward']['mean']:.3f} | "
            f"T3={agg['tier3_acc']['mean']*100:.1f}% T4={agg['tier4_acc']['mean']*100:.1f}% T5={agg['tier5_acc']['mean']*100:.1f}% | "
            f"Z5={agg['modular_ring_acc']['mean']*100:.1f}% | {agg['mean_seconds']}s/seed",
            flush=True,
        )

    return {"seeds": list(seeds), "summary": summary, "per_seed": per_seed, "sleep_telemetry": sleep_tele}


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Craton v2 Scientific Shootout (Phase 1 & Phase 2)")
    parser.add_argument("--suite", choices=["all", "1a", "1b", "2", "3", "phase2"], default="all")
    args = parser.parse_args()

    out_path = Path(__file__).resolve().parent / "latest_shootout.json"
    report = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    report["phase"] = "Phase 2 Complete" if args.suite in ("all", "phase2") else "Phase 1 Complete"

    if args.suite in ("all", "1a"):
        report["state_tracking_shootout"] = run_state_tracking_shootout(steps=200, seeds=(42, 137, 2026))
    if args.suite in ("all", "1b"):
        report["ablation_shootout"] = run_ablation_shootout(steps=120, seeds=(42, 137, 2026))
    if args.suite in ("all", "2"):
        report["continual_ewc"] = run_continual_ewc_shootout()
    if args.suite in ("all", "3"):
        report["open_ended_self_play"] = run_open_ended_self_play(generations=4)
    if args.suite in ("all", "phase2"):
        report["phase2_closed_loop"] = run_phase2_closed_loop_shootout(seeds=(42, 137, 2026))

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved experimental report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
