"""Scaled Kaggle GPU Trainer for Craton v2 (Math-Physics Core + Wake-Sleep MDL + Godel Gate)."""
import json
from pathlib import Path
import random
import torch

from craton_v2.core.models import CratonV2Config, CratonV2Model
from craton_v2.math_world.tokenizer import MathCharTokenizer
from craton_v2.math_world.verifier import SandboxedMathVerifier
from craton_v2.math_world.curriculum import MathWorld, OpenEndedMathCurriculum, MathTask
from craton_v2.math_world.sleep import WakeSleepConsolidator
from craton_v2.math_world.evolution import GodelSelfUpdater, LawGenome


def train_craton_v2_kaggle(
    generations: int = 24,
    steps_per_gen: int = 350,
    batch_size: int = 32,
    d_model: int = 256,
    n_heads: int = 8,
    n_layers: int = 6,
    symplectic_steps: int = 6,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"CRATON v2 KAGGLE CLOUD ENGINE ONLINE | DEVICE={device.upper()}")

    tok = MathCharTokenizer()
    verifier = SandboxedMathVerifier()
    world = MathWorld(seed=2026)
    eval_world = MathWorld(seed=9090)

    curriculum = OpenEndedMathCurriculum(world, max_complexity=6, seed=2026)
    sleep = WakeSleepConsolidator(vsa_dim=512, ewc_weight=45.0)
    updater = GodelSelfUpdater(tok, verifier)
    genome = LawGenome(learning_rate=1.5e-3, ponder_loss_weight=0.01, mdl_loss_weight=5e-5)

    cfg = CratonV2Config(
        vocab_size=tok.vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        max_seq_len=384,
        symplectic_steps=symplectic_steps,
        symplectic_dt=0.15,
        ponder_loss_weight=genome.ponder_loss_weight,
        mdl_loss_weight=genome.mdl_loss_weight,
    )
    model = CratonV2Model(cfg).to(device)
    print(f"Parameters: {model.count_parameters():,}")

    heldout = [eval_world.sample_task(f, c) for f in world.FAMILIES for c in (1, 2, 3, 4) for _ in range(4)]
    updater.try_promote(
        model,
        genome,
        heldout,
        library=sleep.library,
        sleep=sleep,
        use_conditioning=True,
        use_derivations=True,
    )

    out_dir = Path("/kaggle/working" if Path("/kaggle/working").exists() else "./checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    logs = []

    def encode_pair(t: MathTask) -> tuple[str, str]:
        cp = sleep.format_conditioned_prompt(
            t.prompt, use_macros=True, use_vsa=True, min_vsa_sim=0.15, exclude_exact=True
        )
        raw_tgt = t.derivation if t.derivation else t.target
        comp_tgt, _ = (
            sleep.library.compress_expression(raw_tgt)
            if sleep.library.lemmas and len(raw_tgt) > 10
            else (raw_tgt, [])
        )
        return cp, comp_tgt

    for gen in range(1, generations + 1):
        frontier = curriculum.sample_frontier_batch(batch_size=256)
        replay = [
            MathTask(
                family=item["family"],
                complexity=item["complexity"],
                prompt=item["prompt"],
                target=item["solution"],
                derivation=item.get("derivation", ""),
            )
            for item in sleep.verified_buffer[-128:]
        ]
        pool = frontier + replay

        opt = torch.optim.AdamW(model.parameters(), lr=genome.learning_rate, weight_decay=1e-2)
        model.train()
        last_ce = 0.0
        for _ in range(steps_per_gen):
            batch = random.choices(pool, k=batch_size)
            x, y = tok.collate_batch([encode_pair(t) for t in batch], max_len=cfg.max_seq_len)
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(x, y)
            loss = out["loss"] + sleep.ewc.penalty(model)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_ce = float(out["ce_loss"].item())

        model.eval()
        with torch.no_grad():
            for t in frontier[:32]:
                cp, comp_tgt = encode_pair(t)
                x, y = tok.collate_batch([(cp, comp_tgt)], max_len=cfg.max_seq_len)
                x, y = x.to(device), y.to(device)
                post_ce = float(model(x, y)["ce_loss"].item())
                p_ids = [tok.bos_id] + tok.encode(cp)[-(cfg.max_seq_len - 50) :] + [tok.ans_id]
                p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
                gen_ids = model.generate(p_t, max_new_tokens=48, temperature=0.0, eos_token_id=tok.eos_id)
                pred = tok.decode(gen_ids[0, len(p_ids) :].tolist(), skip_special=True).strip()
                dres = verifier.verify_derivation(
                    t.prompt, pred, t.target, mode=t.verify_mode, metadata=t.metadata, library=sleep.library
                )
                curriculum.record_outcome(t.family, t.complexity, dres.final_correct, post_ce)
                if dres.final_correct or len(sleep.verified_buffer) < 64:
                    sleep.record_wake_win(t.prompt, t.target, t.family, t.complexity, derivation=t.derivation)

        anchors = []
        for i in range(0, 48, 16):
            ax, ay = tok.collate_batch([encode_pair(t) for t in frontier[i : i + 16]], max_len=cfg.max_seq_len)
            anchors.append((ax.to(device), ay.to(device)))
        sleep_stats = sleep.sleep_cycle(model=model, anchor_batches=anchors)

        promoted, rep = updater.try_promote(
            model,
            genome,
            heldout,
            library=sleep.library,
            sleep=sleep,
            use_conditioning=True,
            use_derivations=True,
        )
        if promoted:
            torch.save(model.state_dict(), out_dir / "craton_v2_math_best.pt")

        row = {
            "generation": gen,
            "train_ce": round(last_ce, 4),
            "heldout_acc": round(rep.accuracy, 4),
            "heldout_ce": round(rep.mean_ce_loss, 4),
            "step_reward": round(rep.mean_step_reward, 4),
            "ponder": round(rep.mean_ponder_cost, 3),
            "promoted": promoted,
            "sleep": sleep_stats,
        }
        logs.append(row)
        print(
            f"Gen {gen:02d} | train_ce={row['train_ce']:.3f} | heldout_acc={row['heldout_acc']*100:.1f}% "
            f"| step_rew={row['step_reward']:.3f} | lemmas={sleep_stats['total_lemmas']} | promoted={promoted}"
        )

    (out_dir / "craton_v2_report.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
    print(f"Saved Craton v2 artifacts in {out_dir}")


if __name__ == "__main__":
    train_craton_v2_kaggle()
