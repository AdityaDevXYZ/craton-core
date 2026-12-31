from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from typing import Any

import torch

from craton_v2 import __version__


def _cmd_train(args: argparse.Namespace) -> int:
    import train_craton_v2_kaggle as trainer

    argv: list[str] = [
        "--output-dir", str(args.output_dir),
        "--run-id", str(args.run_id),
        "--seed", str(args.seed),
        "--d-model", str(args.d_model),
        "--n-heads", str(args.n_heads),
        "--n-layers", str(args.n_layers),
        "--symplectic-steps", str(args.symplectic_steps),
        "--max-seq-len", str(args.max_seq_len),
        "--generations", str(args.generations),
        "--steps-per-gen", str(args.steps_per_gen),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--amp", str(args.amp),
        "--heldout-size", str(args.heldout_size),
        "--ext-per-suite", str(args.ext_per_suite),
        "--ext-eval-interval", str(args.ext_eval_interval),
    ]
    if args.grad_checkpoint:
        argv.append("--grad-checkpoint")
    else:
        argv.append("--no-grad-checkpoint")
    ns = trainer.parse_args(argv)
    trainer.train_craton_v2_math(ns)
    return 0


def _cmd_shootout(args: argparse.Namespace) -> int:
    if args.suite == "transfer":
        from craton_v2.experiments.cross_world_transfer import run_cross_world_transfer

        seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
        rep = run_cross_world_transfer(
            seeds=seeds,
            math_steps=args.math_steps,
            code_steps=args.code_steps,
            ewc_weight=args.ewc_weight,
            output_path=args.output or "craton_v2/experiments/latest_cross_world_transfer.json",
        )
        print(json.dumps(rep["summary"], indent=2))
        return 0

    from craton_v2.experiments import math_shootout

    if args.suite == "phase2":
        rep = math_shootout.run_phase2_shootout()
    else:
        rep = math_shootout.run_full_shootout()
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2)[:2000])
    return 0


def _cmd_evolve(args: argparse.Namespace) -> int:
    from craton_server import CratonRuntime
    from craton_v2.persistence import BrainStateStore

    runtime = CratonRuntime()
    store = BrainStateStore(args.state_dir)
    if store.exists():
        loaded = store.load(
            model=runtime.model,
            sleep=runtime.sleep,
            curriculum=runtime.curriculum,
            updater=runtime.updater,
        )
        runtime.laws_proven = loaded.get("laws_proven", [])
        runtime._bootstrapped = runtime.updater.incumbent_report is not None
        print(f"[craton evolve] Restored state from {args.state_dir}: {loaded['counts']}")

    pulse = runtime.run_self_play_pulse(steps=args.steps)
    saved = store.save(
        model=runtime.model,
        config_dict=asdict(runtime.cfg),
        sleep=runtime.sleep,
        curriculum=runtime.curriculum,
        updater=runtime.updater,
        laws_proven=runtime.laws_proven,
    )
    print(json.dumps({"pulse": pulse, "persisted": saved}, indent=2))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from craton_v2.benchmarks.external_eval import build_external_benchmark_suite, evaluate_external_benchmarks
    from craton_v2.core.models import CratonV2Config, CratonV2Model
    from craton_v2.math_world.tokenizer import MathCharTokenizer
    from craton_v2.math_world.verifier import SandboxedMathVerifier

    tok = MathCharTokenizer()
    verifier = SandboxedMathVerifier()
    if args.checkpoint and Path(args.checkpoint).exists():
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg = CratonV2Config(**ckpt["config"])
        model = CratonV2Model(cfg)
        state = ckpt.get("model_state") or ckpt.get("model_state_dict") or ckpt
        model.load_state_dict(state)
    else:
        cfg = CratonV2Config(vocab_size=tok.vocab_size, d_model=48, n_heads=4, n_layers=2, symplectic_steps=3)
        model = CratonV2Model(cfg)

    suites = build_external_benchmark_suite(n_per_suite=args.n_per_suite, seed=args.seed)
    res: dict[str, Any] = evaluate_external_benchmarks(
        model, tok, verifier, suites=suites, max_new_tokens=args.max_new_tokens
    )
    if args.include_code:
        from craton_v2.bridge.cortex import HybridNeuroSymbolicCortex, RuleGuidedPlannerBackend
        from craton_v2.code_world.tasks import CodeWorld
        from craton_v2.math_world.curriculum import MathWorld

        mw = MathWorld(seed=args.seed)
        cw = CodeWorld(seed=args.seed)
        cortex = HybridNeuroSymbolicCortex(llm_backend=RuleGuidedPlannerBackend())
        res["mixed_bridge_eval"] = cortex.evaluate_mixed_suite(
            [mw.sample_task("arith_tree", 1), mw.sample_task("linear_eq", 1)],
            [cw.sample_task(f, 2) for f in CodeWorld.FAMILIES],
            max_repair_rounds=1,
        )

    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    if args.state_dir:
        os.environ["CRATON_STATE_DIR"] = str(args.state_dir)
    if args.persist:
        os.environ["CRATON_PERSIST"] = "1"
    if args.api_token:
        os.environ["CRATON_ADMIN_TOKEN"] = str(args.api_token)
    if args.rate_limit is not None:
        os.environ["CRATON_RATE_LIMIT_PER_MIN"] = str(args.rate_limit)

    import craton_server

    # Re-apply runtime persistence if state_dir changed after module import
    if args.state_dir or args.persist:
        craton_server.RUNTIME.configure_persistence(
            state_dir=args.state_dir or os.environ.get("CRATON_STATE_DIR", "checkpoints/brain_state"),
            auto_persist=(args.persist or os.environ.get("CRATON_PERSIST", "0") == "1"),
        )
    if args.api_token:
        craton_server.app.config["ADMIN_TOKEN"] = args.api_token
    if args.rate_limit is not None:
        craton_server.app.config["RATE_LIMIT_PER_MIN"] = int(args.rate_limit)

    print(f"CRATON v2 CLI SERVER ({__version__}) at http://{args.host}:{args.port}")
    craton_server.app.run(host=args.host, port=args.port, debug=args.debug)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="craton", description="Craton v2 Neuro-Symbolic AI CLI.")
    p.add_argument("--version", action="version", version=f"craton-core {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    pt = sub.add_parser("train", help="Train Craton v2 Math-Physics Core")
    pt.add_argument("--output-dir", default="checkpoints/craton_v2_cli")
    pt.add_argument("--run-id", default="craton_v2_cli")
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--d-model", type=int, default=96)
    pt.add_argument("--n-heads", type=int, default=4)
    pt.add_argument("--n-layers", type=int, default=3)
    pt.add_argument("--symplectic-steps", type=int, default=3)
    pt.add_argument("--max-seq-len", type=int, default=224)
    pt.add_argument("--generations", type=int, default=4)
    pt.add_argument("--steps-per-gen", type=int, default=50)
    pt.add_argument("--batch-size", type=int, default=16)
    pt.add_argument("--lr", type=float, default=1.5e-3)
    pt.add_argument("--amp", choices=("auto", "fp16", "bf16", "off"), default="auto")
    pt.add_argument("--grad-checkpoint", action="store_true", default=False)
    pt.add_argument("--heldout-size", type=int, default=16)
    pt.add_argument("--ext-per-suite", type=int, default=8)
    pt.add_argument("--ext-eval-interval", type=int, default=2)
    pt.set_defaults(func=_cmd_train)

    ps = sub.add_parser("shootout", help="Run controlled multi-seed ablation or transfer shootouts")
    ps.add_argument("--suite", choices=("phase1", "phase2", "transfer"), default="phase2")
    ps.add_argument("--seeds", default="42,137,2026")
    ps.add_argument("--math-steps", type=int, default=120)
    ps.add_argument("--code-steps", type=int, default=80)
    ps.add_argument("--ewc-weight", type=float, default=2.0)
    ps.add_argument("--output", default="")
    ps.set_defaults(func=_cmd_shootout)

    pe = sub.add_parser("evolve", help="Run a persistent Wake -> Verify -> Sleep MDL -> Gödel pulse")
    pe.add_argument("--steps", type=int, default=20)
    pe.add_argument("--state-dir", default="checkpoints/brain_state")
    pe.set_defaults(func=_cmd_evolve)

    pv = sub.add_parser("eval", help="Evaluate Craton v2 on external + OOD math (and optional Code World)")
    pv.add_argument("--checkpoint", default="")
    pv.add_argument("--n-per-suite", type=int, default=8)
    pv.add_argument("--max-new-tokens", type=int, default=24)
    pv.add_argument("--seed", type=int, default=9001)
    pv.add_argument("--include-code", action="store_true", default=False)
    pv.add_argument("--output", default="")
    pv.set_defaults(func=_cmd_eval)

    pr = sub.add_parser("serve", help="Start the hardened Craton v2 API & Omni-Dashboard server")
    pr.add_argument("--host", default="127.0.0.1")
    pr.add_argument("--port", type=int, default=5000)
    pr.add_argument("--state-dir", default="")
    pr.add_argument("--persist", action="store_true", default=False)
    pr.add_argument("--api-token", default="")
    pr.add_argument("--rate-limit", type=int, default=None)
    pr.add_argument("--debug", action="store_true", default=False)
    pr.set_defaults(func=_cmd_serve)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
