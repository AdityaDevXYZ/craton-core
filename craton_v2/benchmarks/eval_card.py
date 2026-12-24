from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import torch


def get_git_revision(repo_root: Path | None = None) -> str:
    """Return short git HEAD commit SHA if available, else 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        return out.decode("utf-8").strip() or "unknown"
    except Exception:
        return "unknown"


def compute_config_digest(config_dict: dict[str, Any], seed: int) -> str:
    payload = json.dumps({"config": config_dict, "seed": seed}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def build_eval_card(
    *,
    run_id: str,
    model_name: str,
    config_dict: dict[str, Any],
    param_count: int,
    seed: int,
    generation: int,
    global_step: int,
    precision: str,
    device_name: str,
    gradient_checkpointing: bool,
    baseline_external_eval: dict[str, Any] | None,
    final_external_eval: dict[str, Any],
    heldout_eval: dict[str, Any],
    sleep_stats: dict[str, Any] | None = None,
    git_commit: str = "unknown",
    training_seconds: float = 0.0,
) -> dict[str, Any]:
    """Build a structured versioned checkpoint & external benchmark scorecard."""
    base_ext = (baseline_external_eval or {}).get("external_accuracy", 0.0)
    base_ood = (baseline_external_eval or {}).get("ood_accuracy", 0.0)
    base_all = (baseline_external_eval or {}).get("overall_accuracy", 0.0)

    final_ext = final_external_eval.get("external_accuracy", 0.0)
    final_ood = final_external_eval.get("ood_accuracy", 0.0)
    final_all = final_external_eval.get("overall_accuracy", 0.0)

    suite_deltas: dict[str, dict[str, Any]] = {}
    base_suites = (baseline_external_eval or {}).get("suites", {})
    for suite_name, stats in final_external_eval.get("suites", {}).items():
        b_acc = base_suites.get(suite_name, {}).get("accuracy", 0.0)
        b_ce = base_suites.get(suite_name, {}).get("mean_ce_loss", 0.0)
        f_acc = stats.get("accuracy", 0.0)
        f_ce = stats.get("mean_ce_loss", 0.0)
        suite_deltas[suite_name] = {
            "baseline_accuracy": b_acc,
            "final_accuracy": f_acc,
            "accuracy_gain": round(f_acc - b_acc, 4),
            "baseline_ce_loss": round(b_ce, 4),
            "final_ce_loss": round(f_ce, 4),
            "ce_loss_reduction": round(b_ce - f_ce, 4),
            "solved_count": stats.get("solved_count", 0),
            "total_count": stats.get("total_count", 0),
            "mean_step_reward": stats.get("mean_step_reward", 0.0),
            "fingerprint": stats.get("fingerprint", ""),
            "source": stats.get("source", ""),
        }

    return {
        "schema_version": "craton.eval_card.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "checkpoint_version": f"v2-gen{generation:03d}-step{global_step:06d}-{compute_config_digest(config_dict, seed)}",
        "model_name": model_name,
        "git_commit": git_commit,
        "seed": seed,
        "generation": generation,
        "global_step": global_step,
        "param_count": param_count,
        "precision": precision,
        "device": device_name,
        "gradient_checkpointing": gradient_checkpointing,
        "training_seconds": round(training_seconds, 2),
        "config": config_dict,
        "summary": {
            "baseline_external_accuracy": base_ext,
            "final_external_accuracy": final_ext,
            "external_accuracy_gain": round(final_ext - base_ext, 4),
            "baseline_ood_accuracy": base_ood,
            "final_ood_accuracy": final_ood,
            "ood_accuracy_gain": round(final_ood - base_ood, 4),
            "baseline_overall_accuracy": base_all,
            "final_overall_accuracy": final_all,
            "overall_accuracy_gain": round(final_all - base_all, 4),
            "heldout_accuracy": heldout_eval.get("accuracy", 0.0),
            "heldout_ce_loss": round(heldout_eval.get("mean_ce_loss", 0.0), 4),
            "suite_fingerprint": final_external_eval.get("suite_fingerprint", ""),
        },
        "suites": suite_deltas,
        "sleep_stats": sleep_stats or {},
    }


def render_eval_card_markdown(card: dict[str, Any]) -> str:
    """Format a human-readable EVAL_CARD.md summary from an eval card dictionary."""
    s = card["summary"]
    lines = [
        f"# Craton v2 Evaluation Scorecard — `{card['checkpoint_version']}`",
        "",
        f"- **Run ID:** `{card['run_id']}`",
        f"- **Git Commit:** `{card['git_commit']}`",
        f"- **Parameters:** `{card['param_count']:,}` | **Precision:** `{card['precision']}` | **Grad Checkpointing:** `{card['gradient_checkpointing']}`",
        f"- **Device:** `{card['device']}` | **Seed:** `{card['seed']}` | **Generation / Step:** `{card['generation']} / {card['global_step']}`",
        f"- **Suite Fingerprint:** `{s.get('suite_fingerprint', '')}`",
        "",
        "## Headline Progress",
        "",
        "| Metric | Baseline | Promoted Best | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| External Benchmarks Accuracy | {s['baseline_external_accuracy']*100:.1f}% | {s['final_external_accuracy']*100:.1f}% | {s['external_accuracy_gain']*100:+.1f}% |",
        f"| OOD Extrapolation Accuracy | {s['baseline_ood_accuracy']*100:.1f}% | {s['final_ood_accuracy']*100:.1f}% | {s['ood_accuracy_gain']*100:+.1f}% |",
        f"| Overall Benchmark Accuracy | {s['baseline_overall_accuracy']*100:.1f}% | {s['final_overall_accuracy']*100:.1f}% | {s['overall_accuracy_gain']*100:+.1f}% |",
        "",
        "## Per-Suite Breakdown",
        "",
        "| Suite | Baseline Acc | Final Acc | Gain | Baseline CE | Final CE | Solved |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, st in card.get("suites", {}).items():
        lines.append(
            f"| `{name}` | {st['baseline_accuracy']*100:.1f}% | {st['final_accuracy']*100:.1f}% | "
            f"{st['accuracy_gain']*100:+.1f}% | {st['baseline_ce_loss']:.3f} | {st['final_ce_loss']:.3f} | "
            f"{st['solved_count']}/{st['total_count']} |"
        )
    return "\n".join(lines) + "\n"


def save_versioned_checkpoint(
    *,
    output_dir: str | Path,
    model_state_dict: dict[str, Any],
    cfg_obj: Any,
    genome_obj: Any,
    tokenizer_vocab_size: int,
    eval_card: dict[str, Any],
    extra_metadata: dict[str, Any] | None = None,
    best_filename: str = "craton_v2_math_best.pt",
) -> dict[str, Path]:
    """Save versioned checkpoint `.pt`, `craton_v2_math_best.pt`, `eval_card.json`, and `EVAL_CARD.md`."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_version = eval_card["checkpoint_version"]

    cpu_state = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in model_state_dict.items()}
    payload = {
        "schema_version": "craton.checkpoint.v1",
        "checkpoint_version": ckpt_version,
        "model_state": cpu_state,
        "config": asdict(cfg_obj) if hasattr(cfg_obj, "__dataclass_fields__") else dict(cfg_obj),
        "genome": asdict(genome_obj) if hasattr(genome_obj, "__dataclass_fields__") else dict(genome_obj),
        "vocab_size": int(tokenizer_vocab_size),
        "seed": int(eval_card["seed"]),
        "generation": int(eval_card["generation"]),
        "global_step": int(eval_card["global_step"]),
        "eval_card": eval_card,
        "extra": extra_metadata or {},
    }

    best_path = out_dir / best_filename
    torch.save(payload, best_path)
    manifest_path = out_dir / "checkpoint_manifest.json"
    card_json_path = out_dir / "eval_card.json"
    card_md_path = out_dir / "EVAL_CARD.md"

    card_json_path.write_text(json.dumps(eval_card, indent=2), encoding="utf-8")
    card_md_path.write_text(render_eval_card_markdown(eval_card), encoding="utf-8")
    manifest = {
        "latest_best_file": best_filename,
        "checkpoint_version": ckpt_version,
        "eval_card_file": "eval_card.json",
        "eval_card_markdown": "EVAL_CARD.md",
        "summary": eval_card["summary"],
        "config_digest": compute_config_digest(payload["config"], eval_card["seed"]),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "best_pt": best_path,
        "eval_card_json": card_json_path,
        "eval_card_md": card_md_path,
        "manifest_json": manifest_path,
    }
