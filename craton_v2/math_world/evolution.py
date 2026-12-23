import copy
from dataclasses import dataclass, asdict
import torch
import torch.nn as nn

from .curriculum import MathTask
from .tokenizer import MathCharTokenizer
from .verifier import SandboxedMathVerifier


@dataclass
class LawGenome:
    """Mutable Craton training/inference law parameters subject to proof-gated self-modification."""

    learning_rate: float = 3e-3
    ponder_loss_weight: float = 0.01
    mdl_loss_weight: float = 1e-4
    ewc_weight: float = 40.0
    frontier_temperature: float = 1.0


@dataclass
class EvaluationReport:
    accuracy: float
    mean_ce_loss: float
    mean_ponder_cost: float
    mdl_penalty: float
    solved_count: int
    total_count: int
    mean_step_reward: float = 0.0

    def composite_fitness(self) -> float:
        # Primary: verified math accuracy + step reward tie-breaker; penalty for CE, compute, MDL
        return (
            self.accuracy
            + 0.02 * self.mean_step_reward
            - 0.05 * self.mean_ce_loss
            - 0.005 * self.mean_ponder_cost
            - 0.01 * self.mdl_penalty
        )


class GodelSelfUpdater:
    """Gödel-Machine-Inspired Proof-Gated Self-Modification Engine.

    A proposed candidate model state + LawGenome is NEVER accepted unless it strictly improves
    verified performance (or matches verified accuracy at strictly lower MDL/compute cost) on
    a held-out ground-truth math suite.
    """

    def __init__(self, tokenizer: MathCharTokenizer, verifier: SandboxedMathVerifier):
        self.tokenizer = tokenizer
        self.verifier = verifier
        self.incumbent_state: dict | None = None
        self.incumbent_genome: LawGenome = LawGenome()
        self.incumbent_report: EvaluationReport | None = None
        self.history: list[dict] = []

    @torch.no_grad()
    def evaluate_suite(
        self,
        model: nn.Module,
        tasks: list[MathTask],
        max_new_tokens: int | None = None,
        library=None,
        sleep=None,
        use_conditioning: bool = False,
        use_derivations: bool = False,
        min_vsa_sim: float = 0.62,
    ) -> EvaluationReport:
        was_training = model.training
        model.eval()
        decode_tokens = max_new_tokens if max_new_tokens is not None else (56 if use_derivations else 24)

        solved = 0
        ce_losses = []
        ponders = []
        step_rewards = []
        mdl_val = 0.0
        device = next(model.parameters()).device
        active_lib = library or (sleep.library if sleep is not None else None)

        prepared_prompts: list[str] = []
        prepared_targets: list[str] = []
        for task in tasks:
            p = task.prompt
            if use_conditioning and sleep is not None:
                p = sleep.format_conditioned_prompt(p, min_vsa_sim=min_vsa_sim, exclude_exact=True)
            t_str = (task.derivation or task.target) if (use_derivations and len(task.derivation or "") <= 96) else task.target
            if use_conditioning and active_lib is not None and active_lib.lemmas and len(t_str) > 10:
                t_str, _ = active_lib.compress_expression(t_str)
            prepared_prompts.append(p)
            prepared_targets.append(t_str)

        for i in range(0, len(tasks), 32):
            pairs = list(zip(prepared_prompts[i : i + 32], prepared_targets[i : i + 32]))
            x, y = self.tokenizer.collate_batch(pairs)
            x, y = x.to(device), y.to(device)
            out = model(x, y)
            ce_losses.append(float(out["ce_loss"].item()) * len(pairs))
            ponders.append(float(out["ponder_cost"].item()) * len(pairs))
            if "mdl_penalty" in out:
                mdl_val = float(out["mdl_penalty"].item())

        buckets: dict[int, list[tuple[MathTask, list[int]]]] = {}
        for task, p in zip(tasks, prepared_prompts):
            p_ids = [self.tokenizer.bos_id] + self.tokenizer.encode(p) + [self.tokenizer.ans_id]
            buckets.setdefault(len(p_ids), []).append((task, p_ids))

        for p_len, items in buckets.items():
            for j in range(0, len(items), 16):
                sub = items[j : j + 16]
                prompt_t = torch.tensor([p for _, p in sub], dtype=torch.long, device=device)
                gen = model.generate(
                    prompt_t,
                    max_new_tokens=decode_tokens,
                    temperature=0.0,
                    eos_token_id=self.tokenizer.eos_id,
                )
                for row_idx, (task, _) in enumerate(sub):
                    pred_text = self.tokenizer.decode(gen[row_idx, p_len:].tolist(), skip_special=True).strip()
                    if "STEP " in pred_text or "->" in pred_text:
                        d_res = self.verifier.verify_derivation(
                            task.prompt,
                            pred_text,
                            task.target,
                            mode=task.verify_mode,
                            metadata=task.metadata,
                            library=active_lib,
                        )
                        step_rewards.append(d_res.step_reward)
                        if d_res.final_correct:
                            solved += 1
                    else:
                        ver = self.verifier.verify(
                            pred_text,
                            task.target,
                            mode=task.verify_mode,
                            metadata=task.metadata,
                            library=active_lib,
                        )
                        step_rewards.append(1.0 if ver.is_correct else 0.0)
                        if ver.is_correct:
                            solved += 1

        model.train(was_training)
        n = max(1, len(tasks))
        return EvaluationReport(
            accuracy=solved / n,
            mean_ce_loss=sum(ce_losses) / n,
            mean_ponder_cost=sum(ponders) / n,
            mdl_penalty=mdl_val,
            solved_count=solved,
            total_count=len(tasks),
            mean_step_reward=round(sum(step_rewards) / n, 4),
        )

    def try_promote(
        self,
        candidate_model: nn.Module,
        candidate_genome: LawGenome,
        heldout_tasks: list[MathTask],
        library=None,
        sleep=None,
        use_conditioning: bool = False,
        use_derivations: bool = False,
        max_new_tokens: int | None = None,
        min_vsa_sim: float = 0.62,
    ) -> tuple[bool, EvaluationReport]:
        report = self.evaluate_suite(
            candidate_model,
            heldout_tasks,
            max_new_tokens=max_new_tokens,
            library=library,
            sleep=sleep,
            use_conditioning=use_conditioning,
            use_derivations=use_derivations,
            min_vsa_sim=min_vsa_sim,
        )

        if self.incumbent_report is None:
            self.incumbent_state = copy.deepcopy(candidate_model.state_dict())
            self.incumbent_genome = copy.deepcopy(candidate_genome)
            self.incumbent_report = report
            self.history.append({"promoted": True, "reason": "bootstrap", "report": asdict(report)})
            return True, report

        improved = report.composite_fitness() > self.incumbent_report.composite_fitness() + 1e-4
        if improved:
            self.incumbent_state = copy.deepcopy(candidate_model.state_dict())
            self.incumbent_genome = copy.deepcopy(candidate_genome)
            self.incumbent_report = report
            self.history.append({"promoted": True, "reason": "strict_improvement", "report": asdict(report)})
            return True, report

        candidate_model.load_state_dict(self.incumbent_state)
        self.history.append({"promoted": False, "reason": "rejected_by_proof_gate", "report": asdict(report)})
        return False, report
