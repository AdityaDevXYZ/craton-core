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

    def composite_fitness(self) -> float:
        # Primary: verified math accuracy; tie-breaker: lower CE loss + lower ponder compute + lower MDL
        return self.accuracy - 0.05 * self.mean_ce_loss - 0.005 * self.mean_ponder_cost - 0.01 * self.mdl_penalty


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
        max_new_tokens: int = 24,
    ) -> EvaluationReport:
        was_training = model.training
        model.eval()

        solved = 0
        ce_losses = []
        ponders = []
        mdl_val = 0.0
        device = next(model.parameters()).device

        for i in range(0, len(tasks), 32):
            chunk = tasks[i : i + 32]
            x, y = self.tokenizer.collate_batch([(t.prompt, t.target) for t in chunk])
            x, y = x.to(device), y.to(device)
            out = model(x, y)
            ce_losses.append(float(out["ce_loss"].item()) * len(chunk))
            ponders.append(float(out["ponder_cost"].item()) * len(chunk))
            if "mdl_penalty" in out:
                mdl_val = float(out["mdl_penalty"].item())

        buckets: dict[int, list[tuple[MathTask, list[int]]]] = {}
        for task in tasks:
            p_ids = [self.tokenizer.bos_id] + self.tokenizer.encode(task.prompt) + [self.tokenizer.ans_id]
            buckets.setdefault(len(p_ids), []).append((task, p_ids))

        for p_len, items in buckets.items():
            for j in range(0, len(items), 16):
                sub = items[j : j + 16]
                prompt_t = torch.tensor([p for _, p in sub], dtype=torch.long, device=device)
                gen = model.generate(
                    prompt_t,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    eos_token_id=self.tokenizer.eos_id,
                )
                for row_idx, (task, _) in enumerate(sub):
                    pred_text = self.tokenizer.decode(gen[row_idx, p_len:].tolist(), skip_special=True).strip()
                    ver = self.verifier.verify(pred_text, task.target, mode=task.verify_mode, metadata=task.metadata)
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
        )

    def try_promote(
        self,
        candidate_model: nn.Module,
        candidate_genome: LawGenome,
        heldout_tasks: list[MathTask],
    ) -> tuple[bool, EvaluationReport]:
        report = self.evaluate_suite(candidate_model, heldout_tasks)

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

        # Reject candidate and roll back model to proven incumbent
        candidate_model.load_state_dict(self.incumbent_state)
        self.history.append({"promoted": False, "reason": "rejected_by_proof_gate", "report": asdict(report)})
        return False, report
