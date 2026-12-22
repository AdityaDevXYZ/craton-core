import ast
from collections import Counter
from dataclasses import dataclass
import random
import torch
import torch.nn as nn

from craton_v2.core.memory import EpisodicVSABank


@dataclass
class LearnedLemma:
    name: str
    pattern: str
    occurrences: int
    mdl_savings_bits: float


class SymbolicLibrary:
    """DreamCoder-style Wake-Sleep Library Compressor using Minimum Description Length (MDL).

    Parses verified mathematical expressions into AST subtrees, finds recurring structural
    patterns, and commits a new named lemma ONLY when:
        L_before(corpus) > L(macro) + L_after(corpus)
    strictly compressing the total description length!
    """

    def __init__(self):
        self.lemmas: list[LearnedLemma] = []

    def _canonicalize_subtree(self, node: ast.AST) -> tuple[str, int]:
        """Return (abstracted pattern string, node count) for an AST subtree."""
        var_map: dict[str, str] = {}
        const_count = 0

        def render(n: ast.AST) -> tuple[str, int]:
            nonlocal const_count
            if isinstance(n, ast.BinOp):
                ls, lc = render(n.left)
                rs, rc = render(n.right)
                op_map = {
                    ast.Add: "+",
                    ast.Sub: "-",
                    ast.Mult: "*",
                    ast.Div: "/",
                    ast.Pow: "^",
                }
                op_sym = op_map.get(type(n.op), "?")
                return f"({ls} {op_sym} {rs})", 1 + lc + rc
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                s, c = render(n.operand)
                return f"(-{s})", 1 + c
            if isinstance(n, ast.Name):
                if n.id not in var_map:
                    var_map[n.id] = f"u{len(var_map)}"
                return var_map[n.id], 1
            if isinstance(n, ast.Constant):
                slot = f"c{const_count}"
                const_count += 1
                return slot, 1
            return "?", 1

        return render(node)

    def compress_corpus(self, expressions: list[str], min_occurrences: int = 2) -> list[LearnedLemma]:
        """Discover MDL-improving symbolic macros from verified expressions."""
        pattern_counts: Counter[str] = Counter()
        pattern_sizes: dict[str, int] = {}

        for expr in expressions:
            cleaned = expr.replace("EVAL ", "").replace("DIFF ", "").replace("^", "**").strip()
            try:
                tree = ast.parse(cleaned, mode="eval")
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.BinOp):
                    pat, size = self._canonicalize_subtree(node)
                    if size >= 3:
                        pattern_counts[pat] += 1
                        pattern_sizes[pat] = size

        newly_learned: list[LearnedLemma] = []
        existing_patterns = {lem.pattern for lem in self.lemmas}

        bits_per_node = 4.0
        for pat, count in pattern_counts.most_common(12):
            if pat in existing_patterns or count < min_occurrences:
                continue
            size = pattern_sizes[pat]
            l_before = count * size * bits_per_node
            l_macro_def = size * bits_per_node + 4.0
            l_after = count * 1.5 * bits_per_node
            savings = l_before - (l_macro_def + l_after)
            if savings > 0.0:
                lemma = LearnedLemma(
                    name=f"LEMMA_{len(self.lemmas)}",
                    pattern=pat,
                    occurrences=count,
                    mdl_savings_bits=round(savings, 2),
                )
                self.lemmas.append(lemma)
                newly_learned.append(lemma)

        return newly_learned


class EWCRegularizer:
    """Calibrated Elastic Weight Consolidation (Normalized Fisher Information diagonal)
    to balance stability vs plasticity across continual mathematical domains.
    """

    def __init__(
        self,
        penalty_weight: float = 10.0,
        normalize_fisher: bool = True,
        max_fisher: float = 10.0,
    ):
        self.penalty_weight = penalty_weight
        self.normalize_fisher = normalize_fisher
        self.max_fisher = max_fisher
        self.anchor_params: dict[str, torch.Tensor] = {}
        self.fisher: dict[str, torch.Tensor] = {}

    def consolidate(self, model: nn.Module, batches: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        """Estimate diagonal Fisher Information Matrix on verified anchor batches."""
        was_training = model.training
        model.eval()
        accum = {name: torch.zeros_like(p.data) for name, p in model.named_parameters() if p.requires_grad}

        n_steps = max(1, len(batches))
        for x, y in batches:
            model.zero_grad(set_to_none=True)
            out = model(x, y)
            loss = out["ce_loss"]
            loss.backward()
            for name, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    accum[name] += p.grad.detach() ** 2

        mean_scale = 1.0
        if self.normalize_fisher and accum:
            total_sum = sum(t.sum().item() for t in accum.values())
            total_numel = sum(t.numel() for t in accum.values())
            mean_scale = max(1e-6, (total_sum / n_steps) / max(1, total_numel))

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            new_f = (accum[name] / n_steps) / mean_scale
            if self.normalize_fisher:
                new_f = new_f.clamp(max=self.max_fisher)
            if name in self.fisher:
                self.fisher[name] = 0.5 * self.fisher[name] + 0.5 * new_f
            else:
                self.fisher[name] = new_f
            self.anchor_params[name] = p.detach().clone()

        model.zero_grad(set_to_none=True)
        model.train(was_training)

    def penalty(self, model: nn.Module) -> torch.Tensor:
        if not self.fisher:
            device = next(model.parameters()).device
            return torch.tensor(0.0, device=device)
        loss = torch.tensor(0.0, device=next(model.parameters()).device)
        for name, p in model.named_parameters():
            if name in self.fisher and p.requires_grad:
                diff = p - self.anchor_params[name].to(p.device)
                loss = loss + (self.fisher[name].to(p.device) * (diff * diff)).sum()
        return 0.5 * self.penalty_weight * loss


class WakeSleepConsolidator:
    """Integrates DreamCoder Wake-Sleep MDL library compression, Episodic VSA memory,
    VSA-prioritized experience replay, and calibrated Fisher EWC consolidation.
    """

    def __init__(
        self,
        vsa_dim: int = 256,
        ewc_weight: float = 10.0,
        normalize_fisher: bool = True,
    ):
        self.library = SymbolicLibrary()
        self.vsa_bank = EpisodicVSABank(dim=vsa_dim)
        self.ewc = EWCRegularizer(penalty_weight=ewc_weight, normalize_fisher=normalize_fisher)
        self.verified_buffer: list[dict] = []

    def record_wake_win(self, prompt: str, solution: str, family: str, complexity: int) -> None:
        self.verified_buffer.append(
            {"prompt": prompt, "solution": solution, "family": family, "complexity": complexity}
        )
        self.vsa_bank.write(prompt, solution, metadata={"family": family, "complexity": complexity})

    def sample_replay(self, k: int = 8, query_prompt: str | None = None, seed: int | None = None) -> list[dict]:
        """Sample verified episodes prioritizing VSA-similar anchors + diverse family coverage."""
        if not self.verified_buffer or k <= 0:
            return []
        rng = random.Random(seed) if seed is not None else random
        chosen: list[dict] = []
        seen_prompts: set[str] = set()

        if query_prompt:
            vsa_hits = self.vsa_bank.retrieve(query_prompt, top_k=max(1, k // 2))
            for h in vsa_hits:
                if h["problem"] not in seen_prompts:
                    chosen.append(
                        {
                            "prompt": h["problem"],
                            "solution": h["solution"],
                            "family": h.get("metadata", {}).get("family", "arith_tree"),
                            "complexity": h.get("metadata", {}).get("complexity", 1),
                        }
                    )
                    seen_prompts.add(h["problem"])

        remaining = k - len(chosen)
        if remaining > 0:
            by_family: dict[str, list[dict]] = {}
            for item in self.verified_buffer:
                by_family.setdefault(item["family"], []).append(item)
            families = list(by_family.keys())
            for i in range(remaining):
                fam = families[i % len(families)]
                cand = rng.choice(by_family[fam])
                chosen.append(cand)
        return chosen[:k]

    def sleep_cycle(
        self,
        model: nn.Module | None = None,
        anchor_batches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> dict:
        exprs = [item["prompt"] for item in self.verified_buffer] + [
            item["solution"] for item in self.verified_buffer
        ]
        new_lemmas = self.library.compress_corpus(exprs)
        if model is not None and anchor_batches:
            self.ewc.consolidate(model, anchor_batches)
        return {
            "total_episodes": len(self.vsa_bank.episodes),
            "new_lemmas": [lem.name for lem in new_lemmas],
            "total_lemmas": len(self.library.lemmas),
            "total_mdl_savings_bits": round(sum(l.mdl_savings_bits for l in self.library.lemmas), 2),
        }
