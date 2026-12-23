import ast
from collections import Counter
from dataclasses import dataclass, field
import random
import re
import torch
import torch.nn as nn

from craton_v2.core.memory import EpisodicVSABank


@dataclass
class LearnedLemma:
    name: str
    pattern: str
    occurrences: int
    mdl_savings_bits: float
    macro_token: str = ""
    params: list[str] = field(default_factory=list)
    size: int = 0


class SymbolicLibrary:
    """Bidirectional DreamCoder-style Wake-Sleep Library Compressor using Minimum Description Length (MDL).

    Sleep: parses verified mathematical expressions into AST subtrees, extracts recurring
    structural templates, and commits a new named lemma + atomic macro token (<Mk>) ONLY when:
        L_before(corpus) > L(macro) + L_after(corpus)

    Wake: compiles recurring AST subtrees in new expressions into <Mk>(args) macro calls
    (compress_expression) and safely expands <Mk>(args) back into pure SymPy-verifiable ASTs
    (expand_macros).
    """

    _MACRO_TOKEN_RE = re.compile(r"<M(\d+)>")
    _PARAM_RE = re.compile(r"^(u\d+|c\d+)$")

    def __init__(self, max_macros: int = 16):
        self.max_macros = max_macros
        self.lemmas: list[LearnedLemma] = []

    def _canonicalize_subtree(self, node: ast.AST) -> tuple[str, int, list[str]]:
        """Return (abstracted pattern string, node count, ordered param list) for an AST subtree."""
        var_map: dict[str, str] = {}
        params: list[str] = []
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
                if isinstance(n.operand, ast.Constant):
                    slot = f"c{const_count}"
                    const_count += 1
                    params.append(slot)
                    return slot, 1
                s, c = render(n.operand)
                return f"(-{s})", 1 + c
            if isinstance(n, ast.Name):
                if n.id not in var_map:
                    slot = f"u{len(var_map)}"
                    var_map[n.id] = slot
                    params.append(slot)
                return var_map[n.id], 1
            if isinstance(n, ast.Constant):
                slot = f"c{const_count}"
                const_count += 1
                params.append(slot)
                return slot, 1
            return "?", 1

        pat, size = render(node)
        return pat, size, params

    @staticmethod
    def _extract_math_bodies(expr: str) -> list[str]:
        s = expr.strip()
        for p in ("EVAL ", "DIFF "):
            if s.startswith(p):
                return [s[len(p) :].strip()]
        m_mod = re.match(r"^(?:MOD\s+\d+|Z\d+)\s*:\s*(.+)$", s)
        if m_mod:
            return [m_mod.group(1).strip()]
        if s.startswith("SOLVE ") and "=" in s:
            lhs, rhs = s[len("SOLVE ") :].split("=", 1)
            return [lhs.strip(), rhs.strip()]
        m_game = re.match(r"^(?:GAME|CONJECTURE)\s+g\(u,v\)=([^\s:]+)\s*[:]{1,2}\s*(.+)$", s)
        if m_game:
            return [m_game.group(1).strip()]
        return [s]

    def compress_corpus(self, expressions: list[str], min_occurrences: int = 2) -> list[LearnedLemma]:
        """Discover MDL-improving symbolic macros from verified expressions."""
        pattern_counts: Counter[str] = Counter()
        pattern_meta: dict[str, tuple[int, list[str]]] = {}

        for expr in expressions:
            for raw_body in self._extract_math_bodies(expr):
                cleaned = raw_body.replace("^", "**").strip()
                try:
                    tree = ast.parse(cleaned, mode="eval")
                except SyntaxError:
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, ast.BinOp):
                        pat, size, params = self._canonicalize_subtree(node)
                        if size >= 3 and "?" not in pat:
                            pattern_counts[pat] += 1
                            pattern_meta[pat] = (size, params)

        newly_learned: list[LearnedLemma] = []
        existing_patterns = {lem.pattern for lem in self.lemmas}

        bits_per_node = 4.0
        scored: list[tuple[tuple[int, float], str, int, int, list[str], float]] = []
        for pat, count in pattern_counts.items():
            if pat in existing_patterns or count < min_occurrences:
                continue
            size, params = pattern_meta[pat]
            l_before = count * size * bits_per_node
            l_macro_def = size * bits_per_node + 4.0
            l_after = count * 1.5 * bits_per_node
            savings = l_before - (l_macro_def + l_after)
            if savings > 0.0:
                tier = 2 if size >= 7 else (1 if size >= 5 else 0)
                scored.append(((tier, savings), pat, count, size, params, savings))

        scored.sort(key=lambda item: item[0], reverse=True)
        for _rank, pat, count, size, params, savings in scored[:12]:
            idx = len(self.lemmas)
            macro_tok = f"<M{idx}>" if idx < self.max_macros else f"LEMMA_{idx}"
            lemma = LearnedLemma(
                name=f"LEMMA_{idx}",
                pattern=pat,
                occurrences=count,
                mdl_savings_bits=round(savings, 2),
                macro_token=macro_tok,
                params=params,
                size=size,
            )
            self.lemmas.append(lemma)
            newly_learned.append(lemma)

        return newly_learned

    def _match_ast(self, pat_node: ast.AST, target_node: ast.AST, bindings: dict[str, ast.AST]) -> bool:
        """Attempt structural AST unification of pat_node against target_node."""
        if isinstance(pat_node, ast.Name) and self._PARAM_RE.match(pat_node.id):
            pname = pat_node.id
            if pname.startswith("u"):
                if not isinstance(target_node, ast.Name):
                    return False
                if pname in bindings and ast.dump(bindings[pname]) != ast.dump(target_node):
                    return False
                bindings[pname] = target_node
                return True
            if pname.startswith("c"):
                is_const = isinstance(target_node, ast.Constant) and isinstance(target_node.value, (int, float))
                is_neg_const = (
                    isinstance(target_node, ast.UnaryOp)
                    and isinstance(target_node.op, ast.USub)
                    and isinstance(target_node.operand, ast.Constant)
                    and isinstance(target_node.operand.value, (int, float))
                )
                if not (is_const or is_neg_const):
                    return False
                bindings[pname] = target_node
                return True

        if type(pat_node) is not type(target_node):
            return False

        if isinstance(pat_node, ast.BinOp):
            if type(pat_node.op) is not type(target_node.op):
                return False
            return self._match_ast(pat_node.left, target_node.left, bindings) and self._match_ast(
                pat_node.right, target_node.right, bindings
            )

        if isinstance(pat_node, ast.UnaryOp):
            if type(pat_node.op) is not type(target_node.op):
                return False
            return self._match_ast(pat_node.operand, target_node.operand, bindings)

        if isinstance(pat_node, ast.Constant):
            return pat_node.value == target_node.value

        if isinstance(pat_node, ast.Name):
            return pat_node.id == target_node.id

        return False

    def _render_node_clean(self, node: ast.AST) -> str:
        s = ast.unparse(node)
        return s.replace("**", "^")

    def compress_expression(self, expr: str, min_pattern_size: int = 5) -> tuple[str, list[LearnedLemma]]:
        """Compress recurring AST subtrees in expr using learned lemmas (<Mk>(args)).

        Only rewrites subtrees whose macro invocation is strictly shorter or compresses
        larger composite structure (min_pattern_size >= 5 by default).
        Returns (compressed_expr_string, used_lemmas).
        """
        if not self.lemmas:
            return expr, []

        prefix = ""
        body = expr.strip()
        m_mod = re.match(r"^((?:MOD\s+\d+|Z\d+)\s*:\s*)(.+)$", body)
        if m_mod:
            prefix = m_mod.group(1)
            body = m_mod.group(2).strip()
        else:
            for p in ("EVAL ", "DIFF "):
                if body.startswith(p):
                    prefix = p
                    body = body[len(p) :].strip()
                    break

        try:
            tree = ast.parse(body.replace("^", "**"), mode="eval")
        except SyntaxError:
            return expr, []

        # Prioritize higher-savings / larger lemmas that have atomic <Mk> tokens
        candidates = [
            lem
            for lem in sorted(self.lemmas, key=lambda l: (l.size, l.mdl_savings_bits), reverse=True)
            if lem.size >= min_pattern_size and lem.macro_token.startswith("<M") and len(lem.params) <= 6
        ]
        if not candidates:
            return expr, []

        parsed_candidates: list[tuple[LearnedLemma, ast.AST]] = []
        for lem in candidates:
            try:
                pat_tree = ast.parse(lem.pattern.replace("^", "**"), mode="eval").body
                parsed_candidates.append((lem, pat_tree))
            except SyntaxError:
                continue

        used: list[LearnedLemma] = []

        def rewrite(node: ast.AST) -> str:
            if isinstance(node, ast.BinOp):
                for lem, pat_node in parsed_candidates:
                    bindings: dict[str, ast.AST] = {}
                    if self._match_ast(pat_node, node, bindings) and all(p in bindings for p in lem.params):
                        args_str = ",".join(self._render_node_clean(bindings[p]) for p in lem.params)
                        cand_str = f"{lem.macro_token}({args_str})"
                        orig_str = self._render_node_clean(node)
                        cand_tok_len = len(cand_str) - max(0, len(lem.macro_token) - 1)
                        if cand_tok_len <= len(orig_str):
                            if lem not in used:
                                used.append(lem)
                            return cand_str
                op_map = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "^"}
                op_sym = op_map.get(type(node.op), "?")
                return f"({rewrite(node.left)} {op_sym} {rewrite(node.right)})"
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                return f"(-{rewrite(node.operand)})"
            return self._render_node_clean(node)

        compressed_body = rewrite(tree.body)
        return f"{prefix}{compressed_body}", used

    def expand_macros(self, expr: str, max_depth: int = 6) -> str:
        """Safely expand <Mk>(...) or LEMMA_k(...) macro invocations back into pure math."""
        if not self.lemmas or ("<M" not in expr and "LEMMA_" not in expr):
            return expr

        # Map macro names to lemmas
        by_idx: dict[int, LearnedLemma] = {}
        for idx, lem in enumerate(self.lemmas):
            by_idx[idx] = lem

        def _replace_tok(match: re.Match) -> str:
            return f"_CRATON_M_{match.group(1)}_"

        sanitized = self._MACRO_TOKEN_RE.sub(_replace_tok, expr)
        sanitized = re.sub(r"\bLEMMA_(\d+)\b", r"_CRATON_M_\1_", sanitized)

        prefix = ""
        body = sanitized.strip()
        m_mod = re.match(r"^((?:MOD\s+\d+|Z\d+)\s*:\s*)(.+)$", body)
        if m_mod:
            prefix = m_mod.group(1)
            body = m_mod.group(2).strip()
        else:
            for p in ("EVAL ", "DIFF ", "ANS:", "STEP "):
                if body.startswith(p):
                    prefix = p
                    body = body[len(p) :].strip()
                    break

        try:
            tree = ast.parse(body.replace("^", "**"), mode="eval")
        except SyntaxError:
            return expr

        class _Subst(ast.NodeTransformer):
            def __init__(self, mapping: dict[str, ast.AST]):
                self.mapping = mapping

            def visit_Name(self, node: ast.Name):
                if node.id in self.mapping:
                    return ast.fix_missing_locations(ast.copy_location(self.mapping[node.id], node))
                return node

        def _expand_node(node: ast.AST, depth: int) -> ast.AST:
            if depth > max_depth:
                return node
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                m = re.match(r"^_CRATON_M_(\d+)_$", node.func.id)
                if m:
                    idx = int(m.group(1))
                    lem = by_idx.get(idx)
                    if lem is not None and len(node.args) == len(lem.params):
                        expanded_args = [_expand_node(a, depth + 1) for a in node.args]
                        pat_ast = ast.parse(lem.pattern.replace("^", "**"), mode="eval").body
                        mapping = {p: arg for p, arg in zip(lem.params, expanded_args)}
                        sub = _Subst(mapping).visit(pat_ast)
                        return _expand_node(sub, depth + 1)
            for field_name, value in ast.iter_fields(node):
                if isinstance(value, ast.AST):
                    setattr(node, field_name, _expand_node(value, depth))
                elif isinstance(value, list):
                    setattr(
                        node,
                        field_name,
                        [_expand_node(v, depth) if isinstance(v, ast.AST) else v for v in value],
                    )
            return node

        expanded_body = _expand_node(tree.body, 0)
        ast.fix_missing_locations(expanded_body)
        return f"{prefix}{ast.unparse(expanded_body)}"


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
    """Integrates bidirectional DreamCoder Wake-Sleep MDL library compression,
    Episodic VSA memory, VSA-guided prompt conditioning, and calibrated Fisher EWC.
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

    def record_wake_win(
        self,
        prompt: str,
        solution: str,
        family: str,
        complexity: int,
        derivation: str = "",
    ) -> None:
        self.verified_buffer.append(
            {
                "prompt": prompt,
                "solution": solution,
                "family": family,
                "complexity": complexity,
                "derivation": derivation,
            }
        )
        self.vsa_bank.write(
            prompt,
            solution,
            metadata={"family": family, "complexity": complexity, "derivation": derivation},
        )

    def format_conditioned_prompt(
        self,
        prompt: str,
        use_macros: bool = True,
        use_vsa: bool = True,
        min_vsa_sim: float = 0.15,
        exclude_exact: bool = True,
    ) -> str:
        """Condition a Wake prompt with Sleep-discovered AST macros and VSA analog retrieval."""
        working = prompt
        used_lemmas: list[LearnedLemma] = []
        if use_macros and self.library.lemmas:
            working, used_lemmas = self.library.compress_expression(working)

        parts: list[str] = []
        if use_vsa and self.vsa_bank.episodes:
            hits = self.vsa_bank.retrieve(prompt, top_k=4)
            p_op = re.search(r"g\(u,v\)=[^\s:]+", prompt)
            p_op_str = p_op.group(0) if p_op else ""
            p_bodies = self.library._extract_math_bodies(prompt)
            p_body = p_bodies[0] if p_bodies else prompt
            for h in hits:
                hp = h["problem"].strip()
                if exclude_exact and hp == prompt.strip():
                    continue
                if h["similarity"] < min_vsa_sim:
                    continue
                if min_vsa_sim >= 0.5:
                    h_bodies = self.library._extract_math_bodies(hp)
                    h_body = h_bodies[0] if h_bodies else ""
                    same_op = bool(p_op_str and p_op_str in hp)
                    sub_match = bool(len(h_body) >= 7 and h_body != p_body and h_body in p_body)
                    if not (same_op or sub_match or h["similarity"] >= 0.88):
                        continue
                hint_p = h["problem"][:64]
                hint_s = h["solution"][:24]
                parts.append(f"CTX {hint_p} => {hint_s}")
                break

        if used_lemmas:
            defs = " ".join(f"{l.macro_token}={l.pattern}" for l in used_lemmas[:2])
            parts.append(f"LIB {defs}")

        if not parts:
            return working
        return " | ".join(parts) + " | " + working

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
                            "derivation": h.get("metadata", {}).get("derivation", ""),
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
