import ast
from dataclasses import dataclass
import re
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)


SAFE_SYMBOLS = {
    "x": sp.Symbol("x"),
    "y": sp.Symbol("y"),
    "z": sp.Symbol("z"),
    "n": sp.Symbol("n"),
    "a": sp.Symbol("a"),
    "b": sp.Symbol("b"),
    "c": sp.Symbol("c"),
    "pi": sp.pi,
    "E": sp.E,
    "oo": sp.oo,
    "Rational": sp.Rational,
    "Integer": sp.Integer,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
    "Abs": sp.Abs,
    "max": sp.Max,
    "Max": sp.Max,
    "min": sp.Min,
    "Min": sp.Min,
    "Mod": sp.Mod,
}

ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.BitXor,
    ast.UAdd,
    ast.USub,
)

ALLOWED_CALL_NAMES = {"sqrt", "abs", "Abs", "max", "Max", "min", "Min", "Mod", "Rational"}


@dataclass
class VerificationResult:
    is_valid: bool
    is_correct: bool
    score: float
    reason: str
    normalized_pred: str = ""
    normalized_target: str = ""


@dataclass
class DerivationResult:
    is_valid: bool
    final_correct: bool
    valid_steps: int
    total_steps: int
    step_reward: float
    first_error_step: int | None
    reason: str
    step_statuses: list[bool]


class SandboxedMathVerifier:
    """AST-sandboxed + SymPy-backed ground-truth mathematical verifier.

    Rejects unsafe Python constructs (attribute access, imports, subscripts, lambdas,
    arbitrary calls, and exponent DoS) before parsing into SymPy, expands Sleep-learned
    AST macros when provided, and grades both final answers and step-by-step derivations.
    """

    TRANSFORMATIONS = standard_transformations + (
        implicit_multiplication_application,
        convert_xor,
    )

    def _validate_ast_safety(self, expr_str: str) -> tuple[bool, str]:
        if not expr_str or len(expr_str) > 256:
            return False, "Empty or oversized mathematical expression"
        if "__" in expr_str:
            return False, "Blocked double-underscore identifier"

        py_friendly = expr_str.replace("^", "**")
        try:
            tree = ast.parse(py_friendly, mode="eval")
        except SyntaxError as e:
            return False, f"Syntax error: {e.msg}"

        def _depth(n: ast.AST) -> int:
            children = list(ast.iter_child_nodes(n))
            return 1 + max((_depth(c) for c in children), default=0)

        if _depth(tree) > 16:
            return False, "Expression AST depth exceeds safety limit"

        for node in ast.walk(tree):
            if not isinstance(node, ALLOWED_AST_NODES):
                return False, f"Disallowed AST node: {type(node).__name__}"
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_CALL_NAMES:
                    return False, "Disallowed function call"
            if isinstance(node, ast.Name):
                if node.id not in SAFE_SYMBOLS and node.id not in ALLOWED_CALL_NAMES:
                    return False, f"Unknown symbol: {node.id}"
            if isinstance(node, ast.Constant):
                if not isinstance(node.value, (int, float)):
                    return False, "Only numeric constants are permitted"
                if abs(node.value) > 1_000_000:
                    return False, "Numeric literal exceeds magnitude limit"
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Pow, ast.BitXor)):
                for sub in ast.walk(node.right):
                    if isinstance(sub, (ast.Pow, ast.BitXor)):
                        return False, "Nested exponents are blocked"
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                    if abs(node.right.value) > 12:
                        return False, "Exponent magnitude exceeds safety limit"
                elif not isinstance(node.right, ast.Constant):
                    if not (
                        isinstance(node.right, ast.UnaryOp)
                        and isinstance(node.right.op, ast.USub)
                        and isinstance(node.right.operand, ast.Constant)
                        and isinstance(node.right.operand.value, (int, float))
                        and abs(node.right.operand.value) <= 12
                    ):
                        return False, "Unsupported compound exponent"
        return True, "AST safe"

    def parse_safe_expr(self, expr_str: str, library=None) -> tuple[sp.Expr | None, str]:
        cleaned = expr_str.strip()
        if library is not None and ("<M" in cleaned or "LEMMA_" in cleaned):
            cleaned = library.expand_macros(cleaned)
        cleaned = re.sub(r"^[a-zA-Z]\s*=\s*", "", cleaned)
        ok, msg = self._validate_ast_safety(cleaned)
        if not ok:
            return None, msg
        try:
            expr = parse_expr(
                cleaned,
                local_dict=SAFE_SYMBOLS,
                transformations=self.TRANSFORMATIONS,
                evaluate=True,
            )
            if not isinstance(expr, sp.Basic):
                return None, "Parsed object is not a SymPy expression"
            return expr, "ok"
        except Exception as e:
            return None, f"Parse failure: {e}"

    @staticmethod
    def extract_final_answer(text: str) -> str:
        """Extract final ANS payload if text is a multi-step scratchpad."""
        if "ANS:" in text:
            return text.split("ANS:")[-1].strip()
        if "->" in text:
            return text.split("->")[-1].strip()
        return text.strip()

    @staticmethod
    def parse_derivation(scratchpad: str) -> tuple[list[str], str]:
        """Parse 'STEP 1: ... -> STEP 2: ... -> ANS: ...' or multi-line scratchpad."""
        raw_parts = re.split(r"\n|->", scratchpad)
        steps: list[str] = []
        ans: str | None = None
        for part in raw_parts:
            seg = part.strip()
            if not seg:
                continue
            m_step = re.match(r"^STEP\s*\d*\s*:\s*(.+)$", seg, flags=re.IGNORECASE)
            if m_step:
                steps.append(m_step.group(1).strip())
                continue
            m_ans = re.match(r"^ANS\s*:\s*(.+)$", seg, flags=re.IGNORECASE)
            if m_ans:
                ans = m_ans.group(1).strip()
                continue
            if ans is None:
                # Plain segment without prefix
                steps.append(seg)
            else:
                ans = seg
        if ans is None:
            if steps:
                ans = steps.pop()
            else:
                ans = ""
        return steps, ans

    def verify(
        self,
        prediction: str,
        target: str,
        mode: str = "symbolic",
        metadata: dict | None = None,
        library=None,
    ) -> VerificationResult:
        meta = metadata or {}
        raw_pred = self.extract_final_answer(prediction) if ("ANS:" in prediction or "STEP " in prediction) else prediction

        if mode == "boolean_pair":
            pred_norm = raw_pred.strip().upper()
            targ_norm = target.strip().upper()
            correct = pred_norm == targ_norm
            return VerificationResult(
                is_valid=pred_norm in {"TRUE", "FALSE"} or "," in pred_norm,
                is_correct=correct,
                score=1.0 if correct else 0.0,
                reason="Exact axiom match" if correct else f"Expected {targ_norm}, got {pred_norm}",
                normalized_pred=pred_norm,
                normalized_target=targ_norm,
            )

        if mode == "conjecture":
            pred_norm = raw_pred.strip().upper()
            targ_norm = target.strip().upper()
            pred_tag = "PROVEN" if pred_norm.startswith("PROVEN") else ("REFUTED" if pred_norm.startswith("REFUTED") else pred_norm)
            targ_tag = "PROVEN" if targ_norm.startswith("PROVEN") else ("REFUTED" if targ_norm.startswith("REFUTED") else targ_norm)
            correct = pred_tag == targ_tag
            return VerificationResult(
                is_valid=pred_tag in {"PROVEN", "REFUTED"},
                is_correct=correct,
                score=1.0 if correct else 0.0,
                reason="Conjecture verdict matches proof" if correct else f"Expected {targ_tag}, got {pred_tag}",
                normalized_pred=pred_tag,
                normalized_target=targ_tag,
            )

        pred_expr, pred_msg = self.parse_safe_expr(raw_pred, library=library)
        if pred_expr is None:
            return VerificationResult(
                is_valid=False,
                is_correct=False,
                score=0.0,
                reason=f"Invalid prediction: {pred_msg}",
            )

        if mode == "equation":
            lhs_str = meta.get("lhs", "")
            rhs_str = meta.get("rhs", "")
            var_name = meta.get("var", "x")
            lhs_expr, _ = self.parse_safe_expr(lhs_str, library=library)
            rhs_expr, _ = self.parse_safe_expr(rhs_str, library=library)
            targ_expr, _ = self.parse_safe_expr(target, library=library)
            if lhs_expr is not None and rhs_expr is not None:
                var_sym = SAFE_SYMBOLS[var_name]
                residual = sp.simplify((lhs_expr - rhs_expr).subs(var_sym, pred_expr))
                correct = residual == 0
                return VerificationResult(
                    is_valid=True,
                    is_correct=correct,
                    score=1.0 if correct else 0.0,
                    reason="Equation satisfied" if correct else f"Non-zero residual {residual}",
                    normalized_pred=str(pred_expr),
                    normalized_target=str(targ_expr) if targ_expr is not None else target,
                )

        targ_expr, targ_msg = self.parse_safe_expr(target, library=library)
        if targ_expr is None:
            return VerificationResult(
                is_valid=False,
                is_correct=False,
                score=0.0,
                reason=f"Invalid target: {targ_msg}",
            )

        if mode == "modular":
            modulus = int(meta.get("modulus", 1))
            try:
                diff = sp.simplify(pred_expr - targ_expr)
                correct = bool(diff.is_integer and int(diff) % modulus == 0)
            except Exception:
                correct = False
            return VerificationResult(
                is_valid=True,
                is_correct=correct,
                score=1.0 if correct else 0.0,
                reason=f"Congruent mod {modulus}" if correct else f"Not congruent mod {modulus}",
                normalized_pred=str(pred_expr),
                normalized_target=str(targ_expr),
            )

        try:
            diff = sp.simplify(sp.expand(pred_expr - targ_expr))
            correct = diff == 0
        except Exception:
            correct = str(pred_expr) == str(targ_expr)

        return VerificationResult(
            is_valid=True,
            is_correct=correct,
            score=1.0 if correct else 0.0,
            reason="Algebraically equivalent" if correct else f"Diff {diff}",
            normalized_pred=str(pred_expr),
            normalized_target=str(targ_expr),
        )

    def verify_derivation(
        self,
        prompt: str,
        scratchpad: str,
        target: str,
        mode: str = "symbolic",
        metadata: dict | None = None,
        library=None,
    ) -> DerivationResult:
        """Verify every intermediate step of a multi-line / ->-delimited derivation scratchpad."""
        meta = metadata or {}
        steps, ans_str = self.parse_derivation(scratchpad)
        final_res = self.verify(ans_str, target, mode=mode, metadata=meta, library=library)

        if not steps:
            return DerivationResult(
                is_valid=final_res.is_valid,
                final_correct=final_res.is_correct,
                valid_steps=0,
                total_steps=0,
                step_reward=1.0 if final_res.is_correct else 0.0,
                first_error_step=None if final_res.is_correct else 0,
                reason=final_res.reason,
                step_statuses=[],
            )

        raw_prompt = prompt.split(" | ")[-1].strip()
        if library is not None and ("<M" in raw_prompt or "LEMMA_" in raw_prompt):
            raw_prompt = library.expand_macros(raw_prompt)

        expected_steps: list[str] = list(meta.get("expected_steps", []))
        step_statuses: list[bool] = []
        first_err: int | None = None

        for idx, step_text in enumerate(steps):
            ok = False
            if idx < len(expected_steps):
                exp_s = expected_steps[idx]
                if "=" in step_text and "=" in exp_s and mode == "equation":
                    ok = self._verify_equation_step(step_text, target, meta, library)
                else:
                    ok = self.verify(step_text, exp_s, mode=mode, metadata=meta, library=library).is_correct

            if not ok:
                if mode == "symbolic" and raw_prompt.startswith("EVAL "):
                    orig_expr = raw_prompt[len("EVAL ") :].strip()
                    ok = self.verify(step_text, orig_expr, mode="symbolic", library=library).is_correct
                elif mode == "symbolic" and raw_prompt.startswith("DIFF "):
                    ok = self.verify(step_text, target, mode="symbolic", library=library).is_correct
                elif mode == "modular" and ":" in raw_prompt:
                    orig_expr = raw_prompt.split(":", 1)[1].strip()
                    ok = self.verify(step_text, orig_expr, mode="modular", metadata=meta, library=library).is_correct
                elif mode == "equation" and "=" in step_text:
                    ok = self._verify_equation_step(step_text, target, meta, library)
                elif mode == "conjecture":
                    upper_s = step_text.strip().upper()
                    upper_t = target.strip().upper()
                    if upper_s.startswith(upper_t):
                        ok = self._verify_conjecture_step(step_text, upper_t, meta)
                    else:
                        ok = self.verify(step_text, target, mode="conjecture").is_correct

            step_statuses.append(ok)
            if not ok and first_err is None:
                first_err = idx + 1

        valid_count = sum(1 for s in step_statuses if s)
        total = len(step_statuses)
        step_frac = valid_count / max(1, total)
        reward = 0.5 * step_frac + 0.5 * (1.0 if final_res.is_correct else 0.0)
        all_ok = (valid_count == total) and final_res.is_correct

        return DerivationResult(
            is_valid=final_res.is_valid and valid_count > 0,
            final_correct=final_res.is_correct,
            valid_steps=valid_count,
            total_steps=total,
            step_reward=round(reward, 4),
            first_error_step=first_err if first_err is not None else (None if final_res.is_correct else total + 1),
            reason="All derivation steps & final answer verified" if all_ok else f"Valid steps {valid_count}/{total}; final: {final_res.reason}",
            step_statuses=step_statuses,
        )

    def _verify_equation_step(self, step_text: str, target: str, meta: dict, library=None) -> bool:
        if "=" not in step_text:
            return False
        lhs_s, rhs_s = step_text.split("=", 1)
        var_name = meta.get("var", "x")
        var_sym = SAFE_SYMBOLS[var_name]
        lhs_e, _ = self.parse_safe_expr(lhs_s, library=library)
        rhs_e, _ = self.parse_safe_expr(rhs_s, library=library)
        targ_e, _ = self.parse_safe_expr(target, library=library)
        if lhs_e is None or rhs_e is None or targ_e is None:
            return False
        diff_poly = sp.simplify(lhs_e - rhs_e)
        # Reject vacuous tautologies like 0 = 0
        if diff_poly == 0:
            return False
        return sp.simplify(diff_poly.subs(var_sym, targ_e)) == 0

    def _verify_conjecture_step(self, step_text: str, upper_target: str, meta: dict) -> bool:
        upper_s = step_text.strip().upper()
        if not upper_s.startswith(upper_target):
            return False
        coeffs = meta.get("coeffs")
        law = meta.get("law", "")
        if not coeffs or "[" not in step_text:
            return True

        inner = step_text.split("[", 1)[1].split("]", 1)[0].strip()
        c1, c2, c3, c4 = coeffs

        def g_num(u, v):
            return c1 * u * v + c2 * u + c3 * v + c4

        if upper_target == "REFUTED" and "X=" in inner.upper():
            vals: dict[str, int] = {}
            for m in re.finditer(r"([xyz])\s*=\s*(-?\d+)", inner, flags=re.IGNORECASE):
                vals[m.group(1).lower()] = int(m.group(2))
            xv = vals.get("x")
            yv = vals.get("y")
            zv = vals.get("z")
            if law == "COMMUTATIVE" and xv is not None and yv is not None:
                return g_num(xv, yv) != g_num(yv, xv)
            if law == "ASSOCIATIVE" and xv is not None and yv is not None and zv is not None:
                return g_num(g_num(xv, yv), zv) != g_num(xv, g_num(yv, zv))
            if law == "IDEMPOTENT" and xv is not None:
                return g_num(xv, xv) != xv
            if law == "LEFT_DISTRIBUTIVE_ADD" and xv is not None and yv is not None and zv is not None:
                return g_num(xv, yv + zv) != g_num(xv, yv) + g_num(xv, zv)
            if law == "INVOLUTION_SELF" and xv is not None and yv is not None:
                return g_num(g_num(xv, yv), yv) != xv
        if upper_target == "PROVEN" and inner.lower().startswith("e=") and law == "LEFT_IDENTITY_EXISTS":
            e_expr, msg = self.parse_safe_expr(inner[2:].strip())
            if e_expr is None:
                return False
            x = SAFE_SYMBOLS["x"]
            return sp.simplify(c1 * e_expr * x + c2 * e_expr + c3 * x + c4 - x) == 0
        return True

