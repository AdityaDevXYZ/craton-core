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


class SandboxedMathVerifier:
    """AST-sandboxed + SymPy-backed ground-truth mathematical verifier.

    Rejects unsafe Python constructs (attribute access, imports, subscripts, lambdas,
    arbitrary calls) before parsing into SymPy, and checks exact/algebraic/equation/modular
    equivalence without self-graded heuristics.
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
                # Prevent DoS like 9**9**9 or (x+1)**999999
                for sub in ast.walk(node.right):
                    if isinstance(sub, (ast.Pow, ast.BitXor)):
                        return False, "Nested exponents are blocked"
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                    if abs(node.right.value) > 12:
                        return False, "Exponent magnitude exceeds safety limit"
                elif not isinstance(node.right, ast.Constant):
                    # Allow simple negative constant like x^-2, block symbolic/compound exponents
                    if not (
                        isinstance(node.right, ast.UnaryOp)
                        and isinstance(node.right.op, ast.USub)
                        and isinstance(node.right.operand, ast.Constant)
                        and isinstance(node.right.operand.value, (int, float))
                        and abs(node.right.operand.value) <= 12
                    ):
                        return False, "Unsupported compound exponent"
        return True, "AST safe"

    def parse_safe_expr(self, expr_str: str) -> tuple[sp.Expr | None, str]:
        cleaned = expr_str.strip()
        # Strip optional leading "x =" or "ans ="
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

    def verify(
        self,
        prediction: str,
        target: str,
        mode: str = "symbolic",
        metadata: dict | None = None,
    ) -> VerificationResult:
        meta = metadata or {}

        if mode == "boolean_pair":
            pred_norm = prediction.strip().upper()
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

        pred_expr, pred_msg = self.parse_safe_expr(prediction)
        if pred_expr is None:
            return VerificationResult(
                is_valid=False,
                is_correct=False,
                score=0.0,
                reason=f"Invalid prediction: {pred_msg}",
            )

        if mode == "equation":
            # Verify by substituting pred_expr into equation LHS - RHS == 0
            lhs_str = meta.get("lhs", "")
            rhs_str = meta.get("rhs", "")
            var_name = meta.get("var", "x")
            lhs_expr, _ = self.parse_safe_expr(lhs_str)
            rhs_expr, _ = self.parse_safe_expr(rhs_str)
            targ_expr, _ = self.parse_safe_expr(target)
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

        targ_expr, targ_msg = self.parse_safe_expr(target)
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

        # Default: exact symbolic or numeric algebraic equivalence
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
