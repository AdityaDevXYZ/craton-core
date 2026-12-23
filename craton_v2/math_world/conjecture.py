from dataclasses import dataclass, field
import random
import sympy as sp


@dataclass
class AlgebraicOperator:
    """Custom parametric binary operator g(u, v) = c1*u*v + c2*u + c3*v + c4."""

    c1: int
    c2: int
    c3: int
    c4: int
    name: str = "g"

    def signature(self) -> str:
        return f"{self.name}(u,v)={self.c1}*u*v+{self.c2}*u+{self.c3}*v+{self.c4}"

    def eval_num(self, u: int | float, v: int | float) -> int | float:
        return self.c1 * u * v + self.c2 * u + self.c3 * v + self.c4

    def eval_sym(self, u: sp.Expr, v: sp.Expr) -> sp.Expr:
        return self.c1 * u * v + self.c2 * u + self.c3 * v + self.c4


@dataclass
class ConjectureOutcome:
    law_name: str
    statement: str
    status: str  # "PROVEN" or "REFUTED"
    witness: dict = field(default_factory=dict)
    certificate: str = ""


class ConjectureEngine:
    """Neuro-Symbolic Theorem & Conjecture Discovery Engine.

    For any invented binary algebra g(u, v):
      1. Proposes candidate algebraic laws (Commutativity, Associativity, Idempotence,
         Distributivity over +, Self-Involution, Left/Right Identity existence).
      2. Searches for finite counterexamples over small integers first (fast refutation).
      3. Proves surviving laws symbolically via SymPy expansion/polynomial identity checks.
    """

    LAWS = (
        "COMMUTATIVE",
        "ASSOCIATIVE",
        "IDEMPOTENT",
        "LEFT_DISTRIBUTIVE_ADD",
        "INVOLUTION_SELF",
        "LEFT_IDENTITY_EXISTS",
    )

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self.x, self.y, self.z, self.e = sp.symbols("x y z e")

    def invent_operator(self, complexity: int = 2, structured_bias: float = 0.45) -> AlgebraicOperator:
        """Invent an algebraic operator, periodically sampling structured/associative/commutative manifolds."""
        if self.rng.random() < structured_bias:
            # Structured algebraic families so genuine proven laws occur regularly
            choice = self.rng.choice(["affine_sym", "group_like", "proj_left", "constant_shift"])
            if choice == "affine_sym":
                k = self.rng.randint(-3, 3)
                c = self.rng.randint(-3, 3)
                return AlgebraicOperator(0, k, k, c)
            if choice == "group_like":
                # g(u,v) = u + v + c or c1*(u+k)*(v+k) - k -> associative & commutative!
                k = self.rng.choice([-2, -1, 0, 1, 2])
                if self.rng.random() < 0.5:
                    return AlgebraicOperator(0, 1, 1, k)
                return AlgebraicOperator(1, k, k, k * k - k)
            if choice == "proj_left":
                return AlgebraicOperator(0, 1, 0, 0)  # g(u,v)=u -> associative & idempotent!
            c = self.rng.randint(-3, 3)
            return AlgebraicOperator(0, 0, 0, c)

        c1 = self.rng.randint(-1, 2) if complexity >= 2 else 0
        c2 = self.rng.randint(-2, 3)
        c3 = self.rng.randint(-2, 3)
        c4 = self.rng.randint(-3, 3)
        return AlgebraicOperator(c1, c2, c3, c4)

    def _find_counterexample(self, op: AlgebraicOperator, law_name: str, trials: int = 16) -> dict | None:
        if law_name == "LEFT_IDENTITY_EXISTS":
            # Existential law handled directly symbolically
            return None

        pts = [-3, -2, -1, 0, 1, 2, 3, 4]
        for i in range(trials):
            xv = pts[i % len(pts)] if i < len(pts) else self.rng.choice(pts)
            yv = self.rng.choice(pts)
            zv = self.rng.choice(pts)
            if law_name == "COMMUTATIVE":
                l, r = op.eval_num(xv, yv), op.eval_num(yv, xv)
                if l != r:
                    return {"x": xv, "y": yv, "lhs": l, "rhs": r}
            elif law_name == "ASSOCIATIVE":
                l = op.eval_num(op.eval_num(xv, yv), zv)
                r = op.eval_num(xv, op.eval_num(yv, zv))
                if l != r:
                    return {"x": xv, "y": yv, "z": zv, "lhs": l, "rhs": r}
            elif law_name == "IDEMPOTENT":
                l, r = op.eval_num(xv, xv), xv
                if l != r:
                    return {"x": xv, "lhs": l, "rhs": r}
            elif law_name == "LEFT_DISTRIBUTIVE_ADD":
                l = op.eval_num(xv, yv + zv)
                r = op.eval_num(xv, yv) + op.eval_num(xv, zv)
                if l != r:
                    return {"x": xv, "y": yv, "z": zv, "lhs": l, "rhs": r}
            elif law_name == "INVOLUTION_SELF":
                l, r = op.eval_num(op.eval_num(xv, yv), yv), xv
                if l != r:
                    return {"x": xv, "y": yv, "lhs": l, "rhs": r}
        return None

    def test_conjecture(self, op: AlgebraicOperator, law_name: str) -> ConjectureOutcome:
        statements = {
            "COMMUTATIVE": "g(x,y) = g(y,x)",
            "ASSOCIATIVE": "g(g(x,y),z) = g(x,g(y,z))",
            "IDEMPOTENT": "g(x,x) = x",
            "LEFT_DISTRIBUTIVE_ADD": "g(x,y+z) = g(x,y)+g(x,z)",
            "INVOLUTION_SELF": "g(g(x,y),y) = x",
            "LEFT_IDENTITY_EXISTS": "exists e: g(e,x) = x",
        }
        stmt = statements[law_name]

        # Stage 1: Fast finite counterexample search
        cex = self._find_counterexample(op, law_name)
        if cex is not None:
            return ConjectureOutcome(
                law_name=law_name,
                statement=stmt,
                status="REFUTED",
                witness=cex,
                certificate=f"Counterexample {cex}",
            )

        # Stage 2: Exact SymPy symbolic proof
        x, y, z, e = self.x, self.y, self.z, self.e
        if law_name == "LEFT_IDENTITY_EXISTS":
            # g(e, x) - x = (c1*e + c3 - 1)*x + (c2*e + c4) == 0 identically in x
            expr = sp.expand(op.eval_sym(e, x) - x)
            poly = sp.Poly(expr, x)
            sol = sp.solve(poly.all_coeffs(), e)
            if sol:
                e_val = sol[e] if isinstance(sol, dict) else sol[0]
                if e_val is not sp.nan and e_val.is_real:
                    return ConjectureOutcome(
                        law_name=law_name,
                        statement=stmt,
                        status="PROVEN",
                        witness={"e": str(e_val)},
                        certificate=f"Symbolic identity element e={e_val} gives g({e_val},x)-x == 0",
                    )
            return ConjectureOutcome(
                law_name=law_name,
                statement=stmt,
                status="REFUTED",
                witness={"reason": "no_constant_identity"},
                certificate="No e makes both x-coeff and const-coeff vanish",
            )

        if law_name == "COMMUTATIVE":
            diff = sp.simplify(sp.expand(op.eval_sym(x, y) - op.eval_sym(y, x)))
        elif law_name == "ASSOCIATIVE":
            diff = sp.simplify(sp.expand(op.eval_sym(op.eval_sym(x, y), z) - op.eval_sym(x, op.eval_sym(y, z))))
        elif law_name == "IDEMPOTENT":
            diff = sp.simplify(sp.expand(op.eval_sym(x, x) - x))
        elif law_name == "LEFT_DISTRIBUTIVE_ADD":
            diff = sp.simplify(sp.expand(op.eval_sym(x, y + z) - (op.eval_sym(x, y) + op.eval_sym(x, z))))
        elif law_name == "INVOLUTION_SELF":
            diff = sp.simplify(sp.expand(op.eval_sym(op.eval_sym(x, y), y) - x))
        else:
            raise ValueError(f"Unknown conjecture law: {law_name}")

        if diff == 0:
            return ConjectureOutcome(
                law_name=law_name,
                statement=stmt,
                status="PROVEN",
                witness={},
                certificate="Symbolic residual expanded to 0",
            )
        return ConjectureOutcome(
            law_name=law_name,
            statement=stmt,
            status="REFUTED",
            witness={"residual": str(diff)},
            certificate=f"Non-zero symbolic residual {diff}",
        )

    def discover_laws(self, op: AlgebraicOperator) -> list[ConjectureOutcome]:
        return [self.test_conjecture(op, law) for law in self.LAWS]
