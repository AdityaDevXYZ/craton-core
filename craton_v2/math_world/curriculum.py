from dataclasses import dataclass, field
import random
import sympy as sp


@dataclass
class MathTask:
    family: str
    complexity: int
    prompt: str
    target: str
    verify_mode: str = "symbolic"
    metadata: dict = field(default_factory=dict)


class MathWorld:
    """Generative Mathematical Universe with 6 ground-truth domains,
    including custom operator & axiom invention ('creating our own game').
    """

    FAMILIES = (
        "arith_tree",
        "modular_ring",
        "linear_eq",
        "symbolic_calc",
        "tropical_dp",
        "custom_game",
    )

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def _gen_arith_expr(self, depth: int) -> tuple[str, int]:
        if depth <= 0:
            v = self.rng.randint(-9, 9)
            return (f"({v})" if v < 0 else str(v)), v
        op = self.rng.choice(["+", "-", "*"])
        left_s, left_v = self._gen_arith_expr(depth - 1)
        right_s, right_v = self._gen_arith_expr(depth - 1)
        if op == "+":
            val = left_v + right_v
        elif op == "-":
            val = left_v - right_v
        else:
            val = left_v * right_v
        return f"({left_s} {op} {right_s})", val

    def generate_arith_tree(self, complexity: int = 2) -> MathTask:
        depth = max(1, min(6, complexity))
        expr, val = self._gen_arith_expr(depth)
        return MathTask(
            family="arith_tree",
            complexity=depth,
            prompt=f"EVAL {expr}",
            target=str(val),
            verify_mode="symbolic",
            metadata={"depth": depth},
        )

    def generate_modular_chain(self, complexity: int = 2, modulus: int = 5) -> MathTask:
        """Sequential modular arithmetic chain of length (complexity + 2) for OOD state-tracking."""
        n_steps = max(2, min(14, complexity + 2))
        vals = [self.rng.randint(0, modulus - 1) for _ in range(n_steps)]
        ops = [self.rng.choice(["+", "-", "*"]) for _ in range(n_steps - 1)]
        cur = vals[0]
        expr = str(vals[0])
        for op, v in zip(ops, vals[1:]):
            if op == "+":
                cur = (cur + v) % modulus
            elif op == "-":
                cur = (cur - v) % modulus
            else:
                cur = (cur * v) % modulus
            expr = f"{expr} {op} {v}"
        return MathTask(
            family="modular_ring",
            complexity=complexity,
            prompt=f"Z{modulus} : {expr}",
            target=str(cur),
            verify_mode="modular",
            metadata={"modulus": modulus, "chain_steps": n_steps},
        )

    def generate_modular_ring(self, complexity: int = 2) -> MathTask:
        mod = self.rng.choice([7, 11, 13, 17, 19, 23] if complexity >= 2 else [5, 7, 11])
        terms = max(2, min(6, complexity + 1))
        nums = [self.rng.randint(1, mod - 1) for _ in range(terms)]
        ops = [self.rng.choice(["+", "*"]) for _ in range(terms - 1)]
        expr = str(nums[0])
        for op, num in zip(ops, nums[1:]):
            expr = f"({expr} {op} {num})"
        val = eval(expr, {"__builtins__": {}}, {}) % mod  # safe integer arithmetic generated internally
        return MathTask(
            family="modular_ring",
            complexity=complexity,
            prompt=f"MOD {mod} : {expr}",
            target=str(val),
            verify_mode="modular",
            metadata={"modulus": mod},
        )

    def generate_linear_eq(self, complexity: int = 2) -> MathTask:
        sol = self.rng.randint(-12, 12)
        a = self.rng.choice([i for i in range(-5, 6) if i != 0])
        c = self.rng.choice([i for i in range(-4, 5) if i != a]) if complexity >= 2 else 0
        b = self.rng.randint(-15, 15)
        d = (a - c) * sol + b
        lhs = f"{a}*x + ({b})"
        rhs = f"{c}*x + ({d})" if c != 0 else str(d)
        return MathTask(
            family="linear_eq",
            complexity=complexity,
            prompt=f"SOLVE {lhs} = {rhs}",
            target=str(sol),
            verify_mode="equation",
            metadata={"lhs": lhs, "rhs": rhs, "var": "x"},
        )

    def generate_symbolic_calc(self, complexity: int = 2) -> MathTask:
        x = sp.Symbol("x")
        degree = max(1, min(4, complexity + 1))
        coeffs = [self.rng.randint(-4, 4) for _ in range(degree + 1)]
        if all(c == 0 for c in coeffs[1:]):
            coeffs[1] = self.rng.randint(1, 4)
        poly = sum(c * (x ** p) for p, c in enumerate(coeffs))
        if complexity <= 2:
            deriv = sp.diff(poly, x)
            return MathTask(
                family="symbolic_calc",
                complexity=complexity,
                prompt=f"DIFF {sp.expand(poly)}",
                target=str(sp.expand(deriv)),
                verify_mode="symbolic",
            )
        # Polynomial expansion + derivative composition
        k = self.rng.randint(1, 3)
        expr = (x + k) * poly
        target = sp.diff(sp.expand(expr), x)
        return MathTask(
            family="symbolic_calc",
            complexity=complexity,
            prompt=f"DIFF ({expr})",
            target=str(sp.expand(target)),
            verify_mode="symbolic",
        )

    def generate_tropical_dp(self, complexity: int = 2) -> MathTask:
        """Max-plus shortest/longest path dynamic program on a 1D chain."""
        steps = max(2, min(8, complexity + 2))
        vals = [self.rng.randint(-5, 9) for _ in range(steps)]
        u = self.rng.randint(1, 5)
        v = self.rng.randint(1, 6)
        # dp[i] = vals[i] + max(dp[i-1] + u, dp[i-2] + v)
        dp = [0] * steps
        dp[0] = vals[0]
        if steps > 1:
            dp[1] = max(vals[1], dp[0] + vals[1] + u)
        for i in range(2, steps):
            dp[i] = vals[i] + max(dp[i - 1] + u, dp[i - 2] + v)
        return MathTask(
            family="tropical_dp",
            complexity=complexity,
            prompt=f"TROPICAL_DP u={u} v={v} seq={vals}",
            target=str(dp[-1]),
            verify_mode="symbolic",
            metadata={"steps": steps},
        )

    def generate_custom_game(self, complexity: int = 2) -> MathTask:
        """Craton invents a custom algebraic binary operator 'g(x,y) = c1*x*y + c2*x + c3*y + c4'
        and either evaluates nested applications or proves commutativity/associativity!
        """
        c1 = self.rng.randint(0, 2) if complexity >= 2 else 0
        c2 = self.rng.randint(-2, 3)
        c3 = self.rng.randint(-2, 3)
        c4 = self.rng.randint(-3, 3)
        op_def = f"g(u,v)={c1}*u*v+{c2}*u+{c3}*v+{c4}"

        def g(u_val, v_val):
            return c1 * u_val * v_val + c2 * u_val + c3 * v_val + c4

        if complexity >= 3 and self.rng.random() < 0.4:
            # Axiom verification sub-game: COMMUTATIVE,ASSOCIATIVE
            x, y, z = sp.symbols("x y z")
            g_sym = lambda u, v: c1 * u * v + c2 * u + c3 * v + c4
            is_comm = sp.simplify(g_sym(x, y) - g_sym(y, x)) == 0
            is_assoc = sp.simplify(g_sym(g_sym(x, y), z) - g_sym(x, g_sym(y, z))) == 0
            return MathTask(
                family="custom_game",
                complexity=complexity,
                prompt=f"AXIOM {op_def} : COMM,ASSOC",
                target=f"{str(is_comm).upper()},{str(is_assoc).upper()}",
                verify_mode="boolean_pair",
                metadata={"coeffs": (c1, c2, c3, c4)},
            )

        a = self.rng.randint(-4, 5)
        b = self.rng.randint(-4, 5)
        c = self.rng.randint(-4, 5)
        val = g(g(a, b), c) if complexity >= 2 else g(a, b)
        call_str = f"g(g({a},{b}),{c})" if complexity >= 2 else f"g({a},{b})"
        return MathTask(
            family="custom_game",
            complexity=complexity,
            prompt=f"GAME {op_def} : {call_str}",
            target=str(val),
            verify_mode="symbolic",
            metadata={"coeffs": (c1, c2, c3, c4)},
        )

    def sample_task(self, family: str | None = None, complexity: int = 2) -> MathTask:
        fam = family or self.rng.choice(self.FAMILIES)
        generators = {
            "arith_tree": self.generate_arith_tree,
            "modular_ring": self.generate_modular_ring,
            "linear_eq": self.generate_linear_eq,
            "symbolic_calc": self.generate_symbolic_calc,
            "tropical_dp": self.generate_tropical_dp,
            "custom_game": self.generate_custom_game,
        }
        return generators[fam](complexity)


class OpenEndedMathCurriculum:
    """POET / MAP-Elites Open-Ended Curriculum driven by Schmidhuber Compression Progress.

    Maintains a 2D behavioral archive indexed by (family, complexity_tier) and steers
    task generation toward the competence frontier (high compression progress Delta C
    and Goldilocks solve rate ~0.2..0.75).
    """

    def __init__(self, world: MathWorld, max_complexity: int = 5, seed: int = 42):
        self.world = world
        self.max_complexity = max_complexity
        self.rng = random.Random(seed)
        self.archive: dict[tuple[str, int], dict[str, float]] = {}
        for fam in world.FAMILIES:
            for tier in range(1, max_complexity + 1):
                self.archive[(fam, tier)] = {
                    "attempts": 0.0,
                    "solve_ema": 0.0,
                    "last_loss": 5.0,
                    "compression_progress": 0.1 if tier == 1 else 0.01,
                }

    def record_outcome(
        self,
        family: str,
        complexity: int,
        solved: bool,
        loss_after: float,
    ) -> float:
        key = (family, max(1, min(self.max_complexity, complexity)))
        cell = self.archive[key]
        delta_c = max(0.0, cell["last_loss"] - loss_after)
        cell["attempts"] += 1.0
        cell["solve_ema"] = 0.8 * cell["solve_ema"] + 0.2 * (1.0 if solved else 0.0)
        cell["last_loss"] = 0.7 * cell["last_loss"] + 0.3 * loss_after
        cell["compression_progress"] = 0.6 * cell["compression_progress"] + 0.4 * delta_c
        return delta_c

    def _cell_interest_score(self, fam: str, tier: int) -> float:
        cell = self.archive[(fam, tier)]
        # Gate higher tiers until lower tier is reasonably explored/mastered
        if tier > 1:
            prev = self.archive[(fam, tier - 1)]
            if prev["solve_ema"] < 0.35 and prev["attempts"] > 5:
                return 0.02
        # Goldilocks zone: peak at solve_ema ~ 0.5, boosted by compression progress and novelty
        s = cell["solve_ema"]
        goldilocks = 1.0 - abs(s - 0.5) * 1.4
        novelty = 1.0 / (1.0 + 0.1 * cell["attempts"])
        return max(0.05, goldilocks + 2.0 * cell["compression_progress"] + 0.5 * novelty)

    def sample_frontier_batch(self, batch_size: int = 8) -> list[MathTask]:
        keys = list(self.archive.keys())
        weights = [self._cell_interest_score(f, t) for f, t in keys]
        chosen = self.rng.choices(keys, weights=weights, k=batch_size)
        return [self.world.sample_task(family=f, complexity=t) for f, t in chosen]

    def summary(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for fam in self.world.FAMILIES:
            tiers = [self.archive[(fam, t)] for t in range(1, self.max_complexity + 1)]
            out[fam] = {
                "total_attempts": int(sum(c["attempts"] for c in tiers)),
                "mean_solve_ema": round(sum(c["solve_ema"] for c in tiers) / len(tiers), 3),
                "mean_progress": round(sum(c["compression_progress"] for c in tiers) / len(tiers), 4),
            }
        return out
