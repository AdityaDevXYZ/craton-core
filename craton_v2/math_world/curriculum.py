from dataclasses import dataclass, field
import random
import sympy as sp

from .conjecture import ConjectureEngine


@dataclass
class MathTask:
    family: str
    complexity: int
    prompt: str
    target: str
    verify_mode: str = "symbolic"
    metadata: dict = field(default_factory=dict)
    derivation: str = ""


class MathWorld:
    """Generative Mathematical Universe with 6 ground-truth domains,
    step-by-step derivation ground truths, and a Conjecture & Theorem Game Engine.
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
        self.conjecture_engine = ConjectureEngine(seed=seed)

    def _gen_arith_node(self, depth: int):
        if depth <= 0:
            v = self.rng.randint(-9, 9)
            return ("num", v, f"({v})" if v < 0 else str(v), v)
        op = self.rng.choice(["+", "-", "*"])
        left = self._gen_arith_node(depth - 1)
        right = self._gen_arith_node(depth - 1)
        lv, rv = left[3], right[3]
        val = lv + rv if op == "+" else (lv - rv if op == "-" else lv * rv)
        s = f"({left[2]} {op} {right[2]})"
        return ("op", op, s, val, left, right)

    def _arith_reduction_steps(self, node) -> tuple[list[str], int]:
        """Generate valid algebraic reduction steps by collapsing inner subtrees bottom-up."""
        if node[0] == "num":
            return [], node[3]

        steps: list[str] = []

        def render_with_collapse(cur, target_id: int) -> str:
            if id(cur) == target_id or cur[0] == "num":
                v = cur[3]
                return f"({v})" if v < 0 else str(v)
            return f"({render_with_collapse(cur[4], target_id)} {cur[1]} {render_with_collapse(cur[5], target_id)})"

        def clone_reduced(cur, target_id: int):
            if id(cur) == target_id or cur[0] == "num":
                v = cur[3]
                return ("num", v, f"({v})" if v < 0 else str(v), v)
            nl = clone_reduced(cur[4], target_id)
            nr = clone_reduced(cur[5], target_id)
            lv, rv = nl[3], nr[3]
            op = cur[1]
            val = lv + rv if op == "+" else (lv - rv if op == "-" else lv * rv)
            return ("op", op, f"({nl[2]} {op} {nr[2]})", val, nl, nr)

        cur_tree = node
        # Collapse deepest reducible op nodes one by one until root
        for _ in range(12):
            if cur_tree[4][0] == "num" and cur_tree[5][0] == "num":
                break
            # Find a deepest op node whose both children are numbers
            target_node = None

            def find_leaf_op(n):
                nonlocal target_node
                if target_node is not None or n[0] == "num":
                    return
                if n[4][0] == "num" and n[5][0] == "num":
                    target_node = n
                    return
                find_leaf_op(n[4])
                find_leaf_op(n[5])

            find_leaf_op(cur_tree)
            if target_node is None:
                break
            cur_tree = clone_reduced(cur_tree, id(target_node))
            steps.append(cur_tree[2])

        return steps, cur_tree[3]

    def generate_arith_tree(self, complexity: int = 2) -> MathTask:
        depth = max(1, min(6, complexity))
        tree = self._gen_arith_node(depth)
        expr = tree[2]
        val = tree[3]
        steps, _ = self._arith_reduction_steps(tree)
        deriv_parts = [f"STEP {i+1}: {s}" for i, s in enumerate(steps)] + [f"ANS: {val}"]
        return MathTask(
            family="arith_tree",
            complexity=depth,
            prompt=f"EVAL {expr}",
            target=str(val),
            verify_mode="symbolic",
            metadata={"depth": depth, "expected_steps": steps},
            derivation=" -> ".join(deriv_parts),
        )

    def generate_modular_chain(self, complexity: int = 2, modulus: int = 5) -> MathTask:
        """Sequential modular arithmetic chain of length (complexity + 2) for OOD state-tracking."""
        n_steps = max(2, min(14, complexity + 2))
        vals = [self.rng.randint(0, modulus - 1) for _ in range(n_steps)]
        ops = [self.rng.choice(["+", "-", "*"]) for _ in range(n_steps - 1)]
        cur = vals[0]
        expr = str(vals[0])
        steps: list[str] = []
        for op, v in zip(ops, vals[1:]):
            if op == "+":
                cur = (cur + v) % modulus
            elif op == "-":
                cur = (cur - v) % modulus
            else:
                cur = (cur * v) % modulus
            expr = f"{expr} {op} {v}"
            steps.append(str(cur))
        inter = steps[:-1]
        deriv_parts = [f"STEP {i+1}: {s}" for i, s in enumerate(inter)] + [f"ANS: {cur}"]
        return MathTask(
            family="modular_ring",
            complexity=complexity,
            prompt=f"Z{modulus} : {expr}",
            target=str(cur),
            verify_mode="modular",
            metadata={"modulus": modulus, "chain_steps": n_steps, "expected_steps": inter},
            derivation=" -> ".join(deriv_parts),
        )

    def generate_modular_ring(self, complexity: int = 2) -> MathTask:
        mod = self.rng.choice([7, 11, 13, 17, 19, 23] if complexity >= 2 else [5, 7, 11])
        terms = max(2, min(6, complexity + 1))
        nums = [self.rng.randint(1, mod - 1) for _ in range(terms)]
        ops = [self.rng.choice(["+", "*"]) for _ in range(terms - 1)]
        expr = str(nums[0])
        acc = nums[0] % mod
        steps: list[str] = []
        for op, num in zip(ops, nums[1:]):
            expr = f"({expr} {op} {num})"
            acc = (acc + num) % mod if op == "+" else (acc * num) % mod
            steps.append(str(acc))
        inter = steps[:-1]
        deriv_parts = [f"STEP {i+1}: {s}" for i, s in enumerate(inter)] + [f"ANS: {acc}"]
        return MathTask(
            family="modular_ring",
            complexity=complexity,
            prompt=f"MOD {mod} : {expr}",
            target=str(acc),
            verify_mode="modular",
            metadata={"modulus": mod, "expected_steps": inter},
            derivation=" -> ".join(deriv_parts),
        )

    def generate_linear_eq(self, complexity: int = 2) -> MathTask:
        sol = self.rng.randint(-12, 12)
        a = self.rng.choice([i for i in range(-5, 6) if i != 0])
        c = self.rng.choice([i for i in range(-4, 5) if i != a]) if complexity >= 2 else 0
        b = self.rng.randint(-15, 15)
        d = (a - c) * sol + b
        lhs = f"{a}*x + ({b})"
        rhs = f"{c}*x + ({d})" if c != 0 else str(d)
        net_a = a - c
        net_rhs = d - b
        steps = [f"{net_a}*x = {net_rhs}"]
        deriv = f"STEP 1: {net_a}*x = {net_rhs} -> ANS: {sol}"
        return MathTask(
            family="linear_eq",
            complexity=complexity,
            prompt=f"SOLVE {lhs} = {rhs}",
            target=str(sol),
            verify_mode="equation",
            metadata={"lhs": lhs, "rhs": rhs, "var": "x", "expected_steps": steps},
            derivation=deriv,
        )

    def generate_symbolic_calc(self, complexity: int = 2) -> MathTask:
        x = sp.Symbol("x")
        degree = max(1, min(4, complexity + 1))
        coeffs = [self.rng.randint(-4, 4) for _ in range(degree + 1)]
        if all(c == 0 for c in coeffs[1:]):
            coeffs[1] = self.rng.randint(1, 4)
        poly = sum(c * (x ** p) for p, c in enumerate(coeffs))
        if complexity <= 2:
            deriv = sp.expand(sp.diff(poly, x))
            return MathTask(
                family="symbolic_calc",
                complexity=complexity,
                prompt=f"DIFF {sp.expand(poly)}",
                target=str(deriv),
                verify_mode="symbolic",
                metadata={"expected_steps": [str(deriv)]},
                derivation=f"ANS: {deriv}",
            )
        k = self.rng.randint(1, 3)
        expr = (x + k) * poly
        expanded_expr = sp.expand(expr)
        target = sp.expand(sp.diff(expanded_expr, x))
        # Step 1: product expansion derivative; ANS: simplified polynomial
        step1 = str(sp.expand(sp.diff(poly, x) * (x + k) + poly))
        return MathTask(
            family="symbolic_calc",
            complexity=complexity,
            prompt=f"DIFF ({expr})",
            target=str(target),
            verify_mode="symbolic",
            metadata={"expected_steps": [step1]},
            derivation=f"STEP 1: {step1} -> ANS: {target}",
        )

    def generate_tropical_dp(self, complexity: int = 2) -> MathTask:
        """Max-plus shortest/longest path dynamic program on a 1D chain."""
        steps = max(2, min(8, complexity + 2))
        vals = [self.rng.randint(-5, 9) for _ in range(steps)]
        u = self.rng.randint(1, 5)
        v = self.rng.randint(1, 6)
        dp = [0] * steps
        dp[0] = vals[0]
        if steps > 1:
            dp[1] = max(vals[1], dp[0] + vals[1] + u)
        for i in range(2, steps):
            dp[i] = vals[i] + max(dp[i - 1] + u, dp[i - 2] + v)
        inter = [str(val) for val in dp[:-1]]
        deriv_parts = [f"STEP {i+1}: {s}" for i, s in enumerate(inter)] + [f"ANS: {dp[-1]}"]
        return MathTask(
            family="tropical_dp",
            complexity=complexity,
            prompt=f"TROPICAL_DP u={u} v={v} seq={vals}",
            target=str(dp[-1]),
            verify_mode="symbolic",
            metadata={"steps": steps, "expected_steps": inter},
            derivation=" -> ".join(deriv_parts),
        )

    def generate_custom_game(self, complexity: int = 2) -> MathTask:
        """Craton invents a custom binary operator g(u,v), tests/proves algebraic laws via
        ConjectureEngine, or executes nested evaluations with intermediate step derivations.
        """
        op = self.conjecture_engine.invent_operator(complexity=complexity)
        op_def = op.signature()

        roll = self.rng.random()
        if complexity >= 3 and roll < 0.30:
            # Conjecture theorem-proving / counterexample refutation game
            law = self.rng.choice(self.conjecture_engine.LAWS)
            outcome = self.conjecture_engine.test_conjecture(op, law)
            w = outcome.witness or {}
            if outcome.status == "PROVEN":
                witness_tag = f"e={w['e']}" if "e" in w else "res=0"
            elif "x" in w:
                pts = ",".join(f"{k}={w[k]}" for k in ("x", "y", "z") if k in w)
                witness_tag = pts
            else:
                witness_tag = "res!=0"
            step_str = f"{outcome.status} [{witness_tag}]"
            return MathTask(
                family="custom_game",
                complexity=complexity,
                prompt=f"CONJECTURE {op_def} : {law}",
                target=outcome.status,
                verify_mode="conjecture",
                metadata={
                    "coeffs": (op.c1, op.c2, op.c3, op.c4),
                    "law": law,
                    "witness": outcome.witness,
                    "certificate": outcome.certificate,
                    "expected_steps": [step_str],
                },
                derivation=f"STEP 1: {step_str} -> ANS: {outcome.status}",
            )

        if complexity >= 3 and roll < 0.55:
            x, y, z = sp.symbols("x y z")
            is_comm = sp.simplify(op.eval_sym(x, y) - op.eval_sym(y, x)) == 0
            is_assoc = sp.simplify(op.eval_sym(op.eval_sym(x, y), z) - op.eval_sym(x, op.eval_sym(y, z))) == 0
            target = f"{str(is_comm).upper()},{str(is_assoc).upper()}"
            return MathTask(
                family="custom_game",
                complexity=complexity,
                prompt=f"AXIOM {op_def} : COMM,ASSOC",
                target=target,
                verify_mode="boolean_pair",
                metadata={"coeffs": (op.c1, op.c2, op.c3, op.c4)},
                derivation=f"ANS: {target}",
            )

        a = self.rng.randint(-4, 5)
        b = self.rng.randint(-4, 5)
        c = self.rng.randint(-4, 5)
        if complexity >= 2:
            v1 = op.eval_num(a, b)
            val = op.eval_num(v1, c)
            call_str = f"g(g({a},{b}),{c})"
            steps = [str(v1)]
            deriv = f"STEP 1: {v1} -> ANS: {val}"
        else:
            val = op.eval_num(a, b)
            call_str = f"g({a},{b})"
            steps = []
            deriv = f"ANS: {val}"
        return MathTask(
            family="custom_game",
            complexity=complexity,
            prompt=f"GAME {op_def} : {call_str}",
            target=str(val),
            verify_mode="symbolic",
            metadata={"coeffs": (op.c1, op.c2, op.c3, op.c4), "expected_steps": steps},
            derivation=deriv,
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
        if tier > 1:
            prev = self.archive[(fam, tier - 1)]
            if prev["solve_ema"] < 0.35 and prev["attempts"] > 5:
                return 0.02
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
