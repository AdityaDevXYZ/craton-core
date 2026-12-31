from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Any


@dataclass
class CodeTask:
    family: str
    language: str  # "c" or "python"
    complexity: int
    prompt: str
    target: str
    function_name: str
    signature: str
    test_cases: list[dict[str, Any]]
    property_spec: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    explanation: str = ""


def _gcd(a: int, b: int) -> int:
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True


def _popcount32(x: int) -> int:
    v = x & 0xFFFFFFFF
    c = 0
    while v:
        v &= v - 1
        c += 1
    return c


class CodeWorld:
    """World 2: Verifiable Systems (C11) & Algorithmic (Python) Problem Generator.

    Every generated task includes:
      - A canonical, Constitutional-safe reference implementation (target).
      - Explicit edge-case unit tests.
      - A seeded property-based verification spec executed inside SandboxedCodeVerifier.
      - Prompt/target strings compatible with MathCharTokenizer (no # or " required in targets)
        so Math World -> Code World neural transfer runs without vocabulary expansion.
    """

    FAMILIES = (
        "c_arithmetic_bits",
        "c_arrays_memory",
        "py_algorithms",
        "py_systems_parser",
    )

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def sample_task(self, family: str | None = None, complexity: int = 1) -> CodeTask:
        fam = family if family in self.FAMILIES else self.rng.choice(self.FAMILIES)
        comp = max(1, min(5, int(complexity)))
        if fam == "c_arithmetic_bits":
            return self.generate_c_arithmetic_bits(comp)
        if fam == "c_arrays_memory":
            return self.generate_c_arrays_memory(comp)
        if fam == "py_algorithms":
            return self.generate_py_algorithms(comp)
        return self.generate_py_systems_parser(comp)

    def generate_c_arithmetic_bits(self, complexity: int = 1) -> CodeTask:
        r = self.rng
        choice = min(4, max(0, complexity - 1)) if r.random() < 0.55 else r.randint(0, 4)
        if choice == 0:
            k = r.randint(1, 9)
            m = r.randint(1, 5)
            code = f"int solve(int x) {{ return {m} * x + {k}; }}"
            cases = [{"args": [v], "expected": m * v + k} for v in (-7, -1, 0, 1, 5, 12)]
            return CodeTask(
                family="c_arithmetic_bits",
                language="c",
                complexity=complexity,
                prompt=f"CODE C affine(x) = {m}*x+{k}",
                target=code,
                function_name="solve",
                signature="int solve(int x)",
                test_cases=cases,
                property_spec={"kind": "c_unary_int", "expr": f"lambda x: {m} * x + {k}", "lo": -200, "hi": 200, "trials": 16},
                metadata={"m": m, "k": k, "template": "affine"},
                explanation=f"Computes the exact affine integer map {m}*x + {k} in O(1) time with no side effects.",
            )
        if choice == 1:
            lo = r.randint(-20, 0)
            hi = r.randint(5, 40)
            code = f"int solve(int x) {{ if (x < {lo}) return {lo}; if (x > {hi}) return {hi}; return x; }}"
            cases = [{"args": [v], "expected": max(lo, min(hi, v))} for v in (lo - 50, lo, (lo + hi) // 2, hi, hi + 50)]
            return CodeTask(
                family="c_arithmetic_bits",
                language="c",
                complexity=complexity,
                prompt=f"CODE C clamp(x, {lo}, {hi})",
                target=code,
                function_name="solve",
                signature="int solve(int x)",
                test_cases=cases,
                property_spec={"kind": "c_clamp", "lo_bound": lo, "hi_bound": hi, "trials": 20},
                metadata={"lo": lo, "hi": hi, "template": "clamp"},
                explanation=f"Bounds input x safely within [{lo}, {hi}] using branch guards (idempotent and monotonic).",
            )
        if choice == 2:
            code = (
                "int solve(int a, int b) { "
                "if (a < 0) a = -a; if (b < 0) b = -b; "
                "while (b != 0) { int t = a % b; a = b; b = t; } "
                "return a; }"
            )
            cases = [{"args": [a, b], "expected": _gcd(a, b)} for a, b in ((0, 0), (0, 7), (12, 18), (-24, 36), (17, 13), (100, 25))]
            return CodeTask(
                family="c_arithmetic_bits",
                language="c",
                complexity=complexity,
                prompt="CODE C gcd(a, b)",
                target=code,
                function_name="solve",
                signature="int solve(int a, int b)",
                test_cases=cases,
                property_spec={"kind": "c_gcd", "trials": 16},
                metadata={"template": "gcd"},
                explanation="Uses Euclid's iterative modulo loop on non-negative magnitudes, preserving gcd(a,b) == gcd(b,a).",
            )
        if choice == 3:
            code = (
                "int solve(int x) { "
                "unsigned int u = (unsigned int)x; int c = 0; "
                "while (u != 0u) { u &= (u - 1u); c++; } "
                "return c; }"
            )
            cases = [{"args": [v], "expected": _popcount32(v)} for v in (0, 1, 7, 255, 1024, -1)]
            return CodeTask(
                family="c_arithmetic_bits",
                language="c",
                complexity=complexity,
                prompt="CODE C popcount32(x)",
                target=code,
                function_name="solve",
                signature="int solve(int x)",
                test_cases=cases,
                property_spec={"kind": "c_popcount", "trials": 16},
                metadata={"template": "popcount"},
                explanation="Applies Brian Kernighan's u &= (u - 1) loop over unsigned 32-bit width to avoid signed-shift UB.",
            )
        code = (
            "int solve(int x) { "
            "if (x <= 0) return 0; "
            "return (x & (x - 1)) == 0 ? 1 : 0; }"
        )
        cases = [{"args": [v], "expected": 1 if (v > 0 and (v & (v - 1)) == 0) else 0} for v in (-8, 0, 1, 2, 3, 4, 6, 16, 1023, 1024)]
        return CodeTask(
            family="c_arithmetic_bits",
            language="c",
            complexity=complexity,
            prompt="CODE C is_pow2(x)",
            target=code,
            function_name="solve",
            signature="int solve(int x)",
            test_cases=cases,
            property_spec={"kind": "c_is_pow2", "trials": 20},
            metadata={"template": "is_pow2"},
            explanation="Checks positivity and single set bit using (x & (x - 1)) == 0 in O(1) time.",
        )

    def generate_c_arrays_memory(self, complexity: int = 1) -> CodeTask:
        r = self.rng
        choice = min(3, max(0, complexity - 1)) if r.random() < 0.5 else r.randint(0, 3)
        if choice == 0:
            code = (
                "int solve(const int *a, int n) { "
                "if (a == 0 || n <= 0) return 0; "
                "int s = 0; for (int i = 0; i < n; i++) s += a[i]; "
                "return s; }"
            )
            cases = [
                {"args": [[], 0], "expected": 0},
                {"args": [[5], 1], "expected": 5},
                {"args": [[1, -2, 3, 4], 4], "expected": 6},
                {"args": [[10, 20, -30], 3], "expected": 0},
            ]
            return CodeTask(
                family="c_arrays_memory",
                language="c",
                complexity=complexity,
                prompt="CODE C array_sum(a, n)",
                target=code,
                function_name="solve",
                signature="int solve(const int *a, int n)",
                test_cases=cases,
                property_spec={"kind": "c_array_sum", "trials": 12},
                metadata={"template": "array_sum"},
                explanation="Guards NULL/empty arrays before accumulating elements across [0, n).",
            )
        if choice == 1:
            code = (
                "int solve(const int *a, int n) { "
                "if (a == 0 || n <= 0) return 0; "
                "int m = a[0]; for (int i = 1; i < n; i++) { if (a[i] > m) m = a[i]; } "
                "return m; }"
            )
            cases = [
                {"args": [[], 0], "expected": 0},
                {"args": [[-9, -3, -7], 3], "expected": -3},
                {"args": [[4, 1, 9, 2], 4], "expected": 9},
            ]
            return CodeTask(
                family="c_arrays_memory",
                language="c",
                complexity=complexity,
                prompt="CODE C array_max(a, n)",
                target=code,
                function_name="solve",
                signature="int solve(const int *a, int n)",
                test_cases=cases,
                property_spec={"kind": "c_array_max", "trials": 12},
                metadata={"template": "array_max"},
                explanation="Returns 0 for NULL/empty inputs and tracks the running maximum starting at a[0] to handle all-negative arrays.",
            )
        if choice == 2:
            code = (
                "int solve(const int *a, int n) { "
                "if (a == 0 || n <= 1) return 1; "
                "for (int i = 1; i < n; i++) { if (a[i] < a[i - 1]) return 0; } "
                "return 1; }"
            )
            cases = [
                {"args": [[], 0], "expected": 1},
                {"args": [[7], 1], "expected": 1},
                {"args": [[1, 2, 2, 5], 4], "expected": 1},
                {"args": [[1, 3, 2, 5], 4], "expected": 0},
            ]
            return CodeTask(
                family="c_arrays_memory",
                language="c",
                complexity=complexity,
                prompt="CODE C is_sorted(a, n)",
                target=code,
                function_name="solve",
                signature="int solve(const int *a, int n)",
                test_cases=cases,
                property_spec={"kind": "c_is_sorted", "trials": 12},
                metadata={"template": "is_sorted"},
                explanation="Verifies adjacent non-decreasing order a[i-1] <= a[i] in a single bounds-safe pass.",
            )
        # Bounded prefix-difference / weighted array checksum
        code = (
            "int solve(const int *a, int n) { "
            "if (a == 0 || n <= 0) return 0; "
            "int acc = 0; for (int i = 0; i < n; i++) acc += a[i] * (i + 1); "
            "return acc; }"
        )
        cases = [
            {"args": [[], 0], "expected": 0},
            {"args": [[3], 1], "expected": 3},
            {"args": [[2, 5, -1], 3], "expected": 2 * 1 + 5 * 2 + (-1) * 3},
        ]
        return CodeTask(
            family="c_arrays_memory",
            language="c",
            complexity=complexity,
            prompt="CODE C weighted_sum(a, n)",
            target=code,
            function_name="solve",
            signature="int solve(const int *a, int n)",
            test_cases=cases,
            property_spec={"kind": "c_weighted_sum", "trials": 12},
            metadata={"template": "weighted_sum"},
            explanation="Computes sum_{i=0}^{n-1} a[i] * (i + 1) with explicit NULL and non-positive length guards.",
        )

    def generate_py_algorithms(self, complexity: int = 1) -> CodeTask:
        r = self.rng
        choice = min(4, max(0, complexity - 1)) if r.random() < 0.5 else r.randint(0, 4)
        if choice == 0:
            a_coef = r.randint(1, 5)
            b_coef = r.randint(-4, 6)
            code = f"def solve(x):\n    return {a_coef} * x * x + {b_coef} * x + 1"
            cases = [{"args": [v], "expected": a_coef * v * v + b_coef * v + 1} for v in (-3, -1, 0, 2, 5)]
            return CodeTask(
                family="py_algorithms",
                language="python",
                complexity=complexity,
                prompt=f"CODE PY quad(x) = {a_coef}*x^2 + {b_coef}*x + 1",
                target=code,
                function_name="solve",
                signature="def solve(x)",
                test_cases=cases,
                property_spec={"kind": "py_poly", "coeffs": [1, b_coef, a_coef], "trials": 16},
                metadata={"template": "quad", "a": a_coef, "b": b_coef},
                explanation=f"Evaluates the quadratic {a_coef}x^2 + {b_coef}x + 1 directly.",
            )
        if choice == 1:
            code = (
                "def solve(n):\n"
                "    if n < 2:\n"
                "        return False\n"
                "    if n == 2:\n"
                "        return True\n"
                "    if n % 2 == 0:\n"
                "        return False\n"
                "    d = 3\n"
                "    while d * d <= n:\n"
                "        if n % d == 0:\n"
                "            return False\n"
                "        d += 2\n"
                "    return True"
            )
            cases = [{"args": [v], "expected": _is_prime(v)} for v in (-5, 0, 1, 2, 3, 4, 9, 17, 25, 97, 99)]
            return CodeTask(
                family="py_algorithms",
                language="python",
                complexity=complexity,
                prompt="CODE PY is_prime(n)",
                target=code,
                function_name="solve",
                signature="def solve(n)",
                test_cases=cases,
                property_spec={"kind": "py_is_prime", "trials": 20},
                metadata={"template": "is_prime"},
                explanation="Tests primality by trial division over odd divisors up to sqrt(n).",
            )
        if choice == 2:
            code = (
                "def solve(a, b):\n"
                "    x = abs(a)\n"
                "    y = abs(b)\n"
                "    while y != 0:\n"
                "        x, y = y, x % y\n"
                "    return x"
            )
            cases = [{"args": [a, b], "expected": _gcd(a, b)} for a, b in ((0, 0), (0, 9), (12, 18), (-15, 25), (17, 19))]
            return CodeTask(
                family="py_algorithms",
                language="python",
                complexity=complexity,
                prompt="CODE PY gcd(a, b)",
                target=code,
                function_name="solve",
                signature="def solve(a, b)",
                test_cases=cases,
                property_spec={"kind": "py_gcd", "trials": 20},
                metadata={"template": "gcd"},
                explanation="Iterative Euclidean GCD satisfying commutativity and exact divisibility of both arguments.",
            )
        if choice == 3:
            code = (
                "def solve(nums):\n"
                "    if not nums:\n"
                "        return 0\n"
                "    best = nums[0]\n"
                "    cur = nums[0]\n"
                "    for v in nums[1:]:\n"
                "        cur = v if v > cur + v else cur + v\n"
                "        if cur > best:\n"
                "            best = cur\n"
                "    return best"
            )
            cases = [
                {"args": [[]], "expected": 0},
                {"args": [[-5, -2, -9]], "expected": -2},
                {"args": [[-2, 1, -3, 4, -1, 2, 1, -5, 4]], "expected": 6},
                {"args": [[3, 4, 5]], "expected": 12},
            ]
            return CodeTask(
                family="py_algorithms",
                language="python",
                complexity=complexity,
                prompt="CODE PY max_subarray_sum(nums)",
                target=code,
                function_name="solve",
                signature="def solve(nums)",
                test_cases=cases,
                property_spec={"kind": "py_max_subarray", "trials": 16},
                metadata={"template": "kadane"},
                explanation="Kadane's O(n) dynamic programming scan checked against brute-force subarray enumeration on random arrays.",
            )
        code = (
            "def solve(a, m):\n"
            "    if m <= 1:\n"
            "        return -1\n"
            "    t, new_t = 0, 1\n"
            "    r0, new_r = m, a % m\n"
            "    while new_r != 0:\n"
            "        q = r0 // new_r\n"
            "        t, new_t = new_t, t - q * new_t\n"
            "        r0, new_r = new_r, r0 - q * new_r\n"
            "    if r0 != 1:\n"
            "        return -1\n"
            "    return t % m"
        )
        cases = [
            {"args": [3, 11], "expected": 4},
            {"args": [10, 17], "expected": 12},
            {"args": [2, 4], "expected": -1},
            {"args": [1, 1], "expected": -1},
        ]
        return CodeTask(
            family="py_algorithms",
            language="python",
            complexity=complexity,
            prompt="CODE PY mod_inverse(a, m)",
            target=code,
            function_name="solve",
            signature="def solve(a, m)",
            test_cases=cases,
            property_spec={"kind": "py_mod_inv", "trials": 16},
            metadata={"template": "mod_inv"},
            explanation="Extended Euclidean algorithm returning a^{-1} mod m in [0, m) when gcd(a, m) == 1, else -1.",
        )

    def generate_py_systems_parser(self, complexity: int = 1) -> CodeTask:
        r = self.rng
        choice = min(2, max(0, complexity - 1)) if r.random() < 0.5 else r.randint(0, 2)
        if choice == 0:
            code = (
                "def solve(size, cap):\n"
                "    if cap <= 0 or size <= 0:\n"
                "        return 0\n"
                "    if size > cap:\n"
                "        return cap\n"
                "    return size"
            )
            cases = [
                {"args": [-1, 16], "expected": 0},
                {"args": [5, 0], "expected": 0},
                {"args": [5, 16], "expected": 5},
                {"args": [32, 16], "expected": 16},
            ]
            return CodeTask(
                family="py_systems_parser",
                language="python",
                complexity=complexity,
                prompt="CODE PY clamp_buf_len(size, cap)",
                target=code,
                function_name="solve",
                signature="def solve(size, cap)",
                test_cases=cases,
                property_spec={"kind": "py_clamp_buf", "trials": 20},
                metadata={"template": "clamp_buf"},
                explanation="Clamps requested buffer byte count into [0, max(0, cap)] preventing negative/overflow allocations.",
            )
        if choice == 1:
            code = (
                "def solve(head, step, cap):\n"
                "    if cap <= 0:\n"
                "        return 0\n"
                "    return (head + step) % cap"
            )
            cases = [
                {"args": [3, 5, 6], "expected": 2},
                {"args": [0, -1, 4], "expected": 3},
                {"args": [2, 1, 0], "expected": 0},
            ]
            return CodeTask(
                family="py_systems_parser",
                language="python",
                complexity=complexity,
                prompt="CODE PY ring_advance(head, step, cap)",
                target=code,
                function_name="solve",
                signature="def solve(head, step, cap)",
                test_cases=cases,
                property_spec={"kind": "py_ring", "trials": 20},
                metadata={"template": "ring_advance"},
                explanation="Advances a lock-free ring buffer index modulo capacity with zero negative wraparound.",
            )
        code = (
            "def solve(text):\n"
            "    out = []\n"
            "    for ch in text:\n"
            "        if ch.isalnum() or ch == '_':\n"
            "            out.append(ch.lower())\n"
            "    return ''.join(out)"
        )
        cases = [
            {"args": ["Hello, World! 42"], "expected": "helloworld42"},
            {"args": ["my_var-name; DROP"], "expected": "my_varnamedrop"},
            {"args": ["---"], "expected": ""},
        ]
        return CodeTask(
            family="py_systems_parser",
            language="python",
            complexity=complexity,
            prompt="CODE PY sanitize_ident(text)",
            target=code,
            function_name="solve",
            signature="def solve(text)",
            test_cases=cases,
            property_spec={"kind": "py_sanitize", "trials": 16},
            metadata={"template": "sanitize_ident"},
            explanation="Strips punctuation/injection tokens and lowercases safe identifier characters [a-z0-9_].",
        )
