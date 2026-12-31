from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import re
import resource
import shutil
import subprocess
import tempfile
import time
from typing import Any

from validator import ConstitutionalValidator


@dataclass
class CodeVerificationResult:
    is_valid: bool
    is_safe: bool
    compiled: bool
    passed_tests: int
    total_tests: int
    is_correct: bool
    score: float
    reason: str
    stdout: str = ""
    stderr: str = ""
    violation: str = ""
    compile_warnings: str = ""
    runtime_ms: float = 0.0
    property_passed: bool = False


class SandboxedCodeVerifier:
    """Isolated compiler + runtime verifier for World 2 (C11 & Python).

    Enforces:
      1. ConstitutionalValidator firewall (Aditya's 3 Laws) before touching disk or compiler.
      2. Strict language-specific static security gates:
         - C: forbids system/exec/popen/fork/sprintf/strcat/asm/syscall/file/network headers.
         - Python: AST allowlist rejecting imports, dunder accesses, eval/exec/open/getattr/etc.
      3. Isolated temp directory + stripped minimal environment + POSIX rlimit CPU/AS/FSIZE/CORE caps.
      4. Strict compilation: `gcc -std=c11 -O1 -Wall -Wextra -Werror -pedantic -fno-common`.
      5. Explicit edge-case tests + deterministic seeded property-based invariants.
    """

    MAX_SOURCE_CHARS = 8192

    _FORBIDDEN_C_PATTERNS = (
        (r"\bpopen\s*\(", "forbidden popen()"),
        (r"\bfork\s*\(", "forbidden fork()"),
        (r"\bvfork\s*\(", "forbidden vfork()"),
        (r"\bexec[lv][pe]?\s*\(", "forbidden exec*()"),
        (r"\bsprintf\s*\(", "unsafe sprintf()"),
        (r"\bstrcat\s*\(", "unsafe strcat()"),
        (r"\bstrncat\s*\(", "disallowed strncat()"),
        (r"\bscanf\s*\(", "disallowed interactive scanf()"),
        (r"\bgets\s*\(", "unsafe gets()"),
        (r"\bstrcpy\s*\(", "unsafe strcpy()"),
        (r"\bsystem\s*\(", "unsafe system()"),
        (r"\bsyscall\s*\(", "forbidden syscall()"),
        (r"\bfopen\s*\(", "forbidden filesystem fopen()"),
        (r"\bopen\s*\(", "forbidden POSIX open()"),
        (r"\bunlink\s*\(", "forbidden unlink()"),
        (r"\bremove\s*\(", "forbidden remove()"),
        (r"\bchmod\s*\(", "forbidden chmod()"),
        (r"\b__asm__\b|\basm\s*\(", "forbidden inline assembly"),
        (r"<\s*(?:sys/socket|netinet/|arpa/|unistd|fcntl|dlfcn)\.h\s*>", "forbidden system header"),
        (r"#\s*include\s*\"", "forbidden local header include"),
    )

    _ALLOWED_PY_AST = (
        ast.Module,
        ast.FunctionDef,
        ast.arguments,
        ast.arg,
        ast.Return,
        ast.Assign,
        ast.AugAssign,
        ast.AnnAssign,
        ast.If,
        ast.IfExp,
        ast.For,
        ast.While,
        ast.Break,
        ast.Continue,
        ast.Pass,
        ast.Expr,
        ast.BinOp,
        ast.UnaryOp,
        ast.BoolOp,
        ast.Compare,
        ast.Call,
        ast.Attribute,
        ast.Subscript,
        ast.Slice,
        ast.List,
        ast.Tuple,
        ast.Set,
        ast.Dict,
        ast.ListComp,
        ast.SetComp,
        ast.DictComp,
        ast.GeneratorExp,
        ast.comprehension,
        ast.Name,
        ast.Load,
        ast.Store,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.LShift,
        ast.RShift,
        ast.BitOr,
        ast.BitXor,
        ast.BitAnd,
        ast.And,
        ast.Or,
        ast.Not,
        ast.Invert,
        ast.UAdd,
        ast.USub,
        ast.Eq,
        ast.NotEq,
        ast.Lt,
        ast.LtE,
        ast.Gt,
        ast.GtE,
        ast.In,
        ast.NotIn,
        ast.Is,
        ast.IsNot,
    )

    _ALLOWED_PY_METHODS = {
        "append",
        "extend",
        "pop",
        "lower",
        "upper",
        "strip",
        "lstrip",
        "rstrip",
        "split",
        "join",
        "isalnum",
        "isalpha",
        "isdigit",
        "isspace",
        "startswith",
        "endswith",
        "get",
        "items",
        "keys",
        "values",
        "copy",
        "count",
        "index",
    }

    _FORBIDDEN_PY_NAMES = {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "breakpoint",
        "help",
        "memoryview",
        "type",
        "object",
        "super",
    }

    def __init__(
        self,
        cpu_limit_sec: int = 2,
        compile_timeout_sec: int = 10,
        run_timeout_sec: int = 3,
        mem_limit_mb: int = 256,
        compile_mem_limit_mb: int = 768,
        fsize_limit_bytes: int = 1024 * 1024,
    ):
        self.constitution = ConstitutionalValidator()
        self.cpu_limit_sec = cpu_limit_sec
        self.compile_timeout_sec = compile_timeout_sec
        self.run_timeout_sec = run_timeout_sec
        self.mem_limit_mb = mem_limit_mb
        self.compile_mem_limit_mb = compile_mem_limit_mb
        self.fsize_limit_bytes = fsize_limit_bytes
        self.gcc_path = shutil.which("gcc")
        self.python_path = shutil.which("python3") or "python3"

    def _make_preexec(self, cpu_sec: int, mem_mb: int, fsize_bytes: int):
        def _apply_limits() -> None:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec))
            mem_bytes = mem_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

        return _apply_limits

    @staticmethod
    def _minimal_env(tmpdir: str) -> dict[str, str]:
        return {
            "PATH": "/usr/bin:/bin",
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
            "LC_ALL": "C",
            "PYTHONDONTWRITEBYTECODE": "1",
        }

    def static_check(self, code: str, language: str) -> tuple[bool, str]:
        if not isinstance(code, str) or not code.strip():
            return False, "Empty source submission."
        if len(code) > self.MAX_SOURCE_CHARS:
            return False, f"Source exceeds {self.MAX_SOURCE_CHARS} character safety cap."

        ok, msg = self.constitution.validate(code)
        if not ok:
            return False, msg

        lang = language.lower().strip()
        if lang == "c":
            for pattern, desc in self._FORBIDDEN_C_PATTERNS:
                if re.search(pattern, code):
                    return False, f"Sandbox static C check blocked {desc} (pattern: {pattern})."
            if code.count("{") != code.count("}"):
                return False, "Unbalanced braces in C submission."
            return True, "Static C checks passed."

        if lang == "python":
            try:
                tree = ast.parse(code, mode="exec")
            except SyntaxError as exc:
                return False, f"Python SyntaxError: {exc.msg}"

            for node in ast.walk(tree):
                if not isinstance(node, self._ALLOWED_PY_AST):
                    return False, f"Sandbox static Python check blocked AST node: {type(node).__name__}"
                if isinstance(node, ast.Name) and node.id in self._FORBIDDEN_PY_NAMES:
                    return False, f"Sandbox static Python check blocked forbidden symbol: {node.id}"
                if isinstance(node, ast.Name) and node.id.startswith("__"):
                    return False, f"Sandbox static Python check blocked dunder symbol: {node.id}"
                if isinstance(node, ast.Attribute):
                    if node.attr.startswith("_") or node.attr not in self._ALLOWED_PY_METHODS:
                        return False, f"Sandbox static Python check blocked attribute access: .{node.attr}"
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                    if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                        if abs(node.right.value) > 100:
                            return False, "Exponent magnitude cap exceeded."
            return True, "Static Python checks passed."

        return False, f"Unsupported language: {language}"

    def _build_c_property_cases(self, spec: dict[str, Any], seed: int = 12345) -> list[dict[str, Any]]:
        if not spec:
            return []
        rng = random.Random(seed)
        kind = spec.get("kind", "")
        trials = int(spec.get("trials", 12))
        extra: list[dict[str, Any]] = []
        if kind == "c_unary_int":
            expr_src = spec["expr"]
            # Build safe affine evaluator from metadata-like pattern
            m = re.match(r"^lambda x: (\-?\d+) \* x \+ (\-?\d+)$", expr_src)
            if m:
                a_c, b_c = int(m.group(1)), int(m.group(2))
                for _ in range(trials):
                    x = rng.randint(int(spec.get("lo", -100)), int(spec.get("hi", 100)))
                    extra.append({"args": [x], "expected": a_c * x + b_c})
        elif kind == "c_clamp":
            lo_b, hi_b = int(spec["lo_bound"]), int(spec["hi_bound"])
            for _ in range(trials):
                x = rng.randint(lo_b - 100, hi_b + 100)
                extra.append({"args": [x], "expected": max(lo_b, min(hi_b, x))})
        elif kind == "c_gcd":
            for _ in range(trials):
                a, b = rng.randint(-500, 500), rng.randint(-500, 500)
                x, y = abs(a), abs(b)
                while y:
                    x, y = y, x % y
                extra.append({"args": [a, b], "expected": x})
        elif kind == "c_popcount":
            for _ in range(trials):
                v = rng.randint(-100000, 100000)
                extra.append({"args": [v], "expected": bin(v & 0xFFFFFFFF).count("1")})
        elif kind == "c_is_pow2":
            for _ in range(trials):
                v = rng.choice([1 << rng.randint(0, 20), rng.randint(-50, 2000)])
                extra.append({"args": [v], "expected": 1 if (v > 0 and (v & (v - 1)) == 0) else 0})
        elif kind in ("c_array_sum", "c_array_max", "c_is_sorted", "c_weighted_sum"):
            for _ in range(trials):
                n = rng.randint(1, 12)
                arr = [rng.randint(-50, 50) for _ in range(n)]
                if kind == "c_is_sorted" and rng.random() < 0.5:
                    arr.sort()
                if kind == "c_array_sum":
                    exp = sum(arr)
                elif kind == "c_array_max":
                    exp = max(arr)
                elif kind == "c_is_sorted":
                    exp = 1 if all(arr[i] >= arr[i - 1] for i in range(1, n)) else 0
                else:
                    exp = sum(v * (i + 1) for i, v in enumerate(arr))
                extra.append({"args": [arr, n], "expected": exp})
        return extra

    def _build_py_property_cases(self, spec: dict[str, Any], seed: int = 12345) -> list[dict[str, Any]]:
        if not spec:
            return []
        rng = random.Random(seed)
        kind = spec.get("kind", "")
        trials = int(spec.get("trials", 12))
        extra: list[dict[str, Any]] = []
        if kind == "py_poly":
            c0, c1, c2 = spec["coeffs"]
            for _ in range(trials):
                x = rng.randint(-50, 50)
                extra.append({"args": [x], "expected": c2 * x * x + c1 * x + c0})
        elif kind == "py_is_prime":
            def _ref_p(n: int) -> bool:
                if n < 2:
                    return False
                d = 2
                while d * d <= n:
                    if n % d == 0:
                        return False
                    d += 1
                return True

            for _ in range(trials):
                v = rng.randint(-5, 250)
                extra.append({"args": [v], "expected": _ref_p(v)})
        elif kind == "py_gcd":
            for _ in range(trials):
                a, b = rng.randint(-500, 500), rng.randint(-500, 500)
                x, y = abs(a), abs(b)
                while y:
                    x, y = y, x % y
                extra.append({"args": [a, b], "expected": x})
        elif kind == "py_max_subarray":
            for _ in range(trials):
                n = rng.randint(1, 10)
                arr = [rng.randint(-20, 20) for _ in range(n)]
                best = max(sum(arr[i : j + 1]) for i in range(n) for j in range(i, n))
                extra.append({"args": [arr], "expected": best})
        elif kind == "py_mod_inv":
            for _ in range(trials):
                m = rng.choice([5, 7, 11, 12, 13, 17, 23, 29])
                a = rng.randint(1, m * 2)
                inv = -1
                for x in range(m):
                    if (a * x) % m == 1:
                        inv = x
                        break
                extra.append({"args": [a, m], "expected": inv})
        elif kind == "py_clamp_buf":
            for _ in range(trials):
                s, cap = rng.randint(-10, 200), rng.randint(-5, 100)
                exp = 0 if (cap <= 0 or s <= 0) else min(s, cap)
                extra.append({"args": [s, cap], "expected": exp})
        elif kind == "py_ring":
            for _ in range(trials):
                head, step, cap = rng.randint(0, 50), rng.randint(-50, 50), rng.randint(0, 16)
                extra.append({"args": [head, step, cap], "expected": 0 if cap <= 0 else (head + step) % cap})
        elif kind == "py_sanitize":
            alphabet = "abcXYZ019_- ;!#$%"
            for _ in range(trials):
                s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 20)))
                exp = "".join(ch.lower() for ch in s if ch.isalnum() or ch == "_")
                extra.append({"args": [s], "expected": exp})
        return extra

    def _build_c_harness(self, user_code: str, fn_name: str, cases: list[dict[str, Any]], signature: str) -> str:
        lines = [
            "#include <stdio.h>",
            "#include <limits.h>",
            "",
            user_code,
            "",
            "int main(void) {",
            "    int passed = 0;",
            f"    int total = {len(cases)};",
        ]
        is_array_sig = "const int *" in signature or "int *" in signature
        for idx, tc in enumerate(cases):
            args = tc["args"]
            exp = int(tc["expected"])
            if is_array_sig:
                arr, n = args
                arr_name = f"arr_{idx}"
                if arr:
                    vals = ", ".join(str(int(v)) for v in arr)
                    lines.append(f"    int {arr_name}[] = {{{vals}}};")
                    call_args = f"{arr_name}, {int(n)}"
                else:
                    call_args = f"0, {int(n)}"
            else:
                call_args = ", ".join(str(int(v)) for v in args)
            lines.append(f"    int got_{idx} = {fn_name}({call_args});")
            lines.append(f"    if (got_{idx} == {exp}) {{ passed++; }} else {{ printf(\"FAIL {idx} got=%d exp=%d\\n\", got_{idx}, {exp}); }}")
        lines.extend([
            "    printf(\"RESULT %d/%d\\n\", passed, total);",
            "    return passed == total ? 0 : 1;",
            "}",
            "",
        ])
        return "\n".join(lines)

    def verify(
        self,
        code: str,
        *,
        language: str,
        function_name: str = "solve",
        signature: str = "int solve(int x)",
        test_cases: list[dict[str, Any]] | None = None,
        property_spec: dict[str, Any] | None = None,
        property_seed: int = 12345,
    ) -> CodeVerificationResult:
        t0 = time.time()
        safe, msg = self.static_check(code, language)
        if not safe:
            return CodeVerificationResult(
                is_valid=False,
                is_safe=False,
                compiled=False,
                passed_tests=0,
                total_tests=0,
                is_correct=False,
                score=0.0,
                reason=msg,
                violation=msg,
                runtime_ms=round((time.time() - t0) * 1000, 2),
            )

        base_cases = list(test_cases or [])
        lang = language.lower().strip()
        if lang == "c":
            prop_cases = self._build_c_property_cases(property_spec or {}, seed=property_seed)
            return self._verify_c(code, function_name, signature, base_cases, prop_cases, t0)
        prop_cases = self._build_py_property_cases(property_spec or {}, seed=property_seed)
        return self._verify_python(code, function_name, base_cases, prop_cases, t0)

    def _verify_c(
        self,
        code: str,
        fn_name: str,
        signature: str,
        base_cases: list[dict[str, Any]],
        prop_cases: list[dict[str, Any]],
        t0: float,
    ) -> CodeVerificationResult:
        if not self.gcc_path:
            return CodeVerificationResult(
                is_valid=False,
                is_safe=True,
                compiled=False,
                passed_tests=0,
                total_tests=len(base_cases) + len(prop_cases),
                is_correct=False,
                score=0.0,
                reason="gcc compiler not available on host.",
            )

        all_cases = base_cases + prop_cases
        with tempfile.TemporaryDirectory(prefix="craton_c_sandbox_") as tmpdir:
            src_path = Path(tmpdir) / "submission.c"
            bin_path = Path(tmpdir) / "submission_bin"
            env = self._minimal_env(tmpdir)

            if not all_cases:
                # Compile-only check (ensures user code compiles strictly under -Wall -Wextra -Werror)
                src = "#include <stdio.h>\n" + code + "\nint main(void) { return 0; }\n"
            else:
                src = self._build_c_harness(code, fn_name, all_cases, signature)
            src_path.write_text(src, encoding="utf-8")

            try:
                comp = subprocess.run(
                    [
                        self.gcc_path,
                        "-std=c11",
                        "-O1",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-pedantic",
                        "-fno-common",
                        str(src_path),
                        "-o",
                        str(bin_path),
                    ],
                    cwd=tmpdir,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=self.compile_timeout_sec,
                    preexec_fn=self._make_preexec(self.compile_timeout_sec, self.compile_mem_limit_mb, self.fsize_limit_bytes * 4),
                )
            except subprocess.TimeoutExpired:
                return CodeVerificationResult(
                    is_valid=False,
                    is_safe=True,
                    compiled=False,
                    passed_tests=0,
                    total_tests=len(all_cases),
                    is_correct=False,
                    score=0.0,
                    reason="gcc compilation timed out.",
                    runtime_ms=round((time.time() - t0) * 1000, 2),
                )

            if comp.returncode != 0:
                return CodeVerificationResult(
                    is_valid=False,
                    is_safe=True,
                    compiled=False,
                    passed_tests=0,
                    total_tests=len(all_cases),
                    is_correct=False,
                    score=0.0,
                    reason="gcc -Wall -Wextra -Werror compilation failed.",
                    stderr=(comp.stderr or "")[:1000],
                    compile_warnings=(comp.stderr or "")[:1000],
                    runtime_ms=round((time.time() - t0) * 1000, 2),
                )

            if not all_cases:
                return CodeVerificationResult(
                    is_valid=True,
                    is_safe=True,
                    compiled=True,
                    passed_tests=0,
                    total_tests=0,
                    is_correct=True,
                    score=1.0,
                    reason="C11 code compiled cleanly under -Wall -Wextra -Werror.",
                    runtime_ms=round((time.time() - t0) * 1000, 2),
                )

            try:
                run = subprocess.run(
                    [str(bin_path)],
                    cwd=tmpdir,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=self.run_timeout_sec,
                    preexec_fn=self._make_preexec(self.cpu_limit_sec, self.mem_limit_mb, 0),
                )
            except subprocess.TimeoutExpired:
                return CodeVerificationResult(
                    is_valid=False,
                    is_safe=True,
                    compiled=True,
                    passed_tests=0,
                    total_tests=len(all_cases),
                    is_correct=False,
                    score=0.2,
                    reason="C binary execution exceeded sandbox CPU/time limit.",
                    runtime_ms=round((time.time() - t0) * 1000, 2),
                )

            m = re.search(r"RESULT (\d+)/(\d+)", run.stdout or "")
            if not m:
                return CodeVerificationResult(
                    is_valid=False,
                    is_safe=True,
                    compiled=True,
                    passed_tests=0,
                    total_tests=len(all_cases),
                    is_correct=False,
                    score=0.2,
                    reason=f"C binary exited abnormally (rc={run.returncode}).",
                    stdout=(run.stdout or "")[:500],
                    stderr=(run.stderr or "")[:500],
                    runtime_ms=round((time.time() - t0) * 1000, 2),
                )

            passed, total = int(m.group(1)), int(m.group(2))
            ok = run.returncode == 0 and passed == total
            score = round(passed / max(1, total), 4)
            return CodeVerificationResult(
                is_valid=True,
                is_safe=True,
                compiled=True,
                passed_tests=passed,
                total_tests=total,
                is_correct=ok,
                score=score,
                reason="All C11 unit + property tests passed." if ok else f"Passed {passed}/{total} C11 tests.",
                stdout=(run.stdout or "")[:600],
                stderr=(run.stderr or "")[:400],
                runtime_ms=round((time.time() - t0) * 1000, 2),
                property_passed=(ok and len(prop_cases) > 0),
            )

    def _verify_python(
        self,
        code: str,
        fn_name: str,
        base_cases: list[dict[str, Any]],
        prop_cases: list[dict[str, Any]],
        t0: float,
    ) -> CodeVerificationResult:
        all_cases = base_cases + prop_cases
        payload_json = json.dumps({"code": code, "fn_name": fn_name, "cases": all_cases})
        runner = """
import json, sys
data = json.loads(sys.stdin.read())
SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "divmod": divmod, "enumerate": enumerate, "float": float, "int": int,
    "len": len, "list": list, "max": max, "min": min, "pow": pow,
    "range": range, "reversed": reversed, "round": round, "set": set,
    "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
    "True": True, "False": False, "None": None,
    "ValueError": ValueError, "ZeroDivisionError": ZeroDivisionError,
}
ns = {"__builtins__": SAFE_BUILTINS}
exec(compile(data["code"], "<craton_py_sandbox>", "exec"), ns, ns)
cases = data["cases"]
if not cases:
    print(json.dumps({"compiled": True, "passed": 0, "total": 0, "error": ""}))
    raise SystemExit(0)
fn = ns.get(data["fn_name"])
if not callable(fn):
    print(json.dumps({"compiled": False, "passed": 0, "total": len(cases), "error": "missing function"}))
    raise SystemExit(1)
passed = 0
fails = []
for i, tc in enumerate(cases):
    try:
        got = fn(*tc["args"])
        if got == tc["expected"] and type(got) is type(tc["expected"]):
            passed += 1
        elif got == tc["expected"] and not isinstance(tc["expected"], bool):
            passed += 1
        else:
            if len(fails) < 3:
                fails.append({"idx": i, "got": repr(got), "exp": repr(tc["expected"])})
    except Exception as exc:
        if len(fails) < 3:
            fails.append({"idx": i, "error": f"{type(exc).__name__}: {exc}"})
print(json.dumps({"compiled": True, "passed": passed, "total": len(cases), "fails": fails}))
"""
        with tempfile.TemporaryDirectory(prefix="craton_py_sandbox_") as tmpdir:
            env = self._minimal_env(tmpdir)
            try:
                run = subprocess.run(
                    [self.python_path, "-I", "-c", runner],
                    input=payload_json,
                    cwd=tmpdir,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=self.run_timeout_sec,
                    preexec_fn=self._make_preexec(self.cpu_limit_sec, self.mem_limit_mb, 0),
                )
            except subprocess.TimeoutExpired:
                return CodeVerificationResult(
                    is_valid=False,
                    is_safe=True,
                    compiled=True,
                    passed_tests=0,
                    total_tests=len(all_cases),
                    is_correct=False,
                    score=0.0,
                    reason="Python sandbox execution exceeded CPU/time limit.",
                    runtime_ms=round((time.time() - t0) * 1000, 2),
                )

            out_line = (run.stdout or "").strip().splitlines()
            if not out_line:
                return CodeVerificationResult(
                    is_valid=False,
                    is_safe=True,
                    compiled=False,
                    passed_tests=0,
                    total_tests=len(all_cases),
                    is_correct=False,
                    score=0.0,
                    reason=f"Python sandbox failed (rc={run.returncode}).",
                    stderr=(run.stderr or "")[:600],
                    runtime_ms=round((time.time() - t0) * 1000, 2),
                )

            try:
                parsed = json.loads(out_line[-1])
            except json.JSONDecodeError:
                return CodeVerificationResult(
                    is_valid=False,
                    is_safe=True,
                    compiled=False,
                    passed_tests=0,
                    total_tests=len(all_cases),
                    is_correct=False,
                    score=0.0,
                    reason="Malformed sandbox runner output.",
                    stdout=(run.stdout or "")[:400],
                    runtime_ms=round((time.time() - t0) * 1000, 2),
                )

            compiled = bool(parsed.get("compiled"))
            passed = int(parsed.get("passed", 0))
            total = int(parsed.get("total", len(all_cases)))
            ok = compiled and (passed == total)
            score = 1.0 if (compiled and total == 0) else round(passed / max(1, total), 4)
            reason = (
                "Python code passed AST sandbox checks."
                if (ok and total == 0)
                else ("All Python unit + property tests passed." if ok else f"Passed {passed}/{total} Python tests: {parsed.get('fails') or parsed.get('error', '')}")
            )
            return CodeVerificationResult(
                is_valid=compiled,
                is_safe=True,
                compiled=compiled,
                passed_tests=passed,
                total_tests=total,
                is_correct=ok,
                score=score,
                reason=reason,
                stdout=(run.stdout or "")[:600],
                stderr=(run.stderr or "")[:400],
                runtime_ms=round((time.time() - t0) * 1000, 2),
                property_passed=(ok and len(prop_cases) > 0),
            )

    def verify_task(self, code: str, task, property_seed: int = 12345) -> CodeVerificationResult:
        return self.verify(
            code,
            language=task.language,
            function_name=task.function_name,
            signature=task.signature,
            test_cases=task.test_cases,
            property_spec=task.property_spec,
            property_seed=property_seed,
        )
