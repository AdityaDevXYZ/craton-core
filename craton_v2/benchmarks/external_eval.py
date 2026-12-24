from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Iterable

import sympy as sp
import torch.nn as nn

from craton_v2.math_world.curriculum import MathTask, MathWorld
from craton_v2.math_world.evolution import EvaluationReport, GodelSelfUpdater
from craton_v2.math_world.tokenizer import MathCharTokenizer
from craton_v2.math_world.verifier import SandboxedMathVerifier


BENCHMARK_SUITES = (
    "dm_mathematics",
    "gsm8k_symbolic",
    "olympiad_algebra",
    "ood_extrapolation",
)


@dataclass
class ExternalBenchmarkSuite:
    name: str
    tasks: list[MathTask]
    source: str
    fingerprint: str


def compute_suite_fingerprint(suites: dict[str, list[MathTask]]) -> str:
    """Compute a deterministic SHA-256 fingerprint across benchmark suites and tasks."""
    h = hashlib.sha256()
    for name in sorted(suites.keys()):
        h.update(name.encode("utf-8"))
        for task in suites[name]:
            line = f"|{task.family}|{task.complexity}|{task.verify_mode}|{task.prompt}=>{task.target}\n"
            h.update(line.encode("utf-8"))
    return h.hexdigest()[:16]


def extract_gsm8k_answer(raw_answer: str) -> str:
    """Extract canonical numeric/symbolic answer after GSM8K '####' delimiter."""
    text = str(raw_answer).strip()
    if "####" in text:
        text = text.split("####")[-1].strip()
    text = text.replace(",", "").strip()
    if text.endswith(".") and re.match(r"^-?\d+\.$", text):
        text = text[:-1]
    return text


def adapt_dm_math_record(record: dict, default_complexity: int = 2) -> MathTask:
    """Normalize a DeepMind Mathematics JSONL record into a verified MathTask."""
    q = str(record.get("question") or record.get("prompt") or "").strip()
    ans = str(record.get("answer") or record.get("target") or "").strip()
    module = str(record.get("module") or record.get("family") or "dm_mathematics")

    prompt = q
    verify_mode = "symbolic"
    metadata: dict = {"source": "dm_mathematics", "module": module, "raw_question": q}

    m_solve = re.match(r"^Solve\s+(.+?)\s+for\s+([a-zA-Z])\s*\.?$", q, flags=re.IGNORECASE)
    m_diff = re.match(
        r"^(?:What is the derivative of|Differentiate)\s+(.+?)(?:\s+(?:wrt|with respect to)\s+[a-zA-Z])?\s*\??$",
        q,
        flags=re.IGNORECASE,
    )
    m_calc = re.match(r"^(?:Calculate|Evaluate)\s+(.+?)\s*\.?$", q, flags=re.IGNORECASE)
    m_mod = re.match(r"^What is\s+(.+?)\s+mod(?:ulo)?\s+(\d+)\s*\??$", q, flags=re.IGNORECASE)

    if q.startswith(("EVAL ", "DIFF ", "SOLVE ", "MOD ", "Z")):
        prompt = q
        if q.startswith("SOLVE "):
            verify_mode = "equation"
        elif q.startswith(("MOD ", "Z")):
            verify_mode = "modular"
    elif m_solve:
        eq_body, var = m_solve.group(1).strip(), m_solve.group(2)
        if "=" not in eq_body:
            eq_body = f"{eq_body} = 0"
        prompt = f"SOLVE {eq_body}"
        verify_mode = "equation"
        lhs, rhs = eq_body.split("=", 1)
        metadata.update({"lhs": lhs.strip(), "rhs": rhs.strip(), "var": var})
    elif m_diff:
        expr = m_diff.group(1).strip().replace("**", "^")
        prompt = f"DIFF {expr}"
        verify_mode = "symbolic"
    elif m_mod:
        expr, mod_str = m_mod.group(1).strip(), m_mod.group(2)
        mod_val = int(mod_str)
        prompt = f"MOD {mod_val} : {expr}"
        verify_mode = "modular"
        metadata["modulus"] = mod_val
    elif m_calc:
        expr = m_calc.group(1).strip().replace("**", "^")
        prompt = f"EVAL {expr}"

    return MathTask(
        family=module,
        complexity=int(record.get("complexity", default_complexity)),
        prompt=prompt,
        target=ans,
        verify_mode=verify_mode,
        metadata=metadata,
        derivation=str(record.get("derivation", f"ANS: {ans}")),
    )


def adapt_gsm8k_record(record: dict, default_complexity: int = 2) -> MathTask:
    """Normalize a GSM8K / GSM8K-Symbolic JSONL record into a verified MathTask."""
    q = str(record.get("question") or record.get("prompt") or "").strip()
    raw_ans = str(record.get("answer") or record.get("target") or "").strip()
    ans = extract_gsm8k_answer(raw_ans)
    symbolic_expr = str(record.get("symbolic_expr") or "").strip()

    if symbolic_expr:
        prompt = symbolic_expr if symbolic_expr.startswith(("EVAL ", "SOLVE ")) else f"EVAL {symbolic_expr}"
        verify_mode = "equation" if prompt.startswith("SOLVE ") else "symbolic"
    elif q.startswith(("EVAL ", "SOLVE ", "DIFF ", "MOD ")):
        prompt = q
        verify_mode = "equation" if prompt.startswith("SOLVE ") else "symbolic"
    else:
        # Extract <<lhs=rhs>> calculator annotations if present in GSM8K solutions
        calc_steps = re.findall(r"<<([^=<>]+)=[^<>]+>>", raw_ans)
        if calc_steps:
            last_expr = calc_steps[-1].replace("**", "^").strip()
            prompt = f"EVAL ({last_expr})"
        else:
            prompt = f"EVAL ({q})"
        verify_mode = "symbolic"

    meta = {"source": "gsm8k", "raw_question": q}
    if prompt.startswith("SOLVE ") and "=" in prompt[6:]:
        lhs, rhs = prompt[6:].split("=", 1)
        meta.update({"lhs": lhs.strip(), "rhs": rhs.strip(), "var": "x"})

    return MathTask(
        family=str(record.get("family", "gsm8k_symbolic")),
        complexity=int(record.get("complexity", default_complexity)),
        prompt=prompt,
        target=ans,
        verify_mode=verify_mode,
        metadata=meta,
        derivation=str(record.get("derivation", f"ANS: {ans}")),
    )


def adapt_olympiad_record(record: dict, default_complexity: int = 4) -> MathTask:
    """Normalize an Olympiad / symbolic algebra transform record into a MathTask."""
    prompt = str(record.get("prompt") or record.get("question") or "").strip()
    target = str(record.get("target") or record.get("answer") or "").strip()
    verify_mode = str(record.get("verify_mode") or "")
    if not verify_mode:
        if prompt.startswith("CONJECTURE "):
            verify_mode = "conjecture"
        elif prompt.startswith("AXIOM "):
            verify_mode = "boolean_pair"
        elif prompt.startswith("SOLVE "):
            verify_mode = "equation"
        elif prompt.startswith(("MOD ", "Z")):
            verify_mode = "modular"
        else:
            verify_mode = "symbolic"
    return MathTask(
        family=str(record.get("family", "olympiad_algebra")),
        complexity=int(record.get("complexity", default_complexity)),
        prompt=prompt,
        target=target,
        verify_mode=verify_mode,
        metadata=dict(record.get("metadata", {"source": "olympiad_algebra"})),
        derivation=str(record.get("derivation", f"ANS: {target}")),
    )


def load_jsonl_benchmark(path: str | Path, benchmark_kind: str = "dm_mathematics", limit: int | None = None) -> list[MathTask]:
    """Load an external JSONL file and adapt its entries into SandboxedMathVerifier tasks."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"External benchmark JSONL not found: {p}")

    adapters = {
        "dm_mathematics": adapt_dm_math_record,
        "gsm8k": adapt_gsm8k_record,
        "gsm8k_symbolic": adapt_gsm8k_record,
        "olympiad": adapt_olympiad_record,
        "olympiad_algebra": adapt_olympiad_record,
    }
    adapter = adapters.get(benchmark_kind, adapt_dm_math_record)
    tasks: list[MathTask] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            tasks.append(adapter(json.loads(line)))
            if limit is not None and len(tasks) >= limit:
                break
    return tasks


def _build_dm_mathematics_suite(n_tasks: int, seed: int) -> list[MathTask]:
    """Held-out DeepMind Mathematics modules: algebra__linear_1d, calculus__differentiate,
    arithmetic__mixed, numbers__div_rem.
    """
    world = MathWorld(seed=seed)
    rng = random.Random(seed + 17)
    tasks: list[MathTask] = []
    per_mod = max(1, (n_tasks + 3) // 4)

    # 1. algebra__linear_1d (integer solutions, non-trivial coefficients on both sides)
    for _ in range(per_mod):
        t = world.generate_linear_eq(complexity=rng.choice([2, 3]))
        tasks.append(
            MathTask(
                family="dm_algebra_linear_1d",
                complexity=t.complexity,
                prompt=t.prompt,
                target=t.target,
                verify_mode=t.verify_mode,
                metadata={**t.metadata, "source": "dm_mathematics", "module": "algebra__linear_1d"},
                derivation=t.derivation,
            )
        )

    # 2. calculus__differentiate (degree 2..4 polynomials)
    for _ in range(per_mod):
        t = world.generate_symbolic_calc(complexity=rng.choice([2, 3]))
        tasks.append(
            MathTask(
                family="dm_calculus_differentiate",
                complexity=t.complexity,
                prompt=t.prompt,
                target=t.target,
                verify_mode=t.verify_mode,
                metadata={**t.metadata, "source": "dm_mathematics", "module": "calculus__differentiate"},
                derivation=t.derivation,
            )
        )

    # 3. arithmetic__mixed (nested depth 2..3 mixed +,-,* expressions)
    for _ in range(per_mod):
        t = world.generate_arith_tree(complexity=rng.choice([2, 3]))
        tasks.append(
            MathTask(
                family="dm_arithmetic_mixed",
                complexity=t.complexity,
                prompt=t.prompt,
                target=t.target,
                verify_mode=t.verify_mode,
                metadata={**t.metadata, "source": "dm_mathematics", "module": "arithmetic__mixed"},
                derivation=t.derivation,
            )
        )

    # 4. numbers__div_rem (modular arithmetic rings over prime & composite moduli)
    for _ in range(per_mod):
        t = world.generate_modular_ring(complexity=rng.choice([2, 3]))
        tasks.append(
            MathTask(
                family="dm_numbers_div_rem",
                complexity=t.complexity,
                prompt=t.prompt,
                target=t.target,
                verify_mode=t.verify_mode,
                metadata={**t.metadata, "source": "dm_mathematics", "module": "numbers__div_rem"},
                derivation=t.derivation,
            )
        )

    return tasks[:n_tasks]


def _build_gsm8k_symbolic_suite(n_tasks: int, seed: int) -> list[MathTask]:
    """Deterministic GSM8K-Symbolic compositional multi-step quantitative tasks."""
    rng = random.Random(seed)
    tasks: list[MathTask] = []

    for i in range(n_tasks):
        template_id = i % 4
        if template_id == 0:
            # Batch pricing with flat rebate + extra units
            a = rng.randint(3, 14)
            b = rng.randint(4, 18)
            c = rng.randint(2, 9)
            d = rng.randint(1, 15)
            subtotal = a * b
            ans = subtotal - d + c * a
            q = f"A workshop buys {b} crates of {a} widgets, returns {d} defective, then receives {c} more packs of {a}."
            expr = f"(({a} * {b}) - {d}) + ({c} * {a})"
            step1 = f"({subtotal} - {d}) + {c * a}"
            tasks.append(
                MathTask(
                    family="gsm8k_symbolic",
                    complexity=2,
                    prompt=f"EVAL {expr}",
                    target=str(ans),
                    verify_mode="symbolic",
                    metadata={"source": "gsm8k_symbolic", "raw_question": q, "expected_steps": [step1]},
                    derivation=f"STEP 1: {step1} -> ANS: {ans}",
                )
            )
        elif template_id == 1:
            # Linear unknown balance word problem
            sol = rng.randint(3, 15)
            rate = rng.randint(2, 7)
            fixed = rng.randint(4, 20)
            total = rate * sol + fixed
            q = f"Each box holds {rate} sensors plus {fixed} spares for {total} total. How many boxes x?"
            lhs = f"{rate}*x + ({fixed})"
            rhs = str(total)
            step1 = f"{rate}*x = {total - fixed}"
            tasks.append(
                MathTask(
                    family="gsm8k_symbolic",
                    complexity=2,
                    prompt=f"SOLVE {lhs} = {rhs}",
                    target=str(sol),
                    verify_mode="equation",
                    metadata={
                        "source": "gsm8k_symbolic",
                        "raw_question": q,
                        "lhs": lhs,
                        "rhs": rhs,
                        "var": "x",
                        "expected_steps": [step1],
                    },
                    derivation=f"STEP 1: {step1} -> ANS: {sol}",
                )
            )
        elif template_id == 2:
            # Two-stage net inventory transfer
            init = rng.randint(15, 60)
            mult = rng.randint(2, 5)
            sold = rng.randint(5, 25)
            restock = rng.randint(4, 18)
            ans = (init * mult - sold) + restock
            q = f"Start with {init}, scale {mult}x, ship {sold}, then add {restock}."
            expr = f"(({init} * {mult}) - {sold}) + {restock}"
            step1 = f"({init * mult} - {sold}) + {restock}"
            tasks.append(
                MathTask(
                    family="gsm8k_symbolic",
                    complexity=2,
                    prompt=f"EVAL {expr}",
                    target=str(ans),
                    verify_mode="symbolic",
                    metadata={"source": "gsm8k_symbolic", "raw_question": q, "expected_steps": [step1]},
                    derivation=f"STEP 1: {step1} -> ANS: {ans}",
                )
            )
        else:
            # Difference of two composite production lines
            r1, h1 = rng.randint(3, 12), rng.randint(2, 8)
            r2, h2 = rng.randint(2, 9), rng.randint(2, 7)
            offset = rng.randint(-6, 9)
            ans = (r1 * h1) - (r2 * h2) + offset
            q = f"Line A builds {r1}/hr for {h1}h; Line B builds {r2}/hr for {h2}h; difference plus {offset}."
            off_s = f"({offset})" if offset < 0 else str(offset)
            expr = f"(({r1} * {h1}) - ({r2} * {h2})) + {off_s}"
            step1 = f"({r1 * h1} - {r2 * h2}) + {off_s}"
            tasks.append(
                MathTask(
                    family="gsm8k_symbolic",
                    complexity=3,
                    prompt=f"EVAL {expr}",
                    target=str(ans),
                    verify_mode="symbolic",
                    metadata={"source": "gsm8k_symbolic", "raw_question": q, "expected_steps": [step1]},
                    derivation=f"STEP 1: {step1} -> ANS: {ans}",
                )
            )

    return tasks


def _build_olympiad_algebra_suite(n_tasks: int, seed: int) -> list[MathTask]:
    """Held-out Olympiad-inspired symbolic algebra, operator laws, & higher-degree calculus."""
    world = MathWorld(seed=seed)
    rng = random.Random(seed + 53)
    x = sp.Symbol("x")
    tasks: list[MathTask] = []

    for i in range(n_tasks):
        kind = i % 3
        if kind == 0:
            # Out-of-distribution operator conjectures & axiom discovery
            t = world.generate_custom_game(complexity=4)
            tasks.append(
                MathTask(
                    family="olympiad_operator_law",
                    complexity=t.complexity,
                    prompt=t.prompt,
                    target=t.target,
                    verify_mode=t.verify_mode,
                    metadata={**t.metadata, "source": "olympiad_algebra"},
                    derivation=t.derivation,
                )
            )
        elif kind == 1:
            # Factored product rule calculus (x + k) * (a*x^3 + b*x^2 + c*x + d)
            k = rng.choice([-3, -2, 2, 3, 4])
            coeffs = [rng.randint(-4, 4) for _ in range(4)]
            if coeffs[-1] == 0:
                coeffs[-1] = rng.choice([-2, 2, 3])
            poly = sum(c * (x ** p) for p, c in enumerate(coeffs))
            expr = (x + k) * poly
            expanded = sp.expand(expr)
            deriv = sp.expand(sp.diff(expanded, x))
            step1 = str(sp.expand(sp.diff(poly, x) * (x + k) + poly))
            tasks.append(
                MathTask(
                    family="olympiad_product_calc",
                    complexity=4,
                    prompt=f"DIFF ({expr})",
                    target=str(deriv),
                    verify_mode="symbolic",
                    metadata={"source": "olympiad_algebra", "expected_steps": [step1]},
                    derivation=f"STEP 1: {step1} -> ANS: {deriv}",
                )
            )
        else:
            # Linear equation with larger non-overlapping roots & mixed signs
            sol = rng.choice([v for v in range(-18, 19) if abs(v) >= 5])
            a = rng.choice([-7, -6, 6, 7])
            c = rng.choice([-4, -3, 3, 4])
            b = rng.randint(-20, 20)
            d = (a - c) * sol + b
            lhs = f"{a}*x + ({b})"
            rhs = f"{c}*x + ({d})"
            step1 = f"{a - c}*x = {d - b}"
            tasks.append(
                MathTask(
                    family="olympiad_diophantine_linear",
                    complexity=4,
                    prompt=f"SOLVE {lhs} = {rhs}",
                    target=str(sol),
                    verify_mode="equation",
                    metadata={
                        "source": "olympiad_algebra",
                        "lhs": lhs,
                        "rhs": rhs,
                        "var": "x",
                        "expected_steps": [step1],
                    },
                    derivation=f"STEP 1: {step1} -> ANS: {sol}",
                )
            )

    return tasks


def _build_ood_extrapolation_suite(n_tasks: int, seed: int) -> list[MathTask]:
    """Strict OOD length/depth suite: Z5 chains 7-11 steps, depth-4 arith trees, 7-step tropical DP."""
    world = MathWorld(seed=seed)
    rng = random.Random(seed + 101)
    tasks: list[MathTask] = []

    for i in range(n_tasks):
        kind = i % 3
        if kind == 0:
            tasks.append(world.generate_modular_chain(complexity=rng.choice([5, 6, 7, 8]), modulus=5))
        elif kind == 1:
            tasks.append(world.generate_arith_tree(complexity=4))
        else:
            tasks.append(world.generate_tropical_dp(complexity=rng.choice([4, 5])))
    return tasks


def build_external_benchmark_suite(
    n_per_suite: int = 24,
    seed: int = 9001,
    jsonl_overrides: dict[str, str | Path] | None = None,
) -> dict[str, ExternalBenchmarkSuite]:
    """Build all Phase 3 standardized external & OOD math benchmark suites.

    Optional `jsonl_overrides` maps suite name -> local JSONL file path so downloaded
    HuggingFace/Kaggle external splits can be evaluated through the exact same pipeline.
    """
    overrides = jsonl_overrides or {}
    builders = {
        "dm_mathematics": lambda: _build_dm_mathematics_suite(n_per_suite, seed=seed),
        "gsm8k_symbolic": lambda: _build_gsm8k_symbolic_suite(n_per_suite, seed=seed + 1000),
        "olympiad_algebra": lambda: _build_olympiad_algebra_suite(n_per_suite, seed=seed + 2000),
        "ood_extrapolation": lambda: _build_ood_extrapolation_suite(n_per_suite, seed=seed + 3000),
    }

    result: dict[str, ExternalBenchmarkSuite] = {}
    for name in BENCHMARK_SUITES:
        if name in overrides and Path(overrides[name]).exists():
            tasks = load_jsonl_benchmark(overrides[name], benchmark_kind=name, limit=n_per_suite)
            src = str(overrides[name])
        else:
            tasks = builders[name]()
            src = f"deterministic_canonical_seed_{seed}"
        fp = compute_suite_fingerprint({name: tasks})
        result[name] = ExternalBenchmarkSuite(name=name, tasks=tasks, source=src, fingerprint=fp)
    return result


def evaluate_external_benchmarks(
    model: nn.Module,
    tokenizer: MathCharTokenizer,
    verifier: SandboxedMathVerifier,
    suites: dict[str, ExternalBenchmarkSuite] | None = None,
    n_per_suite: int = 24,
    seed: int = 9001,
    max_new_tokens: int | None = 48,
    library=None,
    sleep=None,
    use_conditioning: bool = False,
    use_derivations: bool = False,
    min_vsa_sim: float = 0.62,
) -> dict:
    """Evaluate a model across all external math benchmarks + OOD extrapolation suite."""
    active_suites = suites or build_external_benchmark_suite(n_per_suite=n_per_suite, seed=seed)
    evaluator = GodelSelfUpdater(tokenizer=tokenizer, verifier=verifier)

    suite_reports: dict[str, dict] = {}
    total_solved = 0
    total_count = 0
    ext_solved = 0
    ext_count = 0
    ood_acc = 0.0

    for name, suite in active_suites.items():
        rep: EvaluationReport = evaluator.evaluate_suite(
            model,
            suite.tasks,
            max_new_tokens=max_new_tokens,
            library=library,
            sleep=sleep,
            use_conditioning=use_conditioning,
            use_derivations=use_derivations,
            min_vsa_sim=min_vsa_sim,
        )
        rep_dict = asdict(rep)
        rep_dict["source"] = suite.source
        rep_dict["fingerprint"] = suite.fingerprint
        suite_reports[name] = rep_dict

        total_solved += rep.solved_count
        total_count += rep.total_count
        if name == "ood_extrapolation":
            ood_acc = rep.accuracy
        else:
            ext_solved += rep.solved_count
            ext_count += rep.total_count

    overall_fp = compute_suite_fingerprint({k: v.tasks for k, v in active_suites.items()})
    return {
        "overall_accuracy": round(total_solved / max(1, total_count), 4),
        "external_accuracy": round(ext_solved / max(1, ext_count), 4),
        "ood_accuracy": round(ood_acc, 4),
        "total_solved": total_solved,
        "total_count": total_count,
        "suite_fingerprint": overall_fp,
        "suites": suite_reports,
    }
