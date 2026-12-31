from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import glob
import os
import re
from typing import Any

import sympy as sp
import torch

from craton_v2.code_world.tasks import CodeTask, CodeWorld
from craton_v2.code_world.verifier import CodeVerificationResult, SandboxedCodeVerifier
from craton_v2.math_world.conjecture import AlgebraicOperator, ConjectureEngine
from craton_v2.math_world.evolution import GodelSelfUpdater
from craton_v2.math_world.sleep import WakeSleepConsolidator
from craton_v2.math_world.tokenizer import MathCharTokenizer
from craton_v2.math_world.verifier import SandboxedMathVerifier
from validator import ConstitutionalValidator


@dataclass
class BridgeResponse:
    query: str
    domain: str
    verified: bool
    constitutional_safe: bool
    backend: str
    explanation: str
    artifact: str
    proof_trace: str
    verifier_badge: str
    verifier_report: dict[str, Any] = field(default_factory=dict)
    vsa_hits: list[dict[str, Any]] = field(default_factory=list)
    active_lemmas: list[str] = field(default_factory=list)
    repair_attempts: int = 0
    memory_written: bool = False

    def format_text(self) -> str:
        lines = [
            f"[HYBRID NEURO-SYMBOLIC CORTEX | domain={self.domain} | backend={self.backend}]",
            f"Status: {self.verifier_badge} (safe={self.constitutional_safe}, repairs={self.repair_attempts}, memory_written={self.memory_written})",
            f"Explanation: {self.explanation}",
        ]
        if self.artifact:
            lines.append(f"Artifact:\n{self.artifact}")
        if self.proof_trace:
            lines.append(f"Proof Trace: {self.proof_trace}")
        if self.vsa_hits:
            top = self.vsa_hits[0]
            lines.append(f"VSA Recall: {top.get('problem', '')[:64]} => {top.get('solution', '')[:48]} (sim={top.get('similarity', 0.0):.2f})")
        if self.active_lemmas:
            lines.append(f"Active MDL Lemmas: {', '.join(self.active_lemmas[:4])}")
        return "\n".join(lines)


class LLMBackend(ABC):
    """Pluggable neural intuition backend for the Hybrid Neuro-Symbolic Cortex."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def generate(self, prompt: str, max_new_tokens: int = 256, temperature: float = 0.0) -> str:
        raise NotImplementedError


class QwenLoRABackend(LLMBackend):
    """Production Qwen2.5-7B 4-bit QLoRA backend matching train_lora_kaggle.py.

    Lazily imports transformers/peft/bitsandbytes so CPU-only environments stay lean.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-7B",
        adapter_path: str | None = None,
        device_map: str | dict[str, int] = "auto",
    ):
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.device_map = device_map
        self._model = None
        self._tokenizer = None

    @property
    def backend_name(self) -> str:
        return f"qwen2.5-7b-qlora:{self.model_id}"

    def _resolve_adapter(self) -> str | None:
        if self.adapter_path and os.path.exists(self.adapter_path):
            return self.adapter_path
        if os.path.exists("/kaggle/working/craton_lora_adapter"):
            return "/kaggle/working/craton_lora_adapter"
        hits = glob.glob("/kaggle/input/**/craton_lora_adapter", recursive=True)
        return hits[0] if hits else None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError(
                "QwenLoRABackend requires optional Kaggle dependencies: "
                "pip install transformers peft bitsandbytes accelerate"
            ) from exc

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            quantization_config=bnb_config,
            device_map=self.device_map,
            torch_dtype=torch.float16,
        )
        adapter = self._resolve_adapter()
        self._model = PeftModel.from_pretrained(base, adapter) if adapter else base
        self._model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 256, temperature: float = 0.0) -> str:
        self.load()
        assert self._model is not None and self._tokenizer is not None
        device = next(self._model.parameters()).device
        inputs = self._tokenizer(prompt, return_tensors="pt").to(device)
        do_sample = temperature > 0.0
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        gen_tokens = out[0, inputs["input_ids"].shape[1] :]
        return self._tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()


class CratonCoreBackend(LLMBackend):
    """In-process Craton v2 non-Euclidean symplectic model backend (works on CPU or GPU)."""

    def __init__(self, model: torch.nn.Module, tokenizer: MathCharTokenizer, label: str = "craton_v2_core"):
        self.model = model
        self.tokenizer = tokenizer
        self._label = label

    @property
    def backend_name(self) -> str:
        return self._label

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 96, temperature: float = 0.0) -> str:
        self.model.eval()
        device = next(self.model.parameters()).device
        max_seq = getattr(getattr(self.model, "cfg", None), "max_seq_len", 224)
        max_p = max(16, max_seq - max_new_tokens - 2)
        p_ids = [self.tokenizer.bos_id] + self.tokenizer.encode(prompt)[-max_p:] + [self.tokenizer.ans_id]
        p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        gen = self.model.generate(
            p_t,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            eos_token_id=self.tokenizer.eos_id,
        )
        return self.tokenizer.decode(gen[0, len(p_ids) :].tolist(), skip_special=True).strip()


class RuleGuidedPlannerBackend(LLMBackend):
    """Transparent deterministic planner backend for local CI tests and offline grounded demos.

    Explicitly labeled `deterministic_planner` (never confused with Qwen2.5-7B). Emits structured
    natural-language explanation + verifiable artifact tags for the cortex verifier loop.
    """

    def __init__(self):
        self.math_verifier = SandboxedMathVerifier()
        self.code_world = CodeWorld(seed=42)

    @property
    def backend_name(self) -> str:
        return "deterministic_planner"

    def generate(self, prompt: str, max_new_tokens: int = 256, temperature: float = 0.0) -> str:
        # Extract the raw QUERY section if wrapped in the cortex prompt template
        m_q = re.search(
            r"QUERY:\s*(.+?)(?:\n(?:SIGNATURE|VSA_MEMORY|MDL_LEMMAS|CONSTRAINTS|REPAIR_FEEDBACK):|\Z)",
            prompt,
            re.DOTALL,
        )
        query = m_q.group(1).strip() if m_q else prompt.strip()

        # Check equation solve requests
        m_eq = re.search(r"SOLVE\s+([^=\n]+)=\s*([^?\n]+)", query, re.IGNORECASE)
        if m_eq:
            lhs_s, rhs_s = m_eq.group(1).strip(), m_eq.group(2).strip()
            lhs, _ = self.math_verifier.parse_safe_expr(lhs_s)
            rhs, _ = self.math_verifier.parse_safe_expr(rhs_s)
            if lhs is not None and rhs is not None:
                x = sp.Symbol("x")
                sols = sp.solve(sp.Eq(lhs, rhs), x)
                if sols:
                    ans = str(sols[0])
                    return (
                        f"EXPLANATION: Subtract the right-hand side from the left-hand side and isolate x symbolically.\n"
                        f"DERIVATION: STEP 1: ({lhs_s}) - ({rhs_s}) = 0 -> STEP 2: x = {ans} -> ANS: {ans}"
                    )

        # Check differentiation requests
        m_diff = re.search(r"(?:DIFF|differentiate)\s+(.+?)(?:\s+wrt\s+x|\s*$)", query, re.IGNORECASE)
        if m_diff:
            expr_s = m_diff.group(1).strip()
            expr, _ = self.math_verifier.parse_safe_expr(expr_s)
            if expr is not None:
                deriv = str(sp.expand(sp.diff(expr, sp.Symbol("x")))).replace("**", "^")
                return (
                    f"EXPLANATION: Apply linearity and the power rule term-by-term to differentiate {expr_s} with respect to x.\n"
                    f"DERIVATION: STEP 1: {deriv} -> ANS: {deriv}"
                )

        # Check arithmetic / algebraic evaluation
        m_eval = re.search(r"(?:EVAL|evaluate|compute)\s+(.+)", query, re.IGNORECASE)
        if m_eval:
            expr_s = m_eval.group(1).strip().rstrip("?.")
            expr, _ = self.math_verifier.parse_safe_expr(expr_s)
            if expr is not None:
                val = str(sp.simplify(expr)).replace("**", "^")
                return (
                    f"EXPLANATION: Parse the expression AST safely and simplify using exact rational/symbolic algebra.\n"
                    f"DERIVATION: STEP 1: {expr_s} -> ANS: {val}"
                )

        # Check conjecture requests: CONJECTURE c1 c2 c3 c4
        m_conj = re.search(r"CONJECTURE\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)", query, re.IGNORECASE)
        if m_conj:
            c1, c2, c3, c4 = m_conj.groups()
            return (
                f"EXPLANATION: Instantiate custom binary operator g(u,v) and run finite counterexample search plus SymPy proof checks.\n"
                f"CONJECTURE: {c1} {c2} {c3} {c4}"
            )

        # Check C code requests
        q_low = query.lower()
        if "code c" in q_low or "in c" in q_low or "c function" in q_low:
            if "gcd" in q_low:
                t = self.code_world.generate_c_arithmetic_bits(complexity=3)
                while t.metadata.get("template") != "gcd":
                    t = self.code_world.generate_c_arithmetic_bits(complexity=3)
                return f"EXPLANATION: {t.explanation}\nCODE_C:\n{t.target}"
            if "popcount" in q_low:
                t = self.code_world.generate_c_arithmetic_bits(complexity=4)
                while t.metadata.get("template") != "popcount":
                    t = self.code_world.generate_c_arithmetic_bits(complexity=4)
                return f"EXPLANATION: {t.explanation}\nCODE_C:\n{t.target}"
            if "clamp" in q_low:
                m_c = re.search(r"clamp[^0-9-]*(-?\d+)\s*,\s*(-?\d+)", q_low)
                lo, hi = (int(m_c.group(1)), int(m_c.group(2))) if m_c else (0, 10)
                return (
                    f"EXPLANATION: Guard lower bound {lo} and upper bound {hi} cleanly with no overflow risk.\n"
                    f"CODE_C:\nint solve(int x) {{ if (x < {lo}) return {lo}; if (x > {hi}) return {hi}; return x; }}"
                )
            if "array_sum" in q_low or "sum array" in q_low:
                return (
                    "EXPLANATION: Guard NULL pointer and non-positive length before accumulating elements.\n"
                    "CODE_C:\nint solve(const int *a, int n) { if (a == 0 || n <= 0) return 0; int s = 0; for (int i = 0; i < n; i++) s += a[i]; return s; }"
                )
            return (
                "EXPLANATION: Provide a safe C11 function satisfying -Wall -Wextra -Werror with no forbidden calls.\n"
                "CODE_C:\nint solve(int x) { return x; }"
            )

        # Check Python code requests
        if "code py" in q_low or "in python" in q_low or "python function" in q_low:
            if "prime" in q_low:
                return (
                    "EXPLANATION: Check edge cases (<2, 2, even) then test odd divisors up to sqrt(n).\n"
                    "CODE_PY:\ndef solve(n):\n    if n < 2:\n        return False\n    if n == 2:\n        return True\n    if n % 2 == 0:\n        return False\n    d = 3\n    while d * d <= n:\n        if n % d == 0:\n            return False\n        d += 2\n    return True"
                )
            if "gcd" in q_low:
                return (
                    "EXPLANATION: Compute non-negative Euclidean GCD iteratively.\n"
                    "CODE_PY:\ndef solve(a, b):\n    x = abs(a)\n    y = abs(b)\n    while y != 0:\n        x, y = y, x % y\n    return x"
                )
            if "kadane" in q_low or "max_subarray" in q_low:
                return (
                    "EXPLANATION: Run Kadane's linear-time dynamic program over the sequence.\n"
                    "CODE_PY:\ndef solve(nums):\n    if not nums:\n        return 0\n    best = nums[0]\n    cur = nums[0]\n    for v in nums[1:]:\n        cur = v if v > cur + v else cur + v\n        if cur > best:\n            best = cur\n    return best"
                )
            return (
                "EXPLANATION: Return a pure, AST-safe Python function.\n"
                "CODE_PY:\ndef solve(x):\n    return x"
            )

        # Fallback: try direct expression parse
        expr, _ = self.math_verifier.parse_safe_expr(query)
        if expr is not None:
            val = str(sp.simplify(expr)).replace("**", "^")
            return (
                f"EXPLANATION: Safely parsed expression and simplified symbolically.\n"
                f"DERIVATION: STEP 1: {query} -> ANS: {val}"
            )

        return "EXPLANATION: Unable to produce a verifiable symbolic or code artifact for this query.\nARTIFACT: NONE"


def _extract_block(text: str, key: str) -> str:
    m = re.search(rf"{key}:\s*(.+?)(?:\n(?:EXPLANATION|DERIVATION|CODE_C|CODE_PY|CONJECTURE|ARTIFACT):|\Z)", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _strip_code_fences(src: str) -> str:
    s = src.strip()
    m = re.match(r"^```(?:c|python|py)?\s*\n(.*?)```$", s, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else s


class HybridNeuroSymbolicCortex:
    """Bridges a neural language backbone (Qwen2.5-7B QLoRA or CratonV2Model) with Craton's
    grounded verification, memory, MDL abstraction, and Gödel proof-gate modules.
    """

    def __init__(
        self,
        llm_backend: LLMBackend,
        *,
        math_verifier: SandboxedMathVerifier | None = None,
        code_verifier: SandboxedCodeVerifier | None = None,
        conjecture_engine: ConjectureEngine | None = None,
        sleep: WakeSleepConsolidator | None = None,
        godel_updater: GodelSelfUpdater | None = None,
        constitutional_validator: ConstitutionalValidator | None = None,
    ):
        self.llm = llm_backend
        self.math_verifier = math_verifier or SandboxedMathVerifier()
        self.code_verifier = code_verifier or SandboxedCodeVerifier()
        self.conjecture_engine = conjecture_engine or ConjectureEngine(seed=42)
        self.sleep = sleep or WakeSleepConsolidator(vsa_dim=256, ewc_weight=10.0)
        self.godel = godel_updater
        self.constitution = constitutional_validator or ConstitutionalValidator()
        self.audit_log: list[dict[str, Any]] = []

    def route_domain(self, query: str) -> str:
        q = query.strip()
        ql = q.lower()
        if ql.startswith("conjecture ") or "conjecture " in ql:
            return "math_conjecture"
        if ql.startswith("code c") or " in c" in ql or "c function" in ql or "c11" in ql:
            return "code_c"
        if ql.startswith("code py") or " in python" in ql or "python function" in ql:
            return "code_py"
        if ql.startswith("solve ") and "=" in q:
            return "math_equation"
        if ql.startswith("diff ") or "differentiate " in ql:
            return "math_diff"
        if ql.startswith("eval ") or "evaluate " in ql or re.search(r"[\dxy]\s*[\+\-\*/\^]\s*[\dxy]", ql):
            return "math_eval"
        return "general"

    def _build_prompt(
        self,
        query: str,
        domain: str,
        vsa_hits: list[dict[str, Any]],
        repair_feedback: str = "",
        code_task: CodeTask | None = None,
    ) -> str:
        ctx_lines = [
            f"- {h.get('problem', '')[:80]} => {h.get('solution', '')[:80]} (sim={h.get('similarity', 0.0):.2f})"
            for h in vsa_hits[:2]
        ]
        lemmas = [f"{l.macro_token}={l.pattern}" for l in self.sleep.library.lemmas[:4]]
        lines = [
            "<|USER|>",
            f"DOMAIN: {domain}",
            f"QUERY: {query}",
        ]
        if code_task is not None:
            lines.append(f"SIGNATURE: {code_task.signature}")
        if ctx_lines:
            lines.append("VSA_MEMORY:\n" + "\n".join(ctx_lines))
        if lemmas:
            lines.append("MDL_LEMMAS: " + " ; ".join(lemmas))
        lines.append(
            "CONSTRAINTS: Respond with EXPLANATION: followed by DERIVATION: (math), "
            "CONJECTURE: c1 c2 c3 c4, CODE_C:, or CODE_PY:. Zero unsafe calls (no strcpy/gets/system/imports)."
        )
        if repair_feedback:
            lines.append(f"REPAIR_FEEDBACK: Previous draft failed verification: {repair_feedback}. Fix it completely.")
        lines.append("<|ASSISTANT|>")
        return "\n".join(lines)

    def _compute_math_ground_truth(self, query: str, domain: str) -> tuple[str | None, str, dict[str, Any]]:
        if domain == "math_equation":
            m = re.search(r"SOLVE\s+([^=]+)=\s*(.+)", query, re.IGNORECASE)
            if m:
                lhs_s, rhs_s = m.group(1).strip(), m.group(2).strip()
                lhs, _ = self.math_verifier.parse_safe_expr(lhs_s)
                rhs, _ = self.math_verifier.parse_safe_expr(rhs_s)
                if lhs is not None and rhs is not None:
                    sols = sp.solve(sp.Eq(lhs, rhs), sp.Symbol("x"))
                    if sols:
                        return str(sols[0]), "equation", {"lhs": lhs_s, "rhs": rhs_s, "var": "x"}
        if domain == "math_diff":
            m = re.search(r"(?:DIFF|differentiate)\s+(.+?)(?:\s+wrt\s+x|\s*$)", query, re.IGNORECASE)
            if m:
                expr, _ = self.math_verifier.parse_safe_expr(m.group(1).strip())
                if expr is not None:
                    return str(sp.diff(expr, sp.Symbol("x"))), "symbolic", {}
        if domain == "math_eval":
            cleaned = re.sub(r"^(?:EVAL|evaluate|compute)\s+", "", query, flags=re.IGNORECASE).strip().rstrip("?.")
            expr, _ = self.math_verifier.parse_safe_expr(cleaned)
            if expr is not None:
                return str(sp.simplify(expr)), "symbolic", {}
        return None, "symbolic", {}

    def solve(
        self,
        query: str,
        *,
        domain: str | None = None,
        code_task: CodeTask | None = None,
        expected_math_target: str | None = None,
        math_mode: str | None = None,
        math_metadata: dict[str, Any] | None = None,
        max_repair_rounds: int = 2,
        record_memory: bool = True,
    ) -> BridgeResponse:
        if code_task is not None:
            active_domain = "code_c" if code_task.language == "c" else "code_py"
        else:
            active_domain = domain or self.route_domain(query)

        vsa_hits = self.sleep.vsa_bank.retrieve(query, top_k=2) if self.sleep.vsa_bank.episodes else []
        active_lemmas = [l.macro_token for l in self.sleep.library.lemmas[:4]]
        repair_feedback = ""

        # Compute symbolic ground truth reference if math target not explicitly supplied
        auto_target, auto_mode, auto_meta = (
            (expected_math_target, math_mode or "symbolic", math_metadata or {})
            if expected_math_target is not None
            else self._compute_math_ground_truth(query, active_domain)
        )

        last_response: BridgeResponse | None = None
        attempts = 0
        for round_idx in range(max(1, max_repair_rounds + 1)):
            attempts = round_idx
            prompt = self._build_prompt(query, active_domain, vsa_hits, repair_feedback=repair_feedback, code_task=code_task)
            raw_out = self.llm.generate(prompt)
            explanation = _extract_block(raw_out, "EXPLANATION") or raw_out.splitlines()[0].strip() if raw_out else ""

            const_ok, const_msg = self.constitution.validate(raw_out)
            if not const_ok:
                repair_feedback = const_msg
                last_response = BridgeResponse(
                    query=query,
                    domain=active_domain,
                    verified=False,
                    constitutional_safe=False,
                    backend=self.llm.backend_name,
                    explanation=explanation,
                    artifact="",
                    proof_trace="",
                    verifier_badge="REJECTED [CONSTITUTIONAL FIREWALL]",
                    verifier_report={"violation": const_msg},
                    vsa_hits=vsa_hits,
                    active_lemmas=active_lemmas,
                    repair_attempts=round_idx,
                    memory_written=False,
                )
                continue

            # Dispatch domain verifier
            if active_domain == "math_conjecture":
                conj_block = _extract_block(raw_out, "CONJECTURE") or query
                nums = re.findall(r"-?\d+", conj_block)
                if len(nums) >= 4:
                    c1, c2, c3, c4 = (int(x) for x in nums[:4])
                    op = AlgebraicOperator(c1, c2, c3, c4)
                    outcomes = self.conjecture_engine.discover_laws(op)
                    proven = [o for o in outcomes if o.status == "PROVEN"]
                    trace = "; ".join(f"{o.law_name}:{o.status}" for o in outcomes)
                    resp = BridgeResponse(
                        query=query,
                        domain=active_domain,
                        verified=True,
                        constitutional_safe=True,
                        backend=self.llm.backend_name,
                        explanation=explanation or f"Discovered {len(proven)}/{len(outcomes)} SymPy-proven laws for {op.signature()}.",
                        artifact=op.signature(),
                        proof_trace=trace,
                        verifier_badge=f"VERIFIED [SYMPY CONJECTURE: {len(proven)}/{len(outcomes)} PROVEN]",
                        verifier_report={"proven_count": len(proven), "outcomes": [o.law_name + ":" + o.status for o in outcomes]},
                        vsa_hits=vsa_hits,
                        active_lemmas=active_lemmas,
                        repair_attempts=round_idx,
                    )
                    if record_memory:
                        self.sleep.record_wake_win(query, op.signature(), "custom_game", 2, derivation=trace)
                        resp.memory_written = True
                    self.audit_log.append({"query": query, "domain": active_domain, "verified": True, "repairs": round_idx})
                    return resp
                repair_feedback = "CONJECTURE requires 4 integer operator coefficients c1 c2 c3 c4."
                last_response = BridgeResponse(
                    query=query,
                    domain=active_domain,
                    verified=False,
                    constitutional_safe=True,
                    backend=self.llm.backend_name,
                    explanation=explanation,
                    artifact=conj_block,
                    proof_trace="",
                    verifier_badge="REJECTED [CONJECTURE PARSE]",
                    verifier_report={"reason": repair_feedback},
                    vsa_hits=vsa_hits,
                    active_lemmas=active_lemmas,
                    repair_attempts=round_idx,
                )
                continue

            if active_domain in ("code_c", "code_py"):
                lang = "c" if active_domain == "code_c" else "python"
                tag = "CODE_C" if lang == "c" else "CODE_PY"
                code_art = _strip_code_fences(_extract_block(raw_out, tag) or raw_out)
                if code_task is not None:
                    vres: CodeVerificationResult = self.code_verifier.verify_task(code_art, code_task)
                else:
                    vres = self.code_verifier.verify(
                        code_art,
                        language=lang,
                        function_name="solve",
                        signature="int solve(int x)" if lang == "c" else "def solve(x)",
                    )
                badge = (
                    f"VERIFIED [{'GCC -Wall -Wextra -Werror' if lang == 'c' else 'PY SANDBOX'}"
                    + (" + PROPERTY TESTS]" if vres.property_passed else "]")
                    if vres.is_correct
                    else f"REJECTED [{'CONSTITUTION/STATIC' if not vres.is_safe else 'COMPILER/TESTS'}]"
                )
                resp = BridgeResponse(
                    query=query,
                    domain=active_domain,
                    verified=vres.is_correct,
                    constitutional_safe=vres.is_safe,
                    backend=self.llm.backend_name,
                    explanation=explanation,
                    artifact=code_art,
                    proof_trace=f"compiled={vres.compiled} tests={vres.passed_tests}/{vres.total_tests} prop={vres.property_passed} {vres.reason}",
                    verifier_badge=badge,
                    verifier_report={
                        "is_safe": vres.is_safe,
                        "compiled": vres.compiled,
                        "passed_tests": vres.passed_tests,
                        "total_tests": vres.total_tests,
                        "property_passed": vres.property_passed,
                        "score": vres.score,
                        "reason": vres.reason,
                        "stderr": vres.stderr,
                    },
                    vsa_hits=vsa_hits,
                    active_lemmas=active_lemmas,
                    repair_attempts=round_idx,
                )
                if vres.is_correct:
                    if record_memory:
                        fam = code_task.family if code_task else active_domain
                        comp = code_task.complexity if code_task else 1
                        self.sleep.record_wake_win(query, code_art, fam, comp)
                        resp.memory_written = True
                    self.audit_log.append({"query": query, "domain": active_domain, "verified": True, "repairs": round_idx})
                    return resp
                repair_feedback = f"{vres.reason} {vres.stderr}".strip()[:300]
                last_response = resp
                continue

            # Math domains
            deriv_art = _extract_block(raw_out, "DERIVATION") or raw_out.strip()
            if auto_target is not None:
                if "STEP " in deriv_art or "->" in deriv_art:
                    dres = self.math_verifier.verify_derivation(
                        query,
                        deriv_art,
                        auto_target,
                        mode=auto_mode,
                        metadata=auto_meta,
                        library=self.sleep.library,
                    )
                    ok = bool(dres.is_valid and dres.final_correct and dres.first_error_step is None)
                    reason = dres.reason
                    trace = f"valid_steps={dres.valid_steps}/{dres.total_steps} reward={dres.step_reward} {dres.reason}"
                    vrep = {
                        "valid_steps": dres.valid_steps,
                        "total_steps": dres.total_steps,
                        "step_reward": dres.step_reward,
                        "final_correct": dres.final_correct,
                        "first_error_step": dres.first_error_step,
                        "reason": dres.reason,
                    }
                else:
                    vr = self.math_verifier.verify(
                        deriv_art, auto_target, mode=auto_mode, metadata=auto_meta, library=self.sleep.library
                    )
                    ok = vr.is_correct
                    reason = vr.reason
                    trace = f"normalized_pred={vr.normalized_pred} vs target={vr.normalized_target} ({vr.reason})"
                    vrep = {"is_valid": vr.is_valid, "is_correct": vr.is_correct, "reason": vr.reason}

                resp = BridgeResponse(
                    query=query,
                    domain=active_domain,
                    verified=ok,
                    constitutional_safe=True,
                    backend=self.llm.backend_name,
                    explanation=explanation,
                    artifact=deriv_art,
                    proof_trace=trace,
                    verifier_badge="VERIFIED [SYMPY]" if ok else "REJECTED [SYMPY]",
                    verifier_report=vrep,
                    vsa_hits=vsa_hits,
                    active_lemmas=active_lemmas,
                    repair_attempts=round_idx,
                )
                if ok:
                    if record_memory:
                        self.sleep.record_wake_win(query, auto_target, active_domain, 2, derivation=deriv_art)
                        resp.memory_written = True
                    self.audit_log.append({"query": query, "domain": active_domain, "verified": True, "repairs": round_idx})
                    return resp
                repair_feedback = reason[:240]
                last_response = resp
                continue

            # General unverified natural-language query — explicitly labeled unverified
            resp = BridgeResponse(
                query=query,
                domain=active_domain,
                verified=False,
                constitutional_safe=True,
                backend=self.llm.backend_name,
                explanation=explanation or raw_out,
                artifact=raw_out,
                proof_trace="No formal verifier target matched.",
                verifier_badge="UNVERIFIED [NATURAL LANGUAGE]",
                verifier_report={"note": "Only verified symbolic/compiler proofs enter EpisodicVSABank."},
                vsa_hits=vsa_hits,
                active_lemmas=active_lemmas,
                repair_attempts=round_idx,
                memory_written=False,
            )
            self.audit_log.append({"query": query, "domain": active_domain, "verified": False, "repairs": round_idx})
            return resp

        assert last_response is not None
        self.audit_log.append({"query": query, "domain": active_domain, "verified": False, "repairs": attempts})
        return last_response

    def sleep_consolidate(self) -> dict[str, Any]:
        """Distill MDL lemmas across verified Math + Code traces stored in EpisodicVSABank."""
        return self.sleep.sleep_cycle(model=None, anchor_batches=None)

    def evaluate_mixed_suite(
        self,
        math_tasks: list,
        code_tasks: list[CodeTask],
        max_repair_rounds: int = 1,
    ) -> dict[str, Any]:
        """Evaluate the hybrid cortex end-to-end across both Math World and Code World."""
        math_ok = 0
        for mt in math_tasks:
            res = self.solve(
                mt.prompt,
                expected_math_target=mt.target,
                math_mode=mt.verify_mode,
                math_metadata=mt.metadata,
                max_repair_rounds=max_repair_rounds,
            )
            if res.verified:
                math_ok += 1

        code_ok = 0
        code_safe = 0
        for ct in code_tasks:
            res = self.solve(ct.prompt, code_task=ct, max_repair_rounds=max_repair_rounds)
            if res.constitutional_safe:
                code_safe += 1
            if res.verified:
                code_ok += 1

        total = len(math_tasks) + len(code_tasks)
        return {
            "backend": self.llm.backend_name,
            "math_verified": math_ok,
            "math_total": len(math_tasks),
            "math_accuracy": round(math_ok / max(1, len(math_tasks)), 4),
            "code_verified": code_ok,
            "code_total": len(code_tasks),
            "code_accuracy": round(code_ok / max(1, len(code_tasks)), 4),
            "code_safe_rate": round(code_safe / max(1, len(code_tasks)), 4),
            "combined_accuracy": round((math_ok + code_ok) / max(1, total), 4),
            "vsa_episodes": len(self.sleep.vsa_bank.episodes),
            "mdl_lemmas": len(self.sleep.library.lemmas),
        }
