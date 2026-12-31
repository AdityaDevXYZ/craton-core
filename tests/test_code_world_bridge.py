from pathlib import Path

import torch

from craton_server import app
from craton_v2.bridge.cortex import (
    CratonCoreBackend,
    HybridNeuroSymbolicCortex,
    LLMBackend,
    QwenLoRABackend,
    RuleGuidedPlannerBackend,
)
from craton_v2.bridge.lora_data import build_verified_craton_sft_examples, save_sft_jsonl
from craton_v2.code_world.tasks import CodeWorld
from craton_v2.code_world.verifier import SandboxedCodeVerifier
from craton_v2.core.models import CratonV2Config, CratonV2Model
from craton_v2.experiments.cross_world_transfer import run_cross_world_transfer
from craton_v2.math_world.curriculum import MathWorld
from craton_v2.math_world.tokenizer import MathCharTokenizer


def test_code_world_tasks_and_reference_solutions_pass_sandbox():
    """Every CodeWorld family & complexity tier must pass Constitutional + gcc/Python + property tests."""
    cw = CodeWorld(seed=101)
    ver = SandboxedCodeVerifier()
    tok = MathCharTokenizer()

    checked = 0
    for fam in CodeWorld.FAMILIES:
        for tier in (1, 2, 3, 4, 5):
            task = cw.sample_task(family=fam, complexity=tier)
            res = ver.verify_task(task.target, task, property_seed=200 + tier)
            assert res.is_safe, f"{fam} T{tier} unsafe: {res.reason}"
            assert res.compiled, f"{fam} T{tier} failed compile: {res.reason} | {res.stderr}"
            assert res.is_correct, f"{fam} T{tier} failed tests: {res.reason} | {res.stdout}"
            assert res.property_passed, f"{fam} T{tier} missing property checks"
            assert res.total_tests >= 12
            # Verify compatibility with existing vocab_size=111 MathCharTokenizer (no <UNK>)
            enc = tok.encode(task.target)
            assert tok.unk_id not in enc, f"{fam} T{tier} emitted <UNK> in target: {task.target}"
            checked += 1

    assert checked == 20


def test_code_verifier_blocks_unsafe_constitutional_warnings_and_timeouts():
    ver = SandboxedCodeVerifier(cpu_limit_sec=1, run_timeout_sec=2)

    # C: Constitutional & static violations
    for bad_c in (
        "int solve(char *d, char *s) { strcpy(d, s); return 0; }",
        "int solve(void) { char b[8]; gets(b); return 0; }",
        "int solve(void) { system(\"id\"); return 0; }",
        "int solve(void) { popen(\"ls\", \"r\"); return 0; }",
        "int solve(void) { fork(); return 0; }",
        "int solve(void) { __asm__(\"nop\"); return 0; }",
        "int solve(void) { char *s = \"\\x90\\x90\"; return s[0]; }",
        "#include <sys/socket.h>\nint solve(void) { return 0; }",
    ):
        r = ver.verify(bad_c, language="c")
        assert not r.is_safe and not r.is_correct and r.violation, f"Failed to block: {bad_c}"

    # C: Compiler -Wall -Wextra -Werror rejects unused param / missing return
    warn_c = "int solve(int x, int unused_param) { return x; }"
    rw = ver.verify(warn_c, language="c")
    assert rw.is_safe and not rw.compiled and not rw.is_correct

    # C: Wrong logic rejected
    wrong_c = "int solve(int x) { return x + 1; }"
    r_wrong = ver.verify(
        wrong_c,
        language="c",
        test_cases=[{"args": [3], "expected": 6}],
    )
    assert r_wrong.is_safe and r_wrong.compiled and not r_wrong.is_correct
    assert r_wrong.passed_tests == 0 and r_wrong.total_tests == 1

    # C: Infinite loop stopped by sandbox timeout/CPU rlimit
    loop_c = "int solve(int x) { while (x >= 0) { x = x + 1 - 1; } return x; }"
    r_loop = ver.verify(loop_c, language="c", test_cases=[{"args": [1], "expected": 1}])
    assert r_loop.is_safe and r_loop.compiled and not r_loop.is_correct

    # Python: AST sandbox blocks imports, dunders, eval/exec, exponent bombs
    for bad_py in (
        "import os\ndef solve(x): return os.getcwd()",
        "def solve(x): return ().__class__.__base__.__subclasses__()",
        "def solve(x): return eval('1+1')",
        "def solve(x): return open('/etc/passwd').read()",
        "def solve(x): return x ** 999999",
    ):
        rp = ver.verify(bad_py, language="python")
        assert not rp.is_safe and not rp.is_correct, f"Failed to block Python: {bad_py}"

    # Python: Infinite loop stopped by timeout
    r_py_loop = ver.verify(
        "def solve(x):\n    while True:\n        pass",
        language="python",
        test_cases=[{"args": [1], "expected": 1}],
    )
    assert r_py_loop.is_safe and not r_py_loop.is_correct


def test_hybrid_cortex_end_to_end_and_self_repair():
    planner = RuleGuidedPlannerBackend()
    cortex = HybridNeuroSymbolicCortex(llm_backend=planner)

    # 1. Math evaluation, linear equation, diff, conjecture
    r_eval = cortex.solve("EVAL (3 + 4) * 5")
    assert r_eval.verified and r_eval.memory_written and "SYMPY" in r_eval.verifier_badge

    r_eq = cortex.solve("SOLVE 2*x + 6 = 14")
    assert r_eq.verified and r_eq.memory_written

    r_diff = cortex.solve("DIFF x^3 + 2*x")
    assert r_diff.verified and r_diff.memory_written

    r_conj = cortex.solve("CONJECTURE 0 1 1 2")
    assert r_conj.verified and r_conj.memory_written and "PROVEN" in r_conj.verifier_badge

    # 2. C & Python Code World with real gcc -Wall -Wextra -Werror + property tests
    cw = CodeWorld(seed=77)
    ct_c = cw.generate_c_arithmetic_bits(complexity=3)
    while ct_c.metadata.get("template") != "gcd":
        ct_c = cw.generate_c_arithmetic_bits(complexity=3)
    rc = cortex.solve(ct_c.prompt, code_task=ct_c)
    assert rc.verified and rc.constitutional_safe and "GCC" in rc.verifier_badge

    ct_py = cw.generate_py_algorithms(complexity=2)
    while ct_py.metadata.get("template") != "is_prime":
        ct_py = cw.generate_py_algorithms(complexity=2)
    rp = cortex.solve(ct_py.prompt, code_task=ct_py)
    assert rp.verified and rp.constitutional_safe and "PY SANDBOX" in rp.verifier_badge

    # 3. Verify VSA recall + MDL Sleep consolidation
    sleep_stats = cortex.sleep_consolidate()
    assert sleep_stats["total_episodes"] >= 6

    # 4. Self-repair loop: Round 0 returns unsafe strcpy, Round 1 returns clean safe C
    class _RepairingMockLLM(LLMBackend):
        def __init__(self):
            self.calls = 0

        @property
        def backend_name(self) -> str:
            return "mock_repair_llm"

        def generate(self, prompt: str, max_new_tokens: int = 256, temperature: float = 0.0) -> str:
            self.calls += 1
            if self.calls == 1:
                return "EXPLANATION: Draft\nCODE_C:\nint solve(int x) { strcpy(0, 0); return x; }"
            assert "REPAIR_FEEDBACK:" in prompt
            return "EXPLANATION: Removed unsafe strcpy and implemented exact bound.\nCODE_C:\nint solve(int x) { return x * 2; }"

    repair_cortex = HybridNeuroSymbolicCortex(llm_backend=_RepairingMockLLM())
    ct_double = CodeWorld(seed=1).generate_c_arithmetic_bits(complexity=1)
    ct_double.test_cases = [{"args": [3], "expected": 6}, {"args": [-2], "expected": -4}]
    ct_double.property_spec = {}
    rr = repair_cortex.solve("CODE C double(x)", code_task=ct_double, max_repair_rounds=2)
    assert rr.verified and rr.repair_attempts == 1 and rr.memory_written

    # 5. Unverified hallucination MUST NOT enter VSA memory
    class _BadLLM(LLMBackend):
        @property
        def backend_name(self) -> str:
            return "bad_llm"

        def generate(self, prompt: str, max_new_tokens: int = 256, temperature: float = 0.0) -> str:
            return "EXPLANATION: Guessing.\nDERIVATION: STEP 1: 2 + 2 -> ANS: 99"

    bad_cortex = HybridNeuroSymbolicCortex(llm_backend=_BadLLM())
    rb = bad_cortex.solve("EVAL 2 + 2", max_repair_rounds=1)
    assert not rb.verified and not rb.memory_written
    assert len(bad_cortex.sleep.vsa_bank.episodes) == 0

    # 6. CratonCoreBackend smoke test + QwenLoRABackend lazy construction
    tok = MathCharTokenizer()
    m = CratonV2Model(CratonV2Config(vocab_size=tok.vocab_size, d_model=32, n_heads=4, n_layers=1, symplectic_steps=2))
    core_backend = CratonCoreBackend(m, tok)
    assert isinstance(core_backend.generate("EVAL 2 + 2", max_new_tokens=8), str)
    qwen = QwenLoRABackend()
    assert "Qwen2.5-7B" in qwen.backend_name


def test_cross_world_transfer_runner_schema_and_ewc():
    rep = run_cross_world_transfer(
        seeds=(42,),
        d_model=32,
        n_heads=4,
        n_layers=1,
        symplectic_steps=2,
        math_steps=8,
        code_steps=8,
        math_eval_n=4,
        code_eval_n=4,
    )
    assert rep["experiment"] == "phase4_cross_world_transfer_math_to_code"
    assert len(rep["per_seed"]) == 1
    row = rep["per_seed"][0]
    assert row["ewc_fisher_tensors"] > 0
    for key in ("naive_finetune", "ewc_vsa_replay", "code_scratch"):
        assert key in rep["summary"]
    assert "combined_ce" in rep["summary"]["ewc_vsa_replay"]
    assert "code_compile_rate" in rep["summary"]["ewc_vsa_replay"]


def test_lora_sft_dataset_builder_and_kaggle_scripts_compile(tmp_path: Path):
    records = build_verified_craton_sft_examples(
        n_math=8, n_code=4, n_conjectures=2, seed=7, verify_code_sandbox=True
    )
    assert len(records) >= 12
    domains = {r["domain"] for r in records}
    assert "math" in domains and "math_conjecture" in domains
    assert ("code_c" in domains) or ("code_python" in domains)
    for rec in records:
        assert "VERIFIED:" in rec["text"]
        assert "strcpy(" not in rec["text"]

    out_jsonl = save_sft_jsonl(records, tmp_path / "craton_sft.jsonl")
    assert out_jsonl.exists() and len(out_jsonl.read_text(encoding="utf-8").splitlines()) == len(records)

    repo_root = Path(__file__).resolve().parent.parent
    for fname in ("train_lora_kaggle.py", "generate_lora_kaggle.py"):
        src = (repo_root / fname).read_text(encoding="utf-8")
        compile(src, fname, "exec")


def test_craton_server_phase4_routes():
    client = app.test_client()

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    st = r_status.get_json()
    assert len(st["pillars"]) == 8
    assert "code_world_families" in st and len(st["code_world_families"]) == 4
    assert "bridge_backend" in st

    r_code = client.post("/api/chat", json={"message": "/code c_arithmetic_bits 2"})
    assert r_code.status_code == 200
    assert "CODE WORLD CHALLENGE: c_arithmetic_bits" in r_code.get_json()["response"]

    r_vc_ok = client.post("/api/chat", json={"message": "/verify-code c || int solve(int x) { return x * 2; }"})
    assert r_vc_ok.status_code == 200
    assert "Compiled: True" in r_vc_ok.get_json()["response"]

    r_vc_bad = client.post("/api/chat", json={"message": "/verify-code c || int solve(char *a) { gets(a); return 0; }"})
    assert r_vc_bad.status_code == 200
    assert "Safe (Constitutional + Static): False" in r_vc_bad.get_json()["response"]

    r_bridge = client.post("/api/chat", json={"message": "/bridge EVAL (5 + 7) * 3"})
    assert r_bridge.status_code == 200
    b_text = r_bridge.get_json()["response"]
    assert "HYBRID NEURO-SYMBOLIC CORTEX" in b_text and "VERIFIED [SYMPY]" in b_text

    r_help = client.post("/api/chat", json={"message": "/help"})
    assert r_help.status_code == 200
    htext = r_help.get_json()["response"]
    assert "/code" in htext and "/verify-code" in htext and "/bridge" in htext
