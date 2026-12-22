import torch
from craton_v2.core.models import CratonV2Config, CratonV2Model, VanillaTransformerBaseline
from craton_v2.math_world.tokenizer import MathCharTokenizer
from craton_v2.math_world.verifier import SandboxedMathVerifier
from craton_v2.math_world.curriculum import MathWorld, OpenEndedMathCurriculum
from craton_v2.math_world.sleep import WakeSleepConsolidator
from craton_v2.math_world.evolution import GodelSelfUpdater, LawGenome


def test_sandboxed_verifier_security_and_math():
    v = SandboxedMathVerifier()

    # Security: block code injection
    bad = v.verify("__import__('os').system('ls')", "0")
    assert not bad.is_valid and not bad.is_correct

    bad_attr = v.verify("x.__class__.__mro__", "0")
    assert not bad_attr.is_valid and not bad_attr.is_correct

    bad_dos = v.verify("9^9^9", "0")
    assert not bad_dos.is_valid and not bad_dos.is_correct

    bad_huge_pow = v.verify("(x + 1)^99999", "0")
    assert not bad_huge_pow.is_valid and not bad_huge_pow.is_correct

    # Algebraic equivalence
    eq_res = v.verify("(x + 1)^2", "x**2 + 2*x + 1", mode="symbolic")
    assert eq_res.is_valid and eq_res.is_correct

    # Equation solving verification
    sol_res = v.verify("x = 4", "4", mode="equation", metadata={"lhs": "3*x + 2", "rhs": "14", "var": "x"})
    assert sol_res.is_valid and sol_res.is_correct

    # Modular congruence
    mod_res = v.verify("18", "4", mode="modular", metadata={"modulus": 7})
    assert mod_res.is_valid and mod_res.is_correct


def test_wake_sleep_mdl_compression_and_ewc():
    sleep = WakeSleepConsolidator(vsa_dim=128, ewc_weight=10.0)
    for i in range(4):
        sleep.record_wake_win(f"EVAL (({i} + 1) * (2 + 3))", str((i + 1) * 5), "arith_tree", 2)
    stats = sleep.sleep_cycle()
    assert stats["total_episodes"] == 4
    assert stats["total_lemmas"] >= 1
    assert stats["total_mdl_savings_bits"] > 0.0
    replay = sleep.sample_replay(k=2, query_prompt="EVAL ((1 + 1) * (2 + 3))", seed=42)
    assert len(replay) == 2


def test_godel_proof_gate_rollback_and_models():
    tok = MathCharTokenizer()
    ver = SandboxedMathVerifier()
    world = MathWorld(seed=7)
    tasks = [world.generate_arith_tree(1) for _ in range(4)]

    cfg = CratonV2Config(vocab_size=tok.vocab_size, d_model=32, n_heads=4, n_layers=1, max_seq_len=64)
    model = CratonV2Model(cfg)
    baseline = VanillaTransformerBaseline(cfg)
    assert model.count_parameters() > 0 and baseline.count_parameters() > 0

    updater = GodelSelfUpdater(tok, ver)
    ok1, _ = updater.try_promote(model, LawGenome(), tasks)
    assert ok1

    # Corrupt model weights dramatically -> proof gate should reject & restore incumbent
    with torch.no_grad():
        for p in model.parameters():
            p.add_(50.0)
    ok2, _ = updater.try_promote(model, LawGenome(), tasks)
    assert not ok2
    assert torch.allclose(model.token_emb.weight, updater.incumbent_state["token_emb.weight"])


def test_curriculum_compression_progress():
    world = MathWorld(seed=11)
    curr = OpenEndedMathCurriculum(world, max_complexity=4)
    dc = curr.record_outcome("arith_tree", 1, solved=True, loss_after=1.2)
    assert dc > 0.0
    batch = curr.sample_frontier_batch(6)
    assert len(batch) == 6

    v = SandboxedMathVerifier()
    chain = world.generate_modular_chain(complexity=3, modulus=5)
    assert chain.prompt.startswith("Z5 :")
    res = v.verify(chain.target, chain.target, mode=chain.verify_mode, metadata=chain.metadata)
    assert res.is_correct
