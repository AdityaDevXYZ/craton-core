import torch
from craton_v2.core.models import CratonV2Config, CratonV2Model, VanillaTransformerBaseline
from craton_v2.math_world.tokenizer import MathCharTokenizer
from craton_v2.math_world.verifier import SandboxedMathVerifier
from craton_v2.math_world.curriculum import MathWorld, OpenEndedMathCurriculum
from craton_v2.math_world.sleep import WakeSleepConsolidator
from craton_v2.math_world.evolution import GodelSelfUpdater, LawGenome
from craton_v2.math_world.conjecture import ConjectureEngine, AlgebraicOperator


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


def test_phase2_macro_tokens_and_bidirectional_sleep():
    tok = MathCharTokenizer()
    assert tok.vocab_size == 111
    sample = "CTX EVAL <M0> + <M1> | ANS: <M0>"
    ids = tok.encode(sample)
    # Each <Mk> is encoded as a single atomic token ID in the macro range (95..110)
    assert tok.stoi[tok.macro_token(0)] in ids
    assert tok.stoi[tok.macro_token(1)] in ids
    assert tok.decode(ids, skip_special=True) == sample

    sleep = WakeSleepConsolidator(vsa_dim=128, ewc_weight=10.0)
    for k in range(1, 5):
        p = f"EVAL (({k} + 2) * (3 + 4)) + ({k} + 2)"
        sleep.record_wake_win(p, str((k + 2) * 8), "arith_tree", 2, derivation=f"STEP 1: ({k}+2)*7 + ({k}+2) -> ANS: {(k+2)*8}")
    sleep.sleep_cycle()
    assert len(sleep.library.lemmas) >= 1
    assert sleep.library.lemmas[0].macro_token.startswith("<M")

    # Compress an expression using discovered lemmas, expand back, and verify equivalence
    raw_expr = "((5 + 2) * (3 + 4)) + (5 + 2)"
    compressed, used = sleep.library.compress_expression(raw_expr, min_pattern_size=5)
    assert len(used) >= 1 and "<M" in compressed
    expanded = sleep.library.expand_macros(compressed)
    v = SandboxedMathVerifier()
    ver_cmp = v.verify(compressed, "56", mode="symbolic", library=sleep.library)
    assert ver_cmp.is_valid and ver_cmp.is_correct
    ver_exp = v.verify(expanded, raw_expr, mode="symbolic")
    assert ver_exp.is_valid and ver_exp.is_correct

    # Conditioned prompt preserves the prompt (possibly macro-compressed) and excludes exact self-match in CTX
    exact_prompt = "EVAL ((1 + 2) * (3 + 4)) + (1 + 2)"
    cond = sleep.format_conditioned_prompt(exact_prompt, use_macros=True, use_vsa=True, min_vsa_sim=0.05, exclude_exact=True)
    assert f"{exact_prompt} =>" not in cond
    assert "CTX " in cond and "LIB " in cond
    tail_expr = cond.split("|")[-1].strip().removeprefix("EVAL").strip()
    assert v.verify(tail_expr, "24", mode="symbolic", library=sleep.library).is_correct


def test_phase2_step_by_step_derivation_verifier():
    v = SandboxedMathVerifier()
    world = MathWorld(seed=23)

    # All generated tasks from MathWorld carry valid step-by-step derivations
    for fam in ("arith_tree", "modular_ring", "linear_eq", "symbolic_calc", "tropical_dp"):
        task = world.sample_task(family=fam, complexity=2)
        assert task.derivation, f"Missing derivation for {fam}"
        dres = v.verify_derivation(task.prompt, task.derivation, task.target, mode=task.verify_mode, metadata=task.metadata)
        assert dres.is_valid and dres.final_correct, f"Failed {fam} derivation: {dres}"
        assert dres.step_reward == 1.0

    # Faulty intermediate step is caught while partial reward < 1.0
    bad_arith = v.verify_derivation(
        "EVAL (3 + 4) * 2",
        "STEP 1: 8 * 2 -> ANS: 14",
        "14",
        mode="symbolic",
    )
    assert not bad_arith.is_valid
    assert bad_arith.final_correct
    assert bad_arith.first_error_step == 1
    assert 0.0 < bad_arith.step_reward < 1.0

    # Tautology equation step (0 = 0) must be rejected
    taut = v.verify_derivation(
        "SOLVE 3*x + 2 = 14",
        "STEP 1: 0 = 0 -> ANS: x = 4",
        "4",
        mode="equation",
        metadata={"lhs": "3*x + 2", "rhs": "14", "var": "x"},
    )
    assert not taut.is_valid
    assert taut.first_error_step == 1


def test_phase2_conjecture_engine_and_custom_game():
    engine = ConjectureEngine(seed=5)
    # Abelian group-like law: g(u, v) = u + v + 2
    abelian = AlgebraicOperator(0, 1, 1, 2)
    laws = {res.law_name: res for res in engine.discover_laws(abelian)}
    assert laws["COMMUTATIVE"].status == "PROVEN"
    assert laws["ASSOCIATIVE"].status == "PROVEN"
    assert laws["LEFT_IDENTITY_EXISTS"].status == "PROVEN"
    assert laws["LEFT_IDENTITY_EXISTS"].witness.get("e") == "-2"
    assert laws["IDEMPOTENT"].status == "REFUTED"

    # Non-associative commutative operator: g(u, v) = u*v + 1
    non_assoc = AlgebraicOperator(1, 0, 0, 1)
    laws2 = {res.law_name: res for res in engine.discover_laws(non_assoc)}
    assert laws2["COMMUTATIVE"].status == "PROVEN"
    assert laws2["ASSOCIATIVE"].status == "REFUTED"
    assert "x" in laws2["ASSOCIATIVE"].witness and "y" in laws2["ASSOCIATIVE"].witness

    # custom_game curriculum generates verified CONJECTURE / AXIOM / GAME tasks across Tiers 2-4
    world = MathWorld(seed=17)
    v = SandboxedMathVerifier()
    seen_prefixes = set()
    for comp in (2, 3, 4):
        for _ in range(10):
            task = world.generate_custom_game(complexity=comp)
            seen_prefixes.add(task.prompt.split()[0])
            ver = v.verify(task.target, task.target, mode=task.verify_mode, metadata=task.metadata)
            assert ver.is_correct, f"custom_game failed verify: {task.prompt} -> {task.target}"
            if task.derivation:
                dres = v.verify_derivation(task.prompt, task.derivation, task.target, mode=task.verify_mode, metadata=task.metadata)
                assert dres.is_valid and dres.final_correct, f"custom_game T{comp} bad derivation: {task.prompt} | {task.derivation} | {dres}"
    assert {"GAME", "CONJECTURE", "AXIOM"}.issubset(seen_prefixes)

