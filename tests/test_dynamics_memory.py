import torch
from craton_v2.core.dynamics import SymplecticHamiltonianBlock
from craton_v2.core.memory import DeltaRuleFastWeights, VSABindingLayer, EpisodicVSABank


def test_symplectic_reversibility_and_energy_stability():
    block = SymplecticHamiltonianBlock(d_model=16, max_steps=6, dt=0.1, adaptive_halting=True, target_steps=3.0)
    x = torch.randn(2, 4, 16)
    u_bias = block.W_u(x)
    q0, p0 = torch.split(x, 8, dim=-1)

    # Exact time-reversal symmetry of Stormer-Verlet leapfrog
    q1, p1 = block.leapfrog_step(q0, p0, u_bias)
    q_back, p_back = block.leapfrog_inverse(q1, p1, u_bias)
    assert torch.allclose(q_back, q0, atol=1e-5)
    assert torch.allclose(p_back, p0, atol=1e-5)

    # Energy conservation over 10 steps should have small bounded drift
    q, p = q0.clone(), p0.clone()
    e_start = block.hamiltonian(q, p, u_bias)
    for _ in range(10):
        q, p = block.leapfrog_step(q, p, u_bias)
    e_end = block.hamiltonian(q, p, u_bias)
    assert (e_end - e_start).abs().max() < 0.1

    out, stats = block(x, return_stats=True)
    assert out.shape == x.shape
    # Negative bias initialization must prevent collapse to 1.0 step
    assert 2.0 <= stats["ponder_cost"].item() <= 6.0
    assert stats["ponder_kl"].item() >= 0.0


def test_delta_rule_fast_weights_chunkwise_exact_equivalence():
    torch.manual_seed(7)
    fw = DeltaRuleFastWeights(d_model=16, n_heads=4, chunk_size=6)
    # Non-divisible length T=23 + non-zero initial state
    x = torch.randn(2, 23, 16)
    init_state = torch.randn(2, 4, 4, 4) * 0.2

    y_seq, w_seq = fw.forward_sequential(x, state=init_state)
    y_chunk, w_chunk = fw(x, state=init_state)

    assert torch.allclose(y_seq, y_chunk, atol=1e-4)
    assert torch.allclose(w_seq, w_chunk, atol=1e-4)

    # Verify gradient flow through chunkwise WY solve_triangular
    x_grad = x.clone().requires_grad_(True)
    y_g, _ = fw(x_grad)
    y_g.pow(2).mean().backward()
    assert x_grad.grad is not None and torch.isfinite(x_grad.grad).all()


def test_delta_rule_fast_weights_overwrite_and_vsa():
    # Direct Delta-Rule associative memory verification with orthogonal unit keys
    B, H, d = 1, 1, 4
    W = torch.zeros(B, H, d, d)
    k1 = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    k2 = torch.tensor([[[0.0, 1.0, 0.0, 0.0]]])
    v1 = torch.tensor([[[2.0, 5.0, -1.0, 3.0]]])
    v1_new = torch.tensor([[[-4.0, 1.0, 7.0, 0.0]]])

    W = W + torch.einsum("bhi,bhj->bhij", v1 - torch.einsum("bhij,bhj->bhi", W, k1), k1)
    W = W + torch.einsum("bhi,bhj->bhij", v1 - torch.einsum("bhij,bhj->bhi", W, k2), k2)
    W = W + torch.einsum("bhi,bhj->bhij", v1_new - torch.einsum("bhij,bhj->bhi", W, k1), k1)

    rec1 = torch.einsum("bhij,bhj->bhi", W, k1)
    assert torch.allclose(rec1, v1_new, atol=1e-6)

    vsa = VSABindingLayer(d_model=16)
    x = torch.randn(2, 12, 16)
    y_vsa = vsa(x)
    assert y_vsa.shape == x.shape and torch.isfinite(y_vsa).all()

    # Causality check for decayed holographic bundle
    x2 = x.clone()
    x2[:, 11, :] += 50.0
    y_vsa2 = vsa(x2)
    assert torch.allclose(y_vsa[:, :11, :], y_vsa2[:, :11, :], atol=1e-5)

    bank = EpisodicVSABank(dim=256)
    bank.write("EVAL (2 + 3)", "5", {"family": "arith_tree"})
    bank.write("DIFF x^2 + 3*x", "2*x + 3", {"family": "symbolic_calc"})
    hits = bank.retrieve("DIFF x^2 + 2*x", top_k=1)
    assert hits[0]["solution"] == "2*x + 3"
