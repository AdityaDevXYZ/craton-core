import torch
from craton_v2.core.dynamics import SymplecticHamiltonianBlock
from craton_v2.core.memory import DeltaRuleFastWeights, VSABindingLayer, EpisodicVSABank


def test_symplectic_reversibility_and_energy_stability():
    block = SymplecticHamiltonianBlock(d_model=16, max_steps=6, dt=0.1, adaptive_halting=True)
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
    assert 1.0 <= stats["ponder_cost"].item() <= 6.0


def test_delta_rule_fast_weights_overwrite_and_vsa():
    # Direct Delta-Rule associative memory verification:
    # W_t = W_{t-1} + (v_t - W_{t-1} k_t) k_t^T with orthogonal unit keys
    B, H, d = 1, 1, 4
    W = torch.zeros(B, H, d, d)
    k1 = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    k2 = torch.tensor([[[0.0, 1.0, 0.0, 0.0]]])
    v1 = torch.tensor([[[2.0, 5.0, -1.0, 3.0]]])
    v1_new = torch.tensor([[[-4.0, 1.0, 7.0, 0.0]]])

    # Write k1 -> v1
    W = W + torch.einsum("bhi,bhj->bhij", v1 - torch.einsum("bhij,bhj->bhi", W, k1), k1)
    # Write k2 -> v1
    W = W + torch.einsum("bhi,bhj->bhij", v1 - torch.einsum("bhij,bhj->bhi", W, k2), k2)
    # Overwrite k1 -> v1_new
    W = W + torch.einsum("bhi,bhj->bhij", v1_new - torch.einsum("bhij,bhj->bhi", W, k1), k1)

    rec1 = torch.einsum("bhij,bhj->bhi", W, k1)
    assert torch.allclose(rec1, v1_new, atol=1e-6)

    fw = DeltaRuleFastWeights(d_model=16, n_heads=4)
    vsa = VSABindingLayer(d_model=16)
    x = torch.randn(2, 10, 16)
    y_fw, state = fw(x)
    y_vsa = vsa(x)
    assert y_fw.shape == x.shape and state.shape == (2, 4, 4, 4)
    assert y_vsa.shape == x.shape

    bank = EpisodicVSABank(dim=256)
    bank.write("EVAL (2 + 3)", "5", {"family": "arith_tree"})
    bank.write("DIFF x^2 + 3*x", "2*x + 3", {"family": "symbolic_calc"})
    hits = bank.retrieve("DIFF x^2 + 2*x", top_k=1)
    assert hits[0]["solution"] == "2*x + 3"
