import torch
from craton_v2.core.algebra import CliffordGeometricLayer, TropicalBellmanLayer


def test_clifford_cl3_axioms_and_rotor_norm():
    layer = CliffordGeometricLayer(d_model=16)

    # Basis check on single group: e1*e1 = 1, e1*e2 = e12 = -e2*e1
    e1 = torch.zeros(1, 1, 8)
    e1[..., 1] = 1.0
    e2 = torch.zeros(1, 1, 8)
    e2[..., 2] = 1.0

    e1_sq = layer.geometric_product(e1, e1)
    assert torch.allclose(e1_sq[..., 0], torch.ones(1, 1))
    assert torch.allclose(e1_sq[..., 1:], torch.zeros(1, 1, 7))

    e12 = layer.geometric_product(e1, e2)
    e21 = layer.geometric_product(e2, e1)
    assert torch.allclose(e12, -e21)

    # Rotor sandwich R x ~R must strictly preserve multivector Euclidean norm
    even = torch.randn(2, 4, 2, 4)
    R = layer.rotor_from_even(even)
    x = torch.randn(2, 4, 2, 8)
    rotated = layer.apply_rotor(R, x)
    assert torch.allclose(rotated.norm(dim=-1), x.norm(dim=-1), atol=1e-5)

    # Full layer forward + backward
    inp = torch.randn(2, 6, 16, requires_grad=True)
    out = layer(inp)
    assert out.shape == inp.shape and torch.isfinite(out).all()
    out.sum().backward()
    assert inp.grad is not None and torch.isfinite(inp.grad).all()


def test_tropical_bellman_max_plus():
    trop = TropicalBellmanLayer(d_model=8, init_tau=0.05)
    x = torch.tensor([[1.0, 3.0, -2.0, 0.5, 0.0, 0.0, 0.0, 0.0]])
    W = torch.zeros(8, 8)
    W[0, 1] = 2.0  # max_j(W[0,j] + x[j]) = 2 + 3 = 5

    y_hard = trop.tropical_max_plus(x, W, hard=True)
    assert torch.isclose(y_hard[0, 0], torch.tensor(5.0))

    y_soft = trop.tropical_max_plus(x, W, hard=False)
    # Smooth LogSumExp is a tight upper bound on max
    assert y_soft[0, 0] >= y_hard[0, 0] - 1e-5
    assert (y_soft[0, 0] - y_hard[0, 0]).abs() < 0.25

    out = trop(torch.randn(2, 5, 8))
    assert out.shape == (2, 5, 8) and torch.isfinite(out).all()

    trop_grouped = TropicalBellmanLayer(d_model=16, init_tau=0.25, n_groups=4)
    out_g = trop_grouped(torch.randn(2, 5, 16))
    assert out_g.shape == (2, 5, 16) and torch.isfinite(out_g).all()
