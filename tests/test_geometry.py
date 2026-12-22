import torch
from craton_v2.core.geometry import LorentzManifold, SphericalManifold, MixedCurvatureSpace


def test_lorentz_manifold_invariants():
    manifold = LorentzManifold(init_curvature=1.5, learnable_curvature=False)
    v = torch.randn(4, 5, 16) * 0.4
    x = manifold.exp_map0(v)

    # Check hyperboloid constraint: <x, x>_L = -1/c
    c = manifold.c.item()
    inner = manifold.minkowski_dot(x, x)
    assert torch.allclose(inner, torch.full_like(inner, -1.0 / c), atol=1e-4)

    # Check roundtrip log_0(exp_0(v)) == v
    v_rec = manifold.log_map0(x)
    assert torch.allclose(v_rec, v, atol=1e-4)

    # Check distance axioms: d(x, x) ≈ 0 (float32 arccosh sensitivity near 1 is ~sqrt(2*eps)) and symmetry
    d_self = manifold.distance(x, x)
    assert torch.allclose(d_self, torch.zeros_like(d_self), atol=5e-3)
    y = manifold.exp_map0(torch.randn(4, 5, 16) * 0.3)
    assert torch.allclose(manifold.distance(x, y), manifold.distance(y, x), atol=1e-5)

    # Check Lorentz centroid remains on hyperboloid
    weights = torch.softmax(torch.randn(4, 5, 5), dim=-1)
    centroid = manifold.lorentz_centroid(weights, x)
    c_inner = manifold.minkowski_dot(centroid, centroid)
    assert torch.allclose(c_inner, torch.full_like(c_inner, -1.0 / c), atol=1e-3)


def test_mixed_curvature_causality_and_grad():
    layer = MixedCurvatureSpace(d_model=24)
    x = torch.randn(2, 8, 24, requires_grad=True)
    y = layer(x, causal=True)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()

    # Perturbing future token t=7 must NOT affect output at t=2
    x2 = x.detach().clone()
    x2[:, 7, :] += 10.0
    y2 = layer(x2, causal=True)
    assert torch.allclose(y[:, :7, :], y2[:, :7, :], atol=1e-5)

    loss = y.pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_spherical_manifold_radius():
    sph = SphericalManifold(init_curvature=2.0, learnable_curvature=False)
    x = sph.project(torch.randn(3, 6))
    expected_norm = 1.0 / torch.sqrt(sph.c)
    norms = x.norm(dim=-1)
    assert torch.allclose(norms, torch.full_like(norms, expected_norm.item()), atol=1e-5)
