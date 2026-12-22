import torch
from craton_v2.core.geometry import LorentzManifold, SphericalManifold, MixedCurvatureSpace, apply_rope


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

    # Check distance axioms: d(x, x) ≈ 0 and symmetry
    d_self = manifold.distance(x, x)
    assert torch.allclose(d_self, torch.zeros_like(d_self), atol=5e-3)
    y = manifold.exp_map0(torch.randn(4, 5, 16) * 0.3)
    assert torch.allclose(manifold.distance(x, y), manifold.distance(y, x), atol=1e-5)

    # Check smooth squared Lorentz distance: zero self-distance, positive elsewhere, smooth grad
    sq_self = manifold.pairwise_squared_distance(x, x).diagonal(dim1=-2, dim2=-1)
    assert torch.allclose(sq_self, torch.zeros_like(sq_self), atol=1e-4)
    sq_xy = manifold.pairwise_squared_distance(x, y)
    assert (sq_xy >= 0).all()

    # Check Lorentz centroid remains on hyperboloid
    weights = torch.softmax(torch.randn(4, 5, 5), dim=-1)
    centroid = manifold.lorentz_centroid(weights, x)
    c_inner = manifold.minkowski_dot(centroid, centroid)
    assert torch.allclose(c_inner, torch.full_like(c_inner, -1.0 / c), atol=1e-3)


def test_rope_manifold_isometry():
    # RoPE preserves Euclidean norm -> exact isometry of Lorentz spatial coords & Sphere
    manifold = LorentzManifold(init_curvature=1.2, learnable_curvature=False)
    v = torch.randn(2, 11, 16) * 0.3
    v_rot = apply_rope(v)
    assert torch.allclose(v.norm(dim=-1), v_rot.norm(dim=-1), atol=1e-5)
    x_rot = manifold.exp_map0(v_rot)
    c = manifold.c.item()
    inner = manifold.minkowski_dot(x_rot, x_rot)
    assert torch.allclose(inner, torch.full_like(inner, -1.0 / c), atol=1e-4)


def test_mixed_curvature_causality_and_grad():
    layer = MixedCurvatureSpace(d_model=24, n_heads=2, use_rope=True, use_alibi=True)
    x = torch.randn(2, 8, 24, requires_grad=True)
    y = layer(x, causal=True)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()

    # Perturbing future token t=7 must NOT affect output at t=0..6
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
    sq_self = sph.pairwise_squared_distance(x, x).diagonal(dim1=-2, dim2=-1)
    assert torch.allclose(sq_self, torch.zeros_like(sq_self), atol=1e-5)
