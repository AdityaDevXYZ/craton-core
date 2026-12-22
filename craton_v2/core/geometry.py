import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_sinh_over_x(u: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Numerically stable sinh(u) / u near u = 0."""
    u_clamped = torch.clamp(u, max=15.0)
    small = u_clamped.abs() < eps
    # Taylor: sinh(u)/u ≈ 1 + u^2 / 6
    taylor = 1.0 + (u_clamped * u_clamped) / 6.0
    exact = torch.sinh(torch.where(small, torch.ones_like(u_clamped), u_clamped)) / torch.where(
        small, torch.ones_like(u_clamped), u_clamped
    )
    return torch.where(small, taylor, exact)


def _safe_arccosh(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Numerically stable arccosh(x) for x >= 1."""
    x = torch.clamp(x, min=1.0 + eps)
    return torch.log(x + torch.sqrt(torch.clamp(x * x - 1.0, min=eps)))


class LorentzManifold(nn.Module):
    """Hyperbolic geometry in the Lorentz (Hyperboloid) model H^n_c.

    Points live in R^{n+1} as (x_0, x_spatial) satisfying:
        <x, x>_L = -x_0^2 + ||x_spatial||^2 = -1/c,  x_0 > 0
    where c > 0 is the curvature magnitude (sectional curvature is -c).
    """

    def __init__(self, init_curvature: float = 1.0, learnable_curvature: bool = True):
        super().__init__()
        raw = math.log(math.exp(init_curvature) - 1.0)
        if learnable_curvature:
            self.raw_c = nn.Parameter(torch.tensor(raw, dtype=torch.float32))
        else:
            self.register_buffer("raw_c", torch.tensor(raw, dtype=torch.float32))

    @property
    def c(self) -> torch.Tensor:
        return F.softplus(self.raw_c).clamp(min=1e-3, max=10.0)

    def minkowski_dot(self, x: torch.Tensor, y: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
        """Lorentz inner product <x, y>_L = -x_0 y_0 + sum_{i>=1} x_i y_i."""
        time_part = -x[..., :1] * y[..., :1]
        space_part = (x[..., 1:] * y[..., 1:]).sum(dim=-1, keepdim=True)
        out = time_part + space_part
        return out if keepdim else out.squeeze(-1)

    def project(self, x_spatial: torch.Tensor) -> torch.Tensor:
        """Map spatial coordinates R^n onto the upper hyperboloid sheet H^n_c."""
        c = self.c
        # Clamp spatial norm to prevent float overflow in x_0
        norm_sq = (x_spatial * x_spatial).sum(dim=-1, keepdim=True).clamp(max=1e4)
        x_0 = torch.sqrt(1.0 / c + norm_sq)
        return torch.cat([x_0, x_spatial], dim=-1)

    def exp_map0(self, v_spatial: torch.Tensor) -> torch.Tensor:
        """Exponential map at origin o = (1/sqrt(c), 0, ..., 0) from tangent vector (0, v_spatial)."""
        c = self.c
        sqrt_c = torch.sqrt(c)
        v_norm = torch.norm(v_spatial, dim=-1, keepdim=True).clamp(max=12.0 / sqrt_c)
        # Scale down direction smoothly if clamped
        raw_norm = torch.norm(v_spatial, dim=-1, keepdim=True).clamp(min=1e-8)
        v_scaled = v_spatial * (v_norm / raw_norm)

        u = sqrt_c * v_norm
        x_0 = torch.cosh(u) / sqrt_c
        x_spatial = _safe_sinh_over_x(u) * v_scaled
        return torch.cat([x_0, x_spatial], dim=-1)

    def log_map0(self, x: torch.Tensor) -> torch.Tensor:
        """Logarithmic map from H^n_c back to tangent space T_o H^n_c ~= R^n."""
        c = self.c
        sqrt_c = torch.sqrt(c)
        x_0 = x[..., :1]
        x_spatial = x[..., 1:]
        alpha = _safe_arccosh(sqrt_c * x_0)
        denom = torch.sinh(alpha).clamp(min=1e-7)
        # Since x_spatial = (sinh(alpha) / alpha) * v_spatial, inverse is alpha / sinh(alpha) -> 1 as alpha -> 0
        scale = torch.where(alpha < 1e-5, torch.ones_like(alpha), alpha / denom)
        return scale * x_spatial

    def distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Geodesic distance d_L(x, y) = (1/sqrt(c)) arccosh(-c <x, y>_L)."""
        c = self.c
        inner = -c * self.minkowski_dot(x, y)
        return _safe_arccosh(inner) / torch.sqrt(c)

    def pairwise_distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Pairwise geodesic distance between x (..., M, D+1) and y (..., N, D+1)."""
        c = self.c
        x_0, x_s = x[..., :1], x[..., 1:]
        y_0, y_s = y[..., :1], y[..., 1:]
        # <x, y>_L = -x_0 y_0^T + x_s y_s^T
        dot = -torch.matmul(x_0, y_0.transpose(-1, -2)) + torch.matmul(x_s, y_s.transpose(-1, -2))
        return _safe_arccosh(-c * dot) / torch.sqrt(c)

    def lorentz_centroid(self, weights: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Weighted Lorentzian midpoint on H^n_c (Law et al., 2019).

        weights: (..., M, N) normalized nonnegative weights summing to 1 along N.
        x: (..., N, D+1) points on H^n_c.
        """
        c = self.c
        ave = torch.matmul(weights, x)  # (..., M, D+1)
        denom_sq = (-self.minkowski_dot(ave, ave, keepdim=True)).clamp(min=1e-6)
        return ave / torch.sqrt(c * denom_sq)


class SphericalManifold(nn.Module):
    """Spherical geometry S^n_c (positive curvature +c) for cyclic/periodic math structure."""

    def __init__(self, init_curvature: float = 1.0, learnable_curvature: bool = True):
        super().__init__()
        raw = math.log(math.exp(init_curvature) - 1.0)
        if learnable_curvature:
            self.raw_c = nn.Parameter(torch.tensor(raw, dtype=torch.float32))
        else:
            self.register_buffer("raw_c", torch.tensor(raw, dtype=torch.float32))

    @property
    def c(self) -> torch.Tensor:
        return F.softplus(self.raw_c).clamp(min=1e-3, max=10.0)

    def project(self, x: torch.Tensor) -> torch.Tensor:
        radius = 1.0 / torch.sqrt(self.c)
        return F.normalize(x, p=2, dim=-1, eps=1e-7) * radius

    def pairwise_distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        c = self.c
        cos_theta = (c * torch.matmul(x, y.transpose(-1, -2))).clamp(min=-1.0 + 1e-6, max=1.0 - 1e-6)
        return torch.acos(cos_theta) / torch.sqrt(c)


class MixedCurvatureSpace(nn.Module):
    """Product manifold M = H^{d_h} x S^{d_s} x R^{d_e} with multi-geometry attention bias.

    - Hyperbolic Lorentz branch H^{d_h}: exponential volume for nested AST/expression trees.
    - Spherical branch S^{d_s}: cyclic/modular/rotational arithmetic structure.
    - Euclidean branch R^{d_e}: linear magnitudes and continuous counters.
    """

    def __init__(self, d_model: int, hyp_frac: float = 0.5, sph_frac: float = 0.25):
        super().__init__()
        self.d_model = d_model
        self.d_h = max(4, int(d_model * hyp_frac))
        self.d_s = max(4, int(d_model * sph_frac))
        self.d_e = max(4, d_model - self.d_h - self.d_s)
        total_in = self.d_h + self.d_s + self.d_e

        self.to_branches = nn.Linear(d_model, total_in)
        self.lorentz = LorentzManifold(init_curvature=1.0)
        self.sphere = SphericalManifold(init_curvature=1.0)

        # Geometric fusion weights (hyperbolic distance, spherical distance, euclidean dot)
        self.alpha_h = nn.Parameter(torch.tensor(0.5))
        self.alpha_s = nn.Parameter(torch.tensor(0.25))
        self.alpha_e = nn.Parameter(torch.tensor(1.0 / math.sqrt(self.d_e)))

        # Map manifold representation back into tangent/model space
        # Lorentz adds 1 time coordinate -> d_h + 1
        self.out_proj = nn.Linear(self.d_h + self.d_s + self.d_e, d_model)

    def embed_manifold(self, x: torch.Tensor):
        """Split x into (H_point, S_point, E_point)."""
        z = self.to_branches(x)
        zh, zs, ze = torch.split(z, [self.d_h, self.d_s, self.d_e], dim=-1)
        h_pt = self.lorentz.exp_map0(zh)
        s_pt = self.sphere.project(zs)
        return h_pt, s_pt, ze

    def geometric_attention_logits(self, q_in: torch.Tensor, k_in: torch.Tensor) -> torch.Tensor:
        """Compute pairwise attention logits combining -d_L^2, -d_S^2, and <q_E, k_E>."""
        qh, qs, qe = self.embed_manifold(q_in)
        kh, ks, ke = self.embed_manifold(k_in)

        d_h = self.lorentz.pairwise_distance(qh, kh)
        d_s = self.sphere.pairwise_distance(qs, ks)
        dot_e = torch.matmul(qe, ke.transpose(-1, -2))

        score = (
            -F.softplus(self.alpha_h) * (d_h * d_h)
            - F.softplus(self.alpha_s) * (d_s * d_s)
            + self.alpha_e * dot_e
        )
        return score

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        """Full mixed-curvature geometric mixing layer with residual connection."""
        B, T, _ = x.shape
        qh, qs, qe = self.embed_manifold(x)

        d_h = self.lorentz.pairwise_distance(qh, qh)
        d_s = self.sphere.pairwise_distance(qs, qs)
        dot_e = torch.matmul(qe, qe.transpose(-1, -2))

        logits = (
            -F.softplus(self.alpha_h) * (d_h * d_h)
            - F.softplus(self.alpha_s) * (d_s * d_s)
            + self.alpha_e * dot_e
        )
        if causal:
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            logits = logits.masked_fill(mask, float("-inf"))

        weights = F.softmax(logits, dim=-1)

        # Aggregate in each geometry natively: Lorentz centroid, spherical normalized mean, Euclidean mean
        agg_h_pt = self.lorentz.lorentz_centroid(weights, qh)
        agg_h_tan = self.lorentz.log_map0(agg_h_pt)
        agg_s = self.sphere.project(torch.matmul(weights, qs))
        agg_e = torch.matmul(weights, qe)

        fused = torch.cat([agg_h_tan, agg_s, agg_e], dim=-1)
        return x + self.out_proj(fused)
