import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_sinh_over_x(u: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Numerically stable sinh(u) / u near u = 0 (float32-promoted for fp16/bf16 safety)."""
    orig_dtype = u.dtype
    u32 = torch.clamp(u.float(), max=10.0)
    small = u32.abs() < eps
    taylor = 1.0 + (u32 * u32) / 6.0
    safe_u = torch.where(small, torch.ones_like(u32), u32)
    exact = torch.sinh(safe_u) / safe_u
    return torch.where(small, taylor, exact).to(orig_dtype)


def _safe_arccosh(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Numerically stable arccosh(x) for x >= 1 (float32-promoted for fp16/bf16 safety)."""
    orig_dtype = x.dtype
    x32 = torch.clamp(x.float(), min=1.0 + eps, max=1e6)
    out = torch.log(x32 + torch.sqrt(torch.clamp(x32 * x32 - 1.0, min=eps)))
    return out.to(orig_dtype)


def _rope_cos_sin(T: int, rot_dim: int, device: torch.device, dtype: torch.dtype, base: float = 10000.0):
    pos = torch.arange(T, device=device, dtype=dtype)
    inv_freq = 1.0 / (base ** (torch.arange(0, rot_dim, 2, device=device, dtype=dtype) / rot_dim))
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(
    x: torch.Tensor,
    base: float = 10000.0,
    cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Apply Rotary Position Embeddings (SO(2) pair rotations) along sequence axis -2.

    Supports arbitrary tensor shape (..., T, D). If D is odd, rotates the first
    2 * (D // 2) coordinates and leaves the last coordinate invariant.
    Because block-2D rotations preserve Euclidean norm ||x||_2, applying RoPE to
    Lorentz spatial coordinates (preserving -x_0^2 + ||x_spatial||^2) or Spherical
    coordinates (preserving ||x||_2 = 1/sqrt(c)) is an EXACT manifold isometry!
    """
    T = x.shape[-2]
    D = x.shape[-1]
    rot_dim = (D // 2) * 2
    if rot_dim == 0:
        return x

    if cos_sin is None:
        cos, sin = _rope_cos_sin(T, rot_dim, x.device, x.dtype, base=base)
    else:
        cos, sin = cos_sin

    view_shape = [1] * (x.ndim - 2) + [T, rot_dim // 2]
    cos = cos.view(*view_shape)
    sin = sin.view(*view_shape)

    x_rot = x[..., :rot_dim]
    x_even = x_rot[..., 0::2]
    x_odd = x_rot[..., 1::2]

    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    rotated = torch.stack([out_even, out_odd], dim=-1).flatten(-2)

    if rot_dim == D:
        return rotated
    return torch.cat([rotated, x[..., rot_dim:]], dim=-1)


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
        orig_dtype = x.dtype
        x32, y32 = x.float(), y.float()
        time_part = -x32[..., :1] * y32[..., :1]
        space_part = (x32[..., 1:] * y32[..., 1:]).sum(dim=-1, keepdim=True)
        out = (time_part + space_part).to(orig_dtype)
        return out if keepdim else out.squeeze(-1)

    def project(self, x_spatial: torch.Tensor) -> torch.Tensor:
        """Map spatial coordinates R^n onto the upper hyperboloid sheet H^n_c."""
        orig_dtype = x_spatial.dtype
        x32 = torch.clamp(x_spatial.float(), min=-1e2, max=1e2)
        c = self.c.float()
        norm_sq = (x32 * x32).sum(dim=-1, keepdim=True).clamp(max=1e4)
        x_0 = torch.sqrt(1.0 / c + norm_sq)
        return torch.cat([x_0, x32], dim=-1).to(orig_dtype)

    def exp_map0(self, v_spatial: torch.Tensor) -> torch.Tensor:
        """Exponential map at origin o = (1/sqrt(c), 0, ..., 0) from tangent vector (0, v_spatial)."""
        orig_dtype = v_spatial.dtype
        v32 = v_spatial.float()
        c = self.c.float()
        sqrt_c = torch.sqrt(c)
        # Smooth Euclidean norm avoids 0/0 gradient singularity at origin v_spatial == 0
        raw_norm = torch.sqrt((v32 * v32).sum(dim=-1, keepdim=True) + 1e-12)
        # u <= 8.5 keeps cosh(u) <= 2457.4, strictly below fp16 overflow (65504)
        max_n = 8.5 / sqrt_c
        v_norm = raw_norm.clamp(max=max_n)
        v_scaled = v32 * (v_norm / raw_norm)

        u = sqrt_c * v_norm
        x_0 = torch.cosh(u) / sqrt_c
        x_spatial = _safe_sinh_over_x(u) * v_scaled
        return torch.cat([x_0, x_spatial], dim=-1).to(orig_dtype)

    def log_map0(self, x: torch.Tensor) -> torch.Tensor:
        """Logarithmic map from H^n_c back to tangent space T_o H^n_c ~= R^n."""
        orig_dtype = x.dtype
        x32 = x.float()
        c = self.c.float()
        sqrt_c = torch.sqrt(c)
        x_0 = x32[..., :1]
        x_spatial = x32[..., 1:]
        alpha = _safe_arccosh(sqrt_c * x_0)
        denom = torch.sinh(alpha).clamp(min=1e-7)
        scale = torch.where(alpha < 1e-5, torch.ones_like(alpha), alpha / denom)
        return (scale * x_spatial).to(orig_dtype)

    def distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Geodesic distance d_L(x, y) = (1/sqrt(c)) arccosh(-c <x, y>_L)."""
        orig_dtype = x.dtype
        c = self.c.float()
        inner = -c * self.minkowski_dot(x.float(), y.float())
        return (_safe_arccosh(inner) / torch.sqrt(c)).to(orig_dtype)

    def pairwise_distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Pairwise geodesic distance between x (..., M, D+1) and y (..., N, D+1)."""
        orig_dtype = x.dtype
        x32, y32 = x.float(), y.float()
        c = self.c.float()
        x_0, x_s = x32[..., :1], x32[..., 1:]
        y_0, y_s = y32[..., :1], y32[..., 1:]
        dot = -torch.matmul(x_0, y_0.transpose(-1, -2)) + torch.matmul(x_s, y_s.transpose(-1, -2))
        return (_safe_arccosh(-c * dot) / torch.sqrt(c)).to(orig_dtype)

    def pairwise_squared_distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Smooth C^inf Squared Lorentzian Distance: (2/c) * (-c <x, y>_L - 1).

        Avoids the 1/sqrt(x-1) gradient singularity of arccosh near identical points
        while preserving exact hyperbolic distance ordering and zero self-distance.
        """
        orig_dtype = x.dtype
        x32, y32 = x.float(), y.float()
        c = self.c.float()
        x_0, x_s = x32[..., :1], x32[..., 1:]
        y_0, y_s = y32[..., :1], y32[..., 1:]
        dot = -torch.matmul(x_0, y_0.transpose(-1, -2)) + torch.matmul(x_s, y_s.transpose(-1, -2))
        return ((2.0 / c) * torch.clamp(-c * dot - 1.0, min=0.0, max=1e4)).to(orig_dtype)

    def lorentz_centroid(self, weights: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Weighted Lorentzian midpoint on H^n_c (Law et al., 2019)."""
        orig_dtype = x.dtype
        c = self.c.float()
        ave = torch.matmul(weights.float(), x.float())
        denom_sq = (-self.minkowski_dot(ave, ave, keepdim=True)).clamp(min=1e-6)
        return (ave / torch.sqrt(c * denom_sq)).to(orig_dtype)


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
        orig_dtype = x.dtype
        radius = 1.0 / torch.sqrt(self.c.float())
        return (F.normalize(x.float(), p=2, dim=-1, eps=1e-7) * radius).to(orig_dtype)

    def pairwise_distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        c = self.c.float()
        cos_theta = (c * torch.matmul(x.float(), y.float().transpose(-1, -2))).clamp(
            min=-1.0 + 1e-6, max=1.0 - 1e-6
        )
        return (torch.acos(cos_theta) / torch.sqrt(c)).to(orig_dtype)

    def pairwise_squared_distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Smooth C^inf Squared Spherical Chordal Distance: (2/c) * (1 - c <x, y>)."""
        orig_dtype = x.dtype
        c = self.c.float()
        cos_theta = c * torch.matmul(x.float(), y.float().transpose(-1, -2))
        return ((2.0 / c) * torch.clamp(1.0 - cos_theta, min=0.0)).to(orig_dtype)


class MixedCurvatureSpace(nn.Module):
    """Multi-Head Product Manifold Attention on M = H^{d_h} x S^{d_s} x R^{d_e}.

    Features:
      - Separate Q/K/V projections for asymmetric relational math binding
      - Isometric Manifold RoPE on all three factor spaces (SO(2) rotations preserve H, S, R)
      - Smooth Squared Lorentzian & Spherical distances (zero arccosh/acos gradient singularities)
      - Learnable per-head ALiBi causal distance decay for length-invariant extrapolation
      - Native Riemannian aggregation (Lorentz centroid, spherical projection, Euclidean mean)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 1,
        hyp_frac: float = 0.5,
        sph_frac: float = 0.25,
        use_rope: bool = True,
        use_alibi: bool = True,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_rope = use_rope
        self.use_alibi = use_alibi

        # Ensure even dims where helpful and >= 2 per branch
        self.d_h = max(2, (int(self.d_head * hyp_frac) // 2) * 2)
        self.d_s = max(2, (int(self.d_head * sph_frac) // 2) * 2)
        if self.d_h + self.d_s >= self.d_head:
            self.d_h = max(2, ((self.d_head // 2) // 2) * 2)
            self.d_s = max(2, ((self.d_head - self.d_h) // 2 // 2) * 2)
        self.d_e = max(2, self.d_head - self.d_h - self.d_s)
        self.branch_total = self.d_h + self.d_s + self.d_e

        self.norm = nn.LayerNorm(d_model)
        self.to_q_branches = nn.Linear(d_model, n_heads * self.branch_total)
        self.to_k_branches = nn.Linear(d_model, n_heads * self.branch_total)
        self.to_v_branches = nn.Linear(d_model, n_heads * self.branch_total)

        self.lorentz = LorentzManifold(init_curvature=1.0)
        self.sphere = SphericalManifold(init_curvature=1.0)

        # Per-head geometric fusion weights
        self.alpha_h = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.35))
        self.alpha_s = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.25))
        self.alpha_e = nn.Parameter(torch.full((1, n_heads, 1, 1), 1.0 / math.sqrt(self.d_e)))
        self.raw_alibi_slopes = nn.Parameter(torch.linspace(-2.5, -0.5, n_heads).view(1, n_heads, 1, 1))

        self.out_proj = nn.Linear(n_heads * self.branch_total, d_model)

    def _rope_tables(self, T: int, device: torch.device, dtype: torch.dtype):
        return (
            _rope_cos_sin(T, (self.d_h // 2) * 2, device, dtype) if self.d_h >= 2 else None,
            _rope_cos_sin(T, (self.d_s // 2) * 2, device, dtype) if self.d_s >= 2 else None,
            _rope_cos_sin(T, (self.d_e // 2) * 2, device, dtype) if self.d_e >= 2 else None,
        )

    def _split_and_map(self, raw: torch.Tensor, apply_pos_rope: bool = True, rope_tables=None):
        """Map tensor (B, T, H * branch_total) -> (qh, qs, qe) each (B, H, T, ...)."""
        B, T, _ = raw.shape
        z = raw.view(B, T, self.n_heads, self.branch_total).transpose(1, 2)
        zh, zs, ze = torch.split(z, [self.d_h, self.d_s, self.d_e], dim=-1)
        if apply_pos_rope and self.use_rope:
            if rope_tables is None:
                rope_tables = self._rope_tables(T, raw.device, raw.dtype)
            ch, cs, ce = rope_tables
            if ch is not None:
                zh = apply_rope(zh, cos_sin=ch)
            if cs is not None:
                zs = apply_rope(zs, cos_sin=cs)
            if ce is not None:
                ze = apply_rope(ze, cos_sin=ce)
        h_pt = self.lorentz.exp_map0(zh)
        s_pt = self.sphere.project(zs)
        return h_pt, s_pt, ze

    def embed_manifold(self, x: torch.Tensor):
        """Public helper mapping x into (H_point, S_point, E_point)."""
        return self._split_and_map(self.to_q_branches(self.norm(x)), apply_pos_rope=False)

    def geometric_attention_logits(self, q_in: torch.Tensor, k_in: torch.Tensor) -> torch.Tensor:
        """Compute pairwise attention logits combining -d_L^2, -d_S^2, and <q_E, k_E>."""
        orig_dtype = q_in.dtype
        rt = self._rope_tables(q_in.shape[1], q_in.device, torch.float32) if self.use_rope else None
        qh, qs, qe = self._split_and_map(self.to_q_branches(self.norm(q_in)).float(), apply_pos_rope=self.use_rope, rope_tables=rt)
        kh, ks, ke = self._split_and_map(self.to_k_branches(self.norm(k_in)).float(), apply_pos_rope=self.use_rope, rope_tables=rt)

        d_h_sq = self.lorentz.pairwise_squared_distance(qh, kh)
        d_s_sq = self.sphere.pairwise_squared_distance(qs, ks)
        dot_e = torch.matmul(qe, ke.transpose(-1, -2))

        logits = (
            -F.softplus(self.alpha_h.float()) * torch.log1p(d_h_sq)
            - F.softplus(self.alpha_s.float()) * d_s_sq
            + self.alpha_e.float() * dot_e
        )
        return logits.to(orig_dtype)

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        """Full multi-head mixed-curvature geometric mixing layer with residual connection."""
        B, T, _ = x.shape
        h = self.norm(x)
        q_proj = self.to_q_branches(h).float()
        k_proj = self.to_k_branches(h).float()
        v_raw = self.to_v_branches(h).float().view(B, T, self.n_heads, self.branch_total).transpose(1, 2)

        dev_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            rt = self._rope_tables(T, x.device, torch.float32) if self.use_rope else None
            qh, qs, qe = self._split_and_map(q_proj, apply_pos_rope=self.use_rope, rope_tables=rt)
            kh, ks, ke = self._split_and_map(k_proj, apply_pos_rope=self.use_rope, rope_tables=rt)

            zh_v, zs_v, ve = torch.split(v_raw, [self.d_h, self.d_s, self.d_e], dim=-1)
            vh = self.lorentz.exp_map0(zh_v)
            vs = self.sphere.project(zs_v)

            d_h_sq = self.lorentz.pairwise_squared_distance(qh, kh)
            d_s_sq = self.sphere.pairwise_squared_distance(qs, ks)
            dot_e = torch.matmul(qe, ke.transpose(-1, -2))

            logits = (
                -F.softplus(self.alpha_h.float()) * torch.log1p(d_h_sq)
                - F.softplus(self.alpha_s.float()) * d_s_sq
                + self.alpha_e.float() * dot_e
            )

            if self.use_alibi:
                idx = torch.arange(T, device=x.device, dtype=torch.float32)
                rel_dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs().view(1, 1, T, T)
                slopes = F.softplus(self.raw_alibi_slopes.float()) * 0.1
                logits = logits - slopes * rel_dist

            if causal:
                mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
                logits = logits.masked_fill(mask, float("-inf"))

            weights = F.softmax(logits, dim=-1)

            # Blend native Riemannian centroid with linear tangent-space superposition (preserves additive math!)
            agg_h_pt = self.lorentz.lorentz_centroid(weights, vh)
            agg_h_lorentz = self.lorentz.log_map0(agg_h_pt)
            agg_h_tan = torch.matmul(weights, zh_v)
            agg_h = 0.5 * agg_h_lorentz + 0.5 * agg_h_tan

            agg_s = 0.5 * self.sphere.project(torch.matmul(weights, vs)) + 0.5 * torch.matmul(weights, zs_v)
            agg_e = torch.matmul(weights, ve)

            fused = torch.cat([agg_h, agg_s, agg_e], dim=-1)  # (B, H, T, branch_total)
            fused = fused.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.branch_total)

        return x + self.out_proj(fused.to(x.dtype))
