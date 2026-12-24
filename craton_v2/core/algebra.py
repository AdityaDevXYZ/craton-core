import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_cl3_cayley_table() -> torch.Tensor:
    """Build exact structure constants C[i, j, k] in {-1, 0, +1} for Clifford algebra Cl(3, 0).

    Basis ordering (8 blades):
        0: 1     (grade 0 scalar)
        1: e1    (grade 1 vector)
        2: e2    (grade 1 vector)
        3: e3    (grade 1 vector)
        4: e12   (grade 2 bivector)
        5: e13   (grade 2 bivector)
        6: e23   (grade 2 bivector)
        7: e123  (grade 3 pseudoscalar)
    With e_i^2 = +1 and e_i e_j = -e_j e_i for i != j.
    """
    blades = [
        (),
        (1,),
        (2,),
        (3,),
        (1, 2),
        (1, 3),
        (2, 3),
        (1, 2, 3),
    ]
    blade_to_idx = {b: idx for idx, b in enumerate(blades)}

    def mul_basis(b1, b2):
        seq = list(b1) + list(b2)
        sign = 1
        changed = True
        while changed:
            changed = False
            i = 0
            while i < len(seq) - 1:
                if seq[i] == seq[i + 1]:
                    del seq[i : i + 2]
                    changed = True
                    break
                elif seq[i] > seq[i + 1]:
                    seq[i], seq[i + 1] = seq[i + 1], seq[i]
                    sign = -sign
                    changed = True
                i += 1
        return sign, blade_to_idx[tuple(seq)]

    table = torch.zeros(8, 8, 8, dtype=torch.float32)
    for i, b1 in enumerate(blades):
        for j, b2 in enumerate(blades):
            sign, k = mul_basis(b1, b2)
            table[i, j, k] = float(sign)
    return table


class CliffordGeometricLayer(nn.Module):
    """Clifford / Geometric Algebra Cl(3, 0) Neural Layer.

    Splits d_model into G blocks of 8-dimensional multivectors (1 + 3 + 3 + 1 grades).
    Applies:
      1. Fast BLAS-contracted Geometric Product: ab = a . b + a ^ b (variance-stabilized)
      2. Learnable Rotor sandwich transformation: R x ~R (norm-preserving rotation/reflection)
    """

    def __init__(self, d_model: int):
        super().__init__()
        if d_model % 8 != 0:
            raise ValueError(f"CliffordGeometricLayer requires d_model divisible by 8, got {d_model}")
        self.d_model = d_model
        self.n_groups = d_model // 8

        cayley = _build_cl3_cayley_table()
        self.register_buffer("cayley", cayley)
        # Pre-flattened (8, 64) Cayley matrix for fast matmul-based geometric product
        self.register_buffer("cayley_flat", cayley.view(8, 64))
        self.register_buffer("rev_signs", torch.tensor([1, 1, 1, 1, -1, -1, -1, -1], dtype=torch.float32))

        self.proj_a = nn.Linear(d_model, d_model)
        self.proj_b = nn.Linear(d_model, d_model)
        self.rotor_proj = nn.Linear(d_model, self.n_groups * 4)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def geometric_product(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Compute exact Cl(3,0) product a * b for tensors of shape (..., G, 8)."""
        # (..., G, 8) @ (8, 64) -> (..., G, 8, 8) where [j, k] = sum_i a_i C[i, j, k]
        a_op = torch.matmul(a, self.cayley_flat).view(*a.shape[:-1], 8, 8)
        return torch.matmul(b.unsqueeze(-2), a_op).squeeze(-2)

    def reverse(self, a: torch.Tensor) -> torch.Tensor:
        """Clifford reversion ~a."""
        return a * self.rev_signs

    def rotor_from_even(self, even_params: torch.Tensor) -> torch.Tensor:
        """Build unit-norm rotor R = (r0, 0, 0, 0, r12, r13, r23, 0) from (..., G, 4)."""
        unit_even = F.normalize(even_params, p=2, dim=-1, eps=1e-7)
        zeros = torch.zeros_like(unit_even[..., :1])
        return torch.cat(
            [
                unit_even[..., 0:1],
                zeros,
                zeros,
                zeros,
                unit_even[..., 1:4],
                zeros,
            ],
            dim=-1,
        )

    def apply_rotor(self, R: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Sandwich product R x ~R, strictly preserving multivector norm."""
        return self.geometric_product(self.geometric_product(R, x), self.reverse(R))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm(x)
        a = self.proj_a(h).view(B, T, self.n_groups, 8)
        b = self.proj_b(h).view(B, T, self.n_groups, 8)

        # Normalize product scale by sqrt(8) so quadratic activation keeps unit variance
        ab = self.geometric_product(a, b) / math.sqrt(8.0)

        even_p = self.rotor_proj(h).view(B, T, self.n_groups, 4)
        R = self.rotor_from_even(even_p)
        rotated = self.apply_rotor(R, ab).reshape(B, T, D)

        return x + self.out_proj(rotated)


class TropicalBellmanLayer(nn.Module):
    """Tropical Geometry (max, +) / (min, +) Semiring Layer.

    Computes smooth temperature-controlled tropical matrix-vector products:
        (A (+) x)_i = tau * logsumexp_j ((A_{ij} + x_j) / tau)
    Supports multi-group execution (n_groups > 1) to slash (B, T, D, D) memory & FLOPs
    by n_groups while cross-mixing all groups in the output projection.
    """

    def __init__(self, d_model: int, init_tau: float = 0.25, n_groups: int = 1):
        super().__init__()
        if d_model % n_groups != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_groups ({n_groups})")
        self.d_model = d_model
        self.n_groups = n_groups
        self.d_group = d_model // n_groups

        self.norm = nn.LayerNorm(d_model)
        if n_groups == 1:
            self.W_max = nn.Parameter(torch.randn(d_model, d_model) * (0.5 / math.sqrt(d_model)))
            self.W_min = nn.Parameter(torch.randn(d_model, d_model) * (0.5 / math.sqrt(d_model)))
        else:
            self.W_max = nn.Parameter(
                torch.randn(n_groups, self.d_group, self.d_group) * (0.5 / math.sqrt(self.d_group))
            )
            self.W_min = nn.Parameter(
                torch.randn(n_groups, self.d_group, self.d_group) * (0.5 / math.sqrt(self.d_group))
            )
        self.raw_tau = nn.Parameter(torch.tensor(math.log(math.exp(init_tau) - 1.0)))
        self.gate = nn.Linear(d_model, d_model)
        self.mix = nn.Linear(2 * d_model, d_model)

    @property
    def tau(self) -> torch.Tensor:
        return F.softplus(self.raw_tau).clamp(min=0.05, max=2.0)

    def tropical_max_plus(self, x: torch.Tensor, W: torch.Tensor, hard: bool = False) -> torch.Tensor:
        """Compute y_i = max_j (W_{ij} + x_j) exactly (hard=True) or via smooth LogSumExp."""
        orig_dtype = x.dtype
        sums = x.float().unsqueeze(-2) + W.float()
        if hard:
            return sums.max(dim=-1).values.to(orig_dtype)
        tau = self.tau.float()
        return (tau * torch.logsumexp(sums / tau, dim=-1)).to(orig_dtype)

    def tropical_min_plus(self, x: torch.Tensor, W: torch.Tensor, hard: bool = False) -> torch.Tensor:
        """Compute y_i = min_j (W_{ij} + x_j) exactly (hard=True) or via smooth -LogSumExp(-.)."""
        orig_dtype = x.dtype
        sums = x.float().unsqueeze(-2) + W.float()
        if hard:
            return sums.min(dim=-1).values.to(orig_dtype)
        tau = self.tau.float()
        return (-tau * torch.logsumexp(-sums / tau, dim=-1)).to(orig_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm(x)
        if self.n_groups == 1:
            y_max = self.tropical_max_plus(h, self.W_max, hard=False)
            y_min = self.tropical_min_plus(h, self.W_min, hard=False)
        else:
            hg = h.view(B, T, self.n_groups, self.d_group)
            y_max = self.tropical_max_plus(hg, self.W_max, hard=False).reshape(B, T, D)
            y_min = self.tropical_min_plus(hg, self.W_min, hard=False).reshape(B, T, D)
        combined = self.mix(torch.cat([y_max, y_min], dim=-1))
        g = torch.sigmoid(self.gate(h))
        return x + g * combined
