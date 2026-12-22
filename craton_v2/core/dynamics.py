import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SymplecticHamiltonianBlock(nn.Module):
    """Reversible Symplectic (Leapfrog / Stormer-Verlet) Hamiltonian Compute Engine
    with Energy-Driven Adaptive Halting.

    State is split into generalized position q (semantic state) and momentum p (reasoning velocity),
    both in R^{d_half} where d_half = d_model // 2.

    Separable Hamiltonian:
        H(q, p; u) = T(p) + V(q; u)
        T(p) = 0.5 * sum_i (m_i^{-1} p_i^2)
        V(q; u) = sum_k log(cosh(W_q q + W_u u + b)_k)  # smooth C^inf convex-like potential

    Because log(cosh(z)) has exact closed-form derivative tanh(z), we obtain analytic
    dV/dq and dT/dp without second-order autograd overhead, and Leapfrog integration is
    strictly symplectic (volume-preserving) and exactly time-reversible!
    """

    def __init__(
        self,
        d_model: int,
        max_steps: int = 6,
        dt: float = 0.2,
        d_hidden: int | None = None,
        adaptive_halting: bool = True,
    ):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"SymplecticHamiltonianBlock requires even d_model, got {d_model}")
        self.d_model = d_model
        self.d_half = d_model // 2
        self.max_steps = max_steps
        self.dt = dt
        self.adaptive_halting = adaptive_halting
        d_pot = d_hidden or (2 * self.d_half)

        # Potential V(q; u) = sum_k alpha_k * log(cosh((W_q q + W_u u + b)_k))
        self.W_q = nn.Parameter(torch.randn(d_pot, self.d_half) * (1.0 / math.sqrt(self.d_half)))
        self.W_u = nn.Linear(d_model, d_pot)
        self.alpha_pot = nn.Parameter(torch.ones(d_pot) * 0.5)

        # Inverse mass diagonal for kinetic energy T(p) = 0.5 * p^T diag(inv_mass) p
        self.raw_inv_mass = nn.Parameter(torch.zeros(self.d_half))

        # Halting controller: inspects [q, p, kinetic_energy] to decide probability of settling
        self.halt_head = nn.Linear(d_model + 1, 1)
        # Learnable dissipative projection only at final readout
        self.readout = nn.Linear(d_model, d_model)

    @property
    def inv_mass(self) -> torch.Tensor:
        return F.softplus(self.raw_inv_mass).clamp(min=0.1, max=5.0)

    def potential_energy(self, q: torch.Tensor, u_bias: torch.Tensor) -> torch.Tensor:
        """Compute scalar potential V(q; u) of shape (...,)."""
        z = F.linear(q, self.W_q) + u_bias
        # log(cosh(z)) = |z| + softplus(-2|z|) - log(2) (overflow-safe)
        abs_z = z.abs()
        log_cosh = abs_z + F.softplus(-2.0 * abs_z) - math.log(2.0)
        return (log_cosh * F.softplus(self.alpha_pot)).sum(dim=-1)

    def kinetic_energy(self, p: torch.Tensor) -> torch.Tensor:
        """Compute scalar kinetic energy T(p) of shape (...,)."""
        return 0.5 * ((p * p) * self.inv_mass).sum(dim=-1)

    def hamiltonian(self, q: torch.Tensor, p: torch.Tensor, u_bias: torch.Tensor) -> torch.Tensor:
        return self.kinetic_energy(p) + self.potential_energy(q, u_bias)

    def grad_V_q(self, q: torch.Tensor, u_bias: torch.Tensor) -> torch.Tensor:
        """Exact analytic gradient dV/dq."""
        z = F.linear(q, self.W_q) + u_bias
        dz = F.softplus(self.alpha_pot) * torch.tanh(z)
        return F.linear(dz, self.W_q.t())

    def grad_T_p(self, p: torch.Tensor) -> torch.Tensor:
        """Exact analytic gradient dT/dp = inv_mass * p."""
        return p * self.inv_mass

    def leapfrog_step(
        self, q: torch.Tensor, p: torch.Tensor, u_bias: torch.Tensor, dt: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One symplectic Stormer-Verlet step."""
        h = self.dt if dt is None else dt
        p_half = p - 0.5 * h * self.grad_V_q(q, u_bias)
        q_next = q + h * self.grad_T_p(p_half)
        p_next = p_half - 0.5 * h * self.grad_V_q(q_next, u_bias)
        return q_next, p_next

    def leapfrog_inverse(
        self, q_next: torch.Tensor, p_next: torch.Tensor, u_bias: torch.Tensor, dt: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact inverse of leapfrog_step (time-reversal symmetry)."""
        h = self.dt if dt is None else dt
        p_half = p_next + 0.5 * h * self.grad_V_q(q_next, u_bias)
        q = q_next - h * self.grad_T_p(p_half)
        p = p_half + 0.5 * h * self.grad_V_q(q, u_bias)
        return q, p

    def forward(
        self, x: torch.Tensor, return_stats: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run up to max_steps symplectic orbits with energy-aware adaptive halting."""
        u_bias = self.W_u(x)
        q, p = torch.split(x, self.d_half, dim=-1)

        if not self.adaptive_halting or self.max_steps == 1:
            for _ in range(self.max_steps):
                q, p = self.leapfrog_step(q, p, u_bias)
            out = x + self.readout(torch.cat([q, p], dim=-1))
            if return_stats:
                e0 = self.hamiltonian(*torch.split(x, self.d_half, dim=-1), u_bias)
                e1 = self.hamiltonian(q, p, u_bias)
                return out, {
                    "ponder_cost": torch.tensor(float(self.max_steps), device=x.device),
                    "energy_drift": (e1 - e0).abs().mean(),
                }
            return out

        B, T, _ = x.shape
        remaining = torch.ones(B, T, 1, device=x.device, dtype=x.dtype)
        acc_state = torch.zeros_like(x)
        ponder_cost = torch.zeros(B, T, 1, device=x.device, dtype=x.dtype)

        e_init = self.hamiltonian(q, p, u_bias)
        e_last = e_init

        for step in range(self.max_steps):
            q, p = self.leapfrog_step(q, p, u_bias)
            state = torch.cat([q, p], dim=-1)
            ke = self.kinetic_energy(p).unsqueeze(-1)
            e_last = self.hamiltonian(q, p, u_bias)

            if step == self.max_steps - 1:
                halt_prob = torch.ones_like(remaining)
                step_weight = remaining
            else:
                halt_logits = self.halt_head(torch.cat([state, ke], dim=-1))
                halt_prob = torch.sigmoid(halt_logits)
                step_weight = remaining * halt_prob

            acc_state = acc_state + step_weight * state
            ponder_cost = ponder_cost + remaining
            remaining = remaining * (1.0 - halt_prob)

        out = x + self.readout(acc_state)
        if return_stats:
            return out, {
                "ponder_cost": ponder_cost.mean(),
                "energy_drift": (e_last - e_init).abs().mean(),
            }
        return out
