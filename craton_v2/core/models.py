from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import MixedCurvatureSpace
from .algebra import CliffordGeometricLayer, TropicalBellmanLayer
from .dynamics import SymplecticHamiltonianBlock
from .memory import DeltaRuleFastWeights, VSABindingLayer


@dataclass
class CratonV2Config:
    vocab_size: int = 128
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    max_seq_len: int = 256
    dropout: float = 0.0

    # Novel research toggles (for strict ablation shootouts)
    use_hyperbolic: bool = True
    use_symplectic: bool = True
    use_clifford: bool = True
    use_tropical: bool = True
    use_fast_weights: bool = True
    use_vsa: bool = True
    use_adaptive_halting: bool = True
    symplectic_steps: int = 4
    symplectic_dt: float = 0.15
    ponder_loss_weight: float = 0.01
    mdl_loss_weight: float = 1e-4


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return x + self.out(y)


class CratonV2Block(nn.Module):
    """Single modular Craton v2 block integrating geometry, algebra, dynamics, and plastic memory."""

    def __init__(self, cfg: CratonV2Config):
        super().__init__()
        self.cfg = cfg

        self.geometry = MixedCurvatureSpace(cfg.d_model) if cfg.use_hyperbolic else CausalSelfAttention(
            cfg.d_model, cfg.n_heads, cfg.dropout
        )
        self.fast_weights = DeltaRuleFastWeights(cfg.d_model, cfg.n_heads) if cfg.use_fast_weights else None
        self.vsa = VSABindingLayer(cfg.d_model) if cfg.use_vsa else None
        self.clifford = CliffordGeometricLayer(cfg.d_model) if cfg.use_clifford else None
        self.tropical = TropicalBellmanLayer(cfg.d_model) if cfg.use_tropical else None

        if cfg.use_symplectic:
            self.dynamics = SymplecticHamiltonianBlock(
                cfg.d_model,
                max_steps=cfg.symplectic_steps,
                dt=cfg.symplectic_dt,
                adaptive_halting=cfg.use_adaptive_halting,
            )
        else:
            self.dynamics = None
            self.ffn_norm = nn.LayerNorm(cfg.d_model)
            self.ffn = nn.Sequential(
                nn.Linear(cfg.d_model, 4 * cfg.d_model),
                nn.GELU(),
                nn.Linear(4 * cfg.d_model, cfg.d_model),
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        stats = {
            "ponder_cost": torch.tensor(1.0, device=x.device),
            "energy_drift": torch.tensor(0.0, device=x.device),
        }

        x = self.geometry(x)

        if self.fast_weights is not None:
            x, _ = self.fast_weights(x)
        if self.vsa is not None:
            x = self.vsa(x)
        if self.clifford is not None:
            x = self.clifford(x)
        if self.tropical is not None:
            x = self.tropical(x)

        if self.dynamics is not None:
            x, d_stats = self.dynamics(x, return_stats=True)
            stats["ponder_cost"] = d_stats["ponder_cost"]
            stats["energy_drift"] = d_stats["energy_drift"]
        else:
            x = x + self.ffn(self.ffn_norm(x))

        return x, stats


class CratonV2Model(nn.Module):
    """Craton v2 Non-Euclidean, Symplectic, Plastic-Memory Research Core."""

    def __init__(self, cfg: CratonV2Config):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList([CratonV2Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying for parameter efficiency & lower MDL codelength
        self.lm_head.weight = self.token_emb.weight

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def mdl_complexity_penalty(self) -> torch.Tensor:
        """Differentiable MDL proxy L(H): L1-log-scale weight codelength penalty."""
        total = torch.tensor(0.0, device=self.token_emb.weight.device)
        for p in self.parameters():
            if p.requires_grad:
                total = total + torch.log1p((p * p) * 100.0).mean()
        return total

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> dict[str, torch.Tensor]:
        B, T = idx.shape
        if T > self.cfg.max_seq_len:
            idx = idx[:, -self.cfg.max_seq_len :]
            if targets is not None:
                targets = targets[:, -self.cfg.max_seq_len :]
            T = self.cfg.max_seq_len

        pos = torch.arange(0, T, device=idx.device, dtype=torch.long)
        x = self.token_emb(idx) + self.pos_emb(pos)

        ponder_costs = []
        energy_drifts = []
        for block in self.blocks:
            x, stats = block(x)
            ponder_costs.append(stats["ponder_cost"])
            energy_drifts.append(stats["energy_drift"])

        logits = self.lm_head(self.norm_f(x))
        out: dict[str, torch.Tensor] = {
            "logits": logits,
            "ponder_cost": torch.stack(ponder_costs).mean(),
            "energy_drift": torch.stack(energy_drifts).mean(),
        }

        if targets is not None:
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )
            mdl_pen = self.mdl_complexity_penalty()
            total_loss = (
                ce_loss
                + self.cfg.ponder_loss_weight * out["ponder_cost"]
                + self.cfg.mdl_loss_weight * mdl_pen
            )
            out["ce_loss"] = ce_loss
            out["mdl_penalty"] = mdl_pen
            out["loss"] = total_loss

        return out

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq_len :]
            logits = self.forward(idx_cond)["logits"][:, -1, :]
            if temperature <= 0.0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if eos_token_id is not None and (next_id == eos_token_id).all():
                break
        return idx


class VanillaTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attn(x)
        return x + self.ffn(self.norm(x))


class VanillaTransformerBaseline(nn.Module):
    """Parameter-matched standard Pre-LN Euclidean Transformer for fair scientific shootouts."""

    def __init__(self, cfg: CratonV2Config, d_ff: int | None = None):
        super().__init__()
        self.cfg = cfg
        ff_dim = d_ff or (4 * cfg.d_model)
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(
            [VanillaTransformerBlock(cfg.d_model, cfg.n_heads, ff_dim, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.norm_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> dict[str, torch.Tensor]:
        B, T = idx.shape
        if T > self.cfg.max_seq_len:
            idx = idx[:, -self.cfg.max_seq_len :]
            if targets is not None:
                targets = targets[:, -self.cfg.max_seq_len :]
            T = self.cfg.max_seq_len

        pos = torch.arange(0, T, device=idx.device, dtype=torch.long)
        x = self.token_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.norm_f(x))

        out: dict[str, torch.Tensor] = {
            "logits": logits,
            "ponder_cost": torch.tensor(float(self.cfg.n_layers), device=idx.device),
            "energy_drift": torch.tensor(0.0, device=idx.device),
        }
        if targets is not None:
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )
            out["ce_loss"] = ce_loss
            out["loss"] = ce_loss
        return out

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq_len :]
            logits = self.forward(idx_cond)["logits"][:, -1, :]
            if temperature <= 0.0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if eos_token_id is not None and (next_id == eos_token_id).all():
                break
        return idx
