from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .geometry import MixedCurvatureSpace, apply_rope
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

    # Length-invariance & positional geometry
    use_pos_emb: bool = False  # Craton v2 relies on isometric RoPE + ALiBi by default
    use_rope: bool = True
    use_alibi: bool = True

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
    target_ponder_steps: float = 2.5
    ponder_loss_weight: float = 0.005
    mdl_loss_weight: float = 1e-4

    fast_weight_chunk_size: int = 32
    tropical_groups: int | None = None
    residual_scale: float | None = None
    gradient_checkpointing: bool = False


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, use_rope: bool = False):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_rope = use_rope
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
        if self.use_rope:
            q = apply_rope(q)
            k = apply_rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return x + self.out(y)


class CratonV2Block(nn.Module):
    """Single modular Craton v2 block integrating geometry, algebra, dynamics, and plastic memory."""

    def __init__(self, cfg: CratonV2Config):
        super().__init__()
        self.cfg = cfg

        if cfg.use_hyperbolic:
            self.geometry = MixedCurvatureSpace(
                cfg.d_model,
                n_heads=cfg.n_heads,
                use_rope=cfg.use_rope,
                use_alibi=cfg.use_alibi,
            )
        else:
            self.geometry = CausalSelfAttention(
                cfg.d_model, cfg.n_heads, cfg.dropout, use_rope=cfg.use_rope
            )

        self.fast_weights = (
            DeltaRuleFastWeights(cfg.d_model, cfg.n_heads, chunk_size=cfg.fast_weight_chunk_size)
            if cfg.use_fast_weights
            else None
        )
        self.vsa = VSABindingLayer(cfg.d_model) if cfg.use_vsa else None
        self.clifford = CliffordGeometricLayer(cfg.d_model) if cfg.use_clifford else None

        trop_groups = cfg.tropical_groups if cfg.tropical_groups is not None else cfg.n_heads
        if cfg.d_model % trop_groups != 0:
            trop_groups = 1
        self.tropical = (
            TropicalBellmanLayer(cfg.d_model, n_groups=trop_groups) if cfg.use_tropical else None
        )

        if cfg.use_symplectic:
            self.dynamics = SymplecticHamiltonianBlock(
                cfg.d_model,
                max_steps=cfg.symplectic_steps,
                dt=cfg.symplectic_dt,
                adaptive_halting=cfg.use_adaptive_halting,
                target_steps=cfg.target_ponder_steps,
            )
        else:
            self.dynamics = None
            self.ffn_norm = nn.LayerNorm(cfg.d_model)
            self.ffn = nn.Sequential(
                nn.Linear(cfg.d_model, 4 * cfg.d_model),
                nn.GELU(),
                nn.Linear(4 * cfg.d_model, cfg.d_model),
            )

        # Learnable LayerScale parameters per sublayer prevent init interference across 6 stacked modules
        active_sublayers = 2 + sum(
            1 for m in (self.fast_weights, self.vsa, self.clifford, self.tropical) if m is not None
        )
        init_scale = (
            cfg.residual_scale
            if cfg.residual_scale is not None
            else 1.0 / math.sqrt(max(1, cfg.n_layers * active_sublayers / 2.0))
        )
        self.ls_geom = nn.Parameter(torch.full((cfg.d_model,), init_scale))
        self.ls_fw = nn.Parameter(torch.full((cfg.d_model,), init_scale)) if self.fast_weights is not None else None
        self.ls_vsa = nn.Parameter(torch.full((cfg.d_model,), init_scale)) if self.vsa is not None else None
        self.ls_clif = nn.Parameter(torch.full((cfg.d_model,), init_scale * 0.5)) if self.clifford is not None else None
        self.ls_trop = nn.Parameter(torch.full((cfg.d_model,), init_scale)) if self.tropical is not None else None
        self.ls_dyn = nn.Parameter(torch.full((cfg.d_model,), init_scale))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        stats = {
            "ponder_cost": torch.tensor(1.0, device=x.device),
            "ponder_kl": torch.tensor(0.0, device=x.device),
            "energy_drift": torch.tensor(0.0, device=x.device),
        }

        x = x + self.ls_geom * (self.geometry(x) - x)

        if self.fast_weights is not None:
            fw_out, _ = self.fast_weights(x)
            x = x + self.ls_fw * (fw_out - x)
        if self.vsa is not None:
            x = x + self.ls_vsa * (self.vsa(x) - x)
        if self.clifford is not None:
            x = x + self.ls_clif * (self.clifford(x) - x)
        if self.tropical is not None:
            x = x + self.ls_trop * (self.tropical(x) - x)

        if self.dynamics is not None:
            dyn_out, d_stats = self.dynamics(x, return_stats=True)
            x = x + self.ls_dyn * (dyn_out - x)
            stats["ponder_cost"] = d_stats["ponder_cost"]
            stats["ponder_kl"] = d_stats["ponder_kl"]
            stats["energy_drift"] = d_stats["energy_drift"]
        else:
            x = x + self.ls_dyn * self.ffn(self.ffn_norm(x))

        return x, stats


class CratonV2Model(nn.Module):
    """Craton v2 Non-Euclidean, Symplectic, Plastic-Memory Research Core."""

    def __init__(self, cfg: CratonV2Config):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.2)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model) if cfg.use_pos_emb else None
        self.blocks = nn.ModuleList([CratonV2Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def mdl_complexity_penalty(self) -> torch.Tensor:
        """Differentiable MDL proxy L(H): normalized log-scale weight codelength penalty."""
        total = torch.zeros((), device=self.token_emb.weight.device, dtype=torch.float32)
        count = 0
        for name, p in self.named_parameters():
            if p.requires_grad and "token_emb" not in name and p.ndim >= 2:
                p32 = p.float()
                total = total + torch.log1p((p32 * p32) * 100.0).mean()
                count += 1
        return total / max(1, count)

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

        x = self.token_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(0, T, device=idx.device, dtype=torch.long)
            x = x + self.pos_emb(pos)

        ponder_costs = []
        ponder_kls = []
        energy_drifts = []
        use_ckpt = self.training and self.cfg.gradient_checkpointing and torch.is_grad_enabled()
        for block in self.blocks:
            if use_ckpt:
                x, stats = checkpoint(block, x, use_reentrant=False)
            else:
                x, stats = block(x)
            ponder_costs.append(stats["ponder_cost"])
            ponder_kls.append(stats["ponder_kl"])
            energy_drifts.append(stats["energy_drift"])

        logits = self.lm_head(self.norm_f(x))
        out: dict[str, torch.Tensor] = {
            "logits": logits,
            "ponder_cost": torch.stack(ponder_costs).float().mean(),
            "ponder_kl": torch.stack(ponder_kls).float().mean(),
            "energy_drift": torch.stack(energy_drifts).float().mean(),
        }

        if targets is not None:
            ce_loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )
            mdl_pen = self.mdl_complexity_penalty()
            total_loss = (
                ce_loss
                + self.cfg.ponder_loss_weight * out["ponder_kl"]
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
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0, use_rope: bool = False):
        super().__init__()
        self.attn = CausalSelfAttention(d_model, n_heads, dropout, use_rope=use_rope)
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

    def __init__(self, cfg: CratonV2Config, d_ff: int | None = None, use_rope: bool = False):
        super().__init__()
        self.cfg = cfg
        self.use_rope = use_rope
        ff_dim = d_ff or (4 * cfg.d_model)
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.2)
        self.pos_emb = None if use_rope else nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                VanillaTransformerBlock(cfg.d_model, cfg.n_heads, ff_dim, cfg.dropout, use_rope=use_rope)
                for _ in range(cfg.n_layers)
            ]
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

        x = self.token_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(0, T, device=idx.device, dtype=torch.long)
            x = x + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.norm_f(x))

        out: dict[str, torch.Tensor] = {
            "logits": logits,
            "ponder_cost": torch.tensor(float(self.cfg.n_layers), device=idx.device),
            "ponder_kl": torch.tensor(0.0, device=idx.device),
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
