import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DeltaRuleFastWeights(nn.Module):
    """Test-Time Plastic Fast-Weight Associative Memory via the Chunkwise-Parallel Delta Rule.

    Instead of growing an unbounded KV cache or using purely additive Hebbian updates,
    each head maintains a fixed-size plastic matrix W_t in R^{d_k x d_v} updated per token:

        k_hat = k_t / (||k_t||_2 + eps)
        err_t = W_{t-1} k_hat - v_t
        W_t   = lambda_t * W_{t-1} - eta_t * outer(err_t, k_hat)
        y_t   = W_t q_t

    Phase 1 Upgrade: Uses exact Chunkwise WY Triangular Inversion (DeltaNet scan) with
    chunk_size=16, achieving 100% mathematical equivalence to the token-by-token recurrence
    with dramatically faster CPU & GPU execution.
    """

    def __init__(self, d_model: int, n_heads: int = 4, chunk_size: int = 16):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.chunk_size = max(1, chunk_size)

        self.norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.eta_proj = nn.Linear(d_model, n_heads)
        self.decay_proj = nn.Linear(d_model, n_heads)
        self.out_proj = nn.Linear(d_model, d_model)

    def _prepare_qkv(self, x: torch.Tensor):
        B, T, _ = x.shape
        H, d = self.n_heads, self.d_head
        h = self.norm(x)
        q = F.normalize(self.q_proj(h).float().view(B, T, H, d), p=2, dim=-1, eps=1e-6).transpose(1, 2)
        k = F.normalize(self.k_proj(h).float().view(B, T, H, d), p=2, dim=-1, eps=1e-6).transpose(1, 2)
        v = self.v_proj(h).float().view(B, T, H, d).transpose(1, 2)
        eta = torch.sigmoid(self.eta_proj(h).float()).transpose(1, 2).unsqueeze(-1)  # (B, H, T, 1)
        lam = torch.sigmoid(self.decay_proj(h).float() + 2.0).transpose(1, 2)  # (B, H, T)
        return q, k, v, eta, lam

    def forward_sequential(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact token-by-token reference recurrence (kept for verification & tiny T)."""
        B, T, D = x.shape
        H, d = self.n_heads, self.d_head
        q, k, v, eta, lam = self._prepare_qkv(x)
        W = (
            torch.zeros(B, H, d, d, device=x.device, dtype=torch.float32)
            if state is None
            else state.float().clone()
        )

        outputs = []
        for t in range(T):
            k_t = k[:, :, t]
            v_t = v[:, :, t]
            q_t = q[:, :, t]
            eta_t = eta[:, :, t]
            lam_t = lam[:, :, t].unsqueeze(-1).unsqueeze(-1)

            pred_v = torch.matmul(W, k_t.unsqueeze(-1)).squeeze(-1)
            delta = (v_t - pred_v) * eta_t
            W = lam_t * W + delta.unsqueeze(-1) * k_t.unsqueeze(-2)
            y_t = torch.matmul(W, q_t.unsqueeze(-1)).squeeze(-1)
            outputs.append(y_t)

        out = torch.stack(outputs, dim=2).transpose(1, 2).contiguous().view(B, T, D).to(x.dtype)
        return x + self.out_proj(out), W.to(x.dtype)

    def forward(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact Chunkwise WY Parallel Delta-Rule forward pass (float32-safe under AMP)."""
        B, T, D = x.shape
        H, d = self.n_heads, self.d_head
        if T <= 4 or self.chunk_size == 1:
            return self.forward_sequential(x, state=state)

        q, k, v, eta, lam = self._prepare_qkv(x)
        W = (
            torch.zeros(B, H, d, d, device=x.device, dtype=torch.float32)
            if state is None
            else state.float()
        )

        chunk_outputs = []
        for start in range(0, T, self.chunk_size):
            end = min(T, start + self.chunk_size)
            c_len = end - start
            q_c = q[:, :, start:end]
            k_c = k[:, :, start:end]
            v_c = v[:, :, start:end]
            eta_c = eta[:, :, start:end]
            lam_c = lam[:, :, start:end]

            log_lam = torch.log(lam_c.clamp(min=1e-5))
            cum_log = torch.cumsum(log_lam, dim=-1)  # (B, H, c_len)
            cum_log_prev = F.pad(cum_log[..., :-1], (1, 0), value=0.0)

            mask_strict = torch.tril(torch.ones(c_len, c_len, device=x.device, dtype=torch.bool), diagonal=-1)
            mask_lower = torch.tril(torch.ones(c_len, c_len, device=x.device, dtype=torch.bool), diagonal=0)

            diff_prev = (cum_log_prev.unsqueeze(-1) - cum_log.unsqueeze(-2)).clamp(max=0.0)
            decay_prev = torch.where(mask_strict, torch.exp(diff_prev), torch.zeros_like(diff_prev))

            kk = torch.matmul(k_c, k_c.transpose(-1, -2))
            A = eta_c * (decay_prev * kk)  # strictly lower triangular (B, H, c_len, c_len)

            W0_k = torch.matmul(k_c, W.transpose(-1, -2))
            R = eta_c * (v_c - torch.exp(cum_log_prev).unsqueeze(-1) * W0_k)

            eye = torch.eye(c_len, device=x.device, dtype=torch.float32).view(1, 1, c_len, c_len)
            U = torch.linalg.solve_triangular(eye + A, R, upper=False, unitriangular=True)

            diff_out = (cum_log.unsqueeze(-1) - cum_log.unsqueeze(-2)).clamp(max=0.0)
            decay_out = torch.where(mask_lower, torch.exp(diff_out), torch.zeros_like(diff_out))
            qk = torch.matmul(q_c, k_c.transpose(-1, -2))
            W0_q = torch.matmul(q_c, W.transpose(-1, -2))

            y_c = torch.exp(cum_log).unsqueeze(-1) * W0_q + torch.matmul(decay_out * qk, U)
            chunk_outputs.append(y_c)

            gamma_end = torch.exp(cum_log[..., -1:]).unsqueeze(-1)
            scale_end = torch.exp((cum_log[..., -1:] - cum_log).clamp(max=0.0)).unsqueeze(-1)
            W = gamma_end * W + torch.matmul((U * scale_end).transpose(-1, -2), k_c)

        out = torch.cat(chunk_outputs, dim=2).transpose(1, 2).contiguous().view(B, T, D).to(x.dtype)
        return x + self.out_proj(out), W.to(x.dtype)


def circular_convolve(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """HRR circular convolution binding a (*) b via real FFT (float32-safe for AMP/CUDA)."""
    orig_dtype = a.dtype
    dim = a.shape[-1]
    fa = torch.fft.rfft(a.float(), n=dim, dim=-1)
    fb = torch.fft.rfft(b.float(), n=dim, dim=-1)
    return torch.fft.irfft(fa * fb, n=dim, dim=-1).to(orig_dtype)


def circular_correlate(a: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Approximate unbinding a (#) c = inv(a) (*) c via FFT conjugate correlation (float32-safe)."""
    orig_dtype = a.dtype
    dim = a.shape[-1]
    fa = torch.fft.rfft(a.float(), n=dim, dim=-1)
    fc = torch.fft.rfft(c.float(), n=dim, dim=-1)
    return torch.fft.irfft(torch.conj(fa) * fc, n=dim, dim=-1).to(orig_dtype)


class VSABindingLayer(nn.Module):
    """Differentiable Vector Symbolic Architecture (Holographic Reduced Representation) Layer.

    Forms compositional role-filler bindings via circular convolution and maintains a
    length-invariant exponentially-decayed holographic superposition so local mathematical
    context stays sharp at arbitrary OOD sequence lengths.
    """

    def __init__(self, d_model: int, init_decay: float = 0.92):
        super().__init__()
        self.d_model = d_model
        self.norm = nn.LayerNorm(d_model)
        self.role_proj = nn.Linear(d_model, d_model)
        self.filler_proj = nn.Linear(d_model, d_model)
        self.query_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        raw_gamma = math.log(init_decay / (1.0 - init_decay))
        self.raw_gamma = nn.Parameter(torch.tensor(raw_gamma, dtype=torch.float32))

    @property
    def gamma(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_gamma).clamp(min=0.5, max=0.995)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm(x)
        role = F.normalize(self.role_proj(h).float(), p=2, dim=-1, eps=1e-6) * math.sqrt(D)
        filler = self.filler_proj(h).float()
        bound = circular_convolve(role, filler)

        # Length-invariant decayed holographic bundle: M[t, s] = gamma^(t - s) for s <= t
        idx = torch.arange(T, device=x.device, dtype=torch.float32)
        dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(min=0.0)
        mask_lower = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=0)
        M = torch.where(mask_lower, self.gamma.float() ** dist, torch.zeros_like(dist))
        # Normalize each row by L2 norm so bundle variance stays unit-invariant at any length T
        row_norm = torch.sqrt((M * M).sum(dim=-1, keepdim=True).clamp(min=1e-6))
        M_norm = M / row_norm

        bundle = torch.matmul(M_norm, bound)
        query_role = F.normalize(self.query_proj(h).float(), p=2, dim=-1, eps=1e-6) * math.sqrt(D)
        retrieved = circular_correlate(query_role, bundle)
        return x + self.out_proj((retrieved / math.sqrt(D)).to(x.dtype))


class EpisodicVSABank:
    """Persistent external Hyperdimensional VSA episodic memory for verified math lemmas/solutions.

    Stores symbolic problem-to-solution associations inside a fixed-dimension holographic trace
    plus exact cosine-indexed episode records for retrieval-augmented math reasoning.
    """

    def __init__(self, dim: int = 256, seed: int = 42):
        self.dim = dim
        self.rng = torch.Generator().manual_seed(seed)
        self.hologram = torch.zeros(dim, dtype=torch.float32)
        self.episodes: list[dict] = []
        self._key_vectors: list[torch.Tensor] = []

    def _text_to_hv(self, text: str) -> torch.Tensor:
        """Deterministic quasi-orthogonal character-trigram hypervector projection (restart-safe)."""
        import hashlib

        hv = torch.zeros(self.dim, dtype=torch.float32)
        padded = f"^{text}$"
        for i in range(max(1, len(padded) - 2)):
            gram = padded[i : i + 3].encode("utf-8", errors="replace")
            digest = hashlib.blake2b(gram, digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dim
            sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
            hv[idx] += sign
        return F.normalize(hv, p=2, dim=-1, eps=1e-6)

    def write(self, problem: str, solution: str, metadata: dict | None = None) -> None:
        key = self._text_to_hv(problem)
        val = self._text_to_hv(solution)
        self.hologram = self.hologram + circular_convolve(key, val)
        self._key_vectors.append(key)
        self.episodes.append({"problem": problem, "solution": solution, "metadata": metadata or {}})

    def query_hologram(self, problem: str) -> torch.Tensor:
        """Unbind approximate solution hypervector from the single fixed-size hologram."""
        key = self._text_to_hv(problem)
        return circular_correlate(key, self.hologram)

    def retrieve(self, problem: str, top_k: int = 3) -> list[dict]:
        if not self.episodes:
            return []
        q = self._text_to_hv(problem)
        keys = torch.stack(self._key_vectors, dim=0)
        sims = torch.matmul(keys, q)
        k = min(top_k, len(self.episodes))
        vals, idxs = torch.topk(sims, k=k)
        return [
            {**self.episodes[int(idx)], "similarity": float(val)}
            for val, idx in zip(vals, idxs)
        ]
