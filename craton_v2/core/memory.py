import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DeltaRuleFastWeights(nn.Module):
    """Test-Time Plastic Fast-Weight Associative Memory via the Online Delta Rule.

    Instead of growing an unbounded KV cache or using purely additive Hebbian updates,
    each head maintains a fixed-size plastic matrix W_t in R^{d_k x d_v} updated per token:

        k_hat = k_t / (||k_t||_2 + eps)
        err_t = W_{t-1} k_hat - v_t
        W_t   = lambda_t * W_{t-1} - eta_t * outer(err_t, k_hat)
        y_t   = W_t q_t

    When eta_t -> 1 and lambda_t -> 1 on orthogonal keys, W_t performs exact one-shot
    associative write AND cleanly overwrites stale values when the same key is rebound!
    """

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.eta_proj = nn.Linear(d_model, n_heads)
        self.decay_proj = nn.Linear(d_model, n_heads)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Process sequence (B, T, D) and return (residual_output, final_fast_weight_state)."""
        B, T, D = x.shape
        H, d = self.n_heads, self.d_head
        h = self.norm(x)

        q = F.normalize(self.q_proj(h).view(B, T, H, d), p=2, dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(h).view(B, T, H, d), p=2, dim=-1, eps=1e-6)
        v = self.v_proj(h).view(B, T, H, d)
        eta = torch.sigmoid(self.eta_proj(h)).unsqueeze(-1)  # (B, T, H, 1)
        lam = torch.sigmoid(self.decay_proj(h) + 2.0).unsqueeze(-1).unsqueeze(-1)  # bias toward retention

        if state is None:
            W = torch.zeros(B, H, d, d, device=x.device, dtype=x.dtype)
        else:
            W = state

        outputs = []
        for t in range(T):
            k_t = k[:, t]  # (B, H, d)
            v_t = v[:, t]
            q_t = q[:, t]
            eta_t = eta[:, t]  # (B, H, 1)
            lam_t = lam[:, t]  # (B, H, 1, 1)

            # Predicted value currently stored under key k_t: (B, H, d)
            pred_v = torch.matmul(W, k_t.unsqueeze(-1)).squeeze(-1)
            delta = (v_t - pred_v) * eta_t  # (B, H, d)

            # Rank-1 delta-rule update: W_t = lam_t * W + delta outer k_t
            W = lam_t * W + delta.unsqueeze(-1) * k_t.unsqueeze(-2)

            # Query updated plastic memory
            y_t = torch.matmul(W, q_t.unsqueeze(-1)).squeeze(-1)
            outputs.append(y_t)

        out = torch.stack(outputs, dim=1).reshape(B, T, D)
        return x + self.out_proj(out), W


def circular_convolve(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """HRR circular convolution binding a (*) b via real FFT."""
    dim = a.shape[-1]
    fa = torch.fft.rfft(a, n=dim, dim=-1)
    fb = torch.fft.rfft(b, n=dim, dim=-1)
    return torch.fft.irfft(fa * fb, n=dim, dim=-1)


def circular_correlate(a: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Approximate unbinding a (#) c = inv(a) (*) c via FFT conjugate correlation."""
    dim = a.shape[-1]
    fa = torch.fft.rfft(a, n=dim, dim=-1)
    fc = torch.fft.rfft(c, n=dim, dim=-1)
    return torch.fft.irfft(torch.conj(fa) * fc, n=dim, dim=-1)


class VSABindingLayer(nn.Module):
    """Differentiable Vector Symbolic Architecture (Holographic Reduced Representation) Layer.

    Forms compositional role-filler bindings via circular convolution across token pairs
    and unbinds structural context without exploding parameter count.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.norm = nn.LayerNorm(d_model)
        self.role_proj = nn.Linear(d_model, d_model)
        self.filler_proj = nn.Linear(d_model, d_model)
        self.query_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        role = F.normalize(self.role_proj(h), p=2, dim=-1, eps=1e-6) * math.sqrt(self.d_model)
        filler = self.filler_proj(h)
        bound = circular_convolve(role, filler)

        # Causal running holographic bundle (superposition of bound role-filler pairs)
        bundle = torch.cumsum(bound, dim=1) / torch.sqrt(
            torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        )
        query_role = F.normalize(self.query_proj(h), p=2, dim=-1, eps=1e-6) * math.sqrt(self.d_model)
        retrieved = circular_correlate(query_role, bundle)
        return x + self.out_proj(retrieved / math.sqrt(self.d_model))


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
        """Deterministic quasi-orthogonal character-trigram hypervector projection."""
        hv = torch.zeros(self.dim, dtype=torch.float32)
        padded = f"^{text}$"
        for i in range(max(1, len(padded) - 2)):
            gram = padded[i : i + 3]
            idx = hash(gram) % self.dim
            sign = 1.0 if ((hash(gram + "_s") & 1) == 0) else -1.0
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
