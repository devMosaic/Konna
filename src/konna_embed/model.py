"""Kanikonna PyTorch prototype (DESIGN.md §7).

Implements the Phase-1 architecture contract:
  * byte-BPE ids -> token embedding E ∈ R^(V×d), RoPE θ=1e6 applied per head
  * one shared block repeated ``n_loop`` times with per-step scalar gates:
      h' = h + g_s · (BidirectionalGLA(LN(h)) + DWConv7(LN(h)))
      h'' = h' + g_s · SwiGLU(LN(h'))
  * masked mean pooling over content tokens (task token excluded)
  * dense MRL head (640/320/160/80/32) with re-L2 + STE INT8/binary QAT
  * sparse hashed n-gram + W_lex head
  * compact ColBERT 128-d per-token projection
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import KonnaConfig
from .qat import (
    quantize_binary_ste,
    quantize_int8_ste,
    quantize_vector_int8_ste,
    quantize_weight_ste,
)


# ------------------------------------------------------- weight-QAT modules
class QATLinear(nn.Linear):
    """nn.Linear whose weight can be fake-quantized with STE during forward."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__(in_features, out_features, bias=bias)
        self.weight_qat_mode = "none"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if self.weight_qat_mode != "none":
            weight = quantize_weight_ste(weight, self.weight_qat_mode)
        return F.linear(x, weight, self.bias)


class QATEmbedding(nn.Embedding):
    """nn.Embedding with per-row INT8 / group INT4 weight QAT."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__(num_embeddings, embedding_dim)
        self.weight_qat_mode = "none"

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if self.weight_qat_mode != "none":
            weight = quantize_weight_ste(weight, self.weight_qat_mode)
        return F.embedding(
            input,
            weight,
            self.padding_idx,
            self.max_norm,
            self.norm_type,
            self.scale_grad_by_freq,
            self.sparse,
        )


class QATConv1d(nn.Conv1d):
    """Depthwise Conv1d with per-output-channel weight QAT (matches export)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight_qat_mode = "none"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if self.weight_qat_mode != "none":
            rows = weight.shape[0]
            quantized = quantize_weight_ste(
                weight.reshape(rows, -1), self.weight_qat_mode
            )
            weight = quantized.reshape_as(weight)
        return F.conv1d(
            x,
            weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


def _autocast_active(device_type: str) -> bool:
    """Return whether autocast is active for ``device_type`` (torch>=2.1)."""
    try:
        return bool(torch.is_autocast_enabled(device_type))
    except TypeError:
        # Older torch: no device_type argument; CPU has a separate probe.
        if device_type == "cuda":
            return bool(torch.is_autocast_enabled())
        probe = getattr(torch, "is_autocast_cpu_enabled", None)
        return bool(probe()) if probe is not None else False
    except Exception:
        return False


def _autocast_off(device: torch.device):
    """Context disabling autocast so FP32 scans are not silently cast down."""
    if not _autocast_active(device.type):
        return contextlib.nullcontext()
    try:
        return torch.autocast(device_type=device.type, enabled=False)
    except Exception:
        return contextlib.nullcontext()


# ---------------------------------------------------------------- RoPE
def build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 1_000_000.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``cos, sin`` each of shape ``(seq_len, head_dim)``.

    Uses the rotate-half convention: the first and second halves of each head
    are rotated against each other.
    """
    exponents = (
        torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim
    )
    freqs = 1.0 / (float(theta) ** exponents)
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = positions[:, None] * freqs[None, :]
    cos = torch.cos(angles).to(dtype)
    sin = torch.sin(angles).to(dtype)
    return torch.cat([cos, cos], dim=-1), torch.cat([sin, sin], dim=-1)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply RoPE to ``x`` of shape ``(B, H, T, Dh)`` in float32."""
    orig_dtype = x.dtype
    xf = x.float()
    half = xf.shape[-1] // 2
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    c = cos[None, None, :, :].to(dtype=torch.float32, device=xf.device)
    s = sin[None, None, :, :].to(dtype=torch.float32, device=xf.device)
    return (xf * c + rotated * s).to(orig_dtype)


# ---------------------------------------------------------------- norms
class RMSNorm(nn.Module):
    """Single-pass RMSNorm with FP32 accumulation and learned gain."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight.to(x.dtype)


# ------------------------------------------------------- bidirectional GLA
class BidirectionalGLA(nn.Module):
    """Gated linear attention with forward + backward scans (§7.6A).

    Per head:
        S_t = β_t (k_t ⊗ v_t) + γ S_{t-1}
        z_t = β_t k_t + γ z_{t-1}
        o_t = (q_tᵀ S_t) / (q_tᵀ z_t + ε)

    RoPE is applied to q and k before both scans.  The backward scan runs on the
    time-flipped sequence and its output is flipped back, then the two outputs
    are summed.  Sparse/padded keys contribute zero state (k, v and β masked).
    """

    def __init__(self, config: KonnaConfig):
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.eps = 1e-6
        self.rope_theta = config.rope_theta

        self.qkv_beta = QATLinear(self.d_model, 4 * self.d_model, bias=False)
        self.o_proj = QATLinear(self.d_model, self.d_model, bias=False)
        self.dwconv = QATConv1d(
            self.d_model,
            self.d_model,
            kernel_size=config.dwconv_kernel,
            padding=config.dwconv_kernel // 2,
            groups=self.d_model,
            bias=False,
        )
        self.scan_chunk_size = 64
        decay = float(config.attn_decay_init)
        raw_init = math.log(decay / (1.0 - decay))
        self.decay_raw = nn.Parameter(torch.full((self.n_heads,), raw_init))
        self._rope_cache: Optional[Tuple[int, torch.device, torch.Tensor, torch.Tensor]] = None

    def _get_rope(
        self, seq_len: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cache = self._rope_cache
        if (
            cache is None
            or cache[0] != seq_len
            or cache[1] != device
        ):
            cos, sin = build_rope_cache(
                seq_len,
                self.head_dim,
                theta=self.rope_theta,
                device=device,
                dtype=torch.float32,
            )
            self._rope_cache = (seq_len, device, cos, sin)
            cache = self._rope_cache
        return cache[2], cache[3]

    def _scan_naive(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        gamma: torch.Tensor,
    ) -> torch.Tensor:
        """Reference token-by-token scan over (B,H,T,Dh); slow, used for tests."""
        orig_dtype = q.dtype
        acc_dtype = (
            torch.float32
            if orig_dtype in (torch.float16, torch.bfloat16)
            else orig_dtype
        )
        q = q.to(acc_dtype)
        k = k.to(acc_dtype)
        v = v.to(acc_dtype)
        beta = beta.to(acc_dtype)
        gamma = gamma.to(acc_dtype)

        bsz, n_heads, seq_len, head_dim = q.shape
        if seq_len == 0:
            return q.new_zeros((bsz, n_heads, 0, head_dim)).to(orig_dtype)
        state = q.new_zeros((bsz, n_heads, head_dim, head_dim))
        normalizer = q.new_zeros((bsz, n_heads, head_dim))
        gs = gamma.view(1, n_heads, 1, 1)
        gz = gamma.view(1, n_heads, 1)

        outputs = []
        for t in range(seq_len):
            qt = q[:, :, t]
            kt = k[:, :, t]
            vt = v[:, :, t]
            bt = beta[:, :, t].unsqueeze(-1)
            kv = kt.unsqueeze(-1) * vt.unsqueeze(-2)
            state = gs * state + bt.unsqueeze(-1) * kv
            normalizer = gz * normalizer + bt * kt
            num = torch.einsum("bhd,bhde->bhe", qt, state)
            den = (qt * normalizer).sum(dim=-1, keepdim=True) + self.eps
            outputs.append(num / den)
        out = torch.stack(outputs, dim=2)
        return out.to(orig_dtype)

    def _scan(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        gamma: torch.Tensor,
    ) -> torch.Tensor:
        """Chunked O(T·C·d + (T/C)·d²) scan over (B,H,T,Dh).

        Within a chunk of size C <= 64 the local recurrence is evaluated with
        one C×C causal decay matmul; chunk states are propagated with a short
        loop (~T/C matrix multiplies instead of T Python steps).  This keeps
        GPU training practical, including for T=2048, while remaining exactly
        equivalent to :meth:`_scan_naive` up to floating-point associativity.
        """
        orig_dtype = q.dtype
        acc_dtype = (
            torch.float32
            if orig_dtype in (torch.float16, torch.bfloat16)
            else orig_dtype
        )
        q = q.to(acc_dtype)
        k = k.to(acc_dtype)
        v = v.to(acc_dtype)
        beta = beta.to(acc_dtype)
        gamma = gamma.to(acc_dtype).clamp_min(1e-12)

        bsz, n_heads, seq_len, head_dim = q.shape
        if seq_len == 0:
            return q.new_zeros((bsz, n_heads, 0, head_dim)).to(orig_dtype)
        device = q.device
        chunk_size = max(1, int(self.scan_chunk_size))
        # scalar decay state before the current chunk
        state = q.new_zeros((bsz, n_heads, head_dim, head_dim))
        z_state = q.new_zeros((bsz, n_heads, head_dim))
        gamma_mat = gamma.view(1, n_heads, 1, 1)
        gamma_vec = gamma.view(1, n_heads, 1)
        num_chunks = []
        den_chunks = []

        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            length = end - start
            qc = q[:, :, start:end]
            kc = k[:, :, start:end]
            vc = v[:, :, start:end]
            bc = beta[:, :, start:end]

            idx = torch.arange(length, device=device, dtype=acc_dtype)
            diff = idx[:, None] - idx[None, :]
            causal = diff >= 0
            decay = torch.pow(
                gamma_mat,
                diff.clamp_min(0).view(1, 1, length, length),
            )
            decay = decay.masked_fill(
                ~causal.view(1, 1, length, length), 0.0
            )
            weights = decay * bc[:, :, None, :]  # B,H,L,L

            sim = torch.matmul(qc, kc.transpose(-1, -2))  # B,H,L,L
            attn_local = sim * weights
            local_num = torch.matmul(attn_local, vc)      # B,H,L,Dv
            local_den = attn_local.sum(dim=-1)            # B,H,L

            prev_num = torch.matmul(qc, state)            # B,H,L,Dv
            prev_den = torch.einsum("bhld,bhd->bhl", qc, z_state)
            pow_i1 = torch.pow(gamma_vec, (idx + 1.0).view(1, 1, length))
            num = local_num + pow_i1.unsqueeze(-1) * prev_num
            den = local_den + pow_i1 * prev_den
            num_chunks.append(num)
            den_chunks.append(den)

            # Chunk summary uses γ^(L-1-j) so state after the chunk is exact.
            tail_exp = (float(length - 1) - idx).view(1, 1, length)
            w_end = torch.pow(gamma_vec, tail_exp) * bc  # B,H,L
            kw = kc * w_end.unsqueeze(-1)
            chunk_state = torch.matmul(kw.transpose(-1, -2), vc)
            chunk_z = kw.sum(dim=-2)
            gamma_l = torch.pow(gamma_vec, float(length))  # 1,H,1
            state = gamma_l.unsqueeze(-1) * state + chunk_state
            z_state = gamma_l * z_state + chunk_z

        num_all = torch.cat(num_chunks, dim=2)
        den_all = torch.cat(den_chunks, dim=2)
        out = num_all / (den_all.unsqueeze(-1) + self.eps)
        return out.to(orig_dtype)

    def forward(
        self, u: torch.Tensor, seq_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        bsz, seq_len, dim = u.shape
        qkv_beta = self.qkv_beta(u)
        q, k, v, beta = qkv_beta.chunk(4, dim=-1)

        nh, hd = self.n_heads, self.head_dim
        q = q.view(bsz, seq_len, nh, hd).transpose(1, 2)
        k = k.view(bsz, seq_len, nh, hd).transpose(1, 2)
        v = v.view(bsz, seq_len, nh, hd).transpose(1, 2)
        # Per-head gating: reduce the per-dim beta logits to one scalar per
        # head before the sigmoid (B,T,D) -> (B,H,T).
        beta = beta.view(bsz, seq_len, nh, hd).mean(dim=-1).sigmoid().transpose(1, 2)

        cos, sin = self._get_rope(seq_len, u.device)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if seq_mask is not None:
            valid = seq_mask.to(device=u.device, dtype=u.dtype)
            k = k * valid[:, None, :, None]
            v = v * valid[:, None, :, None]
            beta = beta * valid[:, None, :]

        gamma = torch.sigmoid(self.decay_raw)
        with _autocast_off(u.device):
            out_f = self._scan(q, k, v, beta, gamma)
            out_b = self._scan(
                q.flip(2), k.flip(2), v.flip(2), beta.flip(2), gamma
            ).flip(2)
        attn = (out_f + out_b).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        attn = self.o_proj(attn)

        # Zero padding before the depthwise convolution so pad-token
        # embeddings cannot leak into the last valid positions.
        conv_input = u
        if seq_mask is not None:
            conv_input = u * valid.unsqueeze(-1)
        dw = self.dwconv(conv_input.transpose(1, 2).contiguous()).transpose(1, 2)
        return attn + dw


# ---------------------------------------------------------------- FFN
class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int):
        super().__init__()
        self.w_gate_up = QATLinear(d_model, 2 * ffn_dim, bias=False)
        self.w_down = QATLinear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class LoopedBlock(nn.Module):
    """Shared transformer block applied once per loop step."""

    def __init__(self, config: KonnaConfig):
        super().__init__()
        self.norm1 = RMSNorm(config.d_model, config.rmsnorm_eps)
        self.attn = BidirectionalGLA(config)
        self.norm2 = RMSNorm(config.d_model, config.rmsnorm_eps)
        self.ffn = SwiGLU(config.d_model, config.ffn_dim)

    def step(
        self,
        h: torch.Tensor,
        gate: torch.Tensor,
        seq_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = h + gate * self.attn(self.norm1(h), seq_mask)
        h = h + gate * self.ffn(self.norm2(h))
        return h


# ---------------------------------------------------------------- heads
class DenseHead(nn.Module):
    """MRL dense slices with re-L2 normalization and STE output QAT."""

    def __init__(self, config: KonnaConfig):
        super().__init__()
        self.mrl_dims = tuple(config.mrl_dims)
        self.alpha = nn.Parameter(torch.ones(config.d_model))

    def normalize(self, pooled: torch.Tensor) -> Dict[int, torch.Tensor]:
        # Normalise in FP32 so BF16/FP16 activations never under/overflow the
        # squared-norm reduction (DESIGN.md anti-goal #6).
        x = pooled.float()
        slices: Dict[int, torch.Tensor] = {}
        for k in self.mrl_dims:
            z = x[..., :k]
            slices[k] = F.normalize(z, p=2, dim=-1, eps=1e-12)
        return slices

    def quantize(
        self, normalized: Dict[int, torch.Tensor], mode: str = "none"
    ) -> Dict[int, torch.Tensor]:
        if mode is None or mode in ("none", "float", "fp32"):
            return normalized
        if mode not in ("int8", "binary"):
            raise ValueError(f"unknown qat mode '{mode}'; expected none|int8|binary")
        out: Dict[int, torch.Tensor] = {}
        for k, z in normalized.items():
            alpha = self.alpha[:k]
            if mode == "int8":
                out[k] = quantize_int8_ste(z, alpha)
            else:
                out[k] = quantize_binary_ste(z, alpha)
        return out


class SparseHead(nn.Module):
    """Hash n-gram sparse vector + learned bucket residual + W_lex gate.

    ``bucket_weights`` (131,072 int8 in export) starts at zero and scales the
    base hash features by ``1 + weight``.  ``w_lex`` (d int8 in export) yields
    a non-negative scalar gate added to active buckets before ReLU + L2.
    """

    def __init__(self, d_model: int, hash_buckets: int):
        super().__init__()
        self.d_model = d_model
        self.hash_buckets = hash_buckets
        self.bucket_weights = nn.Parameter(torch.zeros(hash_buckets))
        self.w_lex = nn.Parameter(torch.randn(d_model) * 0.02)
        self.weight_qat_mode = "none"

    def forward(
        self, pooled: torch.Tensor, hash_feats: torch.Tensor
    ) -> torch.Tensor:
        if hash_feats is None:
            raise ValueError("hash_feats is required for the sparse head")
        if hash_feats.shape[-1] != self.hash_buckets:
            raise ValueError(
                f"hash_feats has {hash_feats.shape[-1]} buckets; "
                f"expected {self.hash_buckets}"
            )
        hf = hash_feats.to(device=pooled.device, dtype=pooled.dtype)
        bucket_weights: torch.Tensor = self.bucket_weights
        w_lex: torch.Tensor = self.w_lex
        if self.weight_qat_mode != "none":
            # Sparse blobs are always INT8 with a per-vector float16 scale.
            bucket_weights = quantize_vector_int8_ste(bucket_weights)
            w_lex = quantize_vector_int8_ste(w_lex)
        gate = F.relu(torch.einsum("bd,d->b", pooled, w_lex.to(pooled.dtype)))
        active = (hf != 0).to(hf.dtype)
        scale = 1.0 + bucket_weights.to(hf.dtype).unsqueeze(0)
        combined = hf * scale + gate.unsqueeze(1) * active
        fused = F.relu(combined).float()
        return F.normalize(fused, p=2, dim=-1, eps=1e-12).to(hf.dtype)


class ColBERTHead(nn.Module):
    def __init__(self, d_model: int, colbert_dim: int):
        super().__init__()
        self.proj = QATLinear(d_model, colbert_dim, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        proj = self.proj(hidden)
        return F.normalize(proj.float(), p=2, dim=-1, eps=1e-12).to(proj.dtype)


# ---------------------------------------------------------------- model
@dataclass
class KonnaOutput:
    hidden: torch.Tensor
    pooled: torch.Tensor
    dense: Dict[int, torch.Tensor]
    dense_float: Dict[int, torch.Tensor]
    sparse: Optional[torch.Tensor]
    colbert: torch.Tensor


class KonnaModel(nn.Module):
    def __init__(self, config: KonnaConfig):
        super().__init__()
        self.config = config.validate()
        self.embed = QATEmbedding(self.config.vocab_size, self.config.d_model)
        self.block = LoopedBlock(self.config)
        self.step_gates = nn.Parameter(
            torch.full((self.config.n_loop,), float(self.config.step_gate_init))
        )
        self.dense_head = DenseHead(self.config)
        self.sparse_head = SparseHead(self.config.d_model, self.config.hash_buckets)
        self.colbert_head = ColBERTHead(
            self.config.d_model, self.config.colbert_dim
        )
        self.weight_qat_mode = "none"
        self.apply(self._init_weights)

    def set_weight_qat_mode(self, mode: str) -> None:
        """Enable/disable weight fake-quant in all QAT-aware modules.

        Mode values: ``none``, ``int8``, ``int4_group128``.
        """
        if mode not in ("none", "int8", "int4_group128"):
            raise ValueError(
                f"unknown weight QAT mode '{mode}'; "
                "expected none|int8|int4_group128"
            )
        self.weight_qat_mode = mode
        for module in self.modules():
            if hasattr(module, "weight_qat_mode"):
                setattr(module, "weight_qat_mode", mode)
        if mode != "none":
            # `.konna` blob 6 is fixed INT8 regardless of the backbone dtype
            # (Gold uses INT4 for embedding/block weights only).  Keep training
            # fake-quant identical to export so parity is exact for Gold too.
            self.colbert_head.proj.weight_qat_mode = "int8"

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pool_mask: Optional[torch.Tensor] = None,
        hash_feats: Optional[torch.Tensor] = None,
        qat_mode: str = "none",
        loop_steps: Optional[int] = None,
    ) -> KonnaOutput:
        if input_ids.dim() != 2:
            raise ValueError("input_ids must have shape (batch, seq_len)")
        bsz, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"sequence length {seq_len} exceeds max_seq_len "
                f"{self.config.max_seq_len}"
            )
        device = input_ids.device
        if attention_mask is None:
            seq_mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
        else:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask must have the same shape as input_ids")
            seq_mask = attention_mask.to(device=device, dtype=torch.bool)
        if pool_mask is not None and pool_mask.shape != input_ids.shape:
            raise ValueError("pool_mask must have the same shape as input_ids")

        n_steps = self.config.n_loop if loop_steps is None else int(loop_steps)
        if n_steps <= 0:
            raise ValueError("loop_steps must be positive")
        n_steps = min(n_steps, self.config.n_loop)
        h = self.embed(input_ids)
        # Padding positions carry no semantic content: zero them before the
        # shared block so they cannot influence valid tokens (DWConv, norms).
        h = h * seq_mask.unsqueeze(-1).to(dtype=h.dtype)
        for step in range(n_steps):
            gate = self.step_gates[step].to(dtype=h.dtype)
            h = self.block.step(h, gate, seq_mask)
            h = h * seq_mask.unsqueeze(-1).to(dtype=h.dtype)

        if pool_mask is None:
            token_pool_mask = seq_mask
        else:
            token_pool_mask = pool_mask.to(device=device, dtype=torch.bool) & seq_mask
        pm = token_pool_mask.to(torch.float32)
        denom = pm.sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = (h.float() * pm.unsqueeze(-1)).sum(dim=1) / denom

        dense_float = self.dense_head.normalize(pooled)
        dense = self.dense_head.quantize(dense_float, mode=qat_mode)
        sparse = None
        if hash_feats is not None:
            sparse = self.sparse_head(pooled, hash_feats)

        colbert = self.colbert_head(h) * seq_mask.to(h.dtype).unsqueeze(-1)
        return KonnaOutput(
            hidden=h,
            pooled=pooled,
            dense=dense,
            dense_float=dense_float,
            sparse=sparse,
            colbert=colbert,
        )

    def embed_texts(
        self,
        tokenizer,
        texts: Sequence[str],
        task: str = "query",
        device: Optional[torch.device] = None,
        qat_mode: str = "none",
        loop_steps: Optional[int] = None,
        max_length: Optional[int] = None,
    ) -> KonnaOutput:
        """Convenience path: strings -> tokenized ids + hash features -> forward."""
        from .sparse import hash_features_dense

        texts = list(texts)
        if not texts:
            raise ValueError("texts must be non-empty")
        tok_vocab = getattr(tokenizer, "vocab_size", None)
        if tok_vocab is not None and int(tok_vocab) > self.config.vocab_size:
            raise ValueError(
                f"tokenizer vocab_size={tok_vocab} exceeds model "
                f"vocab_size={self.config.vocab_size}"
            )
        limit = self.config.max_seq_len if max_length is None else int(max_length)
        if limit <= 0:
            raise ValueError("max_length must be positive")
        limit = min(limit, self.config.max_seq_len)
        ids, attn, pool = tokenizer.encode_batch(
            texts, task=task, max_length=limit
        )
        if device is None:
            device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        input_ids = torch.tensor(ids, dtype=torch.long, device=device)
        attention_mask = torch.tensor(attn, dtype=torch.long, device=device)
        pool_mask = torch.tensor(pool, dtype=torch.long, device=device)
        hash_feats = hash_features_dense(
            texts,
            hash_buckets=self.config.hash_buckets,
            hash_seed=self.config.hash_seed,
            device=device,
            dtype=dtype,
        )
        return self(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pool_mask=pool_mask,
            hash_feats=hash_feats,
            qat_mode=qat_mode,
            loop_steps=loop_steps,
        )

    def parameter_breakdown(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        embedding = self.embed.weight.numel()
        block = sum(p.numel() for p in self.block.parameters())
        step_gates = self.step_gates.numel()
        dense_alpha = self.dense_head.alpha.numel()
        sparse = sum(p.numel() for p in self.sparse_head.parameters())
        colbert = sum(p.numel() for p in self.colbert_head.parameters())
        accounted = (
            embedding + block + step_gates + dense_alpha + sparse + colbert
        )
        return {
            "total": total,
            "embedding": embedding,
            "loop_block": block,
            "step_gates": step_gates,
            "dense_qat_alpha": dense_alpha,
            "sparse_head": sparse,
            "colbert_head": colbert,
            "other": total - accounted,
        }
