import torch
import torch.nn as nn
from typing import Tuple


def precompute_freqs_cis(
    dim: int, max_seq_len: int, theta: float = 10000.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute cosine and sine frequencies for Rotary Position Embeddings (RoPE).
    dim must be an even number (head_dim).
    Returns cos and sin of shape (max_seq_len, dim // 2).
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, freqs)  # shape: (max_seq_len, dim // 2)
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    return cos, sin


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply Rotary Position Embeddings to query and key tensors.
    xq: (batch_size, seq_len, n_heads, head_dim)
    xk: (batch_size, seq_len, n_kv_heads, head_dim)
    cos: (seq_len, head_dim // 2)
    sin: (seq_len, head_dim // 2)
    """
    # Reshape xq and xk into pairs of elements: (..., head_dim // 2, 2)
    xq_r = xq.float().reshape(*xq.shape[:-1], -1, 2)
    xk_r = xk.float().reshape(*xk.shape[:-1], -1, 2)

    xq0, xq1 = xq_r[..., 0], xq_r[..., 1]
    xk0, xk1 = xk_r[..., 0], xk_r[..., 1]

    # cos and sin broadcasting: (1, seq_len, 1, head_dim // 2)
    cos = cos.unsqueeze(0).unsqueeze(2)
    sin = sin.unsqueeze(0).unsqueeze(2)

    # 2D rotation: [x0 * cos - x1 * sin, x0 * sin + x1 * cos]
    xq_out_0 = xq0 * cos - xq1 * sin
    xq_out_1 = xq0 * sin + xq1 * cos
    xq_out = torch.stack([xq_out_0, xq_out_1], dim=-1).flatten(-2)

    xk_out_0 = xk0 * cos - xk1 * sin
    xk_out_1 = xk0 * sin + xk1 * cos
    xk_out = torch.stack([xk_out_0, xk_out_1], dim=-1).flatten(-2)

    return xq_out.type_as(xq), xk_out.type_as(xk)
