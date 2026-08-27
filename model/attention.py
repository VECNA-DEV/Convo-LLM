import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from .config import ModelConfig
from .rope import apply_rotary_emb
from .kv_cache import KVCache


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    Repeat Key/Value heads along head dimension if n_heads > n_kv_heads (Grouped-Query Attention).
    Input shape: (batch_size, n_kv_heads, seq_len, head_dim)
    Output shape: (batch_size, n_heads, seq_len, head_dim)
    """
    if n_rep == 1:
        return x
    batch_size, n_kv_heads, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(batch_size, n_kv_heads, n_rep, seq_len, head_dim)
        .reshape(batch_size, n_kv_heads * n_rep, seq_len, head_dim)
    )


class GroupedQueryAttention(nn.Module):
    """
    Grouped-Query Attention (GQA) with RoPE and FlashAttention (via F.scaled_dot_product_attention).
    """

    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__()
        self.dim = config.dim
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.layer_idx = layer_idx
        self.dropout = config.dropout

        self.wq = nn.Linear(self.dim, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(self.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(self.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(self.n_heads * self.head_dim, self.dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        """
        x: (batch_size, seq_len, dim)
        cos, sin: (seq_len, head_dim // 2)
        kv_cache: optional KVCache for incremental decoding
        start_pos: token offset for KV cache
        """
        batch_size, seq_len, _ = x.shape

        # Linear projections
        xq = self.wq(x)  # (batch, seq_len, n_heads * head_dim)
        xk = self.wk(x)  # (batch, seq_len, n_kv_heads * head_dim)
        xv = self.wv(x)  # (batch, seq_len, n_kv_heads * head_dim)

        xq = xq.view(batch_size, seq_len, self.n_heads, self.head_dim)
        xk = xk.view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
        xv = xv.view(batch_size, seq_len, self.n_kv_heads, self.head_dim)

        # Apply RoPE
        xq, xk = apply_rotary_emb(xq, xk, cos, sin)

        # Transpose for attention: (batch, n_heads, seq_len, head_dim)
        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        # KV-Cache integration
        if kv_cache is not None:
            xk, xv = kv_cache.update(self.layer_idx, xk, xv, start_pos)

        # Repeat KV heads for GQA
        xk = repeat_kv(xk, self.n_rep)
        xv = repeat_kv(xv, self.n_rep)

        # Scaled dot-product attention
        # If start_pos == 0 and seq_len > 1, use causal mask
        is_causal = (seq_len > 1) and (start_pos == 0)

        output = F.scaled_dot_product_attention(
            xq,
            xk,
            xv,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        # Reshape and project back: (batch_size, seq_len, dim)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        return self.wo(output)
