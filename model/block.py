import torch
import torch.nn as nn
from typing import Optional
from .config import ModelConfig
from .rmsnorm import RMSNorm
from .attention import GroupedQueryAttention
from .mlp import SwiGLUFeedForward
from .kv_cache import KVCache


class TransformerBlock(nn.Module):
    """
    Transformer Block with Pre-RMSNorm and Residual Connections.
    """

    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.attn = GroupedQueryAttention(config, layer_idx=layer_idx)
        self.ffn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.ffn = SwiGLUFeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        # Pre-norm Self-Attention with Residual
        normed_attn_in = self.attn_norm(x)
        attn_out = self.attn(normed_attn_in, cos, sin, kv_cache=kv_cache, start_pos=start_pos)
        h = x + attn_out

        # Pre-norm Feed-Forward with Residual
        normed_ffn_in = self.ffn_norm(h)
        ffn_out = self.ffn(normed_ffn_in)
        out = h + ffn_out

        return out
