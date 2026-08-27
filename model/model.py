import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union
from .config import ModelConfig
from .rmsnorm import RMSNorm
from .rope import precompute_freqs_cis
from .block import TransformerBlock
from .kv_cache import KVCache


class LlamaForCausalLM(nn.Module):
    """
    Modern Decoder-Only Causal Language Model (LLaMA-3 Architecture).
    Features RMSNorm, RoPE, Grouped-Query Attention, SwiGLU, and KV-cache.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.tok_embeddings = nn.Embedding(config.vocab_size, config.dim)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()

        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.n_layers)]
        )
        self.norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.output = nn.Linear(config.dim, config.vocab_size, bias=False)

        # Weight tying (shares embedding weights with output projection to save parameters)
        if config.tie_word_embeddings:
            self.output.weight = self.tok_embeddings.weight

        # Precompute RoPE frequencies cache (registered as non-trainable buffers)
        cos, sin = precompute_freqs_cis(
            dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        """Standard normal initialization scaled by depth."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self, non_embedding: bool = False) -> int:
        """Return total number of parameters."""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.tok_embeddings.weight.numel()
        return n_params

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        input_ids: (batch_size, seq_len)
        targets: optional target tokens (batch_size, seq_len) for loss computation
        kv_cache: optional KVCache for fast decoding
        start_pos: current sequence position offset
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # Slice precomputed RoPE frequencies for current positions
        cos = self.cos_cached[start_pos : start_pos + seq_len].to(device)
        sin = self.sin_cached[start_pos : start_pos + seq_len].to(device)

        # Token embeddings
        h = self.tok_embeddings(input_ids)
        h = self.dropout(h)

        # Transformer blocks
        for layer in self.layers:
            h = layer(h, cos, sin, kv_cache=kv_cache, start_pos=start_pos)

        # Final RMSNorm
        h = self.norm(h)

        # Project to vocabulary logits
        logits = self.output(h)

        loss = None
        if targets is not None:
            # Flatten across batch and sequence length for Cross-Entropy Loss
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )

        return logits, loss

    @classmethod
    def from_config_file(cls, config_path: str) -> "LlamaForCausalLM":
        config = ModelConfig.from_json(config_path)
        return cls(config)
