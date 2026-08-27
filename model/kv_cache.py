import torch
from typing import Optional, Tuple, List


class KVCache:
    """
    Key-Value Cache for fast autoregressive generation.
    Stores key and value states across Transformer layers.
    """

    def __init__(self, n_layers: int, max_batch_size: int, max_seq_len: int, n_kv_heads: int, head_dim: int, device: torch.device, dtype: torch.dtype = torch.float32):
        self.n_layers = n_layers
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype

        # Preallocate cache tensors for all layers: (n_layers, batch_size, n_kv_heads, max_seq_len, head_dim)
        self.k_cache: List[torch.Tensor] = [
            torch.zeros((max_batch_size, n_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(n_layers)
        ]
        self.v_cache: List[torch.Tensor] = [
            torch.zeros((max_batch_size, n_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(n_layers)
        ]
        self.current_seq_len = 0

    def update(
        self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor, start_pos: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Update the cache at layer_idx with newly computed keys and values.
        k_new, v_new: (batch_size, n_kv_heads, seq_len, head_dim)
        start_pos: current token index in the sequence.
        Returns full k, v up to start_pos + seq_len.
        """
        batch_size, n_kv_heads, seq_len, head_dim = k_new.shape
        end_pos = start_pos + seq_len

        self.k_cache[layer_idx][:batch_size, :, start_pos:end_pos, :] = k_new
        self.v_cache[layer_idx][:batch_size, :, start_pos:end_pos, :] = v_new

        keys = self.k_cache[layer_idx][:batch_size, :, :end_pos, :]
        values = self.v_cache[layer_idx][:batch_size, :, :end_pos, :]

        return keys, values

    def reset(self):
        """Reset the cache state."""
        for layer_idx in range(self.n_layers):
            self.k_cache[layer_idx].zero_()
            self.v_cache[layer_idx].zero_()
        self.current_seq_len = 0
