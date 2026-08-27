import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import ModelConfig


class SwiGLUFeedForward(nn.Module):
    """
    SwiGLU (Swish-Gated Linear Unit) Feed-Forward Network.
    Provides higher capacity and faster convergence than standard ReLU/GELU MLPs.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.dim = config.dim
        self.hidden_dim = config.hidden_dim

        self.w_gate = nn.Linear(self.dim, self.hidden_dim, bias=False)
        self.w_up = nn.Linear(self.dim, self.hidden_dim, bias=False)
        self.w_down = nn.Linear(self.hidden_dim, self.dim, bias=False)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: SiLU(W_gate * x) * (W_up * x)
        gate = F.silu(self.w_gate(x))
        up = self.w_up(x)
        out = self.w_down(gate * up)
        return self.dropout(out)
