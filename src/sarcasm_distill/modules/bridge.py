"""Projection of the fused multimodal vector into the embedding space of the LM."""
import torch.nn as nn


class ModalityBridge(nn.Module):
    """Two-layer MLP with GELU and dropout, normalised on the output side."""

    def __init__(self, in_dim=768, mid_dim=2048, out_dim=3584, dropout=0.1):
        super().__init__()
        self.in_dim = in_dim
        self.mid_dim = mid_dim
        self.out_dim = out_dim
        self.projector = nn.Sequential(
            nn.Linear(in_dim, mid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, out_dim),
            nn.LayerNorm(out_dim),
        )
        self.reset_parameters()

    def reset_parameters(self):
        """Xavier-uniform weights and zero biases in the linear layers."""
        for layer in self.projector:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, fused):
        if fused.dim() == 1:
            fused = fused.unsqueeze(0)
        return self.projector(fused)
