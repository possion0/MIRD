import torch
import torch.nn as nn


class PooledHead(nn.Module):
    """dense -> tanh -> dropout -> linear, evaluated in the dtype of its own weights."""

    def __init__(self, dim, out_features=1, dropout=0.1):
        super().__init__()
        self.dense = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(dim, out_features)

    def forward(self, hidden_states):
        hidden_states = hidden_states.to(dtype=self.dense.weight.dtype)
        hidden = torch.tanh(self.dense(hidden_states))
        return self.out_proj(self.dropout(hidden))
