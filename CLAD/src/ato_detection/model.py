"""PyTorch SeqNet LSTM model for sequential ATO behavioral detection."""

from __future__ import annotations

import torch
import torch.nn as nn


class SeqNet(nn.Module):
    """Combines a 10-step payment history LSTM with static session & anomaly features."""

    def __init__(self, seq_dim: int = 5, static_dim: int = 13, hidden_dim: int = 32) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=seq_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.seq_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + static_dim, 48),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(48, 1),
        )

    def forward(self, seq_x: torch.Tensor, static_x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(seq_x)
        seq_repr = self.seq_norm(h_n[-1])
        combined = torch.cat([seq_repr, static_x], dim=1)
        return self.head(combined).squeeze(-1)
