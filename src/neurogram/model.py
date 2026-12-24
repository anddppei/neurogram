import torch
from torch import nn

class GRAMGRU(nn.Module):
    """Small baseline sequence classifier; outputs logits for down/up classes."""
    def __init__(self, input_size: int, hidden_size: int = 64, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 2)

    def forward(self, x):
        sequence, _ = self.gru(x)
        return self.head(self.dropout(sequence[:, -1, :]))
