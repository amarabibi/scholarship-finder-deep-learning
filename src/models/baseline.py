"""Placeholder for the first trainable model.

Before implementing a deep-learning model, define the target label
(e.g. eligible/not eligible or a human-rated relevance score) and collect
representative, permissioned training examples.
"""

import torch
from torch import nn

class ScholarshipMatchNetwork(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)
