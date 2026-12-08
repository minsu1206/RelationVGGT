import torch
import torch.nn as nn

class PredicateLinearProjector(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: list[int], last_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.last_dim = last_dim
        self.layer1 = nn.Linear(input_dim, hidden_dim[0])
        self.layers = nn.ModuleList()
        for i in range(1, len(hidden_dim)):
            self.layers.append(nn.Linear(hidden_dim[i-1], hidden_dim[i]))
        self.layer_last = nn.Linear(hidden_dim[-1], last_dim)
        self.activation = nn.GELU()

    def forward(self, x):
        x = self.layer1(x)
        x = self.activation(x)
        for layer in self.layers:
            x = layer(x)
            x = self.activation(x)
        x = self.layer_last(x)
        return x