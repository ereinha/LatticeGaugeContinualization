import math
import torch
import torch.nn as nn


class SirenLayer(nn.Module):
    def __init__(self, in_features, out_features, w0=30.0, is_first=False, bias=True):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.is_first = is_first
        self.w0 = w0
        self._init_weights()

    def _init_weights(self):
        with torch.no_grad():
            if self.is_first:
                # First layer init from SIREN paper
                self.linear.weight.uniform_(-1.0 / self.in_features,
                                            1.0 / self.in_features)
            else:
                # Subsequent layers
                bound = math.sqrt(6.0 / self.in_features) / self.w0
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.w0 * self.linear(x))


class Siren(nn.Module):
    def __init__(self,
                 in_features,
                 out_features,
                 hidden_features=64,
                 hidden_layers=3,
                 w0=30.0,
                 w0_initial=30.0):
        super().__init__()
        layers = []

        # First layer
        layers.append(
            SirenLayer(in_features,
                       hidden_features,
                       w0=w0_initial,
                       is_first=True)
        )

        # Hidden layers
        for _ in range(hidden_layers - 1):
            layers.append(
                SirenLayer(hidden_features,
                           hidden_features,
                           w0=w0)
            )

        self.net = nn.Sequential(*layers)
        self.final_linear = nn.Linear(hidden_features, out_features)

        # Small output init
        with torch.no_grad():
            self.final_linear.weight.uniform_(-1e-4, 1e-4)
            if self.final_linear.bias is not None:
                self.final_linear.bias.zero_()

    def forward(self, x):
        x = self.net(x)
        return self.final_linear(x)
