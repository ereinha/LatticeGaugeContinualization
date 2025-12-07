import torch
import torch.nn as nn

from .single_patch_conv import SirenSinglePatchConv2d


class LatticeSinglePatchModel(nn.Module):
    """
    Hybrid model:
      - SIREN-driven single-patch convolution over full lattice slice
      - MLP head for regression/classification

    Output: (B, num_outputs)
    """
    def __init__(self,
                 in_channels: int,
                 conv_out_channels: int = 32,
                 siren_hidden_features: int = 64,
                 siren_hidden_layers: int = 3,
                 head_hidden_dim: int = 128,
                 num_outputs: int = 1):
        super().__init__()

        self.feature = SirenSinglePatchConv2d(
            in_channels=in_channels,
            out_channels=conv_out_channels,
            hidden_features=siren_hidden_features,
            hidden_layers=siren_hidden_layers,
        )

        self.head = nn.Sequential(
            nn.Linear(conv_out_channels, head_hidden_dim),
            nn.ReLU(),
            nn.Linear(head_hidden_dim, num_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature(x)  # (B, conv_out_channels)
        out = self.head(features)   # (B, num_outputs)
        return out
