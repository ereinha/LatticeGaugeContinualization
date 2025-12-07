from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernel_generator import SirenKernelGenerator


class SirenSinglePatchConv2d(nn.Module):
    """
    Single-patch convolution driven by a SIREN INR.

    For input x of shape (B, C_in, H, W):
      - kernel_size = (H, W)
      - stride      = (H, W)
      - no padding (kernel covers entire lattice slice once)

    Output shape: (B, C_out), i.e. one feature vector per configuration.
    """
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 hidden_features: int = 64,
                 hidden_layers: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.kernel_gen = SirenKernelGenerator(
            dim=2,
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_features=hidden_features,
            hidden_layers=hidden_layers,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C_in, H, W)

        Returns:
            features: (B, C_out)
        """
        if x.dim() != 4:
            raise ValueError("Expected input of shape (B, C, H, W).")

        B, C, H, W = x.shape
        if C != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {C}.")

        device = x.device
        lattice_shape: Tuple[int, int] = (H, W)
        kernel_size: Tuple[int, int] = (H, W)

        # Generate kernel specific to this lattice size
        kernel = self.kernel_gen(
            lattice_shape=lattice_shape,
            kernel_size=kernel_size,
            device=device,
        )  # (C_out, C_in, H, W)

        # Single patch convolution: stride = full lattice, no padding
        out = F.conv2d(x, kernel, stride=kernel_size)  # (B, C_out, 1, 1)
        out = out.view(B, self.out_channels)
        return out
