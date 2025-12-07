from typing import Sequence, Tuple

import torch
import torch.nn as nn

from .siren import Siren


class SirenKernelGenerator(nn.Module):
    """
    Generate a convolution kernel from a SIREN INR, conditioned on:
      - lattice_shape: (H, W, ...)  length dim
      - kernel_size:   (Kh, Kw, ...) length dim

    Input to SIREN = [offsets_normalized, lattice_meta]:
      offsets_normalized[d] = delta x_d / L_d
      lattice_meta = [L_norm, log(L)] per dimension.
    """
    def __init__(self,
                 dim: int,
                 in_channels: int,
                 out_channels: int,
                 hidden_features: int = 64,
                 hidden_layers: int = 3):
        super().__init__()
        self.dim = dim
        self.in_channels = in_channels
        self.out_channels = out_channels

        meta_dim = 2 * dim  # [L_norm, log L]
        siren_in_dim = dim + meta_dim
        siren_out_dim = in_channels * out_channels

        self.siren = Siren(
            in_features=siren_in_dim,
            out_features=siren_out_dim,
            hidden_features=hidden_features,
            hidden_layers=hidden_layers,
        )

    @staticmethod
    def _to_tensor(seq: Sequence[int], device: torch.device) -> torch.Tensor:
        return torch.tensor(seq, dtype=torch.float32, device=device)

    def encode_lattice_meta(self,
                            lattice_shape: Sequence[int],
                            device: torch.device) -> torch.Tensor:
        """
        lattice_shape: iterable of length dim (e.g. (H, W))
        Returns (1, 2*dim) tensor with [L_norm, log L].
        """
        L = self._to_tensor(lattice_shape, device)
        L_norm = L / L.max()
        L_log = torch.log(L)
        meta = torch.cat([L_norm, L_log], dim=0)  # (2*dim,)
        return meta.unsqueeze(0)                  # (1, 2*dim)

    def make_offsets(self,
                     kernel_size: Sequence[int],
                     lattice_shape: Sequence[int],
                     device: torch.device) -> torch.Tensor:
        """
        Build grid of offsets for kernel positions, centered at 0, normalized by L_d:

          offset_d(i) = (i - (k_d - 1)/2) / L_d

        where i in [0, k_d - 1].
        """
        coords_1d = []
        for k, L in zip(kernel_size, lattice_shape):
            center = (k - 1) / 2.0
            xs = torch.arange(k, dtype=torch.float32, device=device) - center
            xs = xs / float(L)
            coords_1d.append(xs)

        # 2D case: meshgrid('ij'), generalization for higher dim analogously
        mesh = torch.meshgrid(*coords_1d, indexing="ij")
        grid = torch.stack(mesh, dim=-1).reshape(-1, self.dim)  # (prod(k), dim)
        return grid

    def forward(self,
                lattice_shape: Sequence[int],
                kernel_size: Sequence[int],
                device: torch.device = None) -> torch.Tensor:
        """
        lattice_shape: tuple/list of ints (H, W)
        kernel_size:   tuple/list of ints (Kh, Kw)

        Returns:
            kernel: (C_out, C_in, Kh, Kw)
        """
        if device is None:
            device = next(self.parameters()).device

        lattice_shape = tuple(lattice_shape)
        kernel_size = tuple(kernel_size)

        offsets = self.make_offsets(kernel_size, lattice_shape, device)  # (N, dim)
        meta = self.encode_lattice_meta(lattice_shape, device)           # (1, 2*dim)
        meta_rep = meta.expand(offsets.shape[0], -1)                     # (N, 2*dim)

        siren_in = torch.cat([offsets, meta_rep], dim=-1)                # (N, dim + 2*dim)
        weights_flat = self.siren(siren_in)                              # (N, C_out*C_in)

        kh, kw = kernel_size
        N_expected = kh * kw
        if weights_flat.shape[0] != N_expected:
            raise RuntimeError("Unexpected number of positions in kernel generation.")

        kernel = weights_flat.transpose(0, 1)  # (C_out*C_in, N)
        kernel = kernel.view(self.out_channels, self.in_channels, kh, kw)
        return kernel
