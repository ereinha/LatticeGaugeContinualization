import random
from typing import Iterable, List, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from ..lattice.pyqcd_generator import (
    generate_wilson_gauge_lattice,
    gauge_field_slice_to_tensor,
    compute_average_plaquette,
)


class PyQCDPlaquetteDataset(Dataset):
    """
    On-the-fly dataset of Wilson gauge configurations with targets
    given by the average plaquette.

    Each __getitem__:
      1. Chooses a lattice shape (T, Lx, Ly, Lz).
      2. Generates a gauge field via heatbath.
      3. Extracts a 2D (x, y) slice at fixed (t, z, mu).
      4. Returns (x_tensor, y_plaq).
    """
    def __init__(
        self,
        lattice_shapes: Sequence[Iterable[int]],
        beta: float = 5.5,
        n_updates: int = 100,
        num_samples: int = 1000,
        slice_t: int = 0,
        slice_z: int = 0,
        slice_mu: int = 0,
    ):
        """
        Args:
            lattice_shapes: list of (T, Lx, Ly, Lz) tuples, possible sizes.
            beta:           gauge coupling.
            n_updates:      number of heatbath sweeps per configuration.
            num_samples:    total number of samples exposed by the dataset.
        """
        self.lattice_shapes: List[Tuple[int, int, int, int]] = [
            tuple(map(int, s)) for s in lattice_shapes
        ]
        self.beta = float(beta)
        self.n_updates = int(n_updates)
        self.num_samples = int(num_samples)
        self.slice_t = int(slice_t)
        self.slice_z = int(slice_z)
        self.slice_mu = int(slice_mu)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        # Randomly choose a lattice shape for this sample
        shape = random.choice(self.lattice_shapes)

        # Generate Wilson gauge configuration via pyQCD
        gauge_field = generate_wilson_gauge_lattice(
            shape=shape,
            beta=self.beta,
            n_updates=self.n_updates,
        )

        # Extract 2D slice as (C_in, H, W) tensor
        x = gauge_field_slice_to_tensor(
            gauge_field,
            t=self.slice_t,
            z=self.slice_z,
            mu=self.slice_mu,
        ).float()  # (18, H, W)

        # Target: average plaquette
        y = torch.tensor(
            compute_average_plaquette(gauge_field),
            dtype=torch.float32,
        )

        return x, y
