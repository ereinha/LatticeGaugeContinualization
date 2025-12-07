from typing import Iterable, Tuple

import numpy as np
import torch

from pyQCD.algorithms import Heatbath
from pyQCD.gauge import WilsonGaugeAction, cold_start, average_plaquette


def generate_wilson_gauge_lattice(
    shape: Iterable[int] = (16, 8, 8, 8),
    beta: float = 5.5,
    n_updates: int = 100,
):
    """
    Generate a Wilson pure-gauge configuration using pyQCD.

    Args:
        shape: (T, Lx, Ly, Lz) lattice extents.
        beta:  gauge coupling.
        n_updates: number of heatbath sweeps.

    Returns:
        gauge_field: pyQCD gauge field object.
    """
    shape = list(shape)

    # Cold start: all links = identity
    gauge_field = cold_start(shape)

    # Wilson gauge action
    action = WilsonGaugeAction(beta, gauge_field.layout)

    # Heatbath updater
    updater = Heatbath(gauge_field.layout, action)

    # Update gauge field
    updater.update(gauge_field, n_updates)

    return gauge_field


def gauge_field_slice_to_tensor(
    gauge_field,
    t: int = 0,
    z: int = 0,
    mu: int = 0,
) -> torch.Tensor:
    """
    Extract a 2D (x, y) slice from a 4D gauge field and convert it to a
    PyTorch tensor suitable as CNN input.

    For each (x, y) at fixed (t, z, mu), the corresponding SU(3) link
    U ∈ C^{3×3} is flattened to 18 real channels:

        [Re(U_00), ..., Re(U_22), Im(U_00), ..., Im(U_22)]

    Resulting shape: (18, Lx, Ly)

    Args:
        gauge_field: pyQCD gauge field object, indexable as
                     gauge_field[t, x, y, z, mu].
        t, z, mu: fixed indices for the slice.

    Returns:
        tensor: torch.FloatTensor of shape (18, Lx, Ly).
    """
    layout = gauge_field.layout
    T, Lx, Ly, Lz = layout.shape

    if not (0 <= t < T):
        raise ValueError(f"t out of range: 0 <= t < {T}")
    if not (0 <= z < Lz):
        raise ValueError(f"z out of range: 0 <= z < {Lz}")

    n_channels = 18  # 3x3 complex -> 18 real
    data = np.zeros((n_channels, Lx, Ly), dtype=np.float32)

    for x in range(Lx):
        for y in range(Ly):
            # pyQCD should expose a NumPy-compatible 3x3 complex matrix here
            U = np.asarray(gauge_field[t, x, y, z, mu])  # (3, 3) complex
            U_real = U.real.reshape(-1)                  # (9,)
            U_imag = U.imag.reshape(-1)                  # (9,)

            data[0:9, x, y] = U_real
            data[9:18, x, y] = U_imag

    tensor = torch.from_numpy(data)  # (18, Lx, Ly)
    return tensor


def compute_average_plaquette(gauge_field) -> float:
    """
    Compute the average plaquette of the gauge field.
    """
    plaq = average_plaquette(gauge_field)
    return float(plaq)
