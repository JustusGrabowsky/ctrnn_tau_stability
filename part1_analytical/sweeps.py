"""Parameter sweeps over time constants to visualize stability boundaries.

Two sweep types are provided:

1. **Single-tau sweep**: vary τ for one unit while keeping the others fixed,
   producing eigenvalue trajectories (root-locus style).
2. **Two-tau grid**: vary (τ₁, τ₂) on a 2-D grid and record max Re(λ) at
   each point, suitable for heatmap visualization.
"""

from typing import List, Tuple

import numpy as np
from numpy.typing import NDArray

from .systems import CTRNNFixedPoint
from .stability import scaled_jacobian, eigenvalues


def sweep_single_tau(
    system: CTRNNFixedPoint,
    unit_idx: int,
    tau_range: NDArray[np.floating],
) -> NDArray[np.complexfloating]:
    """Sweep τ for a single unit and record eigenvalue trajectories.

    Args:
        system: A :class:`CTRNNFixedPoint` providing A and the baseline τ.
        unit_idx: Index of the unit whose τ is varied (0-based).
        tau_range: 1-D array of τ values to sweep over.

    Returns:
        Eigenvalue array of shape ``(len(tau_range), N)`` where each row
        contains the N eigenvalues (sorted by descending real part) of the
        scaled Jacobian at that τ value.
    """
    N = system.A.shape[0]
    n_steps = len(tau_range)
    eig_trajectories = np.empty((n_steps, N), dtype=np.complex128)

    for i, tau_val in enumerate(tau_range):
        tau = system.tau.copy()
        tau[unit_idx] = tau_val
        J = scaled_jacobian(system.A, tau)
        eig_trajectories[i] = eigenvalues(J)

    return eig_trajectories


def sweep_tau_grid(
    system: CTRNNFixedPoint,
    unit_idx_1: int,
    unit_idx_2: int,
    tau1_range: NDArray[np.floating],
    tau2_range: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Sweep two time constants on a 2-D grid and record max Re(λ).

    Args:
        system: A :class:`CTRNNFixedPoint` providing A and the baseline τ.
        unit_idx_1: Index of the first unit whose τ is varied.
        unit_idx_2: Index of the second unit whose τ is varied.
        tau1_range: 1-D array of τ values for the first unit.
        tau2_range: 1-D array of τ values for the second unit.

    Returns:
        2-D array of shape ``(len(tau2_range), len(tau1_range))`` containing
        max Re(λ) at each grid point.  Axes follow matrix convention: row
        index corresponds to tau2, column index to tau1.
    """
    n1 = len(tau1_range)
    n2 = len(tau2_range)
    max_re = np.empty((n2, n1))

    for j, t2 in enumerate(tau2_range):
        for i, t1 in enumerate(tau1_range):
            tau = system.tau.copy()
            tau[unit_idx_1] = t1
            tau[unit_idx_2] = t2
            J = scaled_jacobian(system.A, tau)
            eigs = eigenvalues(J)
            max_re[j, i] = eigs[0].real  # already sorted descending

    return max_re
