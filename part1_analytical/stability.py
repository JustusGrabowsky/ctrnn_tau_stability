"""Stability analysis utilities for linearized CTRNN dynamics.

The key objects are:

- **A** = −I + W D, the *unscaled* linearized dynamics matrix at a fixed point.
- **J** = diag(1/τ) A, the Jacobian that governs actual temporal evolution.

Because diag(1/τ) is a positive diagonal matrix, it cannot change the sign of
det(A).  This leads to the stabilizability criterion:

    sgn(det(A)) == (−1)^N

If the sign is wrong, no positive τ vector can ever make all eigenvalues of J
have negative real part.
"""

import numpy as np
from numpy.typing import NDArray


def scaled_jacobian(
    A: NDArray[np.floating],
    tau: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Compute the scaled Jacobian J = diag(1/τ) @ A.

    Args:
        A: Unscaled dynamics matrix, shape (N, N).
        tau: Time-constant vector, shape (N,). Must be strictly positive.

    Returns:
        J: The Jacobian matrix governing linearized dynamics, shape (N, N).
    """
    inv_tau = np.diag(1.0 / tau)
    return inv_tau @ A


def eigenvalues(J: NDArray[np.floating]) -> NDArray[np.complexfloating]:
    """Compute eigenvalues of a square matrix.

    Args:
        J: Square matrix, shape (N, N).

    Returns:
        Eigenvalues as a complex array, shape (N,), sorted by real part
        (most positive first).
    """
    eigvals = np.linalg.eigvals(J)
    # Sort by descending real part so the dominant eigenvalue is first.
    order = np.argsort(-eigvals.real)
    return eigvals[order]


def is_stabilizable(A: NDArray[np.floating], N: int) -> bool:
    """Check whether a fixed point can potentially be stabilized by τ-tuning.

    The criterion is: sgn(det(A)) == (−1)^N.  When this holds the fixed point
    has an *even* number of eigenvalues with positive real part, and a suitable
    choice of τ can pair them into complex conjugates that cross into the
    left-half plane via a Hopf bifurcation.

    Args:
        A: Unscaled dynamics matrix, shape (N, N).
        N: Dimension of the system (used for the (−1)^N sign).

    Returns:
        ``True`` if the sign condition is satisfied, ``False`` otherwise.
    """
    det_A = np.linalg.det(A)
    target_sign = (-1) ** N
    return np.sign(det_A) == target_sign


def track_eigenvalues(
    eig_array: NDArray[np.complexfloating],
) -> NDArray[np.complexfloating]:
    """Reorder eigenvalues across sweep steps for continuous identity tracking.

    At each step, eigenvalues are matched to the previous step's eigenvalues
    by minimum complex distance (Hungarian-style greedy assignment).  This
    prevents colour swaps at crossings / near-degeneracies.

    Args:
        eig_array: Raw eigenvalue array, shape ``(n_steps, N)``.

    Returns:
        Tracked array of the same shape, with columns reordered so that each
        column index corresponds to a single continuously-tracked eigenvalue.
    """
    n_steps, N = eig_array.shape
    tracked = np.empty_like(eig_array)
    tracked[0] = eig_array[0]

    for i in range(1, n_steps):
        prev = tracked[i - 1]
        curr = eig_array[i].copy()
        used = np.zeros(N, dtype=bool)
        assignment = np.empty(N, dtype=int)

        # Greedy nearest-neighbour matching
        for k in range(N):
            dists = np.abs(curr - prev[k])
            dists[used] = np.inf
            best = np.argmin(dists)
            assignment[k] = best
            used[best] = True

        tracked[i] = curr[assignment]

    return tracked
