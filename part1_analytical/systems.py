"""Manual CTRNN construction: weight matrices, activation slopes, and fixed points.

This module provides hand-crafted 3D systems that illustrate the two stability
categories — irreversibly unstable and potentially stabilizable — without any
training or optimization.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class CTRNNFixedPoint:
    """A fully specified CTRNN linearization at a fixed point.

    Attributes:
        W: Weight matrix, shape (N, N).
        tau: Time-constant vector, shape (N,).
        x_star: Fixed-point state, shape (N,).
        A: Linearized dynamics matrix A = -I + W @ D, shape (N, N).
        D: Diagonal matrix of activation slopes phi'(x*), shape (N, N).
    """

    W: NDArray[np.floating]
    tau: NDArray[np.floating]
    x_star: NDArray[np.floating]
    A: NDArray[np.floating]
    D: NDArray[np.floating]


def _activation_slope(x_star: NDArray[np.floating]) -> NDArray[np.floating]:
    """Compute diagonal matrix of tanh derivatives at the fixed point.

    Args:
        x_star: Fixed-point state vector, shape (N,).

    Returns:
        D: Diagonal matrix with phi'(x*_i) = 1 - tanh(x*_i)^2 on the diagonal.
    """
    slopes = 1.0 - np.tanh(x_star) ** 2
    return np.diag(slopes)


def build_3d_system(case: str = "stabilizable") -> CTRNNFixedPoint:
    """Construct a 3-unit CTRNN system for analytical demonstration.

    Two cases are provided:

    - ``"irreversible"``: A has one positive real eigenvalue and two
      negative, giving det(A) > 0. Since (-1)^3 = -1, the sign condition
      sgn(det(A)) == (-1)^N is *not* satisfied: no positive diagonal τ⁻¹
      can flip the sign of det(J) = det(τ⁻¹) det(A), so the fixed point
      remains a saddle for all τ.

    - ``"stabilizable"``: A has a complex conjugate pair with positive
      real part (+0.5 ± 2j) and one negative real eigenvalue (-0.8),
      giving det(A) = -3.4 < 0. The sign condition sgn(det(A)) == (-1)^3
      is satisfied. Decreasing τ₁ below ≈0.32 pushes the complex pair
      across the imaginary axis via a Hopf bifurcation into the stable
      left-half plane.

    Args:
        case: One of ``"irreversible"`` or ``"stabilizable"``.

    Returns:
        A :class:`CTRNNFixedPoint` instance with all fields populated.

    Raises:
        ValueError: If *case* is not recognized.
    """
    if case not in ("irreversible", "stabilizable"):
        raise ValueError(f"Unknown case {case!r}; expected 'irreversible' or 'stabilizable'.")

    N = 3
    # Use x* near zero so activation slopes are close to 1, keeping the
    # analysis transparent.
    x_star = np.array([0.1, -0.1, 0.05])
    D = _activation_slope(x_star)
    tau = np.ones(N)

    if case == "irreversible":
        # Eigenvalues: one positive real, two negative real → det > 0.
        # Since (-1)^3 = -1, the sign condition det < 0 is NOT met.
        # No positive diagonal scaling can fix this — the fixed point
        # is irreversibly unstable (saddle).
        A = np.array([
            [ 0.8, -0.3,  0.1],
            [-0.2, -1.2,  0.4],
            [ 0.1,  0.3, -0.9],
        ])
        # Recover W from A = -I + W @ D  →  W = (A + I) @ D^{-1}
        W = (A + np.eye(N)) @ np.linalg.inv(D)

    else:  # stabilizable
        # Complex pair (+0.5 ± 2j) and one real (-0.8) → det = -3.4 < 0.
        # sgn(det(A)) = -1 = (-1)^3 ✓ — stabilizable by tau tuning.
        # Block structure: 2×2 oscillator block + decoupled stable unit.
        # Decreasing τ₁ amplifies the negative A₀₀ diagonal entry,
        # pulling the complex pair leftward through a Hopf bifurcation.
        A = np.array([
            [-0.5,  5.0,  0.0],
            [-1.0,  1.5,  0.0],
            [ 0.0,  0.0, -0.8],
        ])
        W = (A + np.eye(N)) @ np.linalg.inv(D)

    return CTRNNFixedPoint(W=W, tau=tau, x_star=x_star, A=A, D=D)
