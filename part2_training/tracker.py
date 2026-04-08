"""Eigenvalue tracking during training.

The :class:`EigenTracker` periodically snapshots the spectral properties of the
network at (approximate) fixed points.  Two methods for locating the operating
point are supported:

1. **Newton's method** — iteratively solves x = W tanh(x) + bias for the true
   fixed point x*.  Used at periodic checkpoints.
2. **Instantaneous state** — takes the network state at the end of the delay
   period as an approximate operating point.  Cheaper, usable every step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import torch
from torch import Tensor

from .ctrnn import CTRNN


@dataclass
class CheckpointRecord:
    """A single eigenvalue-tracking snapshot.

    Attributes:
        epoch: Training epoch at which this snapshot was taken.
        tau: Per-unit time constants, shape (N,).
        A: Unscaled dynamics matrix at x*, shape (N, N).
        J: Scaled Jacobian at x*, shape (N, N).
        eigenvalues_re: Real parts of eigenvalues of J, shape (N,).
        eigenvalues_im: Imaginary parts of eigenvalues of J, shape (N,).
        trace_A: Trace of A.
        det_A: Determinant of A.
        trace_J: Trace of J.
        x_star: Fixed point used for linearization, shape (N,).
    """

    epoch: int
    tau: list[float]
    A: list[list[float]]
    J: list[list[float]]
    eigenvalues_re: list[float]
    eigenvalues_im: list[float]
    trace_A: float
    det_A: float
    trace_J: float
    x_star: list[float]


class EigenTracker:
    """Tracks spectral properties of a CTRNN throughout training.

    Args:
        newton_tol: Convergence tolerance for Newton's method.
        newton_max_iter: Maximum iterations for Newton's method.
    """

    def __init__(
        self,
        newton_tol: float = 1e-8,
        newton_max_iter: int = 100,
    ) -> None:
        self.newton_tol = newton_tol
        self.newton_max_iter = newton_max_iter
        self.history: List[CheckpointRecord] = []

    @staticmethod
    @torch.no_grad()
    def find_fixed_point(
        model: CTRNN,
        x_init: Tensor | None = None,
        tol: float = 1e-8,
        max_iter: int = 100,
    ) -> Tensor:
        """Find a fixed point of the CTRNN dynamics using Newton's method.

        Solves f(x) = −x + W tanh(x) = 0  (ignoring external input).

        Args:
            model: The CTRNN module.
            x_init: Initial guess, shape ``(N,)``.  Defaults to zeros.
            tol: Convergence tolerance on ||f(x)||.
            max_iter: Maximum Newton iterations.

        Returns:
            x_star: Approximate fixed point, shape ``(N,)``.
        """
        N = model.N
        device = model.W.device
        x = x_init if x_init is not None else torch.zeros(N, device=device)

        for _ in range(max_iter):
            phi = torch.tanh(x)
            f = -x + model.W @ phi
            if torch.norm(f) < tol:
                break
            # Jacobian of f w.r.t. x: df/dx = -I + W @ diag(1 - tanh(x)^2)
            phi_prime = 1.0 - phi ** 2
            Jf = -torch.eye(N, device=device) + model.W @ torch.diag(phi_prime)
            # Newton step: x_{k+1} = x_k - Jf^{-1} f
            delta = torch.linalg.solve(Jf, f)
            x = x - delta

        return x

    @torch.no_grad()
    def checkpoint(self, model: CTRNN, epoch: int, x_init: Tensor | None = None) -> CheckpointRecord:
        """Take a spectral snapshot of the model.

        Args:
            model: The CTRNN module.
            epoch: Current training epoch.
            x_init: Optional initial guess for Newton's method.

        Returns:
            The :class:`CheckpointRecord` that was also appended to
            :attr:`history`.
        """
        x_star = self.find_fixed_point(
            model, x_init=x_init, tol=self.newton_tol, max_iter=self.newton_max_iter
        )
        A, J = model.get_jacobian_at(x_star)

        eigvals = torch.linalg.eigvals(J)  # complex
        # Sort by descending real part
        order = torch.argsort(-eigvals.real)
        eigvals = eigvals[order]

        record = CheckpointRecord(
            epoch=epoch,
            tau=model.tau.tolist(),
            A=A.tolist(),
            J=J.tolist(),
            eigenvalues_re=eigvals.real.tolist(),
            eigenvalues_im=eigvals.imag.tolist(),
            trace_A=torch.trace(A).item(),
            det_A=torch.linalg.det(A).item(),
            trace_J=torch.trace(J).item(),
            x_star=x_star.tolist(),
        )
        self.history.append(record)
        return record

    def to_dicts(self) -> List[Dict[str, Any]]:
        """Export history as a list of plain dicts (JSON-serializable).

        Returns:
            List of dicts, one per checkpoint.
        """
        from dataclasses import asdict

        return [asdict(r) for r in self.history]
