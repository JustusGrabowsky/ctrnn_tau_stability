"""Differentiable CTRNN module for PyTorch.

The network dynamics follow:

    τ dx/dt = −x + W tanh(x) + I(t)

integrated with forward Euler.  Both W and log_tau are learnable parameters;
tau is recovered as softplus(log_tau) + tau_min to enforce strict positivity.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class CTRNN(nn.Module):
    """Continuous-time RNN with learnable time constants.

    Args:
        N: Number of units.
        dt: Integration time step.
        tau_init: Initial value for all time constants.
        tau_min: Minimum tau floor (added after softplus).
    """

    def __init__(
        self,
        N: int,
        dt: float = 0.01,
        tau_init: float = 1.0,
        tau_min: float = 0.05,
    ) -> None:
        super().__init__()
        self.N = N
        self.dt = dt
        self.tau_min = tau_min

        # Weight matrix
        self.W = nn.Parameter(torch.randn(N, N) * 0.5)

        # Learnable log-tau; initialized so that softplus(log_tau) + tau_min ≈ tau_init
        # softplus(x) = log(1 + exp(x)); invert: x = log(exp(target) - 1)
        target = tau_init - tau_min
        init_val = torch.log(torch.exp(torch.tensor(target)) - 1.0)
        self.log_tau = nn.Parameter(torch.full((N,), init_val.item()))

        # Read-out layer (single scalar output)
        self.readout = nn.Linear(N, 1, bias=False)

    @property
    def tau(self) -> Tensor:
        """Current time constants, shape (N,)."""
        return F.softplus(self.log_tau) + self.tau_min

    def forward(self, inputs: Tensor, x0: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Integrate the CTRNN over an input time series.

        Args:
            inputs: External input, shape ``(batch, T, N)``.
            x0: Initial state, shape ``(batch, N)``.  Defaults to zeros.

        Returns:
            outputs: Read-out at each time step, shape ``(batch, T, 1)``.
            states: Full state trajectory, shape ``(batch, T, N)``.
        """
        batch, T, _ = inputs.shape
        if x0 is None:
            x0 = torch.zeros(batch, self.N, device=inputs.device)

        tau = self.tau  # (N,)
        x = x0
        all_states = torch.empty(batch, T, self.N, device=inputs.device)

        for t in range(T):
            # (batch, N) @ (N, N)^T → (batch, N) via F.linear
            dx = -x + F.linear(torch.tanh(x), self.W) + inputs[:, t]
            x = x + (self.dt / tau) * dx
            all_states[:, t] = x

        outputs = self.readout(all_states)  # (batch, T, 1)
        return outputs, all_states

    def get_jacobian_at(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Compute the linearized dynamics matrices at a given state.

        Args:
            x: State vector, shape ``(N,)`` (single, unbatched).

        Returns:
            A: Unscaled dynamics matrix A = −I + W diag(φ'(x)), shape ``(N, N)``.
            J: Scaled Jacobian J = diag(1/τ) A, shape ``(N, N)``.
        """
        with torch.no_grad():
            phi_prime = 1.0 - torch.tanh(x) ** 2  # (N,)
            D = torch.diag(phi_prime)
            A = -torch.eye(self.N, device=x.device) + self.W @ D
            inv_tau = torch.diag(1.0 / self.tau)
            J = inv_tau @ A
        return A, J
