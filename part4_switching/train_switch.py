"""CTRNN with neuromodulatory τ-gating for the switching task."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ModulatedCTRNN(nn.Module):
    """CTRNN with cue-dependent τ modulation.

    The effective log_tau at each timestep is:
        log_tau_eff(t) = base_log_tau + cue(t) * delta_log_tau

    where cue(t) is the memory cue input (channel 1).

    Args:
        N: Number of units.
        dt: Integration time step.
        tau_init: Baseline tau value.
        tau_min: Minimum tau floor.
    """

    def __init__(self, N: int, dt: float = 0.01,
                 tau_init: float = 1.0, tau_min: float = 0.05):
        super().__init__()
        self.N = N
        self.dt = dt
        self.tau_min = tau_min

        self.W = nn.Parameter(torch.randn(N, N) * 0.5)

        target = tau_init - tau_min
        init_val = torch.log(torch.exp(torch.tensor(target)) - 1.0)
        self.base_log_tau = nn.Parameter(torch.full((N,), init_val.item()))

        # Neuromodulatory shift: learned delta applied when cue fires
        self.delta_log_tau = nn.Parameter(torch.zeros(N))

        self.readout = nn.Linear(N, 1, bias=False)

    def get_tau(self, cue_strength: Tensor) -> Tensor:
        """Compute effective tau given cue strength (scalar or batch)."""
        log_tau_eff = self.base_log_tau + cue_strength.unsqueeze(-1) * self.delta_log_tau
        return F.softplus(log_tau_eff) + self.tau_min

    @property
    def baseline_tau(self) -> Tensor:
        """Tau values with no cue active."""
        return F.softplus(self.base_log_tau) + self.tau_min

    @property
    def activated_tau(self) -> Tensor:
        """Tau values with full cue (amplitude=1)."""
        return F.softplus(self.base_log_tau + self.delta_log_tau) + self.tau_min

    def forward(self, inputs: Tensor, x0: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Integrate with time-varying τ modulated by cue input (channel 1).

        Args:
            inputs: (batch, T, N)
            x0: (batch, N) or None

        Returns:
            outputs: (batch, T, 1)
            states: (batch, T, N)
        """
        batch, T, _ = inputs.shape
        if x0 is None:
            x0 = torch.zeros(batch, self.N, device=inputs.device)

        x = x0
        all_states = torch.empty(batch, T, self.N, device=inputs.device)

        for t in range(T):
            # Cue input on channel 1 determines τ modulation
            cue = inputs[:, t, 1]  # (batch,)
            tau = self.get_tau(cue)  # (batch, N)

            dx = -x + F.linear(torch.tanh(x), self.W) + inputs[:, t]
            x = x + (self.dt / tau) * dx
            all_states[:, t] = x

        outputs = self.readout(all_states)
        return outputs, all_states

    def get_jacobian_at(self, x: Tensor, cue: float = 0.0) -> tuple[Tensor, Tensor]:
        """Compute A and J at a given state and cue level."""
        with torch.no_grad():
            phi_prime = 1.0 - torch.tanh(x) ** 2
            D = torch.diag(phi_prime)
            A = -torch.eye(self.N, device=x.device) + self.W @ D
            tau = self.get_tau(torch.tensor([cue], device=x.device))[0]
            inv_tau = torch.diag(1.0 / tau)
            J = inv_tau @ A
        return A, J
