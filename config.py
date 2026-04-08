"""Global configuration for the CTRNN tau-stability project."""

from dataclasses import dataclass


@dataclass
class Config:
    """Hyperparameters shared across both parts of the project.

    Attributes:
        N: Network size (number of units).
        dt: Integration time step for forward Euler.
        T_delay: Duration of the delay period in the gated-memory task (seconds).
        noise_sigma: Standard deviation of Gaussian noise injected during the delay.
        lr: Learning rate for Adam optimizer.
        n_epochs: Total number of training epochs.
        checkpoint_every: Eigenvalue tracking frequency (in epochs).
        tau_init: Initial value for all time constants.
        tau_min: Minimum allowed tau, enforced via softplus(log_tau) + tau_min.
    """

    N: int = 3
    dt: float = 0.01
    T_delay: float = 3.0
    noise_sigma: float = 0.5
    lr: float = 1e-3
    n_epochs: int = 2000
    checkpoint_every: int = 50
    tau_init: float = 1.0
    tau_min: float = 0.05
