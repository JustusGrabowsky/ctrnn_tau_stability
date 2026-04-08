"""Noisy gated-memory task for CTRNN training.

Trial structure:
  1. **Signal period** — a constant binary input (+1 or −1) is presented.
  2. **Delay period** — input is zero, but IID Gaussian noise (σ = noise_sigma)
     is injected at every time step to force the network to maintain a genuine
     attractor rather than relying on slow transients.
  3. **Probe period** — a brief pulse cue signals the network to produce the
     remembered signal value as output.
"""

import numpy as np
from numpy.typing import NDArray


def generate_trial(
    T_signal: float = 0.5,
    T_delay: float = 3.0,
    T_probe: float = 0.5,
    dt: float = 0.01,
    noise_sigma: float = 0.5,
    N: int = 3,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
    """Generate a single gated-memory trial.

    Args:
        T_signal: Duration of the signal presentation period (seconds).
        T_delay: Duration of the delay / maintenance period (seconds).
        T_probe: Duration of the probe / readout period (seconds).
        dt: Time step (seconds).
        noise_sigma: Std of Gaussian noise during the delay period.
        N: Network size (inputs have N channels; signal on channel 0,
           probe cue on channel 1, noise on all channels during delay).
        rng: Optional NumPy random generator for reproducibility.

    Returns:
        inputs: Input time series, shape ``(T_total, N)``.
        targets: Target output time series, shape ``(T_total, 1)``.
        mask: Loss mask, shape ``(T_total, 1)`` — 1 during the probe period,
            0 elsewhere (loss is only computed on the probe period).
    """
    if rng is None:
        rng = np.random.default_rng()

    n_signal = int(round(T_signal / dt))
    n_delay = int(round(T_delay / dt))
    n_probe = int(round(T_probe / dt))
    n_total = n_signal + n_delay + n_probe

    inputs = np.zeros((n_total, N), dtype=np.float32)
    targets = np.zeros((n_total, 1), dtype=np.float32)
    mask = np.zeros((n_total, 1), dtype=np.float32)

    # Signal value: +1 or -1
    signal_val = rng.choice([-1.0, 1.0])

    # Signal period: constant input on channel 0
    inputs[:n_signal, 0] = signal_val

    # Delay period: Gaussian noise on all channels
    delay_start = n_signal
    delay_end = n_signal + n_delay
    inputs[delay_start:delay_end, :] = rng.normal(0, noise_sigma, size=(n_delay, N)).astype(np.float32)

    # Probe period: brief pulse on channel 1 (cue to respond)
    probe_start = delay_end
    inputs[probe_start:, 1] = 1.0

    # Target: remembered signal value during probe period
    targets[probe_start:, 0] = signal_val
    mask[probe_start:, 0] = 1.0

    return inputs, targets, mask
