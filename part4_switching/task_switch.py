"""Switchable memory/reactive task with neuromodulatory cue."""

import numpy as np
from numpy.typing import NDArray


def generate_switch_trial(
    trial_type: str,
    T_signal: float = 0.5,
    T_delay: float = 3.0,
    T_probe: float = 0.5,
    dt: float = 0.01,
    noise_sigma: float = 0.5,
    N: int = 3,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray, NDArray, NDArray]:
    """Generate a single memory or reactive trial.

    Args:
        trial_type: "memory" or "reactive".
        Other args: same as generate_trial.

    Returns:
        inputs, targets, mask — same shapes as generate_trial.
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

    signal_val = rng.choice([-1.0, 1.0])

    # Signal period: input on channel 0
    inputs[:n_signal, 0] = signal_val

    # Delay period: noise on all channels
    delay_start = n_signal
    delay_end = n_signal + n_delay
    inputs[delay_start:delay_end, :] = rng.normal(0, noise_sigma, (n_delay, N)).astype(np.float32)

    if trial_type == "memory":
        # Memory cue: pulse on channel 1 at start of delay
        cue_len = min(10, n_delay)  # 0.1s cue pulse
        inputs[delay_start:delay_start + cue_len, 1] = 1.0
        # Target: remembered signal during probe
        probe_start = delay_end
        inputs[probe_start:, 2] = 1.0  # probe cue on channel 2
        targets[probe_start:, 0] = signal_val
        mask[probe_start:, 0] = 1.0

    elif trial_type == "reactive":
        # No memory cue
        # New signal at probe — different from original with 50% chance
        new_signal = rng.choice([-1.0, 1.0])
        probe_start = delay_end
        inputs[probe_start:, 0] = new_signal  # new signal on channel 0
        inputs[probe_start:, 2] = 1.0  # probe cue on channel 2
        targets[probe_start:, 0] = new_signal  # target is NEW signal
        mask[probe_start:, 0] = 1.0

    return inputs, targets, mask


def generate_mixed_batch(
    batch_size: int = 16,
    dt: float = 0.01,
    T_delay: float = 3.0,
    noise_sigma: float = 0.5,
    N: int = 3,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Generate a mixed batch of memory and reactive trials.

    Returns:
        inputs: (batch, T, N)
        targets: (batch, T, 1)
        masks: (batch, T, 1)
        trial_types: (batch,) array of 0 (memory) or 1 (reactive)
    """
    if rng is None:
        rng = np.random.default_rng()

    all_inp, all_tgt, all_mask = [], [], []
    trial_types = []

    for _ in range(batch_size):
        ttype = rng.choice(["memory", "reactive"])
        inp, tgt, msk = generate_switch_trial(
            ttype, dt=dt, T_delay=T_delay, noise_sigma=noise_sigma, N=N, rng=rng,
        )
        all_inp.append(inp)
        all_tgt.append(tgt)
        all_mask.append(msk)
        trial_types.append(0 if ttype == "memory" else 1)

    return (np.stack(all_inp), np.stack(all_tgt), np.stack(all_mask),
            np.array(trial_types))
