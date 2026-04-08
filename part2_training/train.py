"""Main training loop for the differentiable CTRNN on the gated-memory task.

Trains both W and log_tau using Adam with MSE loss on the probe period.
Periodically calls :class:`EigenTracker` to log spectral snapshots.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..config import Config
from .ctrnn import CTRNN
from .task import generate_trial
from .tracker import EigenTracker


def train(cfg: Config | None = None) -> tuple[CTRNN, EigenTracker, list[float]]:
    """Run the full training loop.

    Args:
        cfg: Configuration dataclass.  Uses defaults if ``None``.

    Returns:
        model: The trained CTRNN.
        tracker: EigenTracker with full checkpoint history.
        losses: Per-epoch loss values.
    """
    if cfg is None:
        cfg = Config()

    device = torch.device("cpu")
    model = CTRNN(N=cfg.N, dt=cfg.dt, tau_init=cfg.tau_init, tau_min=cfg.tau_min).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    tracker = EigenTracker()
    losses: list[float] = []

    rng = np.random.default_rng(42)

    # Initial checkpoint
    tracker.checkpoint(model, epoch=0)

    for epoch in range(1, cfg.n_epochs + 1):
        # Generate a fresh trial each epoch
        inp_np, tgt_np, mask_np = generate_trial(
            T_signal=0.5,
            T_delay=cfg.T_delay,
            T_probe=0.5,
            dt=cfg.dt,
            noise_sigma=cfg.noise_sigma,
            N=cfg.N,
            rng=rng,
        )

        inp = torch.from_numpy(inp_np).unsqueeze(0).to(device)   # (1, T, N)
        tgt = torch.from_numpy(tgt_np).unsqueeze(0).to(device)   # (1, T, 1)
        mask = torch.from_numpy(mask_np).unsqueeze(0).to(device)  # (1, T, 1)

        optimizer.zero_grad()
        out, _states = model(inp)

        # MSE loss only on the probe period
        loss = (mask * (out - tgt) ** 2).sum() / mask.sum().clamp(min=1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        losses.append(loss.item())

        # Periodic checkpoint
        if epoch % cfg.checkpoint_every == 0:
            tracker.checkpoint(model, epoch=epoch)

    return model, tracker, losses


if __name__ == "__main__":
    model, tracker, losses = train()
    print(f"Final loss: {losses[-1]:.6f}")
    print(f"Checkpoints recorded: {len(tracker.history)}")
