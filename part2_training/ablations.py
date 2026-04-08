"""Ablation: train only τ with frozen weights from the Part 1 stabilizable system.

This directly tests whether gradient descent can discover the Hopf bifurcation
mechanism by adjusting time constants alone, starting from a weight matrix that
is analytically known to be stabilizable.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..config import Config
from .ctrnn import CTRNN
from .task import generate_trial
from .tracker import EigenTracker


def run_tau_only(
    W_frozen: np.ndarray,
    tau_init: float = 1.0,
    cfg: Config | None = None,
) -> tuple[CTRNN, EigenTracker, list[float]]:
    """Train only log_tau with W fixed from the Part 1 stabilizable configuration.

    Args:
        W_frozen: Weight matrix from Part 1, shape ``(N, N)``.  Will be loaded
            into the model and frozen (requires_grad = False).
        tau_init: Initial value for all time constants.
        cfg: Configuration dataclass.  Uses defaults if ``None``.

    Returns:
        model: The CTRNN after tau-only training.
        tracker: EigenTracker with full checkpoint history.
        losses: Per-epoch loss values.
    """
    if cfg is None:
        cfg = Config()

    device = torch.device("cpu")
    N = W_frozen.shape[0]
    model = CTRNN(N=N, dt=cfg.dt, tau_init=tau_init, tau_min=cfg.tau_min).to(device)

    # Load and freeze W
    with torch.no_grad():
        model.W.copy_(torch.from_numpy(W_frozen).float())
    model.W.requires_grad_(False)

    # Only optimize log_tau and readout
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=cfg.lr)
    tracker = EigenTracker()
    losses: list[float] = []

    rng = np.random.default_rng(123)

    tracker.checkpoint(model, epoch=0)

    for epoch in range(1, cfg.n_epochs + 1):
        inp_np, tgt_np, mask_np = generate_trial(
            T_signal=0.5,
            T_delay=cfg.T_delay,
            T_probe=0.5,
            dt=cfg.dt,
            noise_sigma=cfg.noise_sigma,
            N=N,
            rng=rng,
        )

        inp = torch.from_numpy(inp_np).unsqueeze(0).to(device)
        tgt = torch.from_numpy(tgt_np).unsqueeze(0).to(device)
        mask = torch.from_numpy(mask_np).unsqueeze(0).to(device)

        optimizer.zero_grad()
        out, _states = model(inp)

        loss = (mask * (out - tgt) ** 2).sum() / mask.sum().clamp(min=1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()

        losses.append(loss.item())

        if epoch % cfg.checkpoint_every == 0:
            tracker.checkpoint(model, epoch=epoch)

    return model, tracker, losses
