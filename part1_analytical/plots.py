"""Plotting utilities for Part 1 analytical results.

All functions return (fig, ax) tuples so callers can further customize.
"""

from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from numpy.typing import NDArray


def plot_root_locus(
    tau_range: NDArray[np.floating],
    eig_trajectories: NDArray[np.complexfloating],
    title: str = "Root locus",
) -> Tuple[Figure, Axes]:
    """Plot eigenvalue trajectories in the complex plane as τ is swept.

    Each eigenvalue index gets its own color.  Arrows indicate the direction
    of increasing τ.

    Args:
        tau_range: 1-D array of τ values (used only for arrow direction).
        eig_trajectories: Array of shape ``(len(tau_range), N)`` with complex
            eigenvalues at each step.
        title: Plot title.

    Returns:
        Matplotlib (Figure, Axes) tuple.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    N = eig_trajectories.shape[1]

    for k in range(N):
        re = eig_trajectories[:, k].real
        im = eig_trajectories[:, k].imag
        ax.plot(re, im, ".-", markersize=3, label=f"λ_{k+1}")
        # Start and end markers
        ax.plot(re[0], im[0], "o", color="green", markersize=6)
        ax.plot(re[-1], im[-1], "s", color="red", markersize=6)

    ax.axvline(0, color="k", linewidth=0.5, linestyle="--")
    ax.axhline(0, color="k", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Re(λ)")
    ax.set_ylabel("Im(λ)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_complex_plane(
    eig_trajectories: NDArray[np.complexfloating],
    title: str = "Eigenvalue trajectories",
) -> Tuple[Figure, Axes]:
    """Scatter all eigenvalues in the complex plane, color-coded by sweep index.

    Args:
        eig_trajectories: Array of shape ``(n_steps, N)`` with complex
            eigenvalues.
        title: Plot title.

    Returns:
        Matplotlib (Figure, Axes) tuple.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    n_steps = eig_trajectories.shape[0]
    colors = np.arange(n_steps)

    for k in range(eig_trajectories.shape[1]):
        sc = ax.scatter(
            eig_trajectories[:, k].real,
            eig_trajectories[:, k].imag,
            c=colors,
            cmap="viridis",
            s=8,
            alpha=0.7,
        )

    ax.axvline(0, color="k", linewidth=0.5, linestyle="--")
    ax.axhline(0, color="k", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Re(λ)")
    ax.set_ylabel("Im(λ)")
    ax.set_title(title)
    fig.colorbar(sc, ax=ax, label="Sweep index")
    fig.tight_layout()
    return fig, ax


def plot_stability_heatmap(
    tau1_range: NDArray[np.floating],
    tau2_range: NDArray[np.floating],
    max_re_lambda: NDArray[np.floating],
    title: str = "max Re(λ) over (τ₁, τ₂)",
    unit_labels: Tuple[str, str] = ("τ₁", "τ₂"),
) -> Tuple[Figure, Axes]:
    """Heatmap of max Re(λ) on a 2-D tau grid.

    Args:
        tau1_range: 1-D array of τ values for the x-axis.
        tau2_range: 1-D array of τ values for the y-axis.
        max_re_lambda: 2-D array of shape ``(len(tau2_range), len(tau1_range))``.
        title: Plot title.
        unit_labels: Axis labels for the two tau axes.

    Returns:
        Matplotlib (Figure, Axes) tuple.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    extent = [tau1_range[0], tau1_range[-1], tau2_range[0], tau2_range[-1]]
    im = ax.imshow(
        max_re_lambda,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="RdBu_r",
    )
    # Draw the zero contour
    ax.contour(
        tau1_range,
        tau2_range,
        max_re_lambda,
        levels=[0.0],
        colors="k",
        linewidths=1.5,
    )
    ax.set_xlabel(unit_labels[0])
    ax.set_ylabel(unit_labels[1])
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="max Re(λ)")
    fig.tight_layout()
    return fig, ax
