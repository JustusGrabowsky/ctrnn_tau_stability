"""Shared visual style for all plots in the project."""

import matplotlib.pyplot as plt
import matplotlib as mpl

# Color palette
C_STABLE = "#00d4ff"   # cyan — stable eigenvalues / regions
C_UNSTABLE = "#ff6b6b" # coral — unstable eigenvalues / regions
C_BIFURC = "#ffd700"   # gold — bifurcation markers
C_NEUTRAL = "#cccccc"  # light gray — axes, grid
C_LINE1 = "#00d4ff"    # cyan
C_LINE2 = "#ff6b6b"    # coral
C_LINE3 = "#a0e85c"    # lime green
C_LINE4 = "#c792ea"    # lavender
C_ACCENT = "#ffd700"   # gold

# Condition colors (Part 2)
COND_COLORS = {
    "W only": "#00d4ff",
    "tau only": "#ff6b6b",
    "joint": "#a0e85c",
    "staged": "#c792ea",
}

EIGENVALUE_COLORS = [C_LINE1, C_LINE2, C_LINE3]
TAU_COLORS = [C_LINE1, C_LINE2, C_LINE3]


def apply_style():
    """Apply the project-wide dark style."""
    plt.style.use("dark_background")
    mpl.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 150,
        "figure.facecolor": "#1a1a2e",
        "axes.facecolor": "#16213e",
        "axes.edgecolor": "#cccccc",
        "axes.grid": True,
        "grid.alpha": 0.2,
        "grid.color": "#cccccc",
        "lines.linewidth": 2,
        "savefig.facecolor": "#1a1a2e",
        "savefig.bbox": "tight",
    })
