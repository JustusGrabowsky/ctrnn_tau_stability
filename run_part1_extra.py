"""Part 1 additional plots (Plots 5-8)."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from part1_analytical.systems import build_3d_system
from part1_analytical.stability import scaled_jacobian, eigenvalues
from part1_analytical.sweeps import sweep_single_tau, sweep_tau_grid

FIGDIR = "part1_analytical/figures"
N = 3

sys_stab = build_3d_system("stabilizable")
sys_irrev = build_3d_system("irreversible")

tau_range = np.linspace(0.05, 2.0, 500)

# Pre-compute all three sweeps
eig_stab_correct = sweep_single_tau(sys_stab, unit_idx=0, tau_range=tau_range)
eig_stab_wrong = sweep_single_tau(sys_stab, unit_idx=1, tau_range=tau_range)
eig_irrev = sweep_single_tau(sys_irrev, unit_idx=0, tau_range=tau_range)


# ── Helper: find zero crossing of Re(λ_max) ──
def find_crossing(tau_range, eig_traj):
    """Find tau where max Re(λ) crosses zero (from negative to positive)."""
    max_re = eig_traj.real.max(axis=1)
    for i in range(len(max_re) - 1):
        if max_re[i] <= 0 and max_re[i + 1] > 0:
            # Linear interpolation
            frac = -max_re[i] / (max_re[i + 1] - max_re[i])
            return tau_range[i] + frac * (tau_range[i + 1] - tau_range[i])
        if max_re[i] >= 0 and max_re[i + 1] < 0:
            frac = max_re[i] / (max_re[i] - max_re[i + 1])
            return tau_range[i] + frac * (tau_range[i + 1] - tau_range[i])
    return None


# ══════════════════════════════════════════════════════════════════════
# Plot 5 — Re(λ) vs τ line plots
# ══════════════════════════════════════════════════════════════════════

cases = [
    ("Stabilizable: correct unit (τ₁, A₀₀<0)", eig_stab_correct, "re_vs_tau_stab_correct.png"),
    ("Stabilizable: wrong unit (τ₂, A₁₁>0)", eig_stab_wrong, "re_vs_tau_stab_wrong.png"),
    ("Irreversible: sweep τ₁", eig_irrev, "re_vs_tau_irreversible.png"),
]

for title, eig_traj, fname in cases:
    fig, ax = plt.subplots(figsize=(8, 4))
    for k in range(N):
        ax.plot(tau_range, eig_traj[:, k].real, linewidth=1.5, label=f"Re(λ_{k+1})")
    ax.axhline(0, color="k", lw=1, ls="--", alpha=0.7)

    tau_star = find_crossing(tau_range, eig_traj)
    if tau_star is not None:
        ax.axvline(tau_star, color="red", lw=1, ls="--", alpha=0.7)
        ax.annotate(f"τ* = {tau_star:.3f}", xy=(tau_star, 0),
                    xytext=(tau_star + 0.15, ax.get_ylim()[1] * 0.7),
                    fontsize=10, color="red",
                    arrowprops=dict(arrowstyle="->", color="red", lw=1))

    ax.set_xlabel("τ")
    ax.set_ylabel("Re(λ)")
    ax.set_title(title)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/{fname}", dpi=150)
    plt.close(fig)
    print(f"Saved {fname}" + (f"  [τ* = {tau_star:.3f}]" if tau_star else "  [no crossing]"))


# ══════════════════════════════════════════════════════════════════════
# Plot 6 — Tr(J) and det(J) vs τ₁ (stabilizable, correct unit)
# ══════════════════════════════════════════════════════════════════════

tr_J_vals = np.empty(len(tau_range))
det_J_vals = np.empty(len(tau_range))

for i, tau0 in enumerate(tau_range):
    tau = sys_stab.tau.copy()
    tau[0] = tau0
    J = scaled_jacobian(sys_stab.A, tau)
    tr_J_vals[i] = np.trace(J)
    det_J_vals[i] = np.linalg.det(J)

# Find Tr(J)=0 crossing
tr_cross = None
for i in range(len(tr_J_vals) - 1):
    if tr_J_vals[i] * tr_J_vals[i + 1] < 0:
        frac = -tr_J_vals[i] / (tr_J_vals[i + 1] - tr_J_vals[i])
        tr_cross = tau_range[i] + frac * (tau_range[i + 1] - tau_range[i])
        break

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

ax1.plot(tau_range, tr_J_vals, "b-", linewidth=1.5)
ax1.axhline(0, color="k", lw=1, ls="--", alpha=0.7)
if tr_cross is not None:
    ax1.axvline(tr_cross, color="red", lw=1, ls="--", alpha=0.7)
    ax1.annotate(f"τ* = {tr_cross:.3f}", xy=(tr_cross, 0),
                 xytext=(tr_cross + 0.15, ax1.get_ylim()[1] * 0.5),
                 fontsize=10, color="red",
                 arrowprops=dict(arrowstyle="->", color="red", lw=1))
ax1.set_ylabel("Tr(J)")
ax1.set_title("Stabilizable system: Tr(J) and det(J) vs τ₁")

ax2.plot(tau_range, det_J_vals, "b-", linewidth=1.5)
ax2.axhline(0, color="k", lw=1, ls="--", alpha=0.7)
ax2.set_xlabel("τ₁")
ax2.set_ylabel("det(J)")
ax2.annotate("det(A) < 0 → det(J) stays negative ∀ τ > 0",
             xy=(0.5, 0.85), xycoords="axes fraction", fontsize=9,
             ha="center", style="italic", color="gray")

fig.tight_layout()
fig.savefig(f"{FIGDIR}/trJ_detJ_vs_tau.png", dpi=150)
plt.close(fig)
print(f"Saved trJ_detJ_vs_tau.png  [Tr(J)=0 at τ₁={tr_cross:.3f}]")


# ══════════════════════════════════════════════════════════════════════
# Plot 7 — (τ₁, τ₂) heatmap for STABILIZABLE system
# ══════════════════════════════════════════════════════════════════════

tau_grid = np.linspace(0.05, 5.0, 80)
max_re_stab = sweep_tau_grid(sys_stab, unit_idx_1=0, unit_idx_2=1,
                             tau1_range=tau_grid, tau2_range=tau_grid)

vmax_s = max(abs(max_re_stab.min()), abs(max_re_stab.max()))

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(max_re_stab, origin="lower", aspect="auto",
               extent=[tau_grid[0], tau_grid[-1], tau_grid[0], tau_grid[-1]],
               cmap="RdBu_r", vmin=-vmax_s, vmax=vmax_s)
cs = ax.contour(tau_grid, tau_grid, max_re_stab, levels=[0.0],
                colors="k", linewidths=2)
ax.clabel(cs, fmt="Re(λ)=0", fontsize=9)

# Find stability boundary at τ₂=1.0
idx_t2_1 = np.argmin(np.abs(tau_grid - 1.0))
row = max_re_stab[idx_t2_1, :]
for j in range(len(row) - 1):
    if row[j] > 0 and row[j + 1] <= 0:
        frac = row[j] / (row[j] - row[j + 1])
        tau1_crit = tau_grid[j] + frac * (tau_grid[j + 1] - tau_grid[j])
        ax.plot(tau1_crit, 1.0, "w*", ms=12, zorder=5, markeredgecolor="k")
        ax.annotate(f"τ₁*≈{tau1_crit:.2f} at τ₂=1",
                    xy=(tau1_crit, 1.0), xytext=(tau1_crit + 0.5, 1.8),
                    fontsize=9, color="white", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="white", lw=1.5))
        break

ax.set_xlabel("τ₁")
ax.set_ylabel("τ₂")
ax.set_title("Stabilizable: max Re(λ) — blue = stable region exists")
fig.colorbar(im, ax=ax, label="max Re(λ)")
fig.tight_layout()
fig.savefig(f"{FIGDIR}/heatmap_stabilizable.png", dpi=150)
plt.close(fig)
print("Saved heatmap_stabilizable.png")


# ══════════════════════════════════════════════════════════════════════
# Plot 8 — Side-by-side heatmap comparison
# ══════════════════════════════════════════════════════════════════════

# Recompute irreversible on same grid for fair comparison
max_re_irrev = sweep_tau_grid(sys_irrev, unit_idx_1=0, unit_idx_2=1,
                              tau1_range=tau_grid, tau2_range=tau_grid)

# Shared color scale
vmax_all = max(abs(max_re_stab.min()), abs(max_re_stab.max()),
               abs(max_re_irrev.min()), abs(max_re_irrev.max()))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
extent = [tau_grid[0], tau_grid[-1], tau_grid[0], tau_grid[-1]]

im1 = ax1.imshow(max_re_stab, origin="lower", aspect="auto", extent=extent,
                 cmap="RdBu_r", vmin=-vmax_all, vmax=vmax_all)
ax1.contour(tau_grid, tau_grid, max_re_stab, levels=[0.0],
            colors="k", linewidths=2)
ax1.set_xlabel("τ₁")
ax1.set_ylabel("τ₂")
ax1.set_title("Stabilizable\ndet(A) = −3.4, sgn = (−1)^N ✓")

im2 = ax2.imshow(max_re_irrev, origin="lower", aspect="auto", extent=extent,
                 cmap="RdBu_r", vmin=-vmax_all, vmax=vmax_all)
ax2.set_xlabel("τ₁")
ax2.set_ylabel("τ₂")
ax2.set_title("Irreversible\ndet(A) = +0.8, sgn ≠ (−1)^N ✗")

fig.colorbar(im2, ax=[ax1, ax2], label="max Re(λ)", shrink=0.8)
fig.suptitle("τ-mediated stability: det(A) sign determines existence of stable region",
             fontsize=12, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(f"{FIGDIR}/heatmap_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved heatmap_comparison.png")
