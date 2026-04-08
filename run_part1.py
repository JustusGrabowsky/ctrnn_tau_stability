"""Run Part 1 analytical pipeline end-to-end and save all figures."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from part1_analytical.systems import build_3d_system
from part1_analytical.stability import scaled_jacobian, eigenvalues, is_stabilizable
from part1_analytical.sweeps import sweep_single_tau, sweep_tau_grid

FIGDIR = "part1_analytical/figures"
tau_range = np.linspace(0.05, 2.0, 500)

# --- Build systems ---
sys_stab = build_3d_system("stabilizable")
sys_irrev = build_3d_system("irreversible")

# --- Summary table ---
print("=" * 65)
for name, s in [("STABILIZABLE", sys_stab), ("IRREVERSIBLE", sys_irrev)]:
    det = np.linalg.det(s.A)
    eA = np.linalg.eigvals(s.A)
    J1 = scaled_jacobian(s.A, s.tau)
    eJ = eigenvalues(J1)
    print(f"\n  {name}")
    print(f"  det(A)     = {det:+.4f}")
    print(f"  sgn(det)   = {np.sign(det):+.0f},  (-1)^N = {(-1)**3}")
    print(f"  stabilizable = {is_stabilizable(s.A, 3)}")
    print(f"  diag(A)    = {np.round(np.diag(s.A), 4)}")
    print(f"  eigs(A)    = {np.round(eA, 4)}")
    print(f"  eigs(J|τ=1)= {np.round(eJ, 4)}")
print("\n" + "=" * 65)

# --- Root locus: stabilizable, correct unit (0, A_00 = -1.41 < 0) ---
eig_stab_correct = sweep_single_tau(sys_stab, unit_idx=0, tau_range=tau_range)
fig, ax = plt.subplots(figsize=(7, 6))
N = 3
for k in range(N):
    re, im = eig_stab_correct[:, k].real, eig_stab_correct[:, k].imag
    ax.plot(re, im, "-", linewidth=1.5, label=f"λ_{k+1}")
    ax.plot(re[0], im[0], "o", color="green", ms=7, zorder=5)
    ax.plot(re[-1], im[-1], "s", color="red", ms=7, zorder=5)
    # Arrow at midpoint
    mid = len(re) // 2
    ax.annotate("", xy=(re[mid+1], im[mid+1]), xytext=(re[mid], im[mid]),
                arrowprops=dict(arrowstyle="->", color="gray", lw=1.5))
ax.axvline(0, color="k", lw=0.5, ls="--")
ax.axhline(0, color="k", lw=0.5, ls="--")
ax.set_xlabel("Re(λ)")
ax.set_ylabel("Im(λ)")
ax.set_title("Stabilizable: sweep τ₁ (unit 0, A₀₀ < 0) — CORRECT unit")
ax.legend()
fig.tight_layout()
fig.savefig(f"{FIGDIR}/root_locus_stab_correct.png", dpi=150)
plt.close(fig)
print("Saved root_locus_stab_correct.png")

# --- Root locus: stabilizable, wrong unit (1, A_11 = +0.80 > 0) ---
eig_stab_wrong = sweep_single_tau(sys_stab, unit_idx=1, tau_range=tau_range)
fig, ax = plt.subplots(figsize=(7, 6))
for k in range(N):
    re, im = eig_stab_wrong[:, k].real, eig_stab_wrong[:, k].imag
    ax.plot(re, im, "-", linewidth=1.5, label=f"λ_{k+1}")
    ax.plot(re[0], im[0], "o", color="green", ms=7, zorder=5)
    ax.plot(re[-1], im[-1], "s", color="red", ms=7, zorder=5)
    mid = len(re) // 2
    ax.annotate("", xy=(re[mid+1], im[mid+1]), xytext=(re[mid], im[mid]),
                arrowprops=dict(arrowstyle="->", color="gray", lw=1.5))
ax.axvline(0, color="k", lw=0.5, ls="--")
ax.axhline(0, color="k", lw=0.5, ls="--")
ax.set_xlabel("Re(λ)")
ax.set_ylabel("Im(λ)")
ax.set_title("Stabilizable: sweep τ₂ (unit 1, A₁₁ > 0) — WRONG unit")
ax.legend()
fig.tight_layout()
fig.savefig(f"{FIGDIR}/root_locus_stab_wrong.png", dpi=150)
plt.close(fig)
print("Saved root_locus_stab_wrong.png")

# --- Root locus: irreversible system, sweep unit 0 ---
eig_irrev = sweep_single_tau(sys_irrev, unit_idx=0, tau_range=tau_range)
fig, ax = plt.subplots(figsize=(7, 6))
for k in range(N):
    re, im = eig_irrev[:, k].real, eig_irrev[:, k].imag
    ax.plot(re, im, "-", linewidth=1.5, label=f"λ_{k+1}")
    ax.plot(re[0], im[0], "o", color="green", ms=7, zorder=5)
    ax.plot(re[-1], im[-1], "s", color="red", ms=7, zorder=5)
    mid = len(re) // 2
    ax.annotate("", xy=(re[mid+1], im[mid+1]), xytext=(re[mid], im[mid]),
                arrowprops=dict(arrowstyle="->", color="gray", lw=1.5))
ax.axvline(0, color="k", lw=0.5, ls="--")
ax.axhline(0, color="k", lw=0.5, ls="--")
ax.set_xlabel("Re(λ)")
ax.set_ylabel("Im(λ)")
ax.set_title("Irreversible: sweep τ₁ (unit 0) — cannot stabilize")
ax.legend()
fig.tight_layout()
fig.savefig(f"{FIGDIR}/root_locus_irreversible.png", dpi=150)
plt.close(fig)
print("Saved root_locus_irreversible.png")

# --- Heatmap: irreversible, (τ₁, τ₂) grid ---
tau_grid = np.linspace(0.05, 5.0, 60)
max_re = sweep_tau_grid(sys_irrev, unit_idx_1=0, unit_idx_2=1,
                        tau1_range=tau_grid, tau2_range=tau_grid)

fig, ax = plt.subplots(figsize=(7, 6))
vmax = np.abs(max_re).max()
im = ax.imshow(max_re, origin="lower", aspect="auto",
               extent=[tau_grid[0], tau_grid[-1], tau_grid[0], tau_grid[-1]],
               cmap="RdBu_r", vmin=-vmax, vmax=vmax)
ax.set_xlabel("τ₁")
ax.set_ylabel("τ₂")
ax.set_title("Irreversible: max Re(λ) — no stable region exists")
fig.colorbar(im, ax=ax, label="max Re(λ)")
fig.tight_layout()
fig.savefig(f"{FIGDIR}/heatmap_irreversible.png", dpi=150)
plt.close(fig)

min_val = max_re.min()
print(f"Saved heatmap_irreversible.png")
print(f"  min(max Re(λ)) on grid = {min_val:.4f}  (should be > 0 for irreversible)")
print(f"  entire heatmap unstable: {min_val > 0}")
