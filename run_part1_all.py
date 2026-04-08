"""Part 1: regenerate ALL figures with polished style + new flow plots."""

import numpy as np
import matplotlib
matplotlib.use("Agg")

from style import apply_style, C_STABLE, C_UNSTABLE, C_BIFURC, C_NEUTRAL, EIGENVALUE_COLORS
apply_style()

import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from part1_analytical.systems import build_3d_system
from part1_analytical.stability import scaled_jacobian, eigenvalues, is_stabilizable
from part1_analytical.sweeps import sweep_single_tau, sweep_tau_grid

FIGDIR = "part1_analytical/figures"
N = 3

sys_stab = build_3d_system("stabilizable")
sys_irrev = build_3d_system("irreversible")

tau_range = np.linspace(0.05, 2.0, 500)
tau_grid = np.linspace(0.05, 5.0, 80)

# Pre-compute sweeps
eig_stab_correct = sweep_single_tau(sys_stab, unit_idx=0, tau_range=tau_range)
eig_stab_wrong = sweep_single_tau(sys_stab, unit_idx=1, tau_range=tau_range)
eig_irrev = sweep_single_tau(sys_irrev, unit_idx=0, tau_range=tau_range)


def find_crossing(tau_range, eig_traj):
    """Find tau where max Re(lambda) crosses zero."""
    max_re = eig_traj.real.max(axis=1)
    for i in range(len(max_re) - 1):
        if max_re[i] * max_re[i + 1] < 0:
            frac = abs(max_re[i]) / abs(max_re[i + 1] - max_re[i])
            return tau_range[i] + frac * (tau_range[i + 1] - tau_range[i])
    return None


# ══════════════════════════════════════════════════════════════════════
# Summary table
# ══════════════════════════════════════════════════════════════════════
print("=" * 65)
for name, s in [("STABILIZABLE", sys_stab), ("IRREVERSIBLE", sys_irrev)]:
    det = np.linalg.det(s.A)
    eA = np.linalg.eigvals(s.A)
    J1 = scaled_jacobian(s.A, s.tau)
    eJ = eigenvalues(J1)
    print(f"\n  {name}")
    print(f"  det(A)={det:+.4f}  sgn={np.sign(det):+.0f}  (-1)^N={(-1)**3}")
    print(f"  stabilizable={is_stabilizable(s.A, 3)}")
    print(f"  eigs(A)   = {np.round(eA, 4)}")
    print(f"  eigs(J|1) = {np.round(eJ, 4)}")
print("\n" + "=" * 65)


# ══════════════════════════════════════════════════════════════════════
# Plots 1-3: Root locus (complex plane)
# ══════════════════════════════════════════════════════════════════════

def plot_root_locus(eig_traj, tau_range, title, fname):
    """Root locus in the complex plane."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for k in range(N):
        re, im = eig_traj[:, k].real, eig_traj[:, k].imag
        ax.plot(re, im, "-", color=EIGENVALUE_COLORS[k], label=f"$\\lambda_{k+1}$")
        ax.plot(re[0], im[0], "o", color=C_STABLE, ms=8, zorder=5)
        ax.plot(re[-1], im[-1], "s", color=C_UNSTABLE, ms=8, zorder=5)
        mid = len(re) // 2
        ax.annotate("", xy=(re[mid+1], im[mid+1]), xytext=(re[mid], im[mid]),
                    arrowprops=dict(arrowstyle="->", color=C_NEUTRAL, lw=1.5))
    ax.axvline(0, color=C_NEUTRAL, lw=1, ls="--", alpha=0.5)
    ax.axhline(0, color=C_NEUTRAL, lw=1, ls="--", alpha=0.5)
    ax.set_xlabel("Re($\\lambda$)")
    ax.set_ylabel("Im($\\lambda$)")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/{fname}", dpi=150)
    plt.close(fig)
    print(f"Saved {fname}")


plot_root_locus(eig_stab_correct, tau_range,
                "Stabilizable: sweep $\\tau_1$ (A$_{00}$<0) — CORRECT unit",
                "root_locus_stab_correct.png")
plot_root_locus(eig_stab_wrong, tau_range,
                "Stabilizable: sweep $\\tau_2$ (A$_{11}$>0) — WRONG unit",
                "root_locus_stab_wrong.png")
plot_root_locus(eig_irrev, tau_range,
                "Irreversible: sweep $\\tau_1$ — cannot stabilize",
                "root_locus_irreversible.png")


# ══════════════════════════════════════════════════════════════════════
# Plot 4: Heatmap — irreversible
# ══════════════════════════════════════════════════════════════════════

max_re_irrev = sweep_tau_grid(sys_irrev, 0, 1, tau_grid, tau_grid)

fig, ax = plt.subplots(figsize=(7, 6))
extent = [tau_grid[0], tau_grid[-1], tau_grid[0], tau_grid[-1]]
vmax = np.abs(max_re_irrev).max()
im = ax.imshow(max_re_irrev, origin="lower", aspect="auto", extent=extent,
               cmap="RdBu_r", vmin=-vmax, vmax=vmax)
ax.set_xlabel("$\\tau_1$")
ax.set_ylabel("$\\tau_2$")
ax.set_title("Irreversible: max Re($\\lambda$) — no stable region")
fig.colorbar(im, ax=ax, label="max Re($\\lambda$)")
fig.tight_layout()
fig.savefig(f"{FIGDIR}/heatmap_irreversible.png", dpi=150)
plt.close(fig)
print("Saved heatmap_irreversible.png")


# ══════════════════════════════════════════════════════════════════════
# Plot 5: Re(λ) vs τ line plots
# ══════════════════════════════════════════════════════════════════════

cases = [
    ("Stabilizable: correct unit ($\\tau_1$, A$_{00}$<0)", eig_stab_correct, "re_vs_tau_stab_correct.png"),
    ("Stabilizable: wrong unit ($\\tau_2$, A$_{11}$>0)", eig_stab_wrong, "re_vs_tau_stab_wrong.png"),
    ("Irreversible: sweep $\\tau_1$", eig_irrev, "re_vs_tau_irreversible.png"),
]

for title, eig_traj, fname in cases:
    fig, ax = plt.subplots(figsize=(8, 4))
    for k in range(N):
        ax.plot(tau_range, eig_traj[:, k].real, color=EIGENVALUE_COLORS[k],
                label=f"Re($\\lambda_{k+1}$)")
    ax.axhline(0, color=C_NEUTRAL, lw=1, ls="--", alpha=0.7)

    tau_star = find_crossing(tau_range, eig_traj)
    if tau_star is not None:
        ax.axvline(tau_star, color=C_BIFURC, lw=1.5, ls="--", alpha=0.9)
        ax.plot(tau_star, 0, "*", color=C_BIFURC, ms=14, zorder=5)
        ax.annotate(f"$\\tau^*$ = {tau_star:.3f}", xy=(tau_star, 0),
                    xytext=(tau_star + 0.12, ax.get_ylim()[1] * 0.6),
                    fontsize=10, color=C_BIFURC,
                    arrowprops=dict(arrowstyle="->", color=C_BIFURC, lw=1.2))

    ax.set_xlabel("$\\tau$")
    ax.set_ylabel("Re($\\lambda$)")
    ax.set_title(title)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/{fname}", dpi=150)
    plt.close(fig)
    print(f"Saved {fname}" + (f"  [tau*={tau_star:.3f}]" if tau_star else "  [no crossing]"))


# ══════════════════════════════════════════════════════════════════════
# Plot 6: Tr(J) and det(J) vs τ₁
# ══════════════════════════════════════════════════════════════════════

tr_J = np.empty(len(tau_range))
det_J = np.empty(len(tau_range))
for i, t0 in enumerate(tau_range):
    tau = sys_stab.tau.copy(); tau[0] = t0
    J = scaled_jacobian(sys_stab.A, tau)
    tr_J[i] = np.trace(J)
    det_J[i] = np.linalg.det(J)

tr_cross = None
for i in range(len(tr_J) - 1):
    if tr_J[i] * tr_J[i + 1] < 0:
        frac = abs(tr_J[i]) / abs(tr_J[i + 1] - tr_J[i])
        tr_cross = tau_range[i] + frac * (tau_range[i + 1] - tau_range[i])
        break

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

ax1.plot(tau_range, tr_J, color=C_STABLE)
ax1.axhline(0, color=C_NEUTRAL, lw=1, ls="--", alpha=0.7)
if tr_cross:
    ax1.axvline(tr_cross, color=C_BIFURC, lw=1.5, ls="--", alpha=0.9)
    ax1.plot(tr_cross, 0, "*", color=C_BIFURC, ms=14, zorder=5)
    ax1.annotate(f"$\\tau^*$ = {tr_cross:.3f}", xy=(tr_cross, 0),
                 xytext=(tr_cross + 0.12, 0.3), fontsize=10, color=C_BIFURC,
                 arrowprops=dict(arrowstyle="->", color=C_BIFURC, lw=1.2))
ax1.set_ylabel("Tr(J)")
ax1.set_title("Stabilizable: Tr(J) and det(J) vs $\\tau_1$")

ax2.plot(tau_range, det_J, color=C_STABLE)
ax2.axhline(0, color=C_NEUTRAL, lw=1, ls="--", alpha=0.7)
ax2.set_xlabel("$\\tau_1$")
ax2.set_ylabel("det(J)")
ax2.annotate("det(A) < 0  $\\Rightarrow$  det(J) stays negative $\\forall\\,\\tau > 0$",
             xy=(0.5, 0.85), xycoords="axes fraction", fontsize=9,
             ha="center", style="italic", color=C_NEUTRAL)
fig.tight_layout()
fig.savefig(f"{FIGDIR}/trJ_detJ_vs_tau.png", dpi=150)
plt.close(fig)
print(f"Saved trJ_detJ_vs_tau.png  [Tr(J)=0 at tau={tr_cross:.3f}]")


# ══════════════════════════════════════════════════════════════════════
# Plot 7: Heatmap — stabilizable
# ══════════════════════════════════════════════════════════════════════

max_re_stab = sweep_tau_grid(sys_stab, 0, 1, tau_grid, tau_grid)
vmax_s = max(abs(max_re_stab.min()), abs(max_re_stab.max()))

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(max_re_stab, origin="lower", aspect="auto", extent=extent,
               cmap="RdBu_r", vmin=-vmax_s, vmax=vmax_s)
cs = ax.contour(tau_grid, tau_grid, max_re_stab, levels=[0.0],
                colors=C_BIFURC, linewidths=2.5)
ax.clabel(cs, fmt="Re($\\lambda$)=0", fontsize=9, colors=C_BIFURC)

# Annotate stability boundary at τ₂=1
idx_t2 = np.argmin(np.abs(tau_grid - 1.0))
row = max_re_stab[idx_t2]
for j in range(len(row) - 1):
    if row[j] > 0 and row[j + 1] <= 0:
        frac = row[j] / (row[j] - row[j + 1])
        t1c = tau_grid[j] + frac * (tau_grid[j + 1] - tau_grid[j])
        ax.plot(t1c, 1.0, "*", color=C_BIFURC, ms=14, zorder=5, markeredgecolor="k")
        ax.annotate(f"$\\tau_1^*\\approx${t1c:.2f} at $\\tau_2$=1",
                    xy=(t1c, 1.0), xytext=(t1c + 0.6, 2.0),
                    fontsize=9, color=C_BIFURC, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=C_BIFURC, lw=1.5))
        break

ax.set_xlabel("$\\tau_1$"); ax.set_ylabel("$\\tau_2$")
ax.set_title("Stabilizable: max Re($\\lambda$) — stable region exists")
fig.colorbar(im, ax=ax, label="max Re($\\lambda$)")
fig.tight_layout()
fig.savefig(f"{FIGDIR}/heatmap_stabilizable.png", dpi=150)
plt.close(fig)
print("Saved heatmap_stabilizable.png")


# ══════════════════════════════════════════════════════════════════════
# Plot 8: Side-by-side comparison
# ══════════════════════════════════════════════════════════════════════

vmax_all = max(abs(max_re_stab.min()), abs(max_re_stab.max()),
               abs(max_re_irrev.min()), abs(max_re_irrev.max()))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

im1 = ax1.imshow(max_re_stab, origin="lower", aspect="auto", extent=extent,
                 cmap="RdBu_r", vmin=-vmax_all, vmax=vmax_all)
ax1.contour(tau_grid, tau_grid, max_re_stab, levels=[0.0],
            colors=C_BIFURC, linewidths=2.5)
ax1.set_xlabel("$\\tau_1$"); ax1.set_ylabel("$\\tau_2$")
ax1.set_title("Stabilizable\ndet(A) = $-$3.4, sgn = ($-$1)$^N$ $\\checkmark$")

im2 = ax2.imshow(max_re_irrev, origin="lower", aspect="auto", extent=extent,
                 cmap="RdBu_r", vmin=-vmax_all, vmax=vmax_all)
ax2.set_xlabel("$\\tau_1$"); ax2.set_ylabel("$\\tau_2$")
ax2.set_title("Irreversible\ndet(A) = +0.8, sgn $\\neq$ ($-$1)$^N$ $\\times$")

fig.colorbar(im2, ax=[ax1, ax2], label="max Re($\\lambda$)", shrink=0.8)
fig.suptitle("$\\tau$-mediated stability: det(A) sign determines existence of stable region",
             fontsize=13, fontweight="bold", y=1.02, color=C_BIFURC)
fig.savefig(f"{FIGDIR}/heatmap_comparison.png", dpi=150)
plt.close(fig)
print("Saved heatmap_comparison.png")


# ══════════════════════════════════════════════════════════════════════
# Plots 9-10: Flow / phase portraits
# ══════════════════════════════════════════════════════════════════════

def ctrnn_dynamics(x, system, tau):
    """Full 3D CTRNN RHS: tau^{-1} (-x + W tanh(x))."""
    return (1.0 / tau) * (-x + system.W @ np.tanh(x))


def flow_2d_slice(ax, system, tau, x3_fixed, xlim, ylim, ngrid=30):
    """Plot 2D streamplot + trajectories on the (x1, x2) slice at fixed x3."""
    x1 = np.linspace(xlim[0], xlim[1], ngrid)
    x2 = np.linspace(ylim[0], ylim[1], ngrid)
    X1, X2 = np.meshgrid(x1, x2)
    U = np.zeros_like(X1)
    V = np.zeros_like(X2)

    for i in range(ngrid):
        for j in range(ngrid):
            state = np.array([X1[i, j], X2[i, j], x3_fixed])
            dxdt = ctrnn_dynamics(state, system, tau)
            U[i, j] = dxdt[0]
            V[i, j] = dxdt[1]

    speed = np.sqrt(U**2 + V**2)
    lw = 0.5 + 2.0 * speed / (speed.max() + 1e-8)
    ax.streamplot(x1, x2, U, V, color=C_NEUTRAL, linewidth=lw, density=1.2, arrowsize=0.8, broken_streamlines=False)

    # Trajectories from nearby ICs
    offsets = [
        [0.3, 0.3], [-0.3, 0.3], [0.3, -0.3], [-0.3, -0.3],
        [0.5, 0.0], [0.0, 0.5],
    ]
    colors_traj = plt.cm.plasma(np.linspace(0.2, 0.9, len(offsets)))
    for ic_off, c in zip(offsets, colors_traj):
        x0 = np.array([system.x_star[0] + ic_off[0],
                        system.x_star[1] + ic_off[1],
                        x3_fixed])
        try:
            sol = solve_ivp(lambda t, x: ctrnn_dynamics(x, system, tau),
                            [0, 5.0], x0, max_step=0.02, dense_output=True)
            t_eval = np.linspace(0, sol.t[-1], 300)
            traj = sol.sol(t_eval)
            # Color by time: early=light, late=dark
            for seg_i in range(len(t_eval) - 1):
                alpha = 0.3 + 0.7 * seg_i / len(t_eval)
                ax.plot(traj[0, seg_i:seg_i+2], traj[1, seg_i:seg_i+2],
                        color=c, alpha=alpha, lw=1.5)
        except Exception:
            pass

    # Fixed point marker
    ax.plot(system.x_star[0], system.x_star[1], "*", color=C_BIFURC,
            ms=16, zorder=10, markeredgecolor="k", markeredgewidth=0.5)


# --- Flow: stabilizable, Hopf comparison ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

xlim = (sys_stab.x_star[0] - 0.8, sys_stab.x_star[0] + 0.8)
ylim = (sys_stab.x_star[1] - 0.8, sys_stab.x_star[1] + 0.8)

# τ₁=1.5 (unstable)
tau_unstable = np.array([1.5, 1.0, 1.0])
J_u = scaled_jacobian(sys_stab.A, tau_unstable)
eigs_u = eigenvalues(J_u)
flow_2d_slice(ax1, sys_stab, tau_unstable, sys_stab.x_star[2], xlim, ylim)
ax1.set_xlabel("$x_1$"); ax1.set_ylabel("$x_2$")
re_str = ", ".join(f"{e.real:+.2f}" for e in eigs_u)
ax1.set_title(f"$\\tau_1$ = 1.5 (UNSTABLE)\nRe($\\lambda$) = [{re_str}]", color=C_UNSTABLE)

# τ₁=0.2 (stable)
tau_stable = np.array([0.2, 1.0, 1.0])
J_s = scaled_jacobian(sys_stab.A, tau_stable)
eigs_s = eigenvalues(J_s)
flow_2d_slice(ax2, sys_stab, tau_stable, sys_stab.x_star[2], xlim, ylim)
ax2.set_xlabel("$x_1$"); ax2.set_ylabel("$x_2$")
re_str = ", ".join(f"{e.real:+.2f}" for e in eigs_s)
ax2.set_title(f"$\\tau_1$ = 0.2 (STABLE)\nRe($\\lambda$) = [{re_str}]", color=C_STABLE)

fig.suptitle("Stabilizable system: Hopf bifurcation reverses spiral direction",
             fontsize=13, fontweight="bold", color=C_BIFURC)
fig.tight_layout()
fig.savefig(f"{FIGDIR}/flow_stabilizable_hopf.png", dpi=150)
plt.close(fig)
print("Saved flow_stabilizable_hopf.png")


# --- Flow: irreversible ---
fig, ax = plt.subplots(figsize=(7, 6))
xlim_ir = (sys_irrev.x_star[0] - 0.8, sys_irrev.x_star[0] + 0.8)
ylim_ir = (sys_irrev.x_star[1] - 0.8, sys_irrev.x_star[1] + 0.8)
flow_2d_slice(ax, sys_irrev, sys_irrev.tau, sys_irrev.x_star[2], xlim_ir, ylim_ir)
ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
eigs_ir = eigenvalues(scaled_jacobian(sys_irrev.A, sys_irrev.tau))
re_str = ", ".join(f"{e.real:+.2f}" for e in eigs_ir)
ax.set_title(f"Irreversible ($\\tau$=1): saddle\nRe($\\lambda$) = [{re_str}]", color=C_UNSTABLE)
fig.tight_layout()
fig.savefig(f"{FIGDIR}/flow_irreversible.png", dpi=150)
plt.close(fig)
print("Saved flow_irreversible.png")

print("\nAll Part 1 figures saved.")
