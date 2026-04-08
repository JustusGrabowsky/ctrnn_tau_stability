"""Fix Part 1 plots: eigenvalue tracking, τ-colormap, flow legends."""

import numpy as np
import matplotlib
matplotlib.use("Agg")

from style import apply_style, C_STABLE, C_UNSTABLE, C_BIFURC, C_NEUTRAL, EIGENVALUE_COLORS
apply_style()

import matplotlib.pyplot as plt
import matplotlib.collections as mcoll
from scipy.integrate import solve_ivp

from part1_analytical.systems import build_3d_system
from part1_analytical.stability import scaled_jacobian, eigenvalues, track_eigenvalues
from part1_analytical.sweeps import sweep_single_tau, sweep_tau_grid

FIGDIR = "part1_analytical/figures"
N = 3

sys_stab = build_3d_system("stabilizable")
sys_irrev = build_3d_system("irreversible")

tau_range = np.linspace(0.05, 2.0, 500)

# Pre-compute and TRACK eigenvalues
eig_stab_correct_raw = sweep_single_tau(sys_stab, unit_idx=0, tau_range=tau_range)
eig_stab_wrong_raw = sweep_single_tau(sys_stab, unit_idx=1, tau_range=tau_range)
eig_irrev_raw = sweep_single_tau(sys_irrev, unit_idx=0, tau_range=tau_range)

eig_stab_correct = track_eigenvalues(eig_stab_correct_raw)
eig_stab_wrong = track_eigenvalues(eig_stab_wrong_raw)
eig_irrev = track_eigenvalues(eig_irrev_raw)


def find_crossing(tau_range, eig_traj):
    """Find tau where max Re(lambda) crosses zero."""
    max_re = eig_traj.real.max(axis=1)
    for i in range(len(max_re) - 1):
        if max_re[i] * max_re[i + 1] < 0:
            frac = abs(max_re[i]) / abs(max_re[i + 1] - max_re[i])
            return tau_range[i] + frac * (tau_range[i + 1] - tau_range[i])
    return None


def make_colored_line(x, y, c_values, cmap, ax, lw=2.5, alpha=0.9):
    """Draw a line colored by a continuous variable using LineCollection."""
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    lc = mcoll.LineCollection(segments, cmap=cmap, norm=plt.Normalize(c_values.min(), c_values.max()))
    lc.set_array(c_values[:-1])
    lc.set_linewidth(lw)
    lc.set_alpha(alpha)
    ax.add_collection(lc)
    return lc


# ══════════════════════════════════════════════════════════════════════
# Fix C — Root locus plots (complex plane, τ-colormapped)
# ══════════════════════════════════════════════════════════════════════

def plot_root_locus_tracked(eig_traj, tau_range, title, fname):
    """Root locus with tracked eigenvalues and τ colormap."""
    fig, ax = plt.subplots(figsize=(7.5, 6))

    lc = None
    for k in range(N):
        re = eig_traj[:, k].real
        im = eig_traj[:, k].imag
        lc = make_colored_line(re, im, tau_range, "plasma", ax, lw=3)
        # Identity-colored start/end markers
        ax.plot(re[0], im[0], "o", color=EIGENVALUE_COLORS[k], ms=9, zorder=6,
                markeredgecolor="white", markeredgewidth=0.8,
                label=f"$\\lambda_{k+1}$ start")
        ax.plot(re[-1], im[-1], "s", color=EIGENVALUE_COLORS[k], ms=9, zorder=6,
                markeredgecolor="white", markeredgewidth=0.8)

    ax.axvline(0, color=C_NEUTRAL, lw=1, ls="--", alpha=0.5)
    ax.axhline(0, color=C_NEUTRAL, lw=1, ls="--", alpha=0.5)

    # Autoscale for LineCollection
    all_re = eig_traj.real.flatten()
    all_im = eig_traj.imag.flatten()
    pad_x = (all_re.max() - all_re.min()) * 0.08 + 0.1
    pad_y = (all_im.max() - all_im.min()) * 0.08 + 0.1
    ax.set_xlim(all_re.min() - pad_x, all_re.max() + pad_x)
    ax.set_ylim(all_im.min() - pad_y, all_im.max() + pad_y)

    ax.set_xlabel("Re($\\lambda$)")
    ax.set_ylabel("Im($\\lambda$)")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="best", fontsize=8, framealpha=0.3)
    fig.colorbar(lc, ax=ax, label="$\\tau$ value", pad=0.02)
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/{fname}", dpi=150)
    plt.close(fig)
    print(f"Saved {fname}")


plot_root_locus_tracked(eig_stab_correct, tau_range,
                        "Stabilizable: sweep $\\tau_1$ (A$_{00}$<0) — CORRECT unit",
                        "root_locus_stab_correct.png")
plot_root_locus_tracked(eig_stab_wrong, tau_range,
                        "Stabilizable: sweep $\\tau_2$ (A$_{11}$>0) — WRONG unit",
                        "root_locus_stab_wrong.png")
plot_root_locus_tracked(eig_irrev, tau_range,
                        "Irreversible: sweep $\\tau_1$ — cannot stabilize",
                        "root_locus_irreversible.png")


# ══════════════════════════════════════════════════════════════════════
# Fix B — Re(λ) vs τ line plots (tracked + τ-colormapped)
# ══════════════════════════════════════════════════════════════════════

cases = [
    ("Stabilizable: correct unit ($\\tau_1$, A$_{00}$<0)", eig_stab_correct, "re_vs_tau_stab_correct.png"),
    ("Stabilizable: wrong unit ($\\tau_2$, A$_{11}$>0)", eig_stab_wrong, "re_vs_tau_stab_wrong.png"),
    ("Irreversible: sweep $\\tau_1$", eig_irrev, "re_vs_tau_irreversible.png"),
]

for title, eig_traj, fname in cases:
    fig, ax = plt.subplots(figsize=(8, 4.5))

    lc = None
    for k in range(N):
        re_vals = eig_traj[:, k].real
        lc = make_colored_line(tau_range, re_vals, tau_range, "plasma", ax, lw=3)
        # Thin identity-colored underlay for track identification
        ax.plot(tau_range, re_vals, color=EIGENVALUE_COLORS[k], lw=0.8, alpha=0.4,
                label=f"$\\lambda_{k+1}$")

    ax.axhline(0, color=C_NEUTRAL, lw=1, ls="--", alpha=0.7)

    tau_star = find_crossing(tau_range, eig_traj)
    if tau_star is not None:
        ax.axvline(tau_star, color=C_BIFURC, lw=1.5, ls="--", alpha=0.9)
        ax.plot(tau_star, 0, "*", color=C_BIFURC, ms=16, zorder=10)
        ax.annotate(f"$\\tau^*$ = {tau_star:.3f}", xy=(tau_star, 0),
                    xytext=(tau_star + 0.12, ax.get_ylim()[1] * 0.6 if ax.get_ylim()[1] > 0.5 else 0.3),
                    fontsize=10, color=C_BIFURC,
                    arrowprops=dict(arrowstyle="->", color=C_BIFURC, lw=1.2))

    ax.set_xlabel("$\\tau$")
    ax.set_ylabel("Re($\\lambda$)")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8, framealpha=0.3)

    # Autoscale for LineCollection
    all_re = eig_traj.real.flatten()
    pad = (all_re.max() - all_re.min()) * 0.05 + 0.1
    ax.set_xlim(tau_range[0], tau_range[-1])
    ax.set_ylim(all_re.min() - pad, all_re.max() + pad)

    fig.colorbar(lc, ax=ax, label="$\\tau$ value", pad=0.02)
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/{fname}", dpi=150)
    plt.close(fig)
    print(f"Saved {fname}" + (f"  [tau*={tau_star:.3f}]" if tau_star else "  [no crossing]"))


# ══════════════════════════════════════════════════════════════════════
# Fix A — Flow field plots (legend + annotations)
# ══════════════════════════════════════════════════════════════════════

def ctrnn_dynamics(x, system, tau):
    """Full 3D CTRNN RHS."""
    return (1.0 / tau) * (-x + system.W @ np.tanh(x))


def flow_2d_slice(ax, system, tau, x3_fixed, xlim, ylim, ngrid=30):
    """Plot 2D streamplot + trajectories on (x1, x2) slice."""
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
    ax.streamplot(x1, x2, U, V, color=C_NEUTRAL, linewidth=lw, density=1.2,
                  arrowsize=0.8, broken_streamlines=False)

    offsets = [[0.3, 0.3], [-0.3, 0.3], [0.3, -0.3], [-0.3, -0.3],
               [0.5, 0.0], [0.0, 0.5]]
    colors_traj = plt.cm.plasma(np.linspace(0.2, 0.9, len(offsets)))

    for ic_off, c in zip(offsets, colors_traj):
        x0 = np.array([system.x_star[0] + ic_off[0],
                        system.x_star[1] + ic_off[1], x3_fixed])
        try:
            sol = solve_ivp(lambda t, x: ctrnn_dynamics(x, system, tau),
                            [0, 5.0], x0, max_step=0.02, dense_output=True)
            t_eval = np.linspace(0, sol.t[-1], 300)
            traj = sol.sol(t_eval)
            for seg_i in range(len(t_eval) - 1):
                alpha = 0.3 + 0.7 * seg_i / len(t_eval)
                ax.plot(traj[0, seg_i:seg_i+2], traj[1, seg_i:seg_i+2],
                        color=c, alpha=alpha, lw=1.5)
        except Exception:
            pass

    # Fixed point marker
    ax.plot(system.x_star[0], system.x_star[1], "X", color=C_BIFURC,
            ms=14, zorder=10, markeredgecolor="k", markeredgewidth=0.8)


# --- Stabilizable Hopf comparison ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

xlim = (sys_stab.x_star[0] - 0.8, sys_stab.x_star[0] + 0.8)
ylim = (sys_stab.x_star[1] - 0.8, sys_stab.x_star[1] + 0.8)

# τ₁=1.5 (unstable)
tau_u = np.array([1.5, 1.0, 1.0])
J_u = scaled_jacobian(sys_stab.A, tau_u)
eigs_u = eigenvalues(J_u)
flow_2d_slice(ax1, sys_stab, tau_u, sys_stab.x_star[2], xlim, ylim)
ax1.set_xlabel("$x_1$"); ax1.set_ylabel("$x_2$")
re_pair_u = eigs_u[0].real
ax1.set_title(f"$\\tau_1$ = 1.5 (UNSTABLE)\nRe($\\lambda_{{1,2}}$) = {re_pair_u:+.2f}",
              color=C_UNSTABLE)

# Legend for unstable panel
from matplotlib.lines import Line2D
legend_elems = [
    Line2D([0], [0], marker="X", color="none", markerfacecolor=C_BIFURC,
           markeredgecolor="k", ms=12, label="fixed point $x^*$"),
    Line2D([0], [0], color=plt.cm.plasma(0.2), lw=2, alpha=0.5, label="trajectory (light=early)"),
    Line2D([0], [0], color=plt.cm.plasma(0.9), lw=2, alpha=0.9, label="trajectory (dark=late)"),
]
ax1.legend(handles=legend_elems, loc="lower left", fontsize=7.5,
           framealpha=0.3, edgecolor="none")

# τ₁=0.2 (stable)
tau_s = np.array([0.2, 1.0, 1.0])
J_s = scaled_jacobian(sys_stab.A, tau_s)
eigs_s = eigenvalues(J_s)
flow_2d_slice(ax2, sys_stab, tau_s, sys_stab.x_star[2], xlim, ylim)
ax2.set_xlabel("$x_1$"); ax2.set_ylabel("$x_2$")
re_pair_s = eigs_s[0].real
ax2.set_title(f"$\\tau_1$ = 0.2 (STABLE)\nRe($\\lambda_{{1,2}}$) = {re_pair_s:+.2f}",
              color=C_STABLE)

ax2.legend(handles=legend_elems, loc="lower left", fontsize=7.5,
           framealpha=0.3, edgecolor="none")

fig.suptitle("Stabilizable system: Hopf bifurcation reverses spiral direction",
             fontsize=13, fontweight="bold", color=C_BIFURC)
fig.tight_layout()
fig.savefig(f"{FIGDIR}/flow_stabilizable_hopf.png", dpi=150)
plt.close(fig)
print("Saved flow_stabilizable_hopf.png")

# --- Irreversible flow ---
fig, ax = plt.subplots(figsize=(7, 6))
xlim_ir = (sys_irrev.x_star[0] - 0.8, sys_irrev.x_star[0] + 0.8)
ylim_ir = (sys_irrev.x_star[1] - 0.8, sys_irrev.x_star[1] + 0.8)
flow_2d_slice(ax, sys_irrev, sys_irrev.tau, sys_irrev.x_star[2], xlim_ir, ylim_ir)
ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
eigs_ir = eigenvalues(scaled_jacobian(sys_irrev.A, sys_irrev.tau))
re_str = ", ".join(f"{e.real:+.2f}" for e in eigs_ir)
ax.set_title(f"Irreversible ($\\tau$=1): saddle\nRe($\\lambda$) = [{re_str}]",
             color=C_UNSTABLE)

legend_elems_ir = [
    Line2D([0], [0], marker="X", color="none", markerfacecolor=C_BIFURC,
           markeredgecolor="k", ms=12, label="fixed point $x^*$"),
    Line2D([0], [0], color=plt.cm.plasma(0.2), lw=2, alpha=0.5, label="trajectory (light=early)"),
    Line2D([0], [0], color=plt.cm.plasma(0.9), lw=2, alpha=0.9, label="trajectory (dark=late)"),
]
ax.legend(handles=legend_elems_ir, loc="lower left", fontsize=8,
          framealpha=0.3, edgecolor="none")

fig.tight_layout()
fig.savefig(f"{FIGDIR}/flow_irreversible.png", dpi=150)
plt.close(fig)
print("Saved flow_irreversible.png")

print("\nAll Part 1 fixes applied.")
