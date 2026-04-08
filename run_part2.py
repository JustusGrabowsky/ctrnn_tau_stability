"""Part 2: four training conditions + polished diagnostic plots."""

import os
import pickle

import numpy as np
import matplotlib
matplotlib.use("Agg")

from style import apply_style, C_STABLE, C_UNSTABLE, C_BIFURC, C_NEUTRAL
from style import EIGENVALUE_COLORS, TAU_COLORS, COND_COLORS
apply_style()

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from config import Config
from part1_analytical.systems import build_3d_system
from part2_training.ctrnn import CTRNN
from part2_training.task import generate_trial
from part2_training.tracker import EigenTracker

FIGDIR = "part2_training/figures"
RESDIR = "part2_training/results"
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(RESDIR, exist_ok=True)

cfg = Config()
PYTHON = "/home/justus/miniforge3/envs/prime/bin/python"


# ══════════════════════════════════════════════════════════════════════
# Unified training runner
# ══════════════════════════════════════════════════════════════════════

def run_condition(
    name: str,
    cfg: Config,
    freeze_W: bool = False,
    freeze_tau: bool = False,
    W_init: np.ndarray | None = None,
    staged_handoff: int | None = None,
    seed: int = 42,
) -> tuple:
    """Run a single training condition with eigenvalue tracking."""
    device = torch.device("cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = CTRNN(N=cfg.N, dt=cfg.dt, tau_init=cfg.tau_init, tau_min=cfg.tau_min).to(device)

    if W_init is not None:
        with torch.no_grad():
            model.W.copy_(torch.from_numpy(W_init).float())

    if freeze_W:
        model.W.requires_grad_(False)
    if freeze_tau:
        model.log_tau.requires_grad_(False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=cfg.lr)
    tracker = EigenTracker()
    losses = []
    rng = np.random.default_rng(seed)

    tracker.checkpoint(model, epoch=0)

    for epoch in range(1, cfg.n_epochs + 1):
        # Staged handoff: unfreeze W at the midpoint
        if staged_handoff is not None and epoch == staged_handoff:
            model.W.requires_grad_(True)
            trainable = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.Adam(trainable, lr=cfg.lr)

        inp_np, tgt_np, mask_np = generate_trial(
            T_signal=0.5, T_delay=cfg.T_delay, T_probe=0.5,
            dt=cfg.dt, noise_sigma=cfg.noise_sigma, N=cfg.N, rng=rng,
        )
        inp = torch.from_numpy(inp_np).unsqueeze(0).to(device)
        tgt = torch.from_numpy(tgt_np).unsqueeze(0).to(device)
        mask = torch.from_numpy(mask_np).unsqueeze(0).to(device)

        optimizer.zero_grad()
        out, _ = model(inp)
        loss = (mask * (out - tgt) ** 2).sum() / mask.sum().clamp(min=1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()
        losses.append(loss.item())

        if epoch % cfg.checkpoint_every == 0:
            tracker.checkpoint(model, epoch=epoch)

        if epoch % 500 == 0:
            tau_str = ", ".join(f"{t:.3f}" for t in model.tau.tolist())
            print(f"  [{name}] epoch {epoch:4d}  loss={loss.item():.4f}  tau=[{tau_str}]")

    return model, tracker, losses


# ══════════════════════════════════════════════════════════════════════
# Run all four conditions
# ══════════════════════════════════════════════════════════════════════

sys_stab = build_3d_system("stabilizable")
results = {}

conditions = [
    ("W only",   dict(freeze_tau=True)),
    ("tau only", dict(freeze_W=True, W_init=sys_stab.W)),
    ("joint",    dict()),
    ("staged",   dict(staged_handoff=1001)),
]

for cond_name, kwargs in conditions:
    print(f"\n{'='*50}")
    print(f"Running: {cond_name}")
    print(f"{'='*50}")
    model, tracker, losses = run_condition(cond_name, cfg, **kwargs)
    pkl_name = cond_name.replace(" ", "_")
    with open(f"{RESDIR}/run_{pkl_name}.pkl", "wb") as f:
        pickle.dump({"history": tracker.to_dicts(), "losses": losses}, f)
    results[cond_name] = {
        "model": model, "tracker": tracker, "losses": losses,
        "history": tracker.to_dicts(),
    }
    print(f"  Done. Final loss: {losses[-1]:.4f}")


# ══════════════════════════════════════════════════════════════════════
# Plotting helpers
# ══════════════════════════════════════════════════════════════════════

cond_names = [c[0] for c in conditions]
cond_colors = [COND_COLORS[n] for n in cond_names]


def get_epochs(hist):
    """Extract epoch list from tracker history."""
    return [r["epoch"] for r in hist]


# ══════════════════════════════════════════════════════════════════════
# Plot A: Loss curves
# ══════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(9, 4))
for cname, color in zip(cond_names, cond_colors):
    ls = results[cname]["losses"]
    ax.semilogy(ls, alpha=0.7, color=color, label=cname)
    # Mark epoch where loss < 0.05
    for i, l in enumerate(ls):
        if l < 0.05:
            ax.axvline(i, color=color, lw=0.8, ls=":", alpha=0.6)
            break

ax.axhline(0.05, color=C_NEUTRAL, lw=0.8, ls="--", alpha=0.5)
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss")
ax.set_title("Training loss: all conditions")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(f"{FIGDIR}/loss_curves.png", dpi=150)
plt.close(fig)
print("Saved loss_curves.png")


# ══════════════════════════════════════════════════════════════════════
# Plot B: Re(λ) evolution — 4 panels
# ══════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
for ax, cname, color in zip(axes, cond_names, cond_colors):
    hist = results[cname]["history"]
    epochs = get_epochs(hist)
    for k in range(3):
        re_vals = [r["eigenvalues_re"][k] for r in hist]
        ax.plot(epochs, re_vals, color=EIGENVALUE_COLORS[k],
                label=f"$\\lambda_{k+1}$" if ax is axes[0] else None)
    ax.axhline(0, color=C_NEUTRAL, lw=1, ls="--", alpha=0.7)
    final_loss = results[cname]["losses"][-1]
    ax.set_title(f"{cname}\nloss={final_loss:.4f}", fontsize=11)
    ax.set_xlabel("Epoch")

axes[0].set_ylabel("Re($\\lambda$)")
axes[0].legend(loc="best", fontsize=8)
fig.suptitle("Eigenvalue real parts during training", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{FIGDIR}/eigenvalue_evolution.png", dpi=150)
plt.close(fig)
print("Saved eigenvalue_evolution.png")


# ══════════════════════════════════════════════════════════════════════
# Plot C: τ evolution — 4 panels
# ══════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
for ax, cname, color in zip(axes, cond_names, cond_colors):
    hist = results[cname]["history"]
    epochs = get_epochs(hist)
    taus = np.array([r["tau"] for r in hist])
    for k in range(3):
        ax.plot(epochs, taus[:, k], color=TAU_COLORS[k],
                label=f"$\\tau_{k+1}$" if ax is axes[0] else None)
    if cname == "staged":
        ax.axvline(1000, color=C_BIFURC, lw=1.5, ls="--", alpha=0.8)
        ax.annotate("W unfrozen", xy=(1000, ax.get_ylim()[1] * 0.9),
                    fontsize=8, color=C_BIFURC, ha="center")
    ax.set_title(cname, fontsize=11)
    ax.set_xlabel("Epoch")

axes[0].set_ylabel("$\\tau$")
axes[0].legend(loc="best", fontsize=8)
fig.suptitle("Per-unit $\\tau$ during training", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{FIGDIR}/tau_evolution.png", dpi=150)
plt.close(fig)
print("Saved tau_evolution.png")


# ══════════════════════════════════════════════════════════════════════
# Plot D: Mechanism diagnostic — 2×4 grid
# ══════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(2, 4, figsize=(18, 7), sharex=True)

for col, cname in enumerate(cond_names):
    hist = results[cname]["history"]
    epochs = get_epochs(hist)
    tr_A = [r["trace_A"] for r in hist]
    tr_J = [r["trace_J"] for r in hist]
    det_A = [r["det_A"] for r in hist]

    # Top: Tr(A) and Tr(J)
    ax = axes[0, col]
    ax.plot(epochs, tr_A, color=C_STABLE, label="Tr(A)" if col == 0 else None)
    ax.plot(epochs, tr_J, color=C_UNSTABLE, label="Tr(J)" if col == 0 else None)
    ax.axhline(0, color=C_NEUTRAL, lw=0.8, ls="--", alpha=0.5)
    ax.set_title(cname, fontsize=11)
    if col == 0:
        ax.set_ylabel("Trace")
        ax.legend(fontsize=8)

    # Bottom: det(A)
    ax = axes[1, col]
    ax.plot(epochs, det_A, color=C_STABLE)
    ax.axhline(0, color=C_NEUTRAL, lw=0.8, ls="--", alpha=0.5)
    for i in range(len(det_A) - 1):
        if det_A[i] * det_A[i + 1] < 0:
            ax.axvline(epochs[i], color=C_BIFURC, lw=1.5, ls="--", alpha=0.8)
    ax.set_xlabel("Epoch")
    if col == 0:
        ax.set_ylabel("det(A)")

fig.suptitle("Mechanism diagnostic: Tr(A)/Tr(J) and det(A) evolution",
             fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{FIGDIR}/mechanism_diagnostic.png", dpi=150)
plt.close(fig)
print("Saved mechanism_diagnostic.png")


# ══════════════════════════════════════════════════════════════════════
# Plot E: Complex plane snapshots — 4×4 grid
# ══════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(4, 4, figsize=(16, 14))

for row, cname in enumerate(cond_names):
    hist = results[cname]["history"]
    n_rec = len(hist)
    snap_idxs = [0, n_rec // 3, 2 * n_rec // 3, n_rec - 1]

    # Compute row-wise axis limits
    all_re = [v for r in hist for v in r["eigenvalues_re"]]
    all_im = [v for r in hist for v in r["eigenvalues_im"]]
    pad = 0.5
    xlim = (min(all_re) - pad, max(all_re) + pad)
    ylim_val = max(abs(min(all_im)), abs(max(all_im))) + pad
    ylim = (-ylim_val, ylim_val)

    for col, idx in enumerate(snap_idxs):
        ax = axes[row, col]
        r = hist[idx]
        ax.scatter(r["eigenvalues_re"], r["eigenvalues_im"],
                   s=100, c=EIGENVALUE_COLORS, zorder=5, edgecolors="white", linewidths=0.5)
        ax.axvline(0, color=C_NEUTRAL, lw=0.8, ls="--", alpha=0.5)
        ax.axhline(0, color=C_NEUTRAL, lw=0.8, ls="--", alpha=0.5)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

        if row == 0:
            ax.set_title(f"Epoch {r['epoch']}", fontsize=10)
        if col == 0:
            ax.set_ylabel(f"{cname}\nIm($\\lambda$)", fontsize=9)
        if row == 3:
            ax.set_xlabel("Re($\\lambda$)")

fig.suptitle("Complex plane snapshots across training",
             fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{FIGDIR}/complex_plane_snapshots.png", dpi=150)
plt.close(fig)
print("Saved complex_plane_snapshots.png")


# ══════════════════════════════════════════════════════════════════════
# Final summary table
# ══════════════════════════════════════════════════════════════════════

print("\n" + "=" * 90)
print(f"{'Condition':<12} | {'Final loss':>10} | {'det(A) flip?':>12} | {'tau moved?':>10} | Mechanism")
print("-" * 90)

for cname in cond_names:
    hist = results[cname]["history"]
    losses = results[cname]["losses"]
    init, final = hist[0], hist[-1]

    final_loss = losses[-1]
    det_flip = np.sign(init["det_A"]) != np.sign(final["det_A"])
    tau_init = np.array(init["tau"])
    tau_final = np.array(final["tau"])
    tau_moved = np.any(np.abs(tau_final - tau_init) > 0.1)

    # Determine mechanism
    all_stable = all(v < 0 for v in final["eigenvalues_re"])
    max_tau = max(final["tau"])
    tr_A_change = abs(final["trace_A"] - init["trace_A"])
    tr_J_change = abs(final["trace_J"] - init["trace_J"])

    if final_loss >= 0.1:
        verdict = "failed"
    elif max_tau > 50:
        verdict = "tau->inf degenerate"
    elif not tau_moved and tr_A_change > 1.0:
        verdict = "W-restructuring"
    elif tau_moved and tr_A_change < 0.5:
        verdict = "tau-Hopf"
    elif tau_moved and tr_A_change > 0.5:
        verdict = "mixed"
    else:
        verdict = "W-restructuring"

    det_str = "YES" if det_flip else "no"
    tau_str = "YES" if tau_moved else "no"

    print(f"{cname:<12} | {final_loss:>10.4f} | {det_str:>12} | {tau_str:>10} | {verdict}")

print("=" * 90)

# Detailed final state for each
for cname in cond_names:
    hist = results[cname]["history"]
    final = hist[-1]
    print(f"\n  {cname}:")
    print(f"    tau  = {[f'{t:.4f}' for t in final['tau']]}")
    print(f"    Re(J)= {[f'{v:+.4f}' for v in final['eigenvalues_re']]}")
    print(f"    Im(J)= {[f'{v:+.4f}' for v in final['eigenvalues_im']]}")
    print(f"    Tr(A)={final['trace_A']:+.3f}  det(A)={final['det_A']:+.3f}  Tr(J)={final['trace_J']:+.3f}")
