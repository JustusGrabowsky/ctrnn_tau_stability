"""Part 3: Two-phase τ-recovery experiment.

Phase 1: Pre-train W+τ to convergence on the gated memory task.
Phase 2: Perturb W to make fixed point unstable but stabilizable, then
         test three recovery conditions: W-only, τ-only, joint.
"""

import os
import pickle

import numpy as np
import matplotlib
matplotlib.use("Agg")

from style import apply_style, C_STABLE, C_UNSTABLE, C_BIFURC, C_NEUTRAL
from style import EIGENVALUE_COLORS, TAU_COLORS
apply_style()

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from config import Config
from part1_analytical.stability import scaled_jacobian, eigenvalues, is_stabilizable
from part2_training.ctrnn import CTRNN
from part2_training.task import generate_trial
from part2_training.tracker import EigenTracker

FIGDIR = "part3_recovery/figures"
RESDIR = "part3_recovery/results"
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(RESDIR, exist_ok=True)

cfg = Config(n_epochs=3000)
N = cfg.N


def run_condition(name, cfg, model, freeze_W=False, freeze_tau=False, seed=42):
    """Run a single training condition with eigenvalue tracking."""
    if freeze_W:
        model.W.requires_grad_(False)
    else:
        model.W.requires_grad_(True)
    if freeze_tau:
        model.log_tau.requires_grad_(False)
    else:
        model.log_tau.requires_grad_(True)
    # Readout always trainable
    model.readout.weight.requires_grad_(True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=cfg.lr)
    tracker = EigenTracker()
    losses = []
    rng = np.random.default_rng(seed)

    tracker.checkpoint(model, epoch=0)

    for epoch in range(1, cfg.n_epochs + 1):
        inp_np, tgt_np, mask_np = generate_trial(
            T_signal=0.5, T_delay=cfg.T_delay, T_probe=0.5,
            dt=cfg.dt, noise_sigma=cfg.noise_sigma, N=cfg.N, rng=rng,
        )
        inp = torch.from_numpy(inp_np).unsqueeze(0)
        tgt = torch.from_numpy(tgt_np).unsqueeze(0)
        mask = torch.from_numpy(mask_np).unsqueeze(0)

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

    return tracker, losses


# ══════════════════════════════════════════════════════════════════════
# Phase 1: Pre-train to convergence
# ══════════════════════════════════════════════════════════════════════

print("=" * 60)
print("Phase 1: Pre-training W+τ jointly")
print("=" * 60)

torch.manual_seed(42)
np.random.seed(42)
model_pre = CTRNN(N=N, dt=cfg.dt, tau_init=cfg.tau_init, tau_min=cfg.tau_min)
optimizer_pre = torch.optim.Adam(model_pre.parameters(), lr=cfg.lr)
rng_pre = np.random.default_rng(42)

losses_pre = []
for epoch in range(1, cfg.n_epochs + 1):
    inp_np, tgt_np, mask_np = generate_trial(
        T_signal=0.5, T_delay=cfg.T_delay, T_probe=0.5,
        dt=cfg.dt, noise_sigma=cfg.noise_sigma, N=N, rng=rng_pre,
    )
    inp = torch.from_numpy(inp_np).unsqueeze(0)
    tgt = torch.from_numpy(tgt_np).unsqueeze(0)
    mask = torch.from_numpy(mask_np).unsqueeze(0)

    optimizer_pre.zero_grad()
    out, _ = model_pre(inp)
    loss = (mask * (out - tgt) ** 2).sum() / mask.sum().clamp(min=1.0)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model_pre.parameters(), max_norm=1.0)
    optimizer_pre.step()
    losses_pre.append(loss.item())

    if epoch % 500 == 0:
        print(f"  [pretrain] epoch {epoch:4d}  loss={loss.item():.4f}")
    if loss.item() < 0.005 and epoch >= 500:
        print(f"  [pretrain] converged at epoch {epoch}")
        break

# Save converged state
W_star = model_pre.W.detach().numpy().copy()
tau_star = model_pre.tau.detach().numpy().copy()
readout_star = model_pre.readout.weight.detach().numpy().copy()

tracker_pre = EigenTracker()
rec_pre = tracker_pre.checkpoint(model_pre, epoch=0)

pretrained = {
    "W": W_star, "tau": tau_star, "readout": readout_star,
    "losses": losses_pre,
    "eigenvalues_re": rec_pre.eigenvalues_re,
    "eigenvalues_im": rec_pre.eigenvalues_im,
    "det_A": rec_pre.det_A,
    "trace_A": rec_pre.trace_A,
}
with open(f"{RESDIR}/pretrained.pkl", "wb") as f:
    pickle.dump(pretrained, f)

print(f"\nPre-trained: final loss={losses_pre[-1]:.4f}")
print(f"  W* eigenvalues Re(J): {[f'{v:+.4f}' for v in rec_pre.eigenvalues_re]}")
print(f"  tau*: {[f'{t:.4f}' for t in tau_star]}")
print(f"  det(A)={rec_pre.det_A:+.4f}")
pre_loss_ref = losses_pre[-1]


# ══════════════════════════════════════════════════════════════════════
# Phase 2: Controlled perturbation
# ══════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("Phase 2: Perturbation + recovery")
print("=" * 60)

# Perturb W* until we get a stabilizable but unstable system
rng_pert = np.random.default_rng(123)
sigma_perturb = 0.3
W_perturbed = None

for attempt in range(50):
    noise = rng_pert.normal(0, sigma_perturb, size=W_star.shape).astype(np.float32)
    W_cand = W_star + noise

    # Compute A at the fixed point (x* near 0, so D ≈ I)
    x_test = np.zeros(N)
    D_test = np.diag(1.0 - np.tanh(x_test) ** 2)
    A_cand = -np.eye(N) + W_cand @ D_test
    eigs_cand = np.linalg.eigvals(A_cand)
    max_re = max(e.real for e in eigs_cand)
    stab = is_stabilizable(A_cand, N)

    if max_re > 0 and stab:
        W_perturbed = W_cand
        print(f"\n  Perturbation found (attempt {attempt+1}, sigma={sigma_perturb:.2f})")
        print(f"  A_perturbed eigenvalues: {np.round(eigs_cand, 3)}")
        print(f"  max Re(λ)={max_re:.3f}, stabilizable={stab}")
        print(f"  det(A)={np.linalg.det(A_cand):.3f}")
        break
    sigma_perturb += 0.05

if W_perturbed is None:
    print("WARNING: could not find stabilizable perturbation, using last candidate")
    W_perturbed = W_cand

with open(f"{RESDIR}/W_perturbed.pkl", "wb") as f:
    pickle.dump({"W": W_perturbed, "sigma": sigma_perturb}, f)

# --- Run three recovery conditions ---
cfg_recovery = Config(n_epochs=2000)
results = {}

recovery_conditions = [
    ("W-only",  dict(freeze_tau=True)),
    ("tau-only", dict(freeze_W=True)),
    ("joint",   dict()),
]

for cond_name, kwargs in recovery_conditions:
    print(f"\n{'─'*50}")
    print(f"Recovery: {cond_name}")
    print(f"{'─'*50}")

    # Fresh model from perturbed state
    model_rec = CTRNN(N=N, dt=cfg.dt, tau_init=cfg.tau_init, tau_min=cfg.tau_min)
    with torch.no_grad():
        model_rec.W.copy_(torch.from_numpy(W_perturbed).float())
        model_rec.readout.weight.copy_(torch.from_numpy(readout_star).float())
        # Reset τ to 1.0 (uniform starting point)
        target = cfg.tau_init - cfg.tau_min
        init_val = np.log(np.exp(target) - 1.0)
        model_rec.log_tau.copy_(torch.full((N,), init_val))

    tracker, losses = run_condition(cond_name, cfg_recovery, model_rec, **kwargs)
    pkl_name = cond_name.replace("-", "_")
    with open(f"{RESDIR}/run_{pkl_name}.pkl", "wb") as f:
        pickle.dump({"history": tracker.to_dicts(), "losses": losses}, f)

    results[cond_name] = {
        "tracker": tracker, "losses": losses, "history": tracker.to_dicts(),
        "model": model_rec,
    }
    print(f"  Done. Final loss: {losses[-1]:.4f}")


# ══════════════════════════════════════════════════════════════════════
# Plots
# ══════════════════════════════════════════════════════════════════════

cond_names = [c[0] for c in recovery_conditions]
cond_colors = [C_STABLE, C_UNSTABLE, "#a0e85c"]


# --- Plot A: Loss recovery curves ---
fig, ax = plt.subplots(figsize=(9, 4))
for cname, color in zip(cond_names, cond_colors):
    ax.semilogy(results[cname]["losses"], color=color, alpha=0.7, label=cname)
ax.axhline(pre_loss_ref, color=C_BIFURC, lw=1.5, ls="--", alpha=0.8,
           label=f"Phase 1 ref ({pre_loss_ref:.4f})")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss")
ax.set_title("Part 3: Loss recovery after perturbation")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(f"{FIGDIR}/loss_recovery.png", dpi=150)
plt.close(fig)
print("Saved loss_recovery.png")


# --- Plot B: Re(λ) evolution ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, cname, color in zip(axes, cond_names, cond_colors):
    hist = results[cname]["history"]
    epochs = [r["epoch"] for r in hist]
    for k in range(3):
        ax.plot(epochs, [r["eigenvalues_re"][k] for r in hist],
                color=EIGENVALUE_COLORS[k], label=f"$\\lambda_{k+1}$" if ax is axes[0] else None)
    ax.axhline(0, color=C_NEUTRAL, lw=1, ls="--", alpha=0.7)
    final_loss = results[cname]["losses"][-1]
    ax.set_title(f"{cname}\nloss={final_loss:.4f}", fontsize=11)
    ax.set_xlabel("Epoch")

axes[0].set_ylabel("Re($\\lambda$)")
axes[0].legend(fontsize=8)
fig.suptitle("Part 3: Eigenvalue real parts during recovery", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{FIGDIR}/eigenvalue_recovery.png", dpi=150)
plt.close(fig)
print("Saved eigenvalue_recovery.png")


# --- Plot C: Mechanism diagnostic ---
fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
for col, cname in enumerate(cond_names):
    hist = results[cname]["history"]
    epochs = [r["epoch"] for r in hist]
    tr_A = [r["trace_A"] for r in hist]
    tr_J = [r["trace_J"] for r in hist]
    det_A = [r["det_A"] for r in hist]

    ax = axes[0, col]
    ax.plot(epochs, tr_A, color=C_STABLE, label="Tr(A)" if col == 0 else None)
    ax.plot(epochs, tr_J, color=C_UNSTABLE, label="Tr(J)" if col == 0 else None)
    ax.axhline(0, color=C_NEUTRAL, lw=0.8, ls="--", alpha=0.5)
    ax.set_title(cname, fontsize=11)
    if col == 0:
        ax.set_ylabel("Trace")
        ax.legend(fontsize=8)

    ax = axes[1, col]
    ax.plot(epochs, det_A, color=C_STABLE)
    ax.axhline(0, color=C_NEUTRAL, lw=0.8, ls="--", alpha=0.5)
    for i in range(len(det_A) - 1):
        if det_A[i] * det_A[i + 1] < 0:
            ax.axvline(epochs[i], color=C_BIFURC, lw=1.5, ls="--", alpha=0.8)
    ax.set_xlabel("Epoch")
    if col == 0:
        ax.set_ylabel("det(A)")

fig.suptitle("Part 3: Mechanism diagnostic", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{FIGDIR}/mechanism_diagnostic.png", dpi=150)
plt.close(fig)
print("Saved mechanism_diagnostic.png")


# --- Plot D: τ trajectory during recovery ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

# τ-only
hist_tau = results["tau-only"]["history"]
epochs_tau = [r["epoch"] for r in hist_tau]
taus_tau = np.array([r["tau"] for r in hist_tau])
for k in range(3):
    axes[0].plot(epochs_tau, taus_tau[:, k], color=TAU_COLORS[k],
                 label=f"$\\tau_{k+1}$")
axes[0].axhline(0.333, color=C_BIFURC, lw=1.5, ls="--", alpha=0.8,
                label="$\\tau^*_{Hopf}$ = 0.333")
axes[0].set_title("$\\tau$-only recovery")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("$\\tau$")
axes[0].legend(fontsize=8)

# Joint
hist_j = results["joint"]["history"]
epochs_j = [r["epoch"] for r in hist_j]
taus_j = np.array([r["tau"] for r in hist_j])
for k in range(3):
    axes[1].plot(epochs_j, taus_j[:, k], color=TAU_COLORS[k],
                 label=f"$\\tau_{k+1}$")
axes[1].axhline(0.333, color=C_BIFURC, lw=1.5, ls="--", alpha=0.8,
                label="$\\tau^*_{Hopf}$ = 0.333")
axes[1].set_title("Joint recovery")
axes[1].set_xlabel("Epoch")
axes[1].legend(fontsize=8)

fig.suptitle("Part 3: $\\tau$ trajectory during recovery", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{FIGDIR}/tau_trajectory.png", dpi=150)
plt.close(fig)
print("Saved tau_trajectory.png")


# ══════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════

print("\n" + "=" * 80)
print("PART 3 SUMMARY")
print("=" * 80)

for cname in cond_names:
    hist = results[cname]["history"]
    final = hist[-1]
    final_loss = results[cname]["losses"][-1]
    recovered = final_loss < 0.01

    tau_final = np.array(final["tau"])
    tau_init_val = cfg.tau_init
    tau_moved = np.any(np.abs(tau_final - tau_init_val) > 0.1)

    all_stable = all(v < 0 for v in final["eigenvalues_re"])
    det_flip = np.sign(hist[0]["det_A"]) != np.sign(final["det_A"])

    # Check if τ found Hopf
    found_hopf = tau_moved and any(t < 0.4 for t in tau_final)

    print(f"\n  {cname}:")
    print(f"    Final loss: {final_loss:.4f}  recovered: {'YES' if recovered else 'NO'}")
    print(f"    tau final:  {[f'{t:.3f}' for t in tau_final]}")
    print(f"    Re(J):      {[f'{v:+.3f}' for v in final['eigenvalues_re']]}")
    print(f"    det(A) flip: {det_flip}")
    if cname == "tau-only":
        print(f"    Found Hopf crossing (tau < 0.4): {found_hopf}")

print("=" * 80)
