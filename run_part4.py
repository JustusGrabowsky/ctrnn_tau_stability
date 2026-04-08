"""Part 4: Switchable memory with neuromodulatory τ-gating."""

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
from part4_switching.task_switch import generate_switch_trial, generate_mixed_batch
from part4_switching.train_switch import ModulatedCTRNN

FIGDIR = "part4_switching/figures"
RESDIR = "part4_switching/results"
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(RESDIR, exist_ok=True)

cfg = Config()
N = cfg.N


# ══════════════════════════════════════════════════════════════════════
# Phase 1: Pre-train W on memory-only trials (fixed τ=1)
# ══════════════════════════════════════════════════════════════════════

print("=" * 60)
print("Phase 1: Pre-train W on memory-only trials")
print("=" * 60)

torch.manual_seed(42)
np.random.seed(42)

model_pre = ModulatedCTRNN(N=N, dt=cfg.dt, tau_init=cfg.tau_init, tau_min=cfg.tau_min)
# Freeze τ params during pre-training
model_pre.base_log_tau.requires_grad_(False)
model_pre.delta_log_tau.requires_grad_(False)

trainable_pre = [p for p in model_pre.parameters() if p.requires_grad]
optimizer_pre = torch.optim.Adam(trainable_pre, lr=cfg.lr)
rng_pre = np.random.default_rng(42)
losses_pre = []

for epoch in range(1, 3001):
    inp_np, tgt_np, mask_np = generate_switch_trial(
        "memory", dt=cfg.dt, T_delay=cfg.T_delay, noise_sigma=cfg.noise_sigma,
        N=N, rng=rng_pre,
    )
    inp = torch.from_numpy(inp_np).unsqueeze(0)
    tgt = torch.from_numpy(tgt_np).unsqueeze(0)
    mask = torch.from_numpy(mask_np).unsqueeze(0)

    optimizer_pre.zero_grad()
    out, _ = model_pre(inp)
    loss = (mask * (out - tgt) ** 2).sum() / mask.sum().clamp(min=1.0)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable_pre, max_norm=1.0)
    optimizer_pre.step()
    losses_pre.append(loss.item())

    if epoch % 500 == 0:
        print(f"  [pretrain] epoch {epoch:4d}  loss={loss.item():.4f}")
    if loss.item() < 0.01 and epoch >= 500:
        print(f"  [pretrain] converged at epoch {epoch}")
        break

W_star = model_pre.W.detach().clone()
readout_star = model_pre.readout.weight.detach().clone()
print(f"Pre-train done. Final loss: {losses_pre[-1]:.4f}")


# ══════════════════════════════════════════════════════════════════════
# Phase 2: Train τ-modulation on mixed task
# ══════════════════════════════════════════════════════════════════════

def run_mixed_training(model, freeze_W, name, n_epochs=3000, seed=42,
                       freeze_delta=False):
    """Train on mixed memory+reactive task."""
    if freeze_W:
        model.W.requires_grad_(False)
    model.readout.weight.requires_grad_(True)
    model.base_log_tau.requires_grad_(True)
    if freeze_delta:
        model.delta_log_tau.requires_grad_(False)
    else:
        model.delta_log_tau.requires_grad_(True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=cfg.lr)
    rng = np.random.default_rng(seed)

    losses_mem = []
    losses_react = []
    losses_total = []
    tau_history = []

    for epoch in range(1, n_epochs + 1):
        # Generate one of each type per epoch for balanced training
        inp_m, tgt_m, mask_m = generate_switch_trial(
            "memory", dt=cfg.dt, T_delay=cfg.T_delay, noise_sigma=cfg.noise_sigma,
            N=N, rng=rng)
        inp_r, tgt_r, mask_r = generate_switch_trial(
            "reactive", dt=cfg.dt, T_delay=cfg.T_delay, noise_sigma=cfg.noise_sigma,
            N=N, rng=rng)

        inp = torch.from_numpy(np.stack([inp_m, inp_r]))
        tgt = torch.from_numpy(np.stack([tgt_m, tgt_r]))
        mask = torch.from_numpy(np.stack([mask_m, mask_r]))

        optimizer.zero_grad()
        out, _ = model(inp)
        loss_per_trial = (mask * (out - tgt) ** 2).sum(dim=(1, 2)) / mask.sum(dim=(1, 2)).clamp(min=1.0)
        loss = loss_per_trial.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()

        losses_mem.append(loss_per_trial[0].item())
        losses_react.append(loss_per_trial[1].item())
        losses_total.append(loss.item())

        if epoch % 100 == 0:
            tau_history.append({
                "epoch": epoch,
                "baseline": model.baseline_tau.detach().numpy().tolist(),
                "activated": model.activated_tau.detach().numpy().tolist(),
                "delta": model.delta_log_tau.detach().numpy().tolist(),
            })

        if epoch % 500 == 0:
            base_str = ", ".join(f"{t:.3f}" for t in model.baseline_tau.tolist())
            act_str = ", ".join(f"{t:.3f}" for t in model.activated_tau.tolist())
            print(f"  [{name}] epoch {epoch:4d}  loss_m={losses_mem[-1]:.4f}"
                  f"  loss_r={losses_react[-1]:.4f}  base_tau=[{base_str}]"
                  f"  act_tau=[{act_str}]")

    return {
        "losses_mem": losses_mem, "losses_react": losses_react,
        "losses_total": losses_total, "tau_history": tau_history,
        "model": model,
    }


# --- Modulated condition (τ-gating) ---
print("\n" + "=" * 60)
print("Phase 2a: τ-modulated training (W frozen)")
print("=" * 60)

model_mod = ModulatedCTRNN(N=N, dt=cfg.dt, tau_init=cfg.tau_init, tau_min=cfg.tau_min)
with torch.no_grad():
    model_mod.W.copy_(W_star)
    model_mod.readout.weight.copy_(readout_star)

res_mod = run_mixed_training(model_mod, freeze_W=True, name="modulated", n_epochs=3000)

# --- Control condition (fixed τ, no modulation) ---
print("\n" + "=" * 60)
print("Phase 2b: Fixed-τ control (W frozen)")
print("=" * 60)

model_ctrl = ModulatedCTRNN(N=N, dt=cfg.dt, tau_init=cfg.tau_init, tau_min=cfg.tau_min)
with torch.no_grad():
    model_ctrl.W.copy_(W_star)
    model_ctrl.readout.weight.copy_(readout_star)

# Control: freeze delta_log_tau at zero so τ can't be cue-modulated
res_ctrl = run_mixed_training(model_ctrl, freeze_W=True, name="control",
                              n_epochs=3000, freeze_delta=True)

# Save results
with open(f"{RESDIR}/modulated.pkl", "wb") as f:
    pickle.dump({k: v for k, v in res_mod.items() if k != "model"}, f)
with open(f"{RESDIR}/control.pkl", "wb") as f:
    pickle.dump({k: v for k, v in res_ctrl.items() if k != "model"}, f)


# ══════════════════════════════════════════════════════════════════════
# Plots
# ══════════════════════════════════════════════════════════════════════

# Smoothing helper
def smooth(x, w=50):
    """Simple moving average."""
    return np.convolve(x, np.ones(w)/w, mode="valid")


# --- Plot A: Loss curves by trial type ---
fig, ax = plt.subplots(figsize=(10, 5))
w = 50
ax.semilogy(smooth(res_mod["losses_mem"], w), color=C_STABLE, alpha=0.8,
            label="Modulated: memory")
ax.semilogy(smooth(res_mod["losses_react"], w), color=C_STABLE, ls="--", alpha=0.8,
            label="Modulated: reactive")
ax.semilogy(smooth(res_ctrl["losses_mem"], w), color=C_UNSTABLE, alpha=0.8,
            label="Control: memory")
ax.semilogy(smooth(res_ctrl["losses_react"], w), color=C_UNSTABLE, ls="--", alpha=0.8,
            label="Control: reactive")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss (smoothed)")
ax.set_title("Part 4: Memory vs reactive loss — modulated vs control")
ax.legend(loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig(f"{FIGDIR}/loss_by_trial_type.png", dpi=150)
plt.close(fig)
print("Saved loss_by_trial_type.png")


# --- Plot B: Trial-type diagnostic (example trials) ---
rng_demo = np.random.default_rng(999)
inp_mem, tgt_mem, _ = generate_switch_trial("memory", dt=cfg.dt, T_delay=cfg.T_delay,
                                             noise_sigma=0.0, N=N, rng=rng_demo)
inp_react, tgt_react, _ = generate_switch_trial("reactive", dt=cfg.dt, T_delay=cfg.T_delay,
                                                  noise_sigma=0.0, N=N, rng=rng_demo)

model_mod.eval()
with torch.no_grad():
    inp_m_t = torch.from_numpy(inp_mem).unsqueeze(0)
    out_m, _ = model_mod(inp_m_t)
    inp_r_t = torch.from_numpy(inp_react).unsqueeze(0)
    out_r, _ = model_mod(inp_r_t)

    # Compute τ₁(t) for each trial
    n_total = inp_mem.shape[0]
    tau1_mem = np.empty(n_total)
    tau1_react = np.empty(n_total)
    for t in range(n_total):
        cue_m = torch.tensor([inp_mem[t, 1]])
        cue_r = torch.tensor([inp_react[t, 1]])
        tau1_mem[t] = model_mod.get_tau(cue_m)[0, 0].item()
        tau1_react[t] = model_mod.get_tau(cue_r)[0, 0].item()

time_axis = np.arange(n_total) * cfg.dt

fig, axes = plt.subplots(2, 3, figsize=(15, 6))

# Memory trial row
axes[0, 0].plot(time_axis, inp_mem[:, 0], color=C_STABLE, label="ch0 (signal)")
axes[0, 0].plot(time_axis, inp_mem[:, 1], color=C_BIFURC, label="ch1 (cue)")
axes[0, 0].plot(time_axis, inp_mem[:, 2], color=C_NEUTRAL, label="ch2 (probe)")
axes[0, 0].set_title("Memory trial: input")
axes[0, 0].legend(fontsize=7)

axes[0, 1].plot(time_axis, tau1_mem, color=C_STABLE)
axes[0, 1].axhline(model_mod.baseline_tau[0].item(), color=C_NEUTRAL, ls="--", lw=0.8)
axes[0, 1].set_title("Memory trial: $\\tau_1(t)$")

axes[0, 2].plot(time_axis, tgt_mem[:, 0], color=C_NEUTRAL, ls="--", lw=2, label="target")
axes[0, 2].plot(time_axis, out_m[0, :, 0].numpy(), color=C_STABLE, label="output")
axes[0, 2].set_title("Memory trial: output")
axes[0, 2].legend(fontsize=8)

# Reactive trial row
axes[1, 0].plot(time_axis, inp_react[:, 0], color=C_UNSTABLE, label="ch0 (signal)")
axes[1, 0].plot(time_axis, inp_react[:, 1], color=C_BIFURC, label="ch1 (cue)")
axes[1, 0].plot(time_axis, inp_react[:, 2], color=C_NEUTRAL, label="ch2 (probe)")
axes[1, 0].set_title("Reactive trial: input")
axes[1, 0].legend(fontsize=7)

axes[1, 1].plot(time_axis, tau1_react, color=C_UNSTABLE)
axes[1, 1].axhline(model_mod.baseline_tau[0].item(), color=C_NEUTRAL, ls="--", lw=0.8)
axes[1, 1].set_title("Reactive trial: $\\tau_1(t)$")

axes[1, 2].plot(time_axis, tgt_react[:, 0], color=C_NEUTRAL, ls="--", lw=2, label="target")
axes[1, 2].plot(time_axis, out_r[0, :, 0].numpy(), color=C_UNSTABLE, label="output")
axes[1, 2].set_title("Reactive trial: output")
axes[1, 2].legend(fontsize=8)

for ax in axes.flat:
    ax.set_xlabel("Time (s)")

fig.suptitle("Part 4: Trial-type diagnostic — τ-modulation in action",
             fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{FIGDIR}/trial_diagnostic.png", dpi=150)
plt.close(fig)
print("Saved trial_diagnostic.png")


# --- Plot C: τ bar plot (baseline vs activated) ---
base_tau = model_mod.baseline_tau.detach().numpy()
act_tau = model_mod.activated_tau.detach().numpy()

fig, ax = plt.subplots(figsize=(7, 5))
x = np.arange(N)
width = 0.3
ax.bar(x - width/2, base_tau, width, color=C_UNSTABLE, alpha=0.8, label="Baseline (no cue)")
ax.bar(x + width/2, act_tau, width, color=C_STABLE, alpha=0.8, label="Activated (cue=1)")
ax.axhline(0.333, color=C_BIFURC, lw=2, ls="--", alpha=0.8, label="$\\tau^*_{Hopf}$ = 0.333")
ax.set_xticks(x)
ax.set_xticklabels([f"$\\tau_{k+1}$" for k in range(N)])
ax.set_ylabel("$\\tau$")
ax.set_title("Part 4: Baseline vs cue-activated $\\tau$ values")
ax.legend(loc="best")
fig.tight_layout()
fig.savefig(f"{FIGDIR}/tau_bar_plot.png", dpi=150)
plt.close(fig)
print("Saved tau_bar_plot.png")


# --- Plot D: Eigenvalue shift (baseline vs activated) ---
x_star = torch.zeros(N)  # approximate fixed point
A_base, J_base = model_mod.get_jacobian_at(x_star, cue=0.0)
A_act, J_act = model_mod.get_jacobian_at(x_star, cue=1.0)

eigs_base = torch.linalg.eigvals(J_base)
eigs_act = torch.linalg.eigvals(J_act)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Shared axis limits
all_re = np.concatenate([eigs_base.real.numpy(), eigs_act.real.numpy()])
all_im = np.concatenate([eigs_base.imag.numpy(), eigs_act.imag.numpy()])
pad = max(0.5, max(abs(all_re).max(), abs(all_im).max()) * 0.2)
xlim = (all_re.min() - pad, all_re.max() + pad)
ylim_val = max(abs(all_im).max() + pad, 0.5)
ylim = (-ylim_val, ylim_val)

for ax, eigs, title, color in [
    (ax1, eigs_base, "Baseline $\\tau$ (reactive mode)", C_UNSTABLE),
    (ax2, eigs_act, "Activated $\\tau$ (memory mode)", C_STABLE),
]:
    ax.scatter(eigs.real.numpy(), eigs.imag.numpy(),
               s=120, c=EIGENVALUE_COLORS, zorder=5, edgecolors="white", linewidths=0.8)
    ax.axvline(0, color=C_NEUTRAL, lw=1, ls="--", alpha=0.5)
    ax.axhline(0, color=C_NEUTRAL, lw=1, ls="--", alpha=0.5)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("Re($\\lambda$)")
    ax.set_ylabel("Im($\\lambda$)")

    re_str = ", ".join(f"{e.real.item():+.2f}" for e in eigs)
    ax.set_title(f"{title}\nRe($\\lambda$) = [{re_str}]", color=color, fontsize=11)

fig.suptitle("Part 4: Eigenvalue shift — neuromodulatory gating of Hopf bifurcation",
             fontsize=13, fontweight="bold", color=C_BIFURC)
fig.tight_layout()
fig.savefig(f"{FIGDIR}/eigenvalue_shift.png", dpi=150)
plt.close(fig)
print("Saved eigenvalue_shift.png")


# ══════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════

print("\n" + "=" * 80)
print("PART 4 SUMMARY")
print("=" * 80)

# Final losses (last 100 avg)
mod_mem_final = np.mean(res_mod["losses_mem"][-100:])
mod_react_final = np.mean(res_mod["losses_react"][-100:])
ctrl_mem_final = np.mean(res_ctrl["losses_mem"][-100:])
ctrl_react_final = np.mean(res_ctrl["losses_react"][-100:])

print(f"\n  Modulated condition:")
print(f"    Memory loss (avg last 100):   {mod_mem_final:.4f}")
print(f"    Reactive loss (avg last 100): {mod_react_final:.4f}")
print(f"  Control condition (fixed τ):")
print(f"    Memory loss (avg last 100):   {ctrl_mem_final:.4f}")
print(f"    Reactive loss (avg last 100): {ctrl_react_final:.4f}")

print(f"\n  Baseline τ:   {[f'{t:.4f}' for t in base_tau]}")
print(f"  Activated τ:  {[f'{t:.4f}' for t in act_tau]}")
print(f"  Delta log_tau: {[f'{d:.4f}' for d in model_mod.delta_log_tau.detach().numpy()]}")
print(f"  Hopf threshold (Part 1): τ₁* = 0.333")

# Eigenvalues
print(f"\n  Baseline eigenvalues Re(J):  {[f'{e.real.item():+.4f}' for e in eigs_base]}")
print(f"  Activated eigenvalues Re(J): {[f'{e.real.item():+.4f}' for e in eigs_act]}")

# Verdict
base_unstable = any(e.real.item() > 0 for e in eigs_base)
act_stable = all(e.real.item() < 0 for e in eigs_act)
gated_hopf = base_unstable and act_stable

if gated_hopf:
    verdict = "YES — network learned to gate the Hopf bifurcation"
elif act_stable and not base_unstable:
    verdict = "PARTIAL — both modes stable, no true gating"
elif not act_stable and base_unstable:
    verdict = "NO — both modes unstable, gating failed"
else:
    verdict = "PARTIAL — τ modulation learned but without clean Hopf gating"

print(f"\n  Verdict: {verdict}")
print("=" * 80)
