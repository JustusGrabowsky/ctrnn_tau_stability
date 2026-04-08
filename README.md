# CTRNN Tau Stability

**τ as a stability modulator in Continuous-Time Recurrent Neural Networks**

In a CTRNN with dynamics τ dx/dt = −x + W φ(x) + I(t), fixed points x\* are
entirely determined by W and the input — they are independent of the time
constants τ. Local stability, however, is governed by the scaled Jacobian
J = diag(1/τ) · A, where A = −I + W · diag(φ'(x\*)). Because diag(1/τ) is a
positive diagonal matrix it cannot change the sign of det(A), which partitions
fixed points into two categories:

- **Irreversibly unstable**: sgn(det(A)) ≠ (−1)^N — no choice of τ can
  stabilize these.
- **Potentially stabilizable**: sgn(det(A)) = (−1)^N — by tuning τ one can
  shift Tr(J) < 0, causing eigenvalues to collide, split into complex conjugate
  pairs, and cross the imaginary axis via a Hopf bifurcation into the stable
  left-half plane.

## Structure

### Part 1 — Analytical demonstration (NumPy / SciPy / Matplotlib)

Manually construct a 3D CTRNN and demonstrate:

1. Root-locus sweeps showing stabilization succeeding (correct unit) vs failing
   (wrong unit).
2. A (τ₁, τ₂) heatmap of max Re(λ) for the irreversible case, confirming no τ
   choice helps.

```bash
jupyter notebook notebooks/part1_demo.ipynb
```

### Part 2 — Training dynamics (PyTorch)

Train a differentiable CTRNN (learnable W and log_tau) on a noisy gated-memory
task. Track eigenvalues, Tr(A), det(A), Tr(J), and per-unit τ throughout
training to distinguish τ-tuning from W-restructuring. Includes a τ-only
ablation that freezes W at the Part 1 stabilizable configuration.

```bash
jupyter notebook notebooks/part2_training.ipynb
# or run directly:
python -m part2_training.train
```

## Setup

```bash
pip install -r requirements.txt
```

## Requirements

Python ≥ 3.10, PyTorch, NumPy, SciPy, Matplotlib, Jupyter.
