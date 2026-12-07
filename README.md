# modlattice3d (v0.2.0): Multi-Periodic Modular Lattice Plugin for 3D Spatial Intelligence & World Models

A lightweight, mathematically grounded PyTorch drop-in plugin bringing **commutative modular algebra (CRT)**, **high-dimensional Euclidean lattice reduction (LLL + Schnorr-Euchner Sphere Decoding)**, **Dual-Gate hallucination protection**, **8D $SE(3)$ dual quaternions**, and **exact Conway-Sloane $E_8$ lattice vector quantization** into 3D World Models and embodied spatial AI.

## What's New in v0.2.0

* **Dual-Gate Hallucination Protection (`ModularLatticeRelocalizer`)**: Combines the orthogonal left-null-space geometric residual gate ($\|\mathbf{U}_\perp^T (\boldsymbol{\Lambda}\hat{\mathbf{N}} + \mathbf{r})\|_2 \le \tau_{\text{null}}$) with a kinematic jump bound ($\|\hat{\mathbf{x}} - \mathbf{x}_{\text{prior}}\|_2 \le \tau_{\text{jump}}$) to eliminate rare far-field lattice aliasing while preserving single-frame recovery from sudden visual blackouts.
* **Built-In Calibration API**: `plugin.calibrate_dual_gate(obs_sigma=..., percentile=99.0, max_kinematic_jump=...)` empirically calibrates the chi-distributed null-space rejection threshold.
* **Standard Python Packaging**: Added `pyproject.toml`, `requirements.txt`, `.gitignore`, and a full 600-step multi-floor 3D field test & ablation script (`benchmark_field_test.py`).

## Repository Structure

```text
modlattice3d/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── benchmark_3d_drift.py         # Core component & noise stress benchmarks
├── benchmark_field_test.py       # 2-stage PyTorch training + 600-step 3D ablation study
└── modlattice3d/
    ├── __init__.py
    ├── encoding.py               # MultiPeriodicGridEncoder (Grid-Cell / CRT 3D positional encoding)
    ├── lattice_solver.py         # MAP Lattice + LLL + Schnorr-Euchner Sphere Decoder + Dual-Gate
    ├── e8_quantizer.py           # Exact O(1) Conway-Sloane E8 Lattice Vector Quantizer (with STE)
    ├── dual_quaternion.py        # 8D Unit Dual Quaternions on SE(3) rigid-body manifold
    └── world_model_plugin.py     # Unified drop-in SpatialWorldModelPlugin (torch.nn.Module)
```

## Quickstart

```bash
pip install -e .
python benchmark_3d_drift.py
python benchmark_field_test.py
```

### Drop-In PyTorch Usage (v0.2)

```python
import torch
from modlattice3d import SpatialWorldModelPlugin

plugin = SpatialWorldModelPlugin(
    d_model=128,
    num_periods=8,
    use_e8_quantizer=True,
    max_kinematic_jump=25.0,
)
# Empirically calibrate the 99% orthogonal null-space threshold
plugin.calibrate_dual_gate(obs_sigma=0.18, percentile=99.0)

coords = torch.randn(16, 3) * 8.0
out = plugin(coords)  # out["spatial_token"] -> (16, 128), plus vq_loss & phase_recon_loss

# Snap noisy/drifted predictions back with Dual-Gate hallucination protection:
reloc = plugin.relocalize(out["raw_phases"], x_prior=coords + 3.5)
x_safe = reloc["x_safe"]        # Automatically reverts to x_prior if Dual-Gate flags hallucination
accepted = reloc["accepted"]    # Boolean mask of geometrically verified states
```

## Verified Benchmark Results (`benchmark_field_test.py` & `benchmark_3d_drift.py`)

### 1. 600-Step GPS-Denied Multi-Floor 3D Field Test & Ablation Study
*471.0 m trajectory with persistent odometry bias, a sudden **15.53 m visual blackout jump** at Step 300, and **12 injected out-of-manifold geometric hallucinations* (CPU Python, average **0.81 ms/frame**, 1,230 Hz):*

| Configuration | Full RMSE (m) | Mean Error (m) | Median Error (m) | Max Drift (m) | Final Error (m) | Hallucination Recall / FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Uncorrected Autoregressive Rollout | 37.593 | 31.345 | 31.693 | 63.027 | 62.631 | — |
| 2. Naive Modular Decoding (No LLL) | 23.195 | 17.700 | 19.206 | 35.994 | 35.781 | — |
| 3. LLL-Babai (No Hallucination Gate) | 208.672 | 166.572 | 183.588 | 366.560 | 327.485 | 0.0% / 0.0% |
| 4. `modlattice3d` (Single-Gate: Null-Space Only) | 12.207 | 2.945 | 0.636 | 67.163 | 0.602 | 91.7% / 0.0% |
| **5. `modlattice3d` (Dual-Gate v0.2)** | **0.967** | **0.783** | **0.636** | **2.859** | **0.602** | **100.0% / 0.0%** |

* **Single-Frame Blackout Recovery (Step 300)**: Snapped an **18.03 m** drifted prior back to **0.178 m** in 1 frame.
* **$SE(3)$ Rigid-Body Precision**: Max dual-quaternion orthogonality error $|\langle q_r, q_d \rangle| = 0.00 \times 10^0$.

### 2. Blind Relocalization Noise Stress Test ($27,000\text{ m}^3$ volume, `benchmark_3d_drift.py`)

| Phase Noise $\sigma$ (m) | Naive Lock % | Babai Lock % | **LLL + Sphere Lock %** | 3D RMSE (m) |
| :---: | :---: | :---: | :---: | :---: |
| 0.05 | 68.0% | 100.0% | **100.0%** | 0.053 |
| 0.15 | 70.0% | 100.0% | **100.0%** | 0.158 |
| 0.25 | 75.3% | 100.0% | **100.0%** | 0.262 |
| 0.40 | 69.3% | 98.0% | **99.3%** | 0.424 |
| 0.60 | 71.3% | 88.0% | **92.0%** | 0.681 |

### 3. Exact $E_8$ Lattice Quantization vs. Scalar Quantization $\mathbb{Z}^8$ (Identical Bitrate)

| Latent Distribution | Scalar $\mathbb{Z}^8$ MSE / SQNR | **$E_8$ Lattice MSE / SQNR** | **$E_8$ Gain (Same Density)** |
| :--- | :---: | :---: | :---: |
| Trained 128D Spatial Tokens (`benchmark_field_test.py`) | 0.003907 / 16.33 dB | **0.003361 / 16.98 dB** | **-13.98% MSE (+0.65 dB)** |
| Synthetic 8D Gaussian Vectors (`benchmark_3d_drift.py`) | 0.08337 / 20.34 dB | **0.07158 / 21.00 dB** | **-14.14% MSE (+0.66 dB)** |
