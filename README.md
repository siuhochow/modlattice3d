# modlattice3d: Multi-Periodic Modular Lattice Plugin for 3D Spatial Intelligence & World Models

A lightweight, mathematically grounded PyTorch drop-in plugin that brings **commutative modular algebra**, **high-dimensional Euclidean lattice reduction (LLL + Sphere Decoding)**, **8D SE(3) dual quaternions**, and **exact Conway-Sloane $E_8$ lattice vector quantization** into 3D World Models and embodied spatial AI.

## Core Modules

1. **`MultiPeriodicGridEncoder` (`modlattice3d/encoding.py`)**
   Encodes continuous 3D coordinates onto $K$ near-isotropic directional periodic tori with mutually incommensurate wavelengths (analogous to mammalian entorhinal grid cells and the Chinese Remainder Theorem).
2. **`ModularLatticeRelocalizer` (`modlattice3d/lattice_solver.py`)**
   Recovers global integer cycle ambiguities $\mathbf{N} \in \mathbb{Z}^K$ and drift-free 3D positions from noisy modular phase predictions via orthogonal left-null-space projection, MAP square lattice formulation, LLL basis reduction, and exact Schnorr-Euchner sphere decoding. Outputs a **null-space consistency residual** to detect geometric/physical hallucinations.
3. **`E8LatticeQuantizer` (`modlattice3d/e8_quantizer.py`)**
   Exact $\mathcal{O}(1)$ Conway-Sloane nearest-point decoder for the 8D $E_8$ root lattice with Straight-Through Estimator (STE) gradients, delivering ~14% lower MSE (~0.65 dB SQNR gain) than uniform scalar quantization at identical bitrate.
4. **`DualQuaternionSE3` (`modlattice3d/dual_quaternion.py`)**
   Enforces coupled 3D rotation + translation on the $SE(3)$ rigid-body manifold in 8 dimensions.
5. **`SpatialWorldModelPlugin` (`modlattice3d/world_model_plugin.py`)**
   Single drop-in `torch.nn.Module` combining all four components for Transformers, V-JEPA, 3DGS, and embodied world models.

## Quickstart (5-Minute Verification)

```bash
pip install numpy torch
python benchmark_3d_drift.py
```

### Minimal Drop-In Usage

```python
import torch
from modlattice3d import SpatialWorldModelPlugin

plugin = SpatialWorldModelPlugin(d_model=256, num_periods=8, use_e8_quantizer=True)

coords = torch.randn(16, 3) * 10.0  # (batch, 3)
out = plugin(coords)                # out["spatial_token"] -> (16, 256)

# Snap noisy/drifted predictions back to drift-free 3D coordinates:
reloc = plugin.relocalize(out["raw_phases"], x_prior=coords + 3.0)
print(reloc["x_hat"].shape, reloc["null_residual"].mean())
```
