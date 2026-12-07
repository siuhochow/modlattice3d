"""
Unified Drop-In Spatial World Model Plugin (PyTorch nn.Module) — v0.2.

Integrates:
  1. 8D Dual Quaternion SE(3) Pose Manifold Enforcement
  2. Multi-Periodic Modular Spatial Encoding (Grid-Cell / CRT)
  3. Exact E8 Lattice Vector Quantization for 3D Spatial Latents
  4. LLL + Sphere Decoding Relocalizer with Dual-Gate Hallucination Protection
     (Orthogonal Null-Space Consistency + Kinematic Aliasing Bound)
"""

import torch
import torch.nn as nn

from .encoding import MultiPeriodicGridEncoder
from .lattice_solver import ModularLatticeRelocalizer
from .e8_quantizer import E8LatticeQuantizer
from .dual_quaternion import from_rot_trans


class SpatialWorldModelPlugin(nn.Module):
    """
    Drop-in PyTorch plugin for 3D Spatial Intelligence & World Models.
    """

    def __init__(
        self,
        d_model: int = 256,
        num_periods: int = 8,
        min_wavelength: float = 4.7,
        max_wavelength: float = 23.3,
        use_e8_quantizer: bool = True,
        e8_step_size: float = 0.25,
        obs_sigma: float = 0.20,
        prior_sigma: float = 14.0,
        null_threshold: float | None = None,
        max_kinematic_jump: float | None = 25.0,
    ):
        super().__init__()
        if d_model % 8 != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by 8 to align with E8 blocks.")

        self.d_model = d_model
        self.num_periods = num_periods
        self.use_e8_quantizer = use_e8_quantizer

        self.grid_encoder = MultiPeriodicGridEncoder(
            num_periods=num_periods,
            min_wavelength=min_wavelength,
            max_wavelength=max_wavelength,
            embed_dim=None,
            learnable_geometry=False,
        )

        self.fusion = nn.Sequential(
            nn.Linear(2 * num_periods + 8, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.phase_head = nn.Linear(d_model, 2 * num_periods)
        self.quantizer = E8LatticeQuantizer(step_size=e8_step_size) if use_e8_quantizer else None

        self.relocalizer = ModularLatticeRelocalizer(
            H=self.grid_encoder.H,
            wavelengths=self.grid_encoder.wavelengths,
            obs_sigma=obs_sigma,
            prior_sigma=prior_sigma,
            null_threshold=null_threshold,
            max_kinematic_jump=max_kinematic_jump,
        )

        self.register_buffer("U_perp", torch.tensor(self.relocalizer.U_perp, dtype=torch.float32))

    def calibrate_dual_gate(
        self,
        obs_sigma: float | None = None,
        percentile: float = 99.0,
        max_kinematic_jump: float | None = None,
        num_samples: int = 300,
    ) -> float:
        """Calibrate null-space rejection threshold and optionally update kinematic jump bound."""
        if max_kinematic_jump is not None:
            self.relocalizer.max_kinematic_jump = float(max_kinematic_jump)
        return self.relocalizer.calibrate_null_threshold(
            obs_sigma=obs_sigma,
            percentile=percentile,
            num_samples=num_samples,
        )

    def forward(
        self,
        coords: torch.Tensor,
        rot_quat: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode 3D poses into E8-quantized, SE(3)-aware multi-periodic spatial tokens."""
        if rot_quat is None:
            rot_quat = torch.zeros(*coords.shape[:-1], 4, device=coords.device, dtype=coords.dtype)
            rot_quat[..., 0] = 1.0

        dq = from_rot_trans(rot_quat, coords)
        raw_phases = self.grid_encoder.encode_raw(coords)
        fused = self.fusion(torch.cat([raw_phases, dq], dim=-1))

        if self.quantizer is not None:
            spatial_token, vq_loss = self.quantizer(fused)
        else:
            spatial_token = fused
            vq_loss = torch.tensor(0.0, device=coords.device, dtype=coords.dtype)

        pred_raw = self.phase_head(spatial_token)
        c_p, s_p = torch.chunk(pred_raw, 2, dim=-1)
        norm = torch.sqrt(c_p ** 2 + s_p ** 2 + 1e-8)
        pred_phases = torch.cat([c_p / norm, s_p / norm], dim=-1)
        phase_recon_loss = torch.mean((pred_phases - raw_phases) ** 2)

        return {
            "spatial_token": spatial_token,
            "raw_phases": raw_phases,
            "pred_phases": pred_phases,
            "dual_quat": dq,
            "vq_loss": vq_loss,
            "phase_recon_loss": phase_recon_loss,
        }

    @torch.no_grad()
    def relocalize(
        self,
        pred_phases: torch.Tensor,
        x_prior: torch.Tensor | None = None,
        method: str = "sphere",
        apply_dual_gate: bool = True,
        null_threshold: float | None = None,
        max_kinematic_jump: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Snap noisy/drifted phase predictions back to exact 3D coordinates with Dual-Gate protection.
        Returns dict with: x_hat, x_safe, N_hat, null_residual, jump_distance, accepted.
        """
        r_obs = self.grid_encoder.raw_embedding_to_remainders(pred_phases)
        return self.relocalizer.relocalize_batch(
            r_obs,
            x_prior_batch=x_prior,
            method=method,
            apply_dual_gate=apply_dual_gate,
            null_threshold=null_threshold,
            max_kinematic_jump=max_kinematic_jump,
        )

    def null_space_loss(self, unwrapped_ranges: torch.Tensor) -> torch.Tensor:
        """Differentiable orthogonal null-space consistency loss ||U_perp^T d||^2."""
        proj = torch.matmul(unwrapped_ranges, self.U_perp)
        return torch.mean(proj ** 2)
