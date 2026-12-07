"""
Unified Drop-In Spatial World Model Plugin (PyTorch nn.Module).

Integrates:
  1. 8D Dual Quaternion SE(3) Pose Manifold Enforcement
  2. Multi-Periodic Modular Spatial Encoding (Grid-Cell / CRT)
  3. Exact E8 Lattice Vector Quantization for 3D Spatial Latents
  4. Orthogonal Null-Space Consistency Verification & LLL Lattice Relocalization
"""

import torch
import torch.nn as nn

from .encoding import MultiPeriodicGridEncoder
from .lattice_solver import ModularLatticeRelocalizer
from .e8_quantizer import E8LatticeQuantizer
from .dual_quaternion import normalize_dual_quaternion, to_rot_trans, from_rot_trans


class SpatialWorldModelPlugin(nn.Module):
    """
    Drop-in PyTorch plugin for 3D Spatial Intelligence & World Models.

    Usage:
        plugin = SpatialWorldModelPlugin(d_model=256, num_periods=8)
        out = plugin(coords_3d, quat_4d)
        # During long-horizon rollouts, snap drifted predictions back to manifold:
        reloc = plugin.relocalize(predicted_raw_phases, drifted_coords_prior)
    """

    def __init__(
        self,
        d_model: int = 256,
        num_periods: int = 8,
        min_wavelength: float = 4.7,
        max_wavelength: float = 23.3,
        use_e8_quantizer: bool = True,
        e8_step_size: float = 0.25,
        obs_sigma: float = 0.25,
        prior_sigma: float = 15.0,
    ):
        super().__init__()
        if d_model % 8 != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by 8 to align with E8 blocks.")

        self.d_model = d_model
        self.num_periods = num_periods
        self.use_e8_quantizer = use_e8_quantizer

        # 1. Multi-periodic modular spatial encoder (fixed algebraic geometry for exact inversion)
        self.grid_encoder = MultiPeriodicGridEncoder(
            num_periods=num_periods,
            min_wavelength=min_wavelength,
            max_wavelength=max_wavelength,
            embed_dim=None,
            learnable_geometry=False,
        )

        # 2. Fuse multi-periodic phase embeddings (2*K) + 8D SE(3) dual quaternion -> d_model
        self.fusion = nn.Sequential(
            nn.Linear(2 * num_periods + 8, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # 3. Auxiliary head to predict raw modular phases [cos, sin] from latent tokens
        #    (allows the world model to output phase predictions that can be lattice-relocalized)
        self.phase_head = nn.Linear(d_model, 2 * num_periods)

        # 4. E8 Lattice Vector Quantizer
        self.quantizer = E8LatticeQuantizer(step_size=e8_step_size) if use_e8_quantizer else None

        # 5. Lattice Relocalizer (precomputes LLL reduction once at init)
        self.relocalizer = ModularLatticeRelocalizer(
            H=self.grid_encoder.H,
            wavelengths=self.grid_encoder.wavelengths,
            obs_sigma=obs_sigma,
            prior_sigma=prior_sigma,
        )

        # Register orthogonal null-space projector as PyTorch buffer for differentiable loss
        self.register_buffer("U_perp", torch.tensor(self.relocalizer.U_perp, dtype=torch.float32))

    def forward(
        self,
        coords: torch.Tensor,
        rot_quat: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Encode 3D poses into quantized, SE(3)-aware multi-periodic spatial tokens.

        Args:
            coords: 3D positions of shape (..., 3)
            rot_quat: Optional unit rotation quaternions (w, x, y, z) of shape (..., 4).
                      If None, defaults to identity rotation [1, 0, 0, 0].
        Returns:
            dict containing:
              - "spatial_token": (..., d_model) ready to inject into Transformer / World Model
              - "raw_phases": (..., 2*K) ground-truth modular phase embeddings
              - "pred_phases": (..., 2*K) reconstructed modular phases
              - "dual_quat": (..., 8) unit SE(3) dual quaternion
              - "vq_loss": scalar E8 commitment loss
              - "phase_recon_loss": scalar self-consistency loss on unit circle
        """
        if rot_quat is None:
            rot_quat = torch.zeros(*coords.shape[:-1], 4, device=coords.device, dtype=coords.dtype)
            rot_quat[..., 0] = 1.0

        dq = from_rot_trans(rot_quat, coords)           # (..., 8)
        raw_phases = self.grid_encoder.encode_raw(coords)  # (..., 2*K)

        fused = self.fusion(torch.cat([raw_phases, dq], dim=-1))

        if self.quantizer is not None:
            spatial_token, vq_loss = self.quantizer(fused)
        else:
            spatial_token = fused
            vq_loss = torch.tensor(0.0, device=coords.device, dtype=coords.dtype)

        # Predict unit-circle phase vectors for algebraic readout / relocalization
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
    ) -> dict[str, torch.Tensor]:
        """
        Snap noisy/drifted world-model phase predictions back to exact 3D coordinates
        using LLL lattice reduction + Schnorr-Euchner sphere decoding.

        Returns:
            dict with "x_hat" (..., 3), "N_hat" (..., K), and "null_residual" (...).
            High "null_residual" indicates a geometrically inconsistent hallucination.
        """
        r_obs = self.grid_encoder.raw_embedding_to_remainders(pred_phases)
        x_hat, N_hat, null_res = self.relocalizer.relocalize_batch(r_obs, x_prior, method=method)
        return {
            "x_hat": x_hat,
            "N_hat": N_hat,
            "null_residual": null_res,
        }

    def null_space_loss(self, unwrapped_ranges: torch.Tensor) -> torch.Tensor:
        """
        Differentiable orthogonal null-space consistency loss ||U_perp^T d||^2.
        Penalizes any predicted range vector that violates 3D Euclidean geometry.
        """
        proj = torch.matmul(unwrapped_ranges, self.U_perp)  # (..., K-3)
        return torch.mean(proj ** 2)
