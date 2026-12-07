"""
Multi-Periodic Modular Spatial Encoder (Grid-Cell / CRT Paradigm).

Maps continuous 3D coordinates onto K near-isotropic directional periodic tori
with mutually incommensurate wavelengths. Fully differentiable in PyTorch and
directly pluggable as a drop-in 3D positional encoding for World Models.
"""

import math
import numpy as np
import torch
import torch.nn as nn


def fibonacci_hemisphere(num_directions: int) -> np.ndarray:
    """
    Generate K well-conditioned, near-isotropic unit vectors on the upper hemisphere.
    Avoids antiparallel pairs so the observation matrix H has minimal condition number.
    """
    if num_directions < 3:
        raise ValueError("num_directions must be >= 3 for 3D space.")
    golden_ratio = (1.0 + math.sqrt(5.0)) / 2.0
    indices = np.arange(num_directions, dtype=np.float64) + 0.5
    # Restrict z to [0.05, 0.98] (upper hemisphere) to prevent antiparallel redundancy
    z = 1.0 - (indices / num_directions) * 0.95
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = 2.0 * math.pi * indices / golden_ratio
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    H = np.stack([x, y, z], axis=-1)
    H = H / np.linalg.norm(H, axis=-1, keepdims=True)
    return H


def generate_coprime_wavelengths(
    num_periods: int,
    min_wavelength: float = 4.7,
    max_wavelength: float = 23.3,
) -> np.ndarray:
    """
    Generate K mutually incommensurate wavelengths spaced logarithmically
    with irrational golden-ratio jitter to maximize unambiguous lattice volume.
    """
    if num_periods < 3:
        raise ValueError("num_periods must be >= 3.")
    # Start from prime-inspired geometric progression
    primes = [47, 61, 83, 107, 139, 179, 229, 293, 373, 479, 613, 787, 1009, 1297, 1663, 2131]
    if num_periods <= len(primes):
        raw = np.array(primes[:num_periods], dtype=np.float64)
        # Rescale to [min_wavelength, max_wavelength]
        if num_periods == 1:
            return np.array([min_wavelength])
        norm = (raw - raw[0]) / (raw[-1] - raw[0])
        return min_wavelength + norm * (max_wavelength - min_wavelength)
    else:
        base = np.geomspace(min_wavelength, max_wavelength, num_periods)
        # Slight irrational perturbation to avoid harmonic resonance
        jitter = 1.0 + 0.013 * np.sin(np.arange(num_periods) * math.pi * (math.sqrt(5) - 1))
        return base * jitter


class MultiPeriodicGridEncoder(nn.Module):
    """
    Drop-in PyTorch module encoding 3D coordinates x into multi-periodic
    modular phase embeddings [cos(phi), sin(phi)] with optional linear projection.

    Args:
        num_periods (int): Number of directional modular channels K (must be > 3 for relocalization).
        min_wavelength (float): Shortest spatial wavelength lambda_min (in scene units, e.g., meters).
        max_wavelength (float): Longest spatial wavelength lambda_max.
        embed_dim (int, optional): If provided, adds a learnable projection to embed_dim.
        learnable_geometry (bool): Keep False if exact algebraic relocalization is required.
    """

    def __init__(
        self,
        num_periods: int = 8,
        min_wavelength: float = 4.7,
        max_wavelength: float = 23.3,
        embed_dim: int | None = None,
        learnable_geometry: bool = False,
    ):
        super().__init__()
        self.num_periods = num_periods
        H_np = fibonacci_hemisphere(num_periods)
        lam_np = generate_coprime_wavelengths(num_periods, min_wavelength, max_wavelength)

        H_tensor = torch.tensor(H_np, dtype=torch.float32)
        lam_tensor = torch.tensor(lam_np, dtype=torch.float32)

        if learnable_geometry:
            self.H = nn.Parameter(H_tensor)
            self.wavelengths = nn.Parameter(lam_tensor)
        else:
            self.register_buffer("H", H_tensor)
            self.register_buffer("wavelengths", lam_tensor)

        self.raw_dim = 2 * num_periods
        self.embed_dim = embed_dim if embed_dim is not None else self.raw_dim
        self.proj = nn.Linear(self.raw_dim, embed_dim) if embed_dim is not None else nn.Identity()

    def encode_phases(self, coords: torch.Tensor) -> torch.Tensor:
        """Return wrapped phases phi in [0, 2*pi) of shape (..., K)."""
        proj = torch.matmul(coords, self.H.transpose(-1, -2))  # (..., K)
        phases = (2.0 * math.pi / self.wavelengths) * proj
        return torch.remainder(phases, 2.0 * math.pi)

    def encode_raw(self, coords: torch.Tensor) -> torch.Tensor:
        """Return periodic unit-circle embeddings [cos(phi), sin(phi)] of shape (..., 2*K)."""
        proj = torch.matmul(coords, self.H.transpose(-1, -2))
        phases = (2.0 * math.pi / self.wavelengths) * proj
        return torch.cat([torch.cos(phases), torch.sin(phases)], dim=-1)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Forward pass: coords (..., 3) -> embeddings (..., embed_dim)."""
        raw = self.encode_raw(coords)
        return self.proj(raw)

    @torch.no_grad()
    def raw_embedding_to_remainders(self, raw_emb: torch.Tensor) -> torch.Tensor:
        """
        Extract wrapped spatial remainders r in [0, lambda_k) from (possibly noisy)
        predicted [cos(phi), sin(phi)] embeddings of shape (..., 2*K).
        """
        cos_phi, sin_phi = torch.chunk(raw_emb, 2, dim=-1)
        phi = torch.atan2(sin_phi, cos_phi)
        phi = torch.remainder(phi, 2.0 * math.pi)
        return (phi / (2.0 * math.pi)) * self.wavelengths
