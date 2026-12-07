"""
Exact Conway-Sloane E8 Lattice Vector Quantizer (PyTorch Drop-in Module).

Quantizes latent vectors (in blocks of 8 dimensions, such as 8D Dual Quaternions
or 3D World Model latent tokens) onto the E8 root lattice — the densest sphere
packing in 8 dimensions (det(E8) = 1). Achieves ~0.65 dB (~14% lower MSE) over
uniform scalar quantization Z^8 at identical point density / bitrate.
"""

import torch
import torch.nn as nn


def decode_d8(u: torch.Tensor) -> torch.Tensor:
    """
    Exact O(1) nearest-point decoder for the D8 checkerboard lattice:
    D8 = { v in Z^8 : sum(v) is even }.
    Input shape: (..., 8)
    """
    f = torch.round(u)
    diff = u - f
    parity = torch.remainder(torch.round(f.sum(dim=-1)).long(), 2)
    is_odd = parity.bool()

    if is_odd.any():
        worst_idx = torch.argmax(torch.abs(diff), dim=-1, keepdim=True)
        worst_diff = torch.gather(diff, dim=-1, index=worst_idx)
        step = torch.where(worst_diff >= 0, torch.ones_like(worst_diff), -torch.ones_like(worst_diff))
        delta = torch.zeros_like(f)
        delta.scatter_(-1, worst_idx, step)
        f = torch.where(is_odd.unsqueeze(-1), f + delta, f)

    return f


def decode_e8(u: torch.Tensor) -> torch.Tensor:
    """
    Exact Conway-Sloane nearest-point decoder for the E8 lattice:
    E8 = D8 union (D8 + 0.5 * 1_8).
    Input shape: (..., 8)
    """
    q1 = decode_d8(u)
    q2 = decode_d8(u - 0.5) + 0.5

    d1 = torch.sum((u - q1) ** 2, dim=-1, keepdim=True)
    d2 = torch.sum((u - q2) ** 2, dim=-1, keepdim=True)
    return torch.where(d1 <= d2, q1, q2)


class E8LatticeQuantizer(nn.Module):
    """
    Drop-in PyTorch E8 Lattice Vector Quantizer with Straight-Through Estimator (STE).

    Args:
        step_size (float): Initial quantization lattice scaling step.
        learnable_step (bool): Whether to optimize the step size via backprop.
        commitment_weight (float): Weight for VQ commitment loss ||z - sg(q)||^2.
    """

    def __init__(
        self,
        step_size: float = 0.5,
        learnable_step: bool = True,
        commitment_weight: float = 0.25,
    ):
        super().__init__()
        init_log_step = torch.log(torch.tensor(float(step_size)))
        if learnable_step:
            self.log_step = nn.Parameter(init_log_step)
        else:
            self.register_buffer("log_step", init_log_step)
        self.commitment_weight = commitment_weight

    @property
    def step_size(self) -> torch.Tensor:
        return torch.exp(self.log_step)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Quantize tensor z of shape (..., D) where D is a multiple of 8.
        Returns:
            z_q_ste: Quantized tensor with straight-through gradients, shape (..., D).
            vq_loss: Codebook/step loss + commitment loss scalar.
        """
        orig_shape = z.shape
        D = orig_shape[-1]
        if D % 8 != 0:
            raise ValueError(f"Last dimension D ({D}) must be divisible by 8 for E8 quantization.")

        step = self.step_size
        with torch.no_grad():
            z_blocks = (z / step).reshape(-1, 8)
            q_blocks = decode_e8(z_blocks)

        # q remains differentiable w.r.t. step_size so log_step optimizes cleanly
        q = (q_blocks * step).reshape(orig_shape)
        step_loss = torch.mean((z.detach() - q) ** 2)
        commit_loss = self.commitment_weight * torch.mean((z - q.detach()) ** 2)
        vq_loss = step_loss + commit_loss

        z_q_ste = z + (q - z).detach()
        return z_q_ste, vq_loss
