"""
8-Dimensional Unit Dual Quaternions for Coupled SE(3) Rigid-Body Dynamics.

Represents 3D rotation (q_r) and 3D translation (q_d) as a single 8D algebraic
element on the SE(3) manifold, eliminating scale/shear distortion in World Model
rollouts while aligning naturally with 8D E8 lattice blocks.
"""

import torch


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product of quaternions (w, x, y, z), shape (..., 4)."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate (w, -x, -y, -z)."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([w, -x, -y, -z], dim=-1)


def from_rot_trans(q_r: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
    """
    Convert rotation quaternion q_r (..., 4) [w, x, y, z] and translation
    trans (..., 3) into a unit 8D dual quaternion (..., 8) [q_r, q_d].
    """
    q_r = q_r / (torch.norm(q_r, dim=-1, keepdim=True) + 1e-8)
    t_quat = torch.cat([torch.zeros_like(trans[..., :1]), trans], dim=-1)
    q_d = 0.5 * quat_mul(t_quat, q_r)
    return torch.cat([q_r, q_d], dim=-1)


def normalize_dual_quaternion(dq: torch.Tensor) -> torch.Tensor:
    """
    Project arbitrary 8D neural network output strictly onto the unit
    dual quaternion SE(3) manifold: ||q_r|| = 1 and <q_r, q_d> = 0.
    """
    q_r, q_d = dq[..., :4], dq[..., 4:]
    norm_r = torch.norm(q_r, dim=-1, keepdim=True) + 1e-8
    q_r_unit = q_r / norm_r
    q_d_scaled = q_d / norm_r
    # Enforce orthogonality <q_r, q_d> = 0
    dot = torch.sum(q_r_unit * q_d_scaled, dim=-1, keepdim=True)
    q_d_orth = q_d_scaled - dot * q_r_unit
    return torch.cat([q_r_unit, q_d_orth], dim=-1)


def to_rot_trans(dq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract unit rotation quaternion q_r (..., 4) and translation t (..., 3)."""
    dq = normalize_dual_quaternion(dq)
    q_r, q_d = dq[..., :4], dq[..., 4:]
    t_quat = 2.0 * quat_mul(q_d, quat_conj(q_r))
    return q_r, t_quat[..., 1:]


def compose_se3(dq1: torch.Tensor, dq2: torch.Tensor) -> torch.Tensor:
    """Compose two SE(3) rigid transforms via dual quaternion multiplication."""
    r1, d1 = dq1[..., :4], dq1[..., 4:]
    r2, d2 = dq2[..., :4], dq2[..., 4:]
    r_out = quat_mul(r1, r2)
    d_out = quat_mul(r1, d2) + quat_mul(d1, r2)
    return normalize_dual_quaternion(torch.cat([r_out, d_out], dim=-1))
