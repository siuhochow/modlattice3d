"""
High-Dimensional Euclidean Lattice Relocalizer (CRT + LLL + Sphere Decoding).

Recovers global integer cycle ambiguities N in Z^K and drift-free 3D positions x
from noisy multi-periodic modular remainders r, while computing an orthogonal
null-space consistency residual to flag geometric/physical hallucinations.
"""

import numpy as np
import torch


def gram_schmidt(B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Gram-Schmidt orthogonalization B_star and projection coefficients mu."""
    m, n = B.shape
    B_star = np.zeros((m, n), dtype=np.float64)
    mu = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        v = B[:, i].copy()
        for j in range(i):
            denom = float(np.dot(B_star[:, j], B_star[:, j]))
            mu[i, j] = float(np.dot(B[:, i], B_star[:, j])) / denom if denom > 1e-12 else 0.0
            v -= mu[i, j] * B_star[:, j]
        B_star[:, i] = v
    return B_star, mu


def lll_reduce(B: np.ndarray, delta: float = 0.99) -> tuple[np.ndarray, np.ndarray]:
    """
    Lenstra-Lenstra-Lovasz (LLL) lattice basis reduction.
    Returns (B_red, T) where B_red = B @ T and T in GL_n(Z) is unimodular.
    """
    B_red = np.array(B, dtype=np.float64, copy=True)
    _, n = B_red.shape
    T = np.eye(n, dtype=np.int64)
    B_star, mu = gram_schmidt(B_red)

    k = 1
    while k < n:
        # 1. Size reduction
        for j in range(k - 1, -1, -1):
            if abs(mu[k, j]) > 0.5:
                q = int(np.round(mu[k, j]))
                B_red[:, k] -= q * B_red[:, j]
                T[:, k] -= q * T[:, j]
                B_star, mu = gram_schmidt(B_red)

        # 2. Lovasz swap condition
        norm_k = float(np.dot(B_star[:, k], B_star[:, k]))
        norm_km1 = float(np.dot(B_star[:, k - 1], B_star[:, k - 1]))
        if norm_k >= (delta - mu[k, k - 1] ** 2) * norm_km1:
            k += 1
        else:
            B_red[:, [k, k - 1]] = B_red[:, [k - 1, k]]
            T[:, [k, k - 1]] = T[:, [k - 1, k]]
            B_star, mu = gram_schmidt(B_red)
            k = max(k - 1, 1)

    return B_red, T


def babai_nearest_plane(B_red: np.ndarray, T: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Babai Nearest Plane algorithm for fast approximate CVP decoding."""
    _, n = B_red.shape
    B_star, _ = gram_schmidt(B_red)
    c = np.zeros(n, dtype=np.int64)
    y_curr = y.astype(np.float64).copy()

    for i in range(n - 1, -1, -1):
        denom = float(np.dot(B_star[:, i], B_star[:, i]))
        c[i] = int(np.round(float(np.dot(y_curr, B_star[:, i])) / denom))
        y_curr -= c[i] * B_red[:, i]

    return T @ c, c


def schnorr_euchner_sphere_decode(
    B_red: np.ndarray,
    T: np.ndarray,
    y: np.ndarray,
    max_nodes: int = 20000,
) -> tuple[np.ndarray, float]:
    """
    Exact Schnorr-Euchner Sphere Decoder on the LLL-reduced square basis B_red.
    Uses Babai solution to initialize the tight search radius, guaranteeing the
    exact global CVP / MAP integer optimum within the node budget.
    """
    n = B_red.shape[1]
    # QR factorization: B_red = Q @ R, with R upper triangular and positive diagonal
    Q, R = np.linalg.qr(B_red)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs[None, :]
    R = R * signs[:, None]

    y_rot = Q.T @ y

    # Initialize best solution with Babai nearest plane
    _, c_best = babai_nearest_plane(B_red, T, y)
    best_dist_sq = float(np.sum((R @ c_best - y_rot) ** 2))
    c_curr = np.zeros(n, dtype=np.int64)

    nodes_visited = 0

    def dfs(level: int, partial_dist_sq: float):
        nonlocal best_dist_sq, c_best, nodes_visited
        if nodes_visited >= max_nodes:
            return
        nodes_visited += 1

        # Compute center for coordinate c_curr[level]
        rhs = y_rot[level]
        if level < n - 1:
            rhs -= float(np.dot(R[level, level + 1 :], c_curr[level + 1 :]))
        r_ii = R[level, level]
        center = rhs / r_ii
        c0 = int(np.round(center))

        # Enumerate integers in Schnorr-Euchner zig-zag order outward from center
        step = 1 if center >= c0 else -1
        delta_k = 0
        while True:
            cand = c0 + delta_k
            diff = r_ii * (cand - center)
            new_dist_sq = partial_dist_sq + diff * diff
            if new_dist_sq >= best_dist_sq - 1e-12:
                break

            c_curr[level] = cand
            if level == 0:
                best_dist_sq = new_dist_sq
                c_best = c_curr.copy()
            else:
                dfs(level - 1, new_dist_sq)

            # Next zig-zag candidate
            if delta_k == 0:
                delta_k = step
            elif delta_k * step > 0:
                delta_k = -delta_k
            else:
                delta_k = -delta_k + step

    dfs(n - 1, 0.0)
    return T @ c_best, float(np.sqrt(best_dist_sq))


class ModularLatticeRelocalizer:
    """
    MAP High-Dimensional Lattice Relocalizer for Multi-Periodic Spatial Models.

    Decomposes R^K into:
      - Orthogonal null space U_perp (K x (K-d)): cancels continuous x, exposes
        pure modular cycle consistency constraints & hallucination residual.
      - Column space U_par (K x d): incorporates soft prior x_prior (from drifted
        odometry or previous rollout step) to form a square K x K MAP lattice.

    Args:
        H (np.ndarray | torch.Tensor): (K, d) observation direction matrix.
        wavelengths (np.ndarray | torch.Tensor): (K,) spatial wavelengths.
        obs_sigma (float): Expected phase observation noise std (in scene units).
        prior_sigma (float): Uncertainty std of prior pose estimate (e.g. max drift scale).
    """

    def __init__(
        self,
        H,
        wavelengths,
        obs_sigma: float = 0.25,
        prior_sigma: float = 15.0,
    ):
        self.H = H.detach().cpu().numpy().astype(np.float64) if isinstance(H, torch.Tensor) else np.asarray(H, dtype=np.float64)
        self.wavelengths = (
            wavelengths.detach().cpu().numpy().astype(np.float64)
            if isinstance(wavelengths, torch.Tensor)
            else np.asarray(wavelengths, dtype=np.float64)
        )
        self.K, self.d = self.H.shape
        if self.K <= self.d:
            raise ValueError(f"Redundancy required: K ({self.K}) must exceed d ({self.d}).")
        self.m = self.K - self.d
        self.Lambda = np.diag(self.wavelengths)

        # Full QR decomposition of H gives orthonormal bases for col(H) and null(H^T)
        Q_full, _ = np.linalg.qr(self.H, mode="complete")
        self.U_par = Q_full[:, : self.d]    # (K, d) spans col(H)
        self.U_perp = Q_full[:, self.d :]   # (K, K-d) spans left null space of H
        self.P_perp = self.U_perp @ self.U_perp.T
        self.H_pinv = np.linalg.pinv(self.H)

        self.obs_sigma = float(obs_sigma)
        self.prior_sigma = float(prior_sigma)
        self._build_reduced_lattice(self.obs_sigma, self.prior_sigma)

    def _build_reduced_lattice(self, obs_sigma: float, prior_sigma: float):
        """Construct square K x K MAP lattice basis and precompute its LLL reduction."""
        self.w_perp = 1.0 / max(obs_sigma, 1e-6)
        self.w_par = 1.0 / max(prior_sigma, 1e-6)
        self.B_map = np.vstack([
            self.w_perp * (self.U_perp.T @ self.Lambda),
            self.w_par * (self.U_par.T @ self.Lambda),
        ])  # (K, K) full-rank square matrix
        self.B_red, self.T = lll_reduce(self.B_map, delta=0.99)
        self.approx_packing_radius = 0.5 * float(np.min(np.linalg.norm(self.B_red, axis=0)))

    def relocalize_single(
        self,
        r_obs: np.ndarray,
        x_prior: np.ndarray | None = None,
        method: str = "sphere",
    ) -> dict:
        """
        Recover global 3D position x_hat, integer cycle vector N_hat, and
        null-space consistency residual from a single remainder vector r_obs (K,).

        Args:
            r_obs: Wrapped spatial remainders in [0, lambda_k), shape (K,).
            x_prior: Optional drifted prior position (d,). Defaults to origin (blind relocalization).
            method: "sphere" (exact MAP via LLL + Schnorr-Euchner), "babai" (fast approx), or "naive".
        """
        r_obs = np.asarray(r_obs, dtype=np.float64)
        if x_prior is None:
            x_prior = np.zeros(self.d, dtype=np.float64)
        else:
            x_prior = np.asarray(x_prior, dtype=np.float64)

        y_map = np.concatenate([
            -self.w_perp * (self.U_perp.T @ r_obs),
            self.w_par * (self.U_par.T @ (self.H @ x_prior - r_obs)),
        ])

        if method == "sphere":
            N_hat, _ = schnorr_euchner_sphere_decode(self.B_red, self.T, y_map)
        elif method == "babai":
            N_hat, _ = babai_nearest_plane(self.B_red, self.T, y_map)
        elif method == "naive":
            N_hat, _ = babai_nearest_plane(self.B_map, np.eye(self.K, dtype=np.int64), y_map)
        else:
            raise ValueError(f"Unknown method: {method}")

        unwrapped = self.Lambda @ N_hat + r_obs
        x_hat = self.H_pinv @ unwrapped
        # Null-space residual ||U_perp^T (Lambda N + r)||_2 measures geometric consistency
        null_residual = float(np.linalg.norm(self.U_perp.T @ unwrapped))

        return {
            "x_hat": x_hat,
            "N_hat": N_hat,
            "null_residual": null_residual,
            "unwrapped": unwrapped,
        }

    def relocalize_batch(
        self,
        r_obs_batch: torch.Tensor,
        x_prior_batch: torch.Tensor | None = None,
        method: str = "sphere",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batch PyTorch wrapper returning (x_hat, N_hat, null_residuals)."""
        device = r_obs_batch.device
        dtype = r_obs_batch.dtype
        orig_shape = r_obs_batch.shape[:-1]
        r_flat = r_obs_batch.detach().cpu().numpy().reshape(-1, self.K)

        if x_prior_batch is not None:
            p_flat = x_prior_batch.detach().cpu().numpy().reshape(-1, self.d)
        else:
            p_flat = np.zeros((r_flat.shape[0], self.d), dtype=np.float64)

        xs, Ns, ress = [], [], []
        for i in range(r_flat.shape[0]):
            out = self.relocalize_single(r_flat[i], p_flat[i], method=method)
            xs.append(out["x_hat"])
            Ns.append(out["N_hat"])
            ress.append(out["null_residual"])

        x_out = torch.tensor(np.stack(xs), dtype=dtype, device=device).reshape(*orig_shape, self.d)
        N_out = torch.tensor(np.stack(Ns), dtype=torch.long, device=device).reshape(*orig_shape, self.K)
        res_out = torch.tensor(np.array(ress), dtype=dtype, device=device).reshape(*orig_shape)
        return x_out, N_out, res_out
