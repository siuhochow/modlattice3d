"""
High-Dimensional Euclidean Lattice Relocalizer (CRT + LLL + Sphere Decoding + Dual-Gate).

v0.2 Upgrade:
  Adds Dual-Gate Hallucination Protection combining:
    1) Orthogonal Null-Space Consistency Gate (||U_perp^T (Lambda N + r)||_2 <= tau_null)
    2) Kinematic / Lattice-Aliasing Jump Gate (||x_hat - x_prior||_2 <= max_kinematic_jump)
  Eliminates both out-of-manifold geometric hallucinations and rare far-field lattice aliasing.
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
        for j in range(k - 1, -1, -1):
            if abs(mu[k, j]) > 0.5:
                q = int(np.round(mu[k, j]))
                B_red[:, k] -= q * B_red[:, j]
                T[:, k] -= q * T[:, j]
                B_star, mu = gram_schmidt(B_red)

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
    Uses Babai solution to initialize the tight search radius.
    """
    n = B_red.shape[1]
    Q, R = np.linalg.qr(B_red)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs[None, :]
    R = R * signs[:, None]

    y_rot = Q.T @ y

    _, c_best = babai_nearest_plane(B_red, T, y)
    best_dist_sq = float(np.sum((R @ c_best - y_rot) ** 2))
    c_curr = np.zeros(n, dtype=np.int64)

    nodes_visited = 0

    def dfs(level: int, partial_dist_sq: float):
        nonlocal best_dist_sq, c_best, nodes_visited
        if nodes_visited >= max_nodes:
            return
        nodes_visited += 1

        rhs = y_rot[level]
        if level < n - 1:
            rhs -= float(np.dot(R[level, level + 1 :], c_curr[level + 1 :]))
        r_ii = R[level, level]
        center = rhs / r_ii
        c0 = int(np.round(center))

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
    MAP High-Dimensional Lattice Relocalizer with Dual-Gate Hallucination Protection.

    Args:
        H (np.ndarray | torch.Tensor): (K, d) observation direction matrix.
        wavelengths (np.ndarray | torch.Tensor): (K,) spatial wavelengths.
        obs_sigma (float): Expected phase observation noise std (scene units).
        prior_sigma (float): Uncertainty std of prior pose estimate.
        null_threshold (float | None): Max allowed null-space residual ||U_perp^T (Lambda N + r)||_2.
            If None, can be calibrated via `calibrate_null_threshold()` or passed per call.
        max_kinematic_jump (float | None): Max physically plausible correction ||x_hat - x_prior||_2.
            Blocks far-field lattice aliasing hallucinations while permitting bounded blackout recovery.
    """

    def __init__(
        self,
        H,
        wavelengths,
        obs_sigma: float = 0.20,
        prior_sigma: float = 14.0,
        null_threshold: float | None = None,
        max_kinematic_jump: float | None = None,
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

        Q_full, _ = np.linalg.qr(self.H, mode="complete")
        self.U_par = Q_full[:, : self.d]
        self.U_perp = Q_full[:, self.d :]
        self.P_perp = self.U_perp @ self.U_perp.T
        self.H_pinv = np.linalg.pinv(self.H)

        self.obs_sigma = float(obs_sigma)
        self.prior_sigma = float(prior_sigma)
        self.null_threshold = float(null_threshold) if null_threshold is not None else None
        self.max_kinematic_jump = float(max_kinematic_jump) if max_kinematic_jump is not None else None
        self._build_reduced_lattice(self.obs_sigma, self.prior_sigma)

    def _build_reduced_lattice(self, obs_sigma: float, prior_sigma: float):
        """Construct square K x K MAP lattice basis and precompute its LLL reduction."""
        self.w_perp = 1.0 / max(obs_sigma, 1e-6)
        self.w_par = 1.0 / max(prior_sigma, 1e-6)
        self.B_map = np.vstack([
            self.w_perp * (self.U_perp.T @ self.Lambda),
            self.w_par * (self.U_par.T @ self.Lambda),
        ])
        self.B_red, self.T = lll_reduce(self.B_map, delta=0.99)
        self.approx_packing_radius = 0.5 * float(np.min(np.linalg.norm(self.B_red, axis=0)))

    def calibrate_null_threshold(
        self,
        obs_sigma: float | None = None,
        percentile: float = 99.0,
        num_samples: int = 300,
        seed: int | None = 42,
    ) -> float:
        """
        Empirically calibrate the orthogonal null-space hallucination threshold
        using Monte Carlo samples from the chi-distributed projected noise ||U_perp^T eps||_2.
        """
        sigma = self.obs_sigma if obs_sigma is None else float(obs_sigma)
        rng = np.random.default_rng(seed)
        residuals = []
        for _ in range(num_samples):
            x_rand = rng.uniform(-25.0, 25.0, size=self.d)
            r_clean = np.mod(self.H @ x_rand + rng.normal(0.0, sigma, size=self.K), self.wavelengths)
            out = self.relocalize_single(r_clean, x_prior=x_rand, method="sphere", apply_dual_gate=False)
            residuals.append(out["null_residual"])
        self.null_threshold = float(np.percentile(residuals, percentile))
        return self.null_threshold

    def relocalize_single(
        self,
        r_obs: np.ndarray,
        x_prior: np.ndarray | None = None,
        method: str = "sphere",
        apply_dual_gate: bool = True,
        null_threshold: float | None = None,
        max_kinematic_jump: float | None = None,
    ) -> dict:
        """
        Recover global 3D position x_hat, integer cycle vector N_hat, and Dual-Gate verdict.

        Returns dict:
          - x_hat: Raw lattice-decoded 3D coordinate.
          - x_safe: Dual-gate protected 3D coordinate (reverts to x_prior if rejected).
          - N_hat: Recovered integer cycle vector in Z^K.
          - null_residual: Orthogonal null-space geometric residual (scene units).
          - jump_distance: ||x_hat - x_prior||_2 (0.0 if x_prior is None).
          - accepted: True if candidate passes active Dual-Gate checks.
          - gate_reason: "ok", "null_space_rejected", "kinematic_jump_rejected", or "both_rejected".
          - unwrapped: Lambda @ N_hat + r_obs.
        """
        r_obs = np.asarray(r_obs, dtype=np.float64)
        has_prior = x_prior is not None
        prior_vec = np.zeros(self.d, dtype=np.float64) if not has_prior else np.asarray(x_prior, dtype=np.float64)

        y_map = np.concatenate([
            -self.w_perp * (self.U_perp.T @ r_obs),
            self.w_par * (self.U_par.T @ (self.H @ prior_vec - r_obs)),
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
        null_residual = float(np.linalg.norm(self.U_perp.T @ unwrapped))
        jump_distance = float(np.linalg.norm(x_hat - prior_vec)) if has_prior else 0.0

        # Dual-Gate Verification
        tau_null = self.null_threshold if null_threshold is None else float(null_threshold)
        tau_jump = self.max_kinematic_jump if max_kinematic_jump is None else float(max_kinematic_jump)

        null_fail = apply_dual_gate and (tau_null is not None) and (null_residual > tau_null)
        jump_fail = apply_dual_gate and has_prior and (tau_jump is not None) and (jump_distance > tau_jump)

        if null_fail and jump_fail:
            accepted = False
            gate_reason = "both_rejected"
        elif null_fail:
            accepted = False
            gate_reason = "null_space_rejected"
        elif jump_fail:
            accepted = False
            gate_reason = "kinematic_jump_rejected"
        else:
            accepted = True
            gate_reason = "ok"

        x_safe = x_hat if (accepted or not has_prior) else prior_vec

        return {
            "x_hat": x_hat,
            "x_safe": x_safe,
            "N_hat": N_hat,
            "null_residual": null_residual,
            "jump_distance": jump_distance,
            "accepted": accepted,
            "gate_reason": gate_reason,
            "unwrapped": unwrapped,
        }

    def relocalize_batch(
        self,
        r_obs_batch: torch.Tensor,
        x_prior_batch: torch.Tensor | None = None,
        method: str = "sphere",
        apply_dual_gate: bool = True,
        null_threshold: float | None = None,
        max_kinematic_jump: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Batch PyTorch wrapper returning x_hat, x_safe, N_hat, null_residual, jump_distance, accepted."""
        device = r_obs_batch.device
        dtype = r_obs_batch.dtype
        orig_shape = r_obs_batch.shape[:-1]
        r_flat = r_obs_batch.detach().cpu().numpy().reshape(-1, self.K)

        has_prior = x_prior_batch is not None
        p_flat = x_prior_batch.detach().cpu().numpy().reshape(-1, self.d) if has_prior else None

        xs, xs_safe, Ns, ress, jumps, accs = [], [], [], [], [], []
        for i in range(r_flat.shape[0]):
            prior_i = p_flat[i] if has_prior else None
            out = self.relocalize_single(
                r_flat[i],
                x_prior=prior_i,
                method=method,
                apply_dual_gate=apply_dual_gate,
                null_threshold=null_threshold,
                max_kinematic_jump=max_kinematic_jump,
            )
            xs.append(out["x_hat"])
            xs_safe.append(out["x_safe"])
            Ns.append(out["N_hat"])
            ress.append(out["null_residual"])
            jumps.append(out["jump_distance"])
            accs.append(out["accepted"])

        return {
            "x_hat": torch.tensor(np.stack(xs), dtype=dtype, device=device).reshape(*orig_shape, self.d),
            "x_safe": torch.tensor(np.stack(xs_safe), dtype=dtype, device=device).reshape(*orig_shape, self.d),
            "N_hat": torch.tensor(np.stack(Ns), dtype=torch.long, device=device).reshape(*orig_shape, self.K),
            "null_residual": torch.tensor(np.array(ress), dtype=dtype, device=device).reshape(*orig_shape),
            "jump_distance": torch.tensor(np.array(jumps), dtype=dtype, device=device).reshape(*orig_shape),
            "accepted": torch.tensor(np.array(accs), dtype=torch.bool, device=device).reshape(*orig_shape),
        }
