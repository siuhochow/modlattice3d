"""
5-Minute Reproducible Benchmark for modlattice3d.

Runs four verifiable experiments:
  1. Long-Horizon 3D Trajectory Drift Suppression (500 steps, 200m+ path):
     Uncorrected World Model Rollout vs. Naive Decoding vs. LLL+Sphere Lattice Relocalization.
  2. Noise Stress Test & Null-Space Hallucination Detection.
  3. E8 Lattice Vector Quantization vs. Uniform Scalar Quantization Z^8 on 8D SE(3) tokens.
  4. End-to-End PyTorch Differentiability & Gradient Check (forward + backward pass).
"""

import time
import numpy as np
import torch

from modlattice3d import (
    SpatialWorldModelPlugin,
    MultiPeriodicGridEncoder,
    ModularLatticeRelocalizer,
    decode_e8,
    from_rot_trans,
    to_rot_trans,
)


def benchmark_1_long_horizon_drift():
    print("=" * 80)
    print("BENCHMARK 1: Long-Horizon 3D Spatial Drift Suppression (500-Step Rollout)")
    print("=" * 80)
    np.random.seed(42)
    torch.manual_seed(42)

    K = 8
    encoder = MultiPeriodicGridEncoder(num_periods=K, min_wavelength=4.7, max_wavelength=23.3)
    obs_sigma = 0.20   # 20 cm modular phase measurement noise
    prior_sigma = 12.0 # Relocalizer tolerates large drifted priors (~12m std)
    relocalizer = ModularLatticeRelocalizer(
        encoder.H, encoder.wavelengths, obs_sigma=obs_sigma, prior_sigma=prior_sigma
    )

    # Generate a smooth 500-step 3D spiral/figure-8 trajectory
    steps = 500
    t = np.linspace(0, 8 * np.pi, steps)
    x_true = np.stack([
        60.0 * np.sin(t * 0.5) + 15.0 * np.cos(t * 1.5),
        60.0 * np.cos(t * 0.5) - 10.0 * np.sin(t),
        12.0 * np.sin(t * 0.75) + 0.05 * np.arange(steps),
    ], axis=-1)

    step_deltas_true = np.diff(x_true, axis=0, prepend=x_true[:1])
    drift_noise = np.random.normal(loc=[0.12, -0.09, 0.05], scale=0.22, size=step_deltas_true.shape)
    drift_noise[0] = 0.0
    x_uncorrected = np.cumsum(step_deltas_true + drift_noise, axis=0)

    x_plugin = np.zeros_like(x_true)
    x_plugin[0] = x_true[0]
    x_naive_hist = np.zeros_like(x_true)
    x_naive_hist[0] = x_true[0]

    H_np = encoder.H.numpy()
    lam_np = encoder.wavelengths.numpy()

    reloc_times_ms = []
    reloc_success = 0
    reloc_total = 0

    for i in range(1, steps):
        noisy_step = step_deltas_true[i] + drift_noise[i]
        x_pred = x_plugin[i - 1] + noisy_step
        x_naive_pred = x_naive_hist[i - 1] + noisy_step

        if i % 50 == 0:
            noisy_proj = H_np @ x_true[i] + np.random.normal(0.0, obs_sigma, size=K)
            r_obs = np.mod(noisy_proj, lam_np)
            N_true_noisy = np.floor(noisy_proj / lam_np).astype(np.int64)

            t0 = time.perf_counter()
            out_sphere = relocalizer.relocalize_single(r_obs, x_prior=x_pred, method="sphere")
            reloc_times_ms.append((time.perf_counter() - t0) * 1000.0)

            out_naive = relocalizer.relocalize_single(r_obs, x_prior=x_naive_pred, method="naive")

            x_plugin[i] = out_sphere["x_hat"]
            x_naive_hist[i] = out_naive["x_hat"]

            reloc_total += 1
            if np.array_equal(out_sphere["N_hat"], N_true_noisy):
                reloc_success += 1
        else:
            x_plugin[i] = x_pred
            x_naive_hist[i] = x_naive_pred

    err_uncorr = np.linalg.norm(x_uncorrected - x_true, axis=-1)
    err_naive = np.linalg.norm(x_naive_hist - x_true, axis=-1)
    err_plugin = np.linalg.norm(x_plugin - x_true, axis=-1)

    print(f"Trajectory length: {steps} steps | Relocalization cadence: every 50 steps")
    print(f"Uncorrected Rollout      -> Final Drift: {err_uncorr[-1]:6.2f} m | Mean RMSE: {np.sqrt(np.mean(err_uncorr**2)):6.2f} m")
    print(f"Naive Lattice (No LLL)   -> Final Drift: {err_naive[-1]:6.2f} m | Mean RMSE: {np.sqrt(np.mean(err_naive**2)):6.2f} m")
    print(f"modlattice3d (LLL+Sphere)-> Final Drift: {err_plugin[-1]:6.2f} m | Mean RMSE: {np.sqrt(np.mean(err_plugin**2)):6.2f} m")
    print(f"Exact Integer Lock Rate  : {reloc_success}/{reloc_total} ({100.0*reloc_success/reloc_total:.1f}%)")
    print(f"Avg Relocalization Latency: {np.mean(reloc_times_ms):.2f} ms / frame (CPU Python)\n")


def benchmark_2_noise_and_hallucination():
    print("=" * 80)
    print("BENCHMARK 2: Blind Relocalization Stress Test & Null-Space Hallucination Detection")
    print("=" * 80)
    np.random.seed(123)
    K = 8
    encoder = MultiPeriodicGridEncoder(num_periods=K, min_wavelength=4.7, max_wavelength=23.3)
    H_np = encoder.H.numpy()
    lam_np = encoder.wavelengths.numpy()

    relocalizer = ModularLatticeRelocalizer(H_np, lam_np, obs_sigma=0.25, prior_sigma=12.0)

    print(f"{'Phase Noise (m)':<16} | {'Naive Lock %':<13} | {'Babai Lock %':<13} | {'Sphere Lock %':<14} | {'3D RMSE (m)':<12}")
    print("-" * 78)

    for sigma in [0.05, 0.15, 0.25, 0.40, 0.60]:
        trials = 150
        n_naive = n_babai = n_sphere = 0
        errs = []
        for _ in range(trials):
            x_true = np.random.uniform(-12.0, 12.0, size=3)
            noisy_proj = H_np @ x_true + np.random.normal(0.0, sigma, size=K)
            N_true = np.floor(noisy_proj / lam_np).astype(np.int64)
            r_obs = noisy_proj - N_true * lam_np

            o_n = relocalizer.relocalize_single(r_obs, method="naive")
            o_b = relocalizer.relocalize_single(r_obs, method="babai")
            o_s = relocalizer.relocalize_single(r_obs, method="sphere")

            if np.array_equal(o_n["N_hat"], N_true):
                n_naive += 1
            if np.array_equal(o_b["N_hat"], N_true):
                n_babai += 1
            if np.array_equal(o_s["N_hat"], N_true):
                n_sphere += 1
                errs.append(np.linalg.norm(o_s["x_hat"] - x_true))

        rmse = float(np.sqrt(np.mean(np.square(errs)))) if errs else float("nan")
        print(f"{sigma:<16.2f} | {100*n_naive/trials:>11.1f}% | {100*n_babai/trials:>11.1f}% | {100*n_sphere/trials:>12.1f}% | {rmse:>10.3f}")

    valid_res, hallu_res = [], []
    for _ in range(200):
        x_true = np.random.uniform(-12.0, 12.0, size=3)
        r_valid = np.mod(H_np @ x_true + np.random.normal(0.0, 0.20, size=K), lam_np)
        valid_res.append(relocalizer.relocalize_single(r_valid, method="sphere")["null_residual"])

        r_hallu = np.random.uniform(0.0, lam_np)
        hallu_res.append(relocalizer.relocalize_single(r_hallu, method="sphere")["null_residual"])

    valid_res = np.array(valid_res)
    hallu_res = np.array(hallu_res)
    thresh = np.percentile(valid_res, 95)
    tpr_detect = float(np.mean(hallu_res > thresh)) * 100.0
    print("\nNull-Space Hallucination Detector (sigma=0.20m):")
    print(f"  Valid 3D states median residual       : {np.median(valid_res):.3f} m")
    print(f"  Hallucinated states median residual   : {np.median(hallu_res):.3f} m")
    print(f"  Hallucination detection @ 5% FPR      : {tpr_detect:.1f}%\n")


def benchmark_3_e8_vs_scalar():
    print("=" * 80)
    print("BENCHMARK 3: E8 Lattice Quantization vs. Scalar Quantization Z^8 (Identical Density)")
    print("=" * 80)
    torch.manual_seed(7)
    z = torch.randn(50000, 8) * 3.0
    step = 1.0  # det(E8) == det(Z^8) == 1.0 -> identical lattice point density / bitrate

    q_scalar = torch.round(z / step) * step
    q_e8 = decode_e8(z / step) * step

    mse_scalar = torch.mean((z - q_scalar) ** 2).item()
    mse_e8 = torch.mean((z - q_e8) ** 2).item()
    signal_power = torch.mean(z ** 2).item()
    sqnr_scalar = 10.0 * np.log10(signal_power / mse_scalar)
    sqnr_e8 = 10.0 * np.log10(signal_power / mse_e8)
    mse_reduction = (1.0 - mse_e8 / mse_scalar) * 100.0

    print(f"Scalar Z^8 Quantization  -> MSE: {mse_scalar:.5f} | SQNR: {sqnr_scalar:.2f} dB")
    print(f"E8 Lattice Quantization  -> MSE: {mse_e8:.5f} | SQNR: {sqnr_e8:.2f} dB")
    print(f"E8 Gain at Same Bitrate  -> MSE Reduced by {mse_reduction:.2f}% (+{sqnr_e8 - sqnr_scalar:.2f} dB)\n")


def benchmark_4_pytorch_plugin_e2e():
    print("=" * 80)
    print("BENCHMARK 4: End-to-End PyTorch Drop-In Plugin Forward/Backward & SE(3) Check")
    print("=" * 80)
    torch.manual_seed(0)
    plugin = SpatialWorldModelPlugin(d_model=128, num_periods=8, use_e8_quantizer=True)

    batch_size = 16
    coords = torch.randn(batch_size, 3) * 8.0
    rot_quat = torch.randn(batch_size, 4)
    rot_quat = rot_quat / torch.norm(rot_quat, dim=-1, keepdim=True)

    dq = from_rot_trans(rot_quat, coords)
    q_rec, t_rec = to_rot_trans(dq)
    dq_trans_err = torch.max(torch.abs(t_rec - coords)).item()

    out = plugin(coords, rot_quat)
    loss = out["spatial_token"].pow(2).mean() + out["vq_loss"] + out["phase_recon_loss"]
    loss.backward()

    grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in plugin.parameters() if p.requires_grad)

    noisy_phases = out["raw_phases"] + torch.randn_like(out["raw_phases"]) * 0.03
    reloc = plugin.relocalize(noisy_phases, x_prior=coords + torch.randn_like(coords) * 4.0)
    reloc_err = torch.norm(reloc["x_hat"] - coords, dim=-1).mean().item()

    print(f"Spatial Token Output Shape : {tuple(out['spatial_token'].shape)}")
    print(f"SE(3) Dual-Quat Round-Trip : max translation error = {dq_trans_err:.2e} m")
    print(f"PyTorch Autograd & STE     : {'PASS (all gradients finite)' if grad_ok else 'FAIL'}")
    print(f"Batch Relocalization Error : mean 3D error = {reloc_err:.4f} m (from ~4m drifted prior)")
    print(f"Mean Null-Space Residual   : {reloc['null_residual'].mean().item():.4f} m\n")


if __name__ == "__main__":
    benchmark_1_long_horizon_drift()
    benchmark_2_noise_and_hallucination()
    benchmark_3_e8_vs_scalar()
    benchmark_4_pytorch_plugin_e2e()
