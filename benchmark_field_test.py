"""
Full Two-Stage Field Test & Ablation Study for modlattice3d (v0.2).

Stage 1:
  End-to-end PyTorch training (200 epochs) of SpatialWorldModelPlugin on 3D poses,
  followed by real trained 128D latent token quantization comparison (E8 vs Scalar Z^8).

Stage 2:
  600-step (~471m) GPS-denied multi-floor 3D navigation ablation study under:
    - Persistent odometry bias + random walk drift
    - Sudden 15.53m visual blackout / kidnapped-robot jump at Step 300
    - 12 injected out-of-manifold geometric hallucination frames
  Compares 5 configurations:
    1. Uncorrected Autoregressive Rollout
    2. Naive Modular Decoding (No LLL, No Gate)
    3. LLL-Babai (No Hallucination Gate)
    4. modlattice3d Single-Gate (LLL + Sphere + Null-Space Gate only)
    5. modlattice3d Dual-Gate (LLL + Sphere + Null-Space + Kinematic Jump Bound)
"""

import time
import numpy as np
import torch

from modlattice3d import (
    SpatialWorldModelPlugin,
    decode_e8,
    from_rot_trans,
)


def run_field_test():
    np.random.seed(2026)
    torch.manual_seed(2026)

    print("=" * 88)
    print("STAGE 1: End-to-End PyTorch Plugin Training & Real Trained 128D Latent E8 Quantization")
    print("=" * 88)

    plugin = SpatialWorldModelPlugin(
        d_model=128,
        num_periods=8,
        min_wavelength=4.7,
        max_wavelength=23.3,
        use_e8_quantizer=True,
        e8_step_size=0.35,
        obs_sigma=0.18,
        prior_sigma=14.0,
        max_kinematic_jump=25.0,
    )

    n_train = 2048
    train_coords = torch.empty(n_train, 3).uniform_(-35.0, 35.0)
    train_coords[:, 2] = torch.empty(n_train).uniform_(0.0, 18.0)
    train_quats = torch.randn(n_train, 4)
    train_quats = train_quats / torch.norm(train_quats, dim=-1, keepdim=True)

    optimizer = torch.optim.Adam(plugin.parameters(), lr=3e-3)
    t_start = time.perf_counter()

    for epoch in range(1, 201):
        idx = torch.randint(0, n_train, (128,))
        out = plugin(train_coords[idx], train_quats[idx])
        loss = out["phase_recon_loss"] + 0.1 * out["vq_loss"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch in [1, 50, 100, 150, 200]:
            print(
                f"  Epoch {epoch:3d} | Total Loss: {loss.item():.5f} | "
                f"Phase Recon MSE: {out['phase_recon_loss'].item():.5f} | "
                f"Learned E8 Step: {plugin.quantizer.step_size.item():.4f}"
            )

    train_time = time.perf_counter() - t_start
    num_params = sum(p.numel() for p in plugin.parameters() if p.requires_grad)

    with torch.no_grad():
        dq_eval = from_rot_trans(train_quats[:512], train_coords[:512])
        raw_ph_eval = plugin.grid_encoder.encode_raw(train_coords[:512])
        z_latent = plugin.fusion(torch.cat([raw_ph_eval, dq_eval], dim=-1))
        step = plugin.quantizer.step_size.item()
        z_blocks = (z_latent / step).reshape(-1, 8)
        q_scalar = torch.round(z_blocks) * step
        q_e8 = decode_e8(z_blocks) * step
        z_flat = z_latent.reshape(-1, 8)
        mse_scalar = torch.mean((z_flat - q_scalar) ** 2).item()
        mse_e8 = torch.mean((z_flat - q_e8) ** 2).item()
        sig_pow = torch.mean(z_flat ** 2).item()
        sqnr_s = 10.0 * np.log10(sig_pow / mse_scalar)
        sqnr_e8 = 10.0 * np.log10(sig_pow / mse_e8)
        e8_gain_pct = (1.0 - mse_e8 / mse_scalar) * 100.0

    print(f"  Training Time: {train_time:.2f} s | Trainable Params: {num_params:,}")
    print(f"  Scalar Z^8 Quantization -> MSE: {mse_scalar:.6f} | SQNR: {sqnr_s:.2f} dB")
    print(f"  E8 Lattice Quantization -> MSE: {mse_e8:.6f} | SQNR: {sqnr_e8:.2f} dB")
    print(f"  E8 Gain (Same Bitrate)  -> MSE Reduced by {e8_gain_pct:.2f}% (+{sqnr_e8 - sqnr_s:.2f} dB)\n")

    print("=" * 88)
    print("STAGE 2: 600-Step GPS-Denied Multi-Floor 3D Field Test & Ablation Study")
    print("=" * 88)

    steps = 600
    t = np.linspace(0, 6 * np.pi, steps)
    x_true = np.stack([
        28.0 * np.sin(t) + 8.0 * np.cos(2.0 * t),
        26.0 * np.cos(0.75 * t) - 6.0 * np.sin(1.5 * t),
        8.5 + 7.5 * np.sin(0.5 * t - np.pi / 2),
    ], axis=-1)
    path_len = float(np.sum(np.linalg.norm(np.diff(x_true, axis=0), axis=-1)))

    deltas_true = np.diff(x_true, axis=0, prepend=x_true[:1])
    odom_noise = np.random.normal(loc=[0.055, -0.045, 0.018], scale=0.14, size=deltas_true.shape)
    odom_noise[0] = 0.0

    blackout_step = 300
    blackout_jump = np.array([10.5, -9.2, 6.8])  # 15.53m sudden jump

    reloc_steps = list(range(10, steps, 10))
    hallucination_steps = set(np.random.choice(reloc_steps, size=12, replace=False))
    if blackout_step in hallucination_steps:
        hallucination_steps.remove(blackout_step)
        hallucination_steps.add(320)

    H_np = plugin.grid_encoder.H.numpy()
    lam_np = plugin.grid_encoder.wavelengths.numpy()
    K = plugin.num_periods
    obs_sigma = 0.18

    # Calibrate Dual-Gate using built-in API
    hallu_threshold = plugin.calibrate_dual_gate(
        obs_sigma=obs_sigma,
        percentile=99.0,
        max_kinematic_jump=25.0,
        num_samples=300,
    )

    print(f"  Path Length: {path_len:.1f} m ({steps} steps) | Blackout Jump @ Step {blackout_step}: {np.linalg.norm(blackout_jump):.2f} m")
    print(f"  Injected Hallucinations: {len(hallucination_steps)} frames | Calibrated Null Threshold (99%): {hallu_threshold:.3f} m | Kinematic Bound: 25.0 m\n")

    traj_uncorr = np.zeros_like(x_true); traj_uncorr[0] = x_true[0]
    traj_naive  = np.zeros_like(x_true); traj_naive[0]  = x_true[0]
    traj_babai  = np.zeros_like(x_true); traj_babai[0]  = x_true[0]
    traj_single = np.zeros_like(x_true); traj_single[0] = x_true[0]
    traj_dual   = np.zeros_like(x_true); traj_dual[0]   = x_true[0]

    tp_s = fp_s = fn_s = tn_s = 0
    tp_d = fp_d = fn_d = tn_d = 0
    latencies_ms = []
    se3_ortho_errs = []
    blackout_pre = blackout_post = 0.0
    curr_rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

    for i in range(1, steps):
        step_delta = deltas_true[i] + odom_noise[i]
        if i == blackout_step:
            step_delta = step_delta + blackout_jump

        traj_uncorr[i] = traj_uncorr[i - 1] + step_delta
        p_naive  = traj_naive[i - 1]  + step_delta
        p_babai  = traj_babai[i - 1]  + step_delta
        p_single = traj_single[i - 1] + step_delta
        p_dual   = traj_dual[i - 1]   + step_delta

        if i % 10 == 0:
            is_hallu = i in hallucination_steps
            if is_hallu:
                r_obs = np.random.uniform(0.0, lam_np)
            else:
                noisy_proj = H_np @ x_true[i] + np.random.normal(0.0, obs_sigma, size=K)
                r_obs = np.mod(noisy_proj, lam_np)

            # 2. Naive (No LLL, No Gate)
            traj_naive[i] = plugin.relocalizer.relocalize_single(
                r_obs, x_prior=p_naive, method="naive", apply_dual_gate=False
            )["x_hat"]

            # 3. LLL-Babai (No Gate)
            traj_babai[i] = plugin.relocalizer.relocalize_single(
                r_obs, x_prior=p_babai, method="babai", apply_dual_gate=False
            )["x_hat"]

            # 4. Single-Gate (Null-Space only)
            out_s = plugin.relocalizer.relocalize_single(
                r_obs, x_prior=p_single, method="sphere", apply_dual_gate=True, max_kinematic_jump=1e9
            )
            traj_single[i] = out_s["x_safe"]
            if is_hallu:
                if not out_s["accepted"]: tp_s += 1
                else: fn_s += 1
            else:
                if not out_s["accepted"]: fp_s += 1
                else: tn_s += 1

            # 5. Dual-Gate (Null-Space + Kinematic Jump Bound) + SE(3) Dual Quaternion
            t0 = time.perf_counter()
            out_d = plugin.relocalizer.relocalize_single(
                r_obs, x_prior=p_dual, method="sphere", apply_dual_gate=True
            )
            dq = from_rot_trans(curr_rot, torch.from_numpy(out_d["x_safe"].astype(np.float32)).unsqueeze(0))
            se3_ortho_errs.append(float(torch.abs(torch.sum(dq[:, :4] * dq[:, 4:])).item()))
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            if i == blackout_step:
                blackout_pre = float(np.linalg.norm(p_dual - x_true[i]))
                blackout_post = float(np.linalg.norm(out_d["x_safe"] - x_true[i]))

            traj_dual[i] = out_d["x_safe"]
            if is_hallu:
                if not out_d["accepted"]: tp_d += 1
                else: fn_d += 1
            else:
                if not out_d["accepted"]: fp_d += 1
                else: tn_d += 1
        else:
            traj_naive[i]  = p_naive
            traj_babai[i]  = p_babai
            traj_single[i] = p_single
            traj_dual[i]   = p_dual

    def metrics(traj):
        err = np.linalg.norm(traj - x_true, axis=-1)
        return (
            float(np.sqrt(np.mean(err ** 2))),
            float(np.mean(err)),
            float(np.median(err)),
            float(np.max(err)),
            float(err[-1]),
        )

    rows = [
        ("1. Uncorrected Rollout", *metrics(traj_uncorr)),
        ("2. Naive Decoding (No LLL)", *metrics(traj_naive)),
        ("3. LLL-Babai (No Gate)", *metrics(traj_babai)),
        ("4. modlattice3d (Single-Gate)", *metrics(traj_single)),
        ("5. modlattice3d (Dual-Gate v0.2)", *metrics(traj_dual)),
    ]

    print(f"{'Configuration':<34} | {'RMSE (m)':<9} | {'Mean (m)':<9} | {'Median (m)':<10} | {'Max (m)':<9} | {'Final (m)':<9}")
    print("-" * 94)
    for name, rmse, mean, med, mx, fin in rows:
        print(f"{name:<34} | {rmse:>9.3f} | {mean:>9.3f} | {med:>10.3f} | {mx:>9.3f} | {fin:>9.3f}")

    print("\n[Key Field-Test Highlights]")
    print(f"  Blackout Recovery (Step {blackout_step}) : {blackout_pre:.2f} m drifted prior -> {blackout_post:.3f} m in 1 frame")
    print(f"  Single-Gate Hallucination    : Recall {tp_s}/{tp_s+fn_s} ({100*tp_s/(tp_s+fn_s):.1f}%), FPR {fp_s}/{tn_s+fp_s} ({100*fp_s/(tn_s+fp_s):.1f}%)")
    print(f"  Dual-Gate Hallucination v0.2 : Recall {tp_d}/{tp_d+fn_d} ({100*tp_d/(tp_d+fn_d):.1f}%), FPR {fp_d}/{tn_d+fp_d} ({100*fp_d/(tn_d+fp_d):.1f}%)")
    print(f"  SE(3) Dual-Quat Max Ortho Err: {max(se3_ortho_errs):.2e}")
    print(f"  CPU Latency (Dual-Gate+SE3)  : Mean {np.mean(latencies_ms):.2f} ms | P95 {np.percentile(latencies_ms, 95):.2f} ms ({1000/np.mean(latencies_ms):.0f} Hz)")


if __name__ == "__main__":
    run_field_test()
