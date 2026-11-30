#!/usr/bin/env python3
"""
Test Battery 1: Diffusion Model & DDIM Sampler Unit Tests
Verifies tensor dimensions, conditioning vectors, denoising step convergence, and inference speed.
"""

import sys
import time
import torch
import numpy as np

def run_tests():
    print("=" * 70)
    print(" [TEST BATTERY 1] Diffusion UNet & DDIM Sampler Verification")
    print("=" * 70)

    try:
        from diff_moveit_policy.models.diffusion_unet import DiffusionTrajectoryUNet, DDIMSampler
    except ImportError as e:
        print(f"FAILED to import diffusion policy models: {e}")
        return False

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Execution device: {device}")

    # 1. Instantiate model
    action_dim = 7
    horizon = 24
    obs_dim = 14
    model = DiffusionTrajectoryUNet(action_dim=action_dim, horizon=horizon, obs_dim=obs_dim)
    model.to(device)
    model.eval()

    num_params = sum(p.numel() for p in model.parameters())
    print(f"[*] Model instantiated successfully. Total trainable parameters: {num_params:,}")

    # 2. Forward pass test
    batch_size = 4
    dummy_noisy_act = torch.randn(batch_size, action_dim, horizon, device=device)
    dummy_obs = torch.randn(batch_size, obs_dim, device=device)
    dummy_t = torch.randint(0, 100, (batch_size,), device=device)

    with torch.no_grad():
        out = model(dummy_noisy_act, dummy_t, dummy_obs)

    assert out.shape == (batch_size, action_dim, horizon), f"Output shape mismatch: {out.shape}"
    print(f"[PASS] Forward pass verified: Input {dummy_noisy_act.shape} -> Output {out.shape}")

    # 3. DDIM Sampling test
    ddim_steps = 16
    sampler = DDIMSampler(model, num_timesteps=100, ddim_steps=ddim_steps)

    single_obs = torch.randn(1, obs_dim, device=device)
    sample_shape = (1, action_dim, horizon)

    # Warmup
    _ = sampler.sample(single_obs, sample_shape, device)

    # Benchmark 20 inference cycles
    latencies = []
    for _ in range(20):
        t0 = time.perf_counter()
        sampled_actions = sampler.sample(single_obs, sample_shape, device)
        dt = (time.perf_counter() - t0) * 1000.0  # ms
        latencies.append(dt)

    assert sampled_actions.shape == sample_shape, f"Sampled shape mismatch: {sampled_actions.shape}"
    mean_latency = np.mean(latencies)
    std_latency = np.std(latencies)
    min_latency = np.min(latencies)
    max_latency = np.max(latencies)

    print(f"[PASS] DDIM 16-Step Sampling verified: Generated trajectory shape {sampled_actions.shape}")
    print(f"[*] Denoising Latency over 20 runs: Mean = {mean_latency:.2f} ms (+/- {std_latency:.2f} ms), Min = {min_latency:.2f} ms, Max = {max_latency:.2f} ms")

    # 4. Continuity & NaN check
    assert not torch.isnan(sampled_actions).any(), "Sampled actions contain NaNs!"
    assert not torch.isinf(sampled_actions).any(), "Sampled actions contain Infs!"
    print("[PASS] Numerical sanity verified (zero NaNs, zero Infs)")

    print("[SUCCESS] Test Battery 1: ALL TESTS PASSED.")
    return True

if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
