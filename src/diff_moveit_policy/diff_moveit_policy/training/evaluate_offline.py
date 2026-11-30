#!/usr/bin/env python3
"""
Offline Validation for the End-to-End Visual + Goal-Conditioned Diffusion Policy.
"""

import os
import time
import numpy as np
import torch
from diff_moveit_policy.models.diffusion_unet import DiffusionTrajectoryUNet, DDIMSampler
from diff_moveit_policy.models.vision_encoder import VisualFeatureEncoder


def evaluate():
    ckpt_dir = "/mnt/c/Users/droni/Desktop/robot/src/diff_moveit_policy/checkpoints"
    demo_path = os.path.join(ckpt_dir, "demos.npz")
    ckpt_path = os.path.join(ckpt_dir, "diff_moveit_policy.pt")

    data = np.load(demo_path)
    obs_np, img_np, act_np = data["obs"], data["images"], data["actions"]
    val_start = int(0.9 * len(obs_np))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vision_enc = VisualFeatureEncoder(in_channels=4, out_dim=64).to(device).eval()
    unet = DiffusionTrajectoryUNet(action_dim=7, horizon=24, obs_dim=81).to(device).eval()

    ckpt = torch.load(ckpt_path, map_location=device)
    vision_enc.load_state_dict(ckpt["vision_encoder"])
    unet.load_state_dict(ckpt["unet"])
    sampler = DDIMSampler(unet, num_timesteps=50, ddim_steps=4)

    with torch.no_grad():
        b_obs = torch.from_numpy(obs_np[val_start:val_start + 128]).to(device)
        b_img = torch.from_numpy(img_np[val_start:val_start + 128]).permute(0, 3, 1, 2).float().to(device) / 255.0
        if b_img.shape[-1] != 64:
            b_img = torch.nn.functional.interpolate(b_img, size=(64, 64), mode='bilinear', align_corners=False)
        b_act = torch.from_numpy(act_np[val_start:val_start + 128]).to(device)
        cond = torch.cat([b_obs, vision_enc(b_img)], dim=-1)
        pred_act = sampler.sample(cond, b_act.shape, device)

        mse = torch.nn.functional.mse_loss(pred_act, b_act).item()
        mae = torch.nn.functional.l1_loss(pred_act, b_act).item()

        s_cond = cond[:1]
        for _ in range(5):
            _ = sampler.sample(s_cond, (1, 7, 24), device)
        if device.type == 'cuda':
            torch.cuda.synchronize()

        latencies = []
        for _ in range(30):
            ts = time.perf_counter()
            _ = sampler.sample(s_cond, (1, 7, 24), device)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - ts) * 1000.0)

    print("======================================================================")
    print(" Diff-MoveIt End-to-End Visual+Goal Policy Validation")
    print("======================================================================")
    print(f" Validation Samples:  {len(obs_np) - val_start}")
    print(f" DDIM-4 Action MSE:   {mse:.5f} (rad/s)^2")
    print(f" DDIM-4 Action MAE:   {mae:.5f} rad/s")
    print(f" Single-Sample Mean:  {np.mean(latencies):.2f} ms (Target < 25.0 ms)")
    print("======================================================================")


def main():
    evaluate()


if __name__ == '__main__':
    main()
