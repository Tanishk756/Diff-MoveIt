#!/usr/bin/env python3
"""
End-to-End Training of VisualFeatureEncoder (64-dim) + DiffusionTrajectoryUNet (obs_dim=81)
on MuJoCo wrist_cam RGB images + [q, q_dot, target_xyz] using CUDA.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from diff_moveit_policy.models.diffusion_unet import DiffusionTrajectoryUNet
from diff_moveit_policy.models.vision_encoder import VisualFeatureEncoder
from diff_moveit_policy.dataset.collect_demonstrations import generate_demonstrations


def train_policy(epochs=45, batch_size=256, lr=1.5e-3):
    ckpt_dir = "/mnt/c/Users/droni/Desktop/robot/src/diff_moveit_policy/checkpoints"
    demo_path = os.path.join(ckpt_dir, "demos.npz")
    ckpt_path = os.path.join(ckpt_dir, "diff_moveit_policy.pt")

    if os.path.exists(demo_path):
        data = np.load(demo_path)
        obs_np, img_np, act_np = data["obs"], data["images"], data["actions"]
    else:
        obs_np, img_np, act_np = generate_demonstrations(out_path=demo_path)

    n_train = int(0.9 * len(obs_np))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training End-to-End Visual + Goal Diffusion Policy on {device} ({n_train} samples)...")

    obs_t = torch.from_numpy(obs_np[:n_train])
    img_t = torch.from_numpy(img_np[:n_train]).permute(0, 3, 1, 2).float() / 255.0
    if img_t.shape[-1] != 64:
        img_t = nn.functional.interpolate(img_t, size=(64, 64), mode='bilinear', align_corners=False)
    act_t = torch.from_numpy(act_np[:n_train])

    dataset = TensorDataset(obs_t, img_t, act_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    vision_enc = VisualFeatureEncoder(in_channels=4, out_dim=64).to(device)
    unet = DiffusionTrajectoryUNet(action_dim=7, horizon=24, obs_dim=81).to(device)

    params = list(vision_enc.parameters()) + list(unet.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    num_timesteps = 50
    betas = torch.linspace(1e-4, 0.02, num_timesteps, device=device)
    alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for obs_b, img_b, act_b in loader:
            obs_b = obs_b.to(device)
            img_b = img_b.to(device)
            act_b = act_b.to(device)
            B = act_b.shape[0]

            vis_feat = vision_enc(img_b)
            cond = torch.cat([obs_b, vis_feat], dim=-1)  # (B, 81)

            t = torch.randint(0, num_timesteps, (B,), device=device).long()
            noise = torch.randn_like(act_b)
            sqrt_ab = torch.sqrt(alphas_cumprod[t])[:, None, None]
            sqrt_1mab = torch.sqrt(1.0 - alphas_cumprod[t])[:, None, None]
            noisy_act = sqrt_ab * act_b + sqrt_1mab * noise

            pred_noise = unet(noisy_act, t, cond)
            loss = nn.functional.mse_loss(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{epochs} | Visual+Diffusion MSE: {total_loss / len(loader):.5f}", flush=True)

    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save({
        "vision_encoder": vision_enc.state_dict(),
        "unet": unet.state_dict(),
        "obs_dim": 81,
    }, ckpt_path)
    print(f"Saved End-to-End Visual+Goal checkpoint to {ckpt_path} in {time.time() - t0:.2f}s")


def main():
    train_policy()


if __name__ == '__main__':
    main()
