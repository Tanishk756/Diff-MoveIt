import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialSoftmax(nn.Module):
    """Differentiable 2D Spatial Softmax extracting keypoint coordinates from feature maps."""
    def __init__(self):
        super().__init__()

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B, C, H, W = feat.shape
        pos_x = torch.linspace(-1.0, 1.0, W, device=feat.device).view(1, 1, 1, W)
        pos_y = torch.linspace(-1.0, 1.0, H, device=feat.device).view(1, 1, H, 1)
        probs = F.softmax(feat.view(B, C, -1), dim=-1).view(B, C, H, W)
        exp_x = (probs * pos_x).sum(dim=(-2, -1))
        exp_y = (probs * pos_y).sum(dim=(-2, -1))
        return torch.cat([exp_x, exp_y], dim=-1)  # (B, 2*C)


class VisualFeatureEncoder(nn.Module):
    """
    Lightweight RGB-D Spatial-Softmax Vision Backbone for 30 Hz closed-loop inference.
    Maps (B, C_in, H, W) camera frames -> (B, out_dim) spatial feature embedding.
    """
    def __init__(self, in_channels: int = 3, out_dim: int = 64):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 32),
            nn.Mish(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.Mish(),
            nn.Conv2d(64, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.Mish(),
        )
        self.spatial_softmax = SpatialSoftmax()
        self.proj = nn.Sequential(
            nn.Linear(64, out_dim),
            nn.LayerNorm(out_dim),
            nn.Mish(),
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(img)
        kp = self.spatial_softmax(feat)
        return self.proj(kp)
