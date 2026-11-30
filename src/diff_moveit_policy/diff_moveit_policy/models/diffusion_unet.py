import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embedding for diffusion timestep t."""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class Conv1dBlock(nn.Module):
    """1D Convolution block with GroupNorm and Mish activation."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(8, out_channels),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock1D(nn.Module):
    """Residual block with FiLM conditioning along the trajectory horizon."""
    def __init__(self, in_channels: int, out_channels: int, cond_dim: int, kernel_size: int = 5):
        super().__init__()
        self.conv1 = Conv1dBlock(in_channels, out_channels, kernel_size)
        self.conv2 = Conv1dBlock(out_channels, out_channels, kernel_size)

        # FiLM projection: scale and shift
        self.cond_proj = nn.Linear(cond_dim, out_channels * 2)

        if in_channels != out_channels:
            self.residual_conv = nn.Conv1d(in_channels, out_channels, 1)
        else:
            self.residual_conv = nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        x: (B, in_channels, Horizon)
        cond: (B, cond_dim)
        """
        h = self.conv1(x)
        # FiLM modulation
        scale_shift = self.cond_proj(cond).unsqueeze(-1)  # (B, out_channels * 2, 1)
        scale, shift = scale_shift.chunk(2, dim=1)
        h = h * (scale + 1.0) + shift
        h = self.conv2(h)
        return h + self.residual_conv(x)


class DiffusionTrajectoryUNet(nn.Module):
    """
    1D Temporal U-Net for Action-Chunk Trajectory Diffusion.
    Predicts noise epsilon_theta(a_t, t, condition) for a_t in R^(B, Action_Dim, Horizon).
    """
    def __init__(
        self,
        action_dim: int = 7,
        horizon: int = 24,
        obs_dim: int = 128,  # Visual embedding (e.g. 64) + proprioception (14)
        hidden_dims: list = None
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 128, 256]

        self.action_dim = action_dim
        self.horizon = horizon

        # Timestep embedding
        time_dim = 64
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.Mish(),
            nn.Linear(time_dim * 2, time_dim),
        )

        cond_dim = time_dim + obs_dim

        # Encoder blocks
        self.in_conv = nn.Conv1d(action_dim, hidden_dims[0], kernel_size=3, padding=1)
        self.down1 = ResidualBlock1D(hidden_dims[0], hidden_dims[1], cond_dim)
        self.pool1 = nn.AvgPool1d(2)

        self.mid = ResidualBlock1D(hidden_dims[1], hidden_dims[2], cond_dim)

        # Decoder blocks
        self.up1 = nn.Upsample(scale_factor=2, mode='linear', align_corners=False)
        self.up_conv1 = ResidualBlock1D(hidden_dims[2] + hidden_dims[1], hidden_dims[0], cond_dim)

        self.out_conv = nn.Sequential(
            Conv1dBlock(hidden_dims[0], hidden_dims[0]),
            nn.Conv1d(hidden_dims[0], action_dim, kernel_size=1)
        )

    def forward(self, a_t: torch.Tensor, t: torch.Tensor, obs_cond: torch.Tensor) -> torch.Tensor:
        """
        a_t: (B, action_dim, horizon)
        t: (B,)
        obs_cond: (B, obs_dim)
        """
        t_emb = self.time_mlp(t)
        cond = torch.cat([t_emb, obs_cond], dim=-1)

        # Forward U-Net
        h0 = self.in_conv(a_t)
        h1 = self.down1(h0, cond)
        h1_pooled = self.pool1(h1)

        mid = self.mid(h1_pooled, cond)

        up = self.up1(mid)
        # Match shapes if pooling left off-by-one
        if up.shape[-1] != h1.shape[-1]:
            up = F.interpolate(up, size=h1.shape[-1], mode='linear', align_corners=False)
        up = torch.cat([up, h1], dim=1)
        h_dec = self.up_conv1(up, cond)

        if h_dec.shape[-1] != a_t.shape[-1]:
            h_dec = F.interpolate(h_dec, size=a_t.shape[-1], mode='linear', align_corners=False)

        pred_noise = self.out_conv(h_dec)
        return pred_noise


class DDIMSampler:
    """Fast Denoising Diffusion Implicit Models (DDIM) inference sampler."""
    def __init__(self, model: nn.Module, num_timesteps: int = 100, ddim_steps: int = 16):
        self.model = model
        self.num_timesteps = num_timesteps
        self.ddim_steps = ddim_steps

        # Linear beta schedule
        betas = torch.linspace(1e-4, 0.02, num_timesteps)
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)
        self._cached_device = None
        self._step_indices = None
        self._sqrt_ac = None
        self._sqrt_1mac = None

    @torch.inference_mode()
    def sample(self, obs_cond: torch.Tensor, shape: tuple, device: torch.device) -> torch.Tensor:
        """
        Samples an action chunk in ddim_steps steps.
        """
        B = obs_cond.shape[0]
        a_t = torch.randn(shape, device=device)

        if self._cached_device != device:
            ac = self.alphas_cumprod.to(device)
            self._sqrt_ac = torch.sqrt(ac)
            self._sqrt_1mac = torch.sqrt(1.0 - ac)
            self._step_indices = torch.linspace(self.num_timesteps - 1, 0, self.ddim_steps, device=device).long()
            self._cached_device = device

        step_indices = self._step_indices
        for i in range(len(step_indices) - 1):
            cur_step = step_indices[i]
            next_step = step_indices[i + 1]

            t_batch = cur_step.expand(B)
            pred_noise = self.model(a_t, t_batch, obs_cond)

            pred_a0 = (a_t - self._sqrt_1mac[cur_step] * pred_noise) / self._sqrt_ac[cur_step]
            dir_xt = self._sqrt_1mac[next_step] * pred_noise
            a_t = self._sqrt_ac[next_step] * pred_a0 + dir_xt

        return a_t
