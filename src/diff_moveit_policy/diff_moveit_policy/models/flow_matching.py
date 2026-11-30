import torch
import torch.nn as nn


class FlowMatchingSampler:
    """
    Continuous Rectified Flow / Euler-N ODE sampler for ultra-fast trajectory generation.
    Integrates dx/dt = v_theta(x_t, t, obs_cond) from t=0 (noise) to t=1 (action chunk).
    """
    def __init__(self, model: nn.Module, num_steps: int = 4):
        self.model = model
        self.num_steps = num_steps

    @torch.no_grad()
    def sample(self, obs_cond: torch.Tensor, shape: tuple, device: torch.device) -> torch.Tensor:
        x = torch.randn(shape, device=device)
        dt = 1.0 / self.num_steps
        B = shape[0]
        for step in range(self.num_steps):
            t_val = (step / self.num_steps) * 99.0
            t_tensor = torch.full((B,), t_val, device=device, dtype=torch.float32)
            v_pred = self.model(x, t_tensor, obs_cond)
            x = x + v_pred * dt
        return x
