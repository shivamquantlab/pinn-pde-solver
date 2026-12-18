"""Neural network architectures for Parametric Physics-Informed Neural Networks."""

from __future__ import annotations

import math
import torch
import torch.nn as nn


class FourierFeatureMapping(nn.Module):
    """Random Fourier feature projection to mitigate spectral bias in MLPs."""

    def __init__(self, in_features: int, mapping_size: int = 32, scale: float = 1.0) -> None:
        super().__init__()
        self.register_buffer("B", torch.randn(in_features, mapping_size) * scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * math.pi * (x @ self.B)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class ParametricPINN(nn.Module):
    """Fully connected MLP with Tanh activations for solving parametric 1D PDEs.

    Inputs:
        x: Spatial coordinate tensor of shape (N, 1)
        t: Temporal coordinate tensor of shape (N, 1)
        param: Physical PDE parameter tensor of shape (N, 1), e.g., diffusivity alpha or viscosity nu

    Output:
        u_hat: Predicted scalar field u(x, t; param) of shape (N, 1)
    """

    def __init__(
        self,
        hidden_layers: int = 4,
        hidden_dim: int = 64,
        x_bounds: tuple[float, float] = (0.0, 1.0),
        t_bounds: tuple[float, float] = (0.0, 1.0),
        param_bounds: tuple[float, float] = (0.01, 0.25),
        use_fourier: bool = False,
        fourier_features: int = 32,
        fourier_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.use_fourier = use_fourier

        self.register_buffer("lb", torch.tensor([[x_bounds[0], t_bounds[0], param_bounds[0]]], dtype=torch.float32))
        self.register_buffer("ub", torch.tensor([[x_bounds[1], t_bounds[1], param_bounds[1]]], dtype=torch.float32))

        if use_fourier:
            self.fourier = FourierFeatureMapping(3, mapping_size=fourier_features, scale=fourier_scale)
            in_dim = 2 * fourier_features
        else:
            self.fourier = None
            in_dim = 3

        layers: list[nn.Module] = []
        dims = [in_dim] + [hidden_dim] * hidden_layers + [1]
        for idx in range(len(dims) - 1):
            linear = nn.Linear(dims[idx], dims[idx + 1])
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            if idx < len(dims) - 2:
                layers.append(nn.Tanh())

        self.net = nn.Sequential(*layers)

    def normalize(self, inputs: torch.Tensor) -> torch.Tensor:
        """Scale inputs linearly to [-1, 1] for stable Tanh gradients."""
        span = torch.clamp(self.ub - self.lb, min=1e-8)
        return 2.0 * (inputs - self.lb) / span - 1.0

    def forward(self, x: torch.Tensor, t: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x, t, param], dim=-1)
        inp_norm = self.normalize(inp)
        if self.fourier is not None:
            inp_norm = self.fourier(inp_norm)
        return self.net(inp_norm)
