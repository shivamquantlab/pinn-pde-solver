"""Physics-informed PDE residuals and collocation sampling utilities."""

from __future__ import annotations

import torch


def _grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Compute exact partial derivative via PyTorch reverse-mode autograd."""
    return torch.autograd.grad(
        outputs=outputs,
        inputs=inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
    )[0]


def heat_pde_residual(
    model: torch.nn.Module,
    x: torch.Tensor,
    t: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Residual for the 1D Heat Diffusion Equation: u_t - alpha * u_xx = 0."""
    x_req = x.clone().detach().requires_grad_(True)
    t_req = t.clone().detach().requires_grad_(True)
    u = model(x_req, t_req, alpha)
    u_t = _grad(u, t_req)
    u_x = _grad(u, x_req)
    u_xx = _grad(u_x, x_req)
    return u_t - alpha * u_xx


def burgers_pde_residual(
    model: torch.nn.Module,
    x: torch.Tensor,
    t: torch.Tensor,
    nu: torch.Tensor,
) -> torch.Tensor:
    """Residual for the 1D Viscous Burgers' Equation: u_t + u * u_x - nu * u_xx = 0."""
    x_req = x.clone().detach().requires_grad_(True)
    t_req = t.clone().detach().requires_grad_(True)
    u = model(x_req, t_req, nu)
    u_t = _grad(u, t_req)
    u_x = _grad(u, x_req)
    u_xx = _grad(u_x, x_req)
    return u_t + u * u_x - nu * u_xx


def sample_domain_points(
    n_colloc: int,
    n_ic: int,
    n_bc: int,
    x_bounds: tuple[float, float],
    t_bounds: tuple[float, float],
    param_range: tuple[float, float],
    pde_type: str = "heat",
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Generate quasi-random (Sobol) collocation, initial, and boundary training sets."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    sobol = torch.quasirandom.SobolEngine(dimension=3, scramble=True, seed=seed)

    pts = sobol.draw(n_colloc)
    x_col = x_bounds[0] + (x_bounds[1] - x_bounds[0]) * pts[:, 0:1]
    t_col = t_bounds[0] + (t_bounds[1] - t_bounds[0]) * pts[:, 1:2]
    p_col = param_range[0] + (param_range[1] - param_range[0]) * pts[:, 2:3]

    x_ic = x_bounds[0] + (x_bounds[1] - x_bounds[0]) * torch.rand((n_ic, 1), generator=gen)
    t_ic = torch.full((n_ic, 1), t_bounds[0], dtype=torch.float32)
    p_ic = param_range[0] + (param_range[1] - param_range[0]) * torch.rand((n_ic, 1), generator=gen)

    if pde_type == "heat":
        u_ic = torch.sin(torch.pi * x_ic)
    elif pde_type == "burgers":
        u_ic = -torch.sin(torch.pi * x_ic)
    else:
        raise ValueError(f"Unsupported pde_type: {pde_type}. Choose 'heat' or 'burgers'.")

    n_half = n_bc // 2
    t_bc_left = t_bounds[0] + (t_bounds[1] - t_bounds[0]) * torch.rand((n_half, 1), generator=gen)
    t_bc_right = t_bounds[0] + (t_bounds[1] - t_bounds[0]) * torch.rand((n_bc - n_half, 1), generator=gen)
    x_bc = torch.cat(
        [
            torch.full((n_half, 1), x_bounds[0], dtype=torch.float32),
            torch.full((n_bc - n_half, 1), x_bounds[1], dtype=torch.float32),
        ],
        dim=0,
    )
    t_bc = torch.cat([t_bc_left, t_bc_right], dim=0)
    p_bc = param_range[0] + (param_range[1] - param_range[0]) * torch.rand((n_bc, 1), generator=gen)
    u_bc = torch.zeros((n_bc, 1), dtype=torch.float32)

    return {
        "x_col": x_col.to(device),
        "t_col": t_col.to(device),
        "p_col": p_col.to(device),
        "x_ic": x_ic.to(device),
        "t_ic": t_ic.to(device),
        "p_ic": p_ic.to(device),
        "u_ic": u_ic.to(device),
        "x_bc": x_bc.to(device),
        "t_bc": t_bc.to(device),
        "p_bc": p_bc.to(device),
        "u_bc": u_bc.to(device),
    }
