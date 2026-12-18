"""Classical analytical and Finite Difference Method (FDM) reference solvers."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded


def heat_analytical_solution(
    x: np.ndarray,
    t: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Exact closed-form solution for 1D Heat Equation with u(x, 0) = sin(pi * x), u(0, t) = u(1, t) = 0."""
    X, T = np.meshgrid(x, t)
    return np.exp(-alpha * (np.pi ** 2) * T) * np.sin(np.pi * X)


def solve_heat_crank_nicolson(
    alpha: float,
    nx: int = 101,
    nt: int = 101,
    x_bounds: tuple[float, float] = (0.0, 1.0),
    t_bounds: tuple[float, float] = (0.0, 1.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unconditionally stable 2nd-order Crank-Nicolson FDM solver for 1D Heat Equation."""
    x = np.linspace(x_bounds[0], x_bounds[1], nx)
    t = np.linspace(t_bounds[0], t_bounds[1], nt)
    dx = x[1] - x[0]
    dt = t[1] - t[0]

    r = alpha * dt / (2.0 * dx * dx)
    n_int = nx - 2

    u = np.zeros((nt, nx), dtype=np.float64)
    u[0, :] = np.sin(np.pi * x)
    u[0, 0] = 0.0
    u[0, -1] = 0.0

    ab = np.zeros((3, n_int), dtype=np.float64)
    ab[0, 1:] = -r
    ab[1, :] = 1.0 + 2.0 * r
    ab[2, :-1] = -r

    for n in range(nt - 1):
        u_int = u[n, 1:-1]
        rhs = (1.0 - 2.0 * r) * u_int + r * u[n, :-2] + r * u[n, 2:]
        u[n + 1, 1:-1] = solve_banded((1, 1), ab, rhs)

    return x, t, u


def solve_burgers_fdm(
    nu: float,
    nx: int = 256,
    nt: int = 101,
    x_bounds: tuple[float, float] = (-1.0, 1.0),
    t_bounds: tuple[float, float] = (0.0, 1.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stable semi-implicit IMEX FDM solver for 1D Viscous Burgers' Equation."""
    x = np.linspace(x_bounds[0], x_bounds[1], nx)
    t_out = np.linspace(t_bounds[0], t_bounds[1], nt)
    dx = x[1] - x[0]
    dt_out = t_out[1] - t_out[0]

    max_u = 1.0
    dt_cfl = 0.35 * dx / max_u
    n_sub = max(1, int(np.ceil(dt_out / dt_cfl)))
    dt = dt_out / n_sub

    r = nu * dt / (2.0 * dx * dx)
    n_int = nx - 2

    ab = np.zeros((3, n_int), dtype=np.float64)
    ab[0, 1:] = -r
    ab[1, :] = 1.0 + 2.0 * r
    ab[2, :-1] = -r

    u_curr = -np.sin(np.pi * x)
    u_curr[0] = 0.0
    u_curr[-1] = 0.0

    u_hist = np.zeros((nt, nx), dtype=np.float64)
    u_hist[0, :] = u_curr

    for step in range(1, nt):
        for _ in range(n_sub):
            f = 0.5 * (u_curr ** 2)
            alpha_lf = np.maximum(np.abs(u_curr[:-1]), np.abs(u_curr[1:]))
            flux_half = 0.5 * (f[:-1] + f[1:]) - 0.5 * alpha_lf * (u_curr[1:] - u_curr[:-1])
            adv = -(dt / dx) * (flux_half[1:] - flux_half[:-1])

            diff_rhs = (1.0 - 2.0 * r) * u_curr[1:-1] + r * u_curr[:-2] + r * u_curr[2:]
            rhs = diff_rhs + adv

            u_next = np.zeros_like(u_curr)
            u_next[1:-1] = solve_banded((1, 1), ab, rhs)
            u_curr = u_next
        u_hist[step, :] = u_curr

    return x, t_out, u_hist


def compute_error_metrics(u_pred: np.ndarray, u_ref: np.ndarray) -> dict[str, float]:
    """Compute standard scientific ML accuracy metrics between predicted and reference fields."""
    diff = u_pred - u_ref
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(u_ref) + 1e-12))
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    max_err = float(np.max(np.abs(diff)))
    return {
        "relative_l2_error": rel_l2,
        "relative_l2_percent": rel_l2 * 100.0,
        "mae": mae,
        "rmse": rmse,
        "max_abs_error": max_err,
    }
