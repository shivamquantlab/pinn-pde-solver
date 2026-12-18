"""Parametric Physics-Informed Neural Network (PINN) PDE Solver package."""

from .models import ParametricPINN, FourierFeatureMapping
from .physics import heat_pde_residual, burgers_pde_residual
from .fdm_baseline import (
    heat_analytical_solution,
    solve_heat_crank_nicolson,
    solve_burgers_fdm,
    compute_error_metrics,
)
