"""Training pipeline for Parametric PINN PDE Solver (Adam + L-BFGS two-stage optimization)."""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.fdm_baseline import (
    compute_error_metrics,
    heat_analytical_solution,
    solve_burgers_fdm,
    solve_heat_crank_nicolson,
)
from src.models import ParametricPINN
from src.physics import burgers_pde_residual, heat_pde_residual, sample_domain_points


PDE_CONFIGS: dict[str, dict[str, Any]] = {
    "heat": {
        "x_bounds": (0.0, 1.0),
        "t_bounds": (0.0, 1.0),
        "default_param": 0.1,
        "default_param_range": (0.02, 0.25),
        "param_symbol": "alpha",
        "title": "1D Heat Diffusion Equation",
    },
    "burgers": {
        "x_bounds": (-1.0, 1.0),
        "t_bounds": (0.0, 1.0),
        "default_param": 0.01 / np.pi,
        "default_param_range": (0.003, 0.03),
        "param_symbol": "nu",
        "title": "1D Viscous Burgers' Equation",
    },
}


def predict_grid(
    model: ParametricPINN,
    x: np.ndarray,
    t: np.ndarray,
    param_val: float,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, float]:
    """Evaluate trained PINN across a full 2D (t, x) grid and return (u_pred, inference_ms)."""
    model.eval()
    X, T = np.meshgrid(x, t)
    x_flat = torch.tensor(X.reshape(-1, 1), dtype=torch.float32, device=device)
    t_flat = torch.tensor(T.reshape(-1, 1), dtype=torch.float32, device=device)
    p_flat = torch.full_like(x_flat, float(param_val))

    t0 = time.perf_counter()
    with torch.no_grad():
        u_pred = model(x_flat, t_flat, p_flat).cpu().numpy().reshape(len(t), len(x))
    infer_ms = (time.perf_counter() - t0) * 1000.0
    return u_pred, infer_ms


def train_pinn(
    pde_type: str = "heat",
    param_val: float | None = None,
    parametric: bool = False,
    param_range: tuple[float, float] | None = None,
    hidden_layers: int = 4,
    hidden_dim: int = 64,
    use_fourier: bool = False,
    n_colloc: int = 4000,
    n_ic: int = 400,
    n_bc: int = 400,
    epochs_adam: int = 1500,
    epochs_lbfgs: int = 300,
    lr: float = 1e-3,
    w_pde: float = 1.0,
    w_ic: float = 10.0,
    w_bc: float = 10.0,
    seed: int = 42,
    device: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train a PINN using Adam warm-up followed by L-BFGS second-order refinement."""
    if pde_type not in PDE_CONFIGS:
        raise ValueError(f"Unknown pde_type '{pde_type}'. Expected one of {list(PDE_CONFIGS)}.")

    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = PDE_CONFIGS[pde_type]
    x_bounds = cfg["x_bounds"]
    t_bounds = cfg["t_bounds"]
    eval_param = float(param_val if param_val is not None else cfg["default_param"])

    if parametric:
        p_range = param_range if param_range is not None else cfg["default_param_range"]
        model_param_bounds = p_range
    else:
        p_range = (eval_param, eval_param)
        model_param_bounds = cfg["default_param_range"]

    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

    model = ParametricPINN(
        hidden_layers=hidden_layers,
        hidden_dim=hidden_dim,
        x_bounds=x_bounds,
        t_bounds=t_bounds,
        param_bounds=model_param_bounds,
        use_fourier=use_fourier,
    ).to(dev)

    data = sample_domain_points(
        n_colloc=n_colloc,
        n_ic=n_ic,
        n_bc=n_bc,
        x_bounds=x_bounds,
        t_bounds=t_bounds,
        param_range=p_range,
        pde_type=pde_type,
        device=dev,
        seed=seed,
    )

    residual_fn = heat_pde_residual if pde_type == "heat" else burgers_pde_residual
    mse = torch.nn.MSELoss()

    history: dict[str, list[float]] = {"total": [], "pde": [], "ic": [], "bc": []}

    def compute_losses() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        res = residual_fn(model, data["x_col"], data["t_col"], data["p_col"])
        loss_pde = torch.mean(res ** 2)

        u_ic_pred = model(data["x_ic"], data["t_ic"], data["p_ic"])
        loss_ic = mse(u_ic_pred, data["u_ic"])

        u_bc_pred = model(data["x_bc"], data["t_bc"], data["p_bc"])
        loss_bc = mse(u_bc_pred, data["u_bc"])

        total = w_pde * loss_pde + w_ic * loss_ic + w_bc * loss_bc
        return total, loss_pde, loss_ic, loss_bc

    start_time = time.perf_counter()

    optimizer_adam = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_adam, T_max=max(1, epochs_adam), eta_min=lr * 0.05)

    model.train()
    for epoch in range(1, epochs_adam + 1):
        optimizer_adam.zero_grad()
        total, l_pde, l_ic, l_bc = compute_losses()
        total.backward()
        optimizer_adam.step()
        scheduler.step()

        history["total"].append(float(total.item()))
        history["pde"].append(float(l_pde.item()))
        history["ic"].append(float(l_ic.item()))
        history["bc"].append(float(l_bc.item()))

        if verbose and (epoch == 1 or epoch % 500 == 0 or epoch == epochs_adam):
            print(
                f"[Adam {epoch:4d}/{epochs_adam}] "
                f"Total: {total.item():.3e} | PDE: {l_pde.item():.3e} | "
                f"IC: {l_ic.item():.3e} | BC: {l_bc.item():.3e}"
            )

    if epochs_lbfgs > 0:
        optimizer_lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=epochs_lbfgs,
            max_eval=int(epochs_lbfgs * 1.25),
            history_size=50,
            tolerance_grad=1e-8,
            tolerance_change=1e-10,
            line_search_fn="strong_wolfe",
        )
        lbfgs_step = [0]

        def closure() -> torch.Tensor:
            optimizer_lbfgs.zero_grad()
            total, l_pde, l_ic, l_bc = compute_losses()
            total.backward()
            lbfgs_step[0] += 1
            history["total"].append(float(total.item()))
            history["pde"].append(float(l_pde.item()))
            history["ic"].append(float(l_ic.item()))
            history["bc"].append(float(l_bc.item()))
            return total

        optimizer_lbfgs.step(closure)
        if verbose:
            print(
                f"[L-BFGS done ({lbfgs_step[0]} evals)] "
                f"Final Total: {history['total'][-1]:.3e} | PDE: {history['pde'][-1]:.3e}"
            )

    train_time_sec = time.perf_counter() - start_time

    t_fdm0 = time.perf_counter()
    if pde_type == "heat":
        x_grid, t_grid, u_fdm = solve_heat_crank_nicolson(alpha=eval_param, nx=101, nt=101)
        u_ref = heat_analytical_solution(x_grid, t_grid, alpha=eval_param)
        ref_label = "Analytical Solution"
    else:
        x_grid, t_grid, u_ref = solve_burgers_fdm(nu=eval_param, nx=256, nt=101)
        u_fdm = u_ref
        ref_label = "IMEX FDM Reference"
    fdm_ms = (time.perf_counter() - t_fdm0) * 1000.0

    u_pred, pinn_infer_ms = predict_grid(model, x_grid, t_grid, eval_param, device=dev)
    metrics = compute_error_metrics(u_pred, u_ref)
    metrics["train_time_sec"] = round(train_time_sec, 3)
    metrics["pinn_inference_ms"] = round(pinn_infer_ms, 3)
    metrics["fdm_solve_ms"] = round(fdm_ms, 3)
    metrics["final_total_loss"] = history["total"][-1]
    metrics["final_pde_residual"] = history["pde"][-1]
    metrics["device"] = str(dev)
    metrics["pde_type"] = pde_type
    metrics["eval_param"] = eval_param
    metrics["parametric"] = parametric

    if verbose:
        print(
            f"Evaluation ({ref_label}): Rel L2 = {metrics['relative_l2_percent']:.3f}% | "
            f"MAE = {metrics['mae']:.3e} | Max Err = {metrics['max_abs_error']:.3e} | "
            f"Train: {train_time_sec:.2f}s | PINN infer: {pinn_infer_ms:.2f}ms"
        )

    return {
        "model": model,
        "history": history,
        "metrics": metrics,
        "x_grid": x_grid,
        "t_grid": t_grid,
        "u_pred": u_pred,
        "u_ref": u_ref,
        "u_fdm": u_fdm,
        "ref_label": ref_label,
        "config": {
            "pde_type": pde_type,
            "eval_param": eval_param,
            "parametric": parametric,
            "param_range": list(p_range),
            "x_bounds": list(x_bounds),
            "t_bounds": list(t_bounds),
            "model_param_bounds": list(model_param_bounds),
            "hidden_layers": hidden_layers,
            "hidden_dim": hidden_dim,
            "use_fourier": use_fourier,
        },
    }


def save_benchmark_figure(result: dict[str, Any], out_path: str) -> None:
    """Save a publication-quality dark-mode diagnostic figure for the README and portfolio."""
    x = result["x_grid"]
    t = result["t_grid"]
    u_pred = result["u_pred"]
    u_ref = result["u_ref"]
    err = np.abs(u_pred - u_ref)
    hist = result["history"]
    metrics = result["metrics"]
    pde_type = result["config"]["pde_type"]
    title = PDE_CONFIGS[pde_type]["title"]
    sym = r"\alpha" if pde_type == "heat" else r"\nu"
    pval = result["config"]["eval_param"]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=160)
    fig.patch.set_facecolor("#0d1117")
    for ax in axes.flat:
        ax.set_facecolor("#161b22")

    extent = [t[0], t[-1], x[0], x[-1]]
    vmin, vmax = float(np.min(u_ref)), float(np.max(u_ref))

    im0 = axes[0, 0].imshow(u_pred.T, origin="lower", aspect="auto", extent=extent, cmap="inferno", vmin=vmin, vmax=vmax)
    axes[0, 0].set_title(f"PINN Prediction  (${sym} = {pval:.4f}$)", fontsize=11, fontweight="bold", color="#f0f6fc")
    axes[0, 0].set_xlabel("Time $t$")
    axes[0, 0].set_ylabel("Space $x$")
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

    im1 = axes[0, 1].imshow(err.T, origin="lower", aspect="auto", extent=extent, cmap="magma")
    axes[0, 1].set_title(
        f"Absolute Error $|u_{{PINN}} - u_{{ref}}|$  (Rel $L_2$: {metrics['relative_l2_percent']:.2f}%)",
        fontsize=11,
        fontweight="bold",
        color="#f0f6fc",
    )
    axes[0, 1].set_xlabel("Time $t$")
    axes[0, 1].set_ylabel("Space $x$")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    slice_indices = [0, len(t) // 4, len(t) // 2, (3 * len(t)) // 4, len(t) - 1]
    colors = ["#58a6ff", "#3fb950", "#d29922", "#f778ba", "#ff7b72"]
    for idx, col in zip(slice_indices, colors):
        axes[1, 0].plot(x, u_ref[idx], color=col, lw=2.0, alpha=0.9, label=f"Ref t={t[idx]:.2f}")
        axes[1, 0].plot(x, u_pred[idx], color=col, lw=1.4, ls="--", marker="o", markevery=max(1, len(x) // 18), ms=3.2)
    axes[1, 0].set_title("Temporal Slices: Solid = Reference, Dashed = PINN", fontsize=11, fontweight="bold", color="#f0f6fc")
    axes[1, 0].set_xlabel("Space $x$")
    axes[1, 0].set_ylabel("$u(x, t)$")
    axes[1, 0].grid(alpha=0.2)
    axes[1, 0].legend(fontsize=8, ncol=2, frameon=False)

    iters = np.arange(1, len(hist["total"]) + 1)
    axes[1, 1].semilogy(iters, hist["total"], color="#58a6ff", lw=1.8, label="Total Loss")
    axes[1, 1].semilogy(iters, hist["pde"], color="#ff7b72", lw=1.2, alpha=0.85, label="PDE Residual")
    axes[1, 1].semilogy(iters, hist["ic"], color="#3fb950", lw=1.2, alpha=0.85, label="Initial Condition")
    axes[1, 1].semilogy(iters, hist["bc"], color="#d29922", lw=1.2, alpha=0.85, label="Boundary Condition")
    axes[1, 1].set_title("Adam + L-BFGS Training Convergence", fontsize=11, fontweight="bold", color="#f0f6fc")
    axes[1, 1].set_xlabel("Optimization Step")
    axes[1, 1].set_ylabel("Loss (Log Scale)")
    axes[1, 1].grid(alpha=0.2)
    axes[1, 1].legend(fontsize=8.5, frameon=False)

    fig.suptitle(f"Parametric PINN Benchmark — {title}", fontsize=14, fontweight="bold", color="#ffffff", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Parametric PINN PDE Solver.")
    parser.add_argument("--pde", type=str, default="heat", choices=["heat", "burgers"], help="PDE benchmark to solve.")
    parser.add_argument("--param", type=float, default=None, help="Evaluation parameter (alpha for heat, nu for burgers).")
    parser.add_argument("--parametric", action="store_true", help="Train across a range of physical parameters.")
    parser.add_argument("--epochs-adam", type=int, default=1500, help="Number of Adam warm-up epochs.")
    parser.add_argument("--epochs-lbfgs", type=int, default=300, help="Max L-BFGS fine-tuning iterations.")
    parser.add_argument("--hidden-layers", type=int, default=4, help="Number of hidden layers.")
    parser.add_argument("--hidden-dim", type=int, default=64, help="Hidden neurons per layer.")
    parser.add_argument("--fourier", action="store_true", help="Enable Random Fourier Feature embedding.")
    parser.add_argument("--n-colloc", type=int, default=4000, help="Number of interior collocation points.")
    parser.add_argument("--save-dir", type=str, default="checkpoints", help="Directory to store model weights and metrics.")
    parser.add_argument("--plot-path", type=str, default=None, help="Optional output path for diagnostic plot.")
    args = parser.parse_args()

    result = train_pinn(
        pde_type=args.pde,
        param_val=args.param,
        parametric=args.parametric,
        hidden_layers=args.hidden_layers,
        hidden_dim=args.hidden_dim,
        use_fourier=args.fourier,
        n_colloc=args.n_colloc,
        epochs_adam=args.epochs_adam,
        epochs_lbfgs=args.epochs_lbfgs,
    )

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, f"pinn_{args.pde}.pt")
    torch.save({"state_dict": result["model"].state_dict(), "config": result["config"], "metrics": result["metrics"]}, ckpt_path)

    metrics_path = os.path.join(args.save_dir, f"metrics_{args.pde}.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(result["metrics"], f, indent=2)

    plot_path = args.plot_path or os.path.join("assets", f"{args.pde}_pinn_benchmark.png")
    save_benchmark_figure(result, plot_path)
    print(f"Saved checkpoint -> {ckpt_path}")
    print(f"Saved metrics    -> {metrics_path}")
    print(f"Saved figure     -> {plot_path}")


if __name__ == "__main__":
    main()
