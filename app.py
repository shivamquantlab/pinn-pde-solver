"""Interactive Streamlit & Plotly Dashboard for the Parametric PINN PDE Solver."""

from __future__ import annotations

import os
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch

from src.fdm_baseline import (
    compute_error_metrics,
    heat_analytical_solution,
    solve_burgers_fdm,
    solve_heat_crank_nicolson,
)
from src.models import ParametricPINN
from src.train import PDE_CONFIGS, predict_grid, train_pinn

st.set_page_config(
    page_title="Parametric PINN PDE Solver",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0d1117; color: #e6edf3; }
    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 14px 18px;
        text-align: center;
    }
    .metric-label { font-size: 0.82rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-value { font-size: 1.55rem; font-weight: 700; color: #58a6ff; margin-top: 4px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Parametric Physics-Informed Neural Network (PINN) PDE Solver")
st.caption("PyTorch Autograd Physics Loss  •  Adam + L-BFGS Two-Stage Optimization  •  Classical FDM / Analytical Verification")

with st.sidebar:
    st.header("PDE & Physics Setup")
    pde_label = st.selectbox(
        "Select Benchmark PDE",
        ["1D Heat Diffusion Equation", "1D Viscous Burgers' Equation"],
    )
    pde_type = "heat" if "Heat" in pde_label else "burgers"

    if pde_type == "heat":
        st.latex(r"\frac{\partial u}{\partial t} = \alpha \frac{\partial^2 u}{\partial x^2}, \quad x \in [0, 1]")
        param_val = st.slider("Thermal Diffusivity (α)", min_value=0.02, max_value=0.25, value=0.10, step=0.01)
    else:
        st.latex(r"\frac{\partial u}{\partial t} + u \frac{\partial u}{\partial x} = \nu \frac{\partial^2 u}{\partial x^2}, \quad x \in [-1, 1]")
        param_val = st.slider("Kinematic Viscosity (ν)", min_value=0.003, max_value=0.050, value=0.0200, step=0.001, format="%.4f")

    st.divider()
    st.header("Model & Optimizer")
    parametric_mode = st.checkbox("Parametric Training (Generalize across parameter range)", value=False)
    hidden_layers = st.slider("Hidden Layers", 2, 6, 4)
    hidden_dim = st.select_slider("Neurons per Layer", options=[32, 48, 64, 96, 128], value=64)
    use_fourier = st.checkbox("Enable Fourier Feature Embedding", value=False)
    n_colloc = st.slider("Collocation Points (Sobol)", 1000, 8000, 3000, step=500)
    epochs_adam = st.slider("Adam Warm-Up Epochs", 200, 3000, 1200, step=200)
    epochs_lbfgs = st.slider("L-BFGS Fine-Tuning Iterations", 0, 500, 200, step=50)

    train_btn = st.button("Train PINN & Compare vs Baseline", type="primary", use_container_width=True)

    ckpt_path = os.path.join("checkpoints", f"pinn_{pde_type}.pt")
    load_btn = st.button(
        f"Load Pretrained Checkpoint ({os.path.basename(ckpt_path)})",
        disabled=not os.path.exists(ckpt_path),
        use_container_width=True,
    )


def render_dashboard(result: dict) -> None:
    metrics = result["metrics"]
    x_grid = result["x_grid"]
    t_grid = result["t_grid"]
    u_pred = result["u_pred"]
    u_ref = result["u_ref"]
    abs_err = np.abs(u_pred - u_ref)

    cols = st.columns(4)
    cards = [
        ("Relative L2 Error", f"{metrics['relative_l2_percent']:.3f}%"),
        ("Max Abs Error (L∞)", f"{metrics['max_abs_error']:.2e}"),
        ("PINN Inference Time", f"{metrics['pinn_inference_ms']:.2f} ms"),
        ("Classical Baseline Time", f"{metrics['fdm_solve_ms']:.2f} ms"),
    ]
    for col, (label, val) in zip(cols, cards):
        col.markdown(
            f'<div class="metric-card"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{val}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### 1. Spatiotemporal Field Comparison")
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("PINN Prediction û(x, t)", result["ref_label"], "Pointwise Error |û − u|"),
        horizontal_spacing=0.07,
    )
    fig.add_trace(go.Heatmap(z=u_pred.T, x=t_grid, y=x_grid, colorscale="Inferno", showscale=False), row=1, col=1)
    fig.add_trace(go.Heatmap(z=u_ref.T, x=t_grid, y=x_grid, colorscale="Inferno", showscale=False), row=1, col=2)
    fig.add_trace(go.Heatmap(z=abs_err.T, x=t_grid, y=x_grid, colorscale="Magma", colorbar=dict(title="|Error|")), row=1, col=3)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#161b22",
        height=410,
        margin=dict(l=20, r=20, t=45, b=30),
    )
    for c in range(1, 4):
        fig.update_xaxes(title_text="Time t", row=1, col=c)
    fig.update_yaxes(title_text="Space x", row=1, col=1)
    st.plotly_chart(fig, use_container_width=True)

    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown("### 2. Interactive Time-Slice Inspection")
        t_idx = st.slider("Select Time Step Index", 0, len(t_grid) - 1, len(t_grid) // 2)
        t_val = t_grid[t_idx]
        slice_fig = go.Figure()
        slice_fig.add_trace(
            go.Scatter(x=x_grid, y=u_ref[t_idx], mode="lines", name=result["ref_label"], line=dict(color="#58a6ff", width=3))
        )
        slice_fig.add_trace(
            go.Scatter(x=x_grid, y=u_pred[t_idx], mode="lines+markers", name="PINN Prediction", line=dict(color="#ff7b72", width=2, dash="dash"), marker=dict(size=4))
        )
        slice_fig.update_layout(
            title=f"Cross-section at t = {t_val:.3f}",
            xaxis_title="Space x",
            yaxis_title="u(x, t)",
            template="plotly_dark",
            paper_bgcolor="#0d1117",
            plot_bgcolor="#161b22",
            height=360,
        )
        st.plotly_chart(slice_fig, use_container_width=True)

    with right_col:
        st.markdown("### 3. Physics Loss Convergence")
        hist = result.get("history")
        if hist and len(hist.get("total", [])) > 0:
            steps = list(range(1, len(hist["total"]) + 1))
            loss_fig = go.Figure()
            loss_fig.add_trace(go.Scatter(x=steps, y=hist["total"], name="Total Loss", line=dict(color="#58a6ff", width=2.2)))
            loss_fig.add_trace(go.Scatter(x=steps, y=hist["pde"], name="PDE Residual", line=dict(color="#ff7b72", width=1.5)))
            loss_fig.add_trace(go.Scatter(x=steps, y=hist["ic"], name="Initial Cond.", line=dict(color="#3fb950", width=1.5)))
            loss_fig.add_trace(go.Scatter(x=steps, y=hist["bc"], name="Boundary Cond.", line=dict(color="#d29922", width=1.5)))
            loss_fig.update_layout(
                yaxis_type="log",
                xaxis_title="Optimization Step (Adam → L-BFGS)",
                yaxis_title="MSE Loss (log)",
                template="plotly_dark",
                paper_bgcolor="#0d1117",
                plot_bgcolor="#161b22",
                height=360,
            )
            st.plotly_chart(loss_fig, use_container_width=True)
        else:
            st.info("Loss history is shown after live training in this session.")


if train_btn:
    with st.spinner("Training PINN with PyTorch autograd (Adam + L-BFGS)..."):
        st.session_state["pinn_result"] = train_pinn(
            pde_type=pde_type,
            param_val=param_val,
            parametric=parametric_mode,
            hidden_layers=hidden_layers,
            hidden_dim=hidden_dim,
            use_fourier=use_fourier,
            n_colloc=n_colloc,
            epochs_adam=epochs_adam,
            epochs_lbfgs=epochs_lbfgs,
            verbose=False,
        )

elif load_btn and os.path.exists(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    c = ckpt["config"]
    model = ParametricPINN(
        hidden_layers=c["hidden_layers"],
        hidden_dim=c["hidden_dim"],
        x_bounds=tuple(c["x_bounds"]),
        t_bounds=tuple(c["t_bounds"]),
        param_bounds=tuple(c["model_param_bounds"]),
        use_fourier=c["use_fourier"],
    )
    model.load_state_dict(ckpt["state_dict"])
    if pde_type == "heat":
        x_g, t_g, _ = solve_heat_crank_nicolson(alpha=param_val, nx=101, nt=101)
        u_ref = heat_analytical_solution(x_g, t_g, alpha=param_val)
        ref_label = "Analytical Solution"
    else:
        x_g, t_g, u_ref = solve_burgers_fdm(nu=param_val, nx=256, nt=101)
        ref_label = "IMEX FDM Reference"
    u_pred, infer_ms = predict_grid(model, x_g, t_g, param_val)
    m = compute_error_metrics(u_pred, u_ref)
    m["pinn_inference_ms"] = infer_ms
    m["fdm_solve_ms"] = ckpt["metrics"].get("fdm_solve_ms", 0.0)
    st.session_state["pinn_result"] = {
        "metrics": m,
        "x_grid": x_g,
        "t_grid": t_g,
        "u_pred": u_pred,
        "u_ref": u_ref,
        "ref_label": ref_label,
        "history": {},
    }

if "pinn_result" in st.session_state:
    render_dashboard(st.session_state["pinn_result"])
else:
    st.info("Configure PDE parameters in the sidebar and click **Train PINN & Compare vs Baseline** to start.")
