# Parametric Physics-Informed Neural Network (PINN) PDE Solver

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square)

A mesh-free **Physics-Informed Neural Network (PINN)** framework built in PyTorch for solving linear and nonlinear 1D partial differential equations (PDEs), verified against classical analytical solutions and Finite Difference Method (FDM) baselines, and paired with an interactive **Streamlit + Plotly** scientific dashboard.

---

## Key Highlights

- **Exact Physics Residuals via Autograd:** Computes $\frac{\partial u}{\partial t}$, $\frac{\partial u}{\partial x}$, and $\frac{\partial^2 u}{\partial x^2}$ analytically through `torch.autograd.grad` with zero spatial discretization error.
- **Parametric Surrogate Architecture:** Accepts $(x, t, \theta)$ inputs with linear domain normalization to $[-1, 1]$, `Tanh` smooth activations, Xavier initialization, and optional **Random Fourier Feature** embeddings.
- **Two-Stage Hybrid Optimization:** Combines **Adam** (with cosine learning-rate annealing) for global exploration and **L-BFGS** (strong Wolfe line search) for high-precision residual convergence.
- **Quasi-Random Sobol Sampling:** Samples interior collocation points with scrambled Sobol sequences for lower discrepancy than uniform random sampling.
- **Classical Numerical Verification:** Benchmarked against both a closed-form analytical solution / **2nd-order Crank-Nicolson FDM** (1D Heat) and a conservative **IMEX FDM solver** (1D Viscous Burgers').
- **Interactive Web Dashboard:** Explore spatiotemporal heatmaps, pointwise error distributions, interactive time-slice cross-sections, and log-scale loss curves in Streamlit.

---

## Mathematical Formulation

A neural network $\hat{u}_\theta(x, t; p)$ approximates the PDE solution by minimizing a composite physics-informed objective:

$$\mathcal{L}(\theta) = \lambda_{\text{PDE}}\,\mathcal{L}_{\text{PDE}} + \lambda_{\text{IC}}\,\mathcal{L}_{\text{IC}} + \lambda_{\text{BC}}\,\mathcal{L}_{\text{BC}}$$

where:

$$\mathcal{L}_{\text{PDE}} = \frac{1}{N_f}\sum_{i=1}^{N_f} \left|\mathcal{N}[\hat{u}_\theta](x_i, t_i; p_i)\right|^2, \quad \mathcal{L}_{\text{IC}} = \frac{1}{N_0}\sum_{j=1}^{N_0} \left|\hat{u}_\theta(x_j, 0) - u_0(x_j)\right|^2, \quad \mathcal{L}_{\text{BC}} = \frac{1}{N_b}\sum_{k=1}^{N_b} \left|\hat{u}_\theta(x_k^b, t_k) - g(t_k)\right|^2$$

### Implemented Benchmark PDEs

| Benchmark | Governing Equation | Domain | Initial & Boundary Conditions | Reference Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **1D Heat Diffusion** | $\frac{\partial u}{\partial t} - \alpha \frac{\partial^2 u}{\partial x^2} = 0$ | $x \in [0, 1],\; t \in [0, 1]$ | $u(x,0)=\sin(\pi x)$, $u(0,t)=u(1,t)=0$ | Closed-form Analytical & Crank-Nicolson FDM |
| **1D Viscous Burgers'** | $\frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} - \nu \frac{\partial^2 u}{\partial x^2} = 0$ | $x \in [-1, 1],\; t \in [0, 1]$ | $u(x,0)=-\sin(\pi x)$, $u(-1,t)=u(1,t)=0$ | Semi-Implicit IMEX Conservative FDM |

---

## Verified Benchmark Results

All pretrained checkpoints (`checkpoints/`) and diagnostic plots (`assets/`) in this repository were produced directly by running `src/train.py` with Adam warm-up followed by L-BFGS refinement:

| Benchmark PDE | Parameter | Relative $L_2$ Error | MAE | Max Error ($L_\infty$) | Final PDE Residual | PINN Grid Inference |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1D Heat Diffusion** | $\alpha = 0.10$ | **0.308%** | `1.137e-03` | `7.828e-03` | `1.800e-04` | 119.29 ms ($101 \times 101$) |
| **1D Viscous Burgers'** | $\nu = 0.02$ | **1.198%** | `3.692e-03` | `4.429e-02` | `5.181e-04` | 4.25 ms ($101 \times 256$) |

### 1D Heat Diffusion Benchmark
![1D Heat Diffusion PINN Benchmark](assets/heat_pinn_benchmark.png)

### 1D Viscous Burgers' Benchmark
![1D Viscous Burgers PINN Benchmark](assets/burgers_pinn_benchmark.png)

---

## Repository Structure

```text
pinn-pde-solver/
├── app.py                              # Interactive Streamlit + Plotly dashboard
├── requirements.txt                    # Python dependencies
├── LICENSE                             # MIT License
├── README.md                           # Project documentation & math formulation
├── src/
│   ├── __init__.py                     # Package exports
│   ├── models.py                       # ParametricPINN MLP & FourierFeatureMapping
│   ├── physics.py                      # Autograd PDE residuals & Sobol sampling
│   ├── fdm_baseline.py                 # Analytical, Crank-Nicolson & IMEX FDM solvers
│   └── train.py                        # CLI training pipeline (Adam + L-BFGS)
├── notebooks/
│   └── PINN_PDE_Solver_Colab.ipynb     # Ready-to-run Google Colab GPU notebook
├── checkpoints/
│   ├── pinn_heat.pt                    # Pretrained Heat PINN checkpoint
│   ├── metrics_heat.json               # Heat evaluation metrics
│   ├── pinn_burgers.pt                 # Pretrained Burgers' PINN checkpoint
│   └── metrics_burgers.json            # Burgers' evaluation metrics
└── assets/
    ├── heat_pinn_benchmark.png         # Heat diagnostic plot
    └── burgers_pinn_benchmark.png      # Burgers' diagnostic plot
```

---

## Quickstart

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/shivamquantlab/pinn-pde-solver.git
cd pinn-pde-solver
pip install -r requirements.txt
```

### 2. Train via Command Line
```bash
# 1D Heat Diffusion Equation
python -m src.train --pde heat --param 0.1 --epochs-adam 1500 --epochs-lbfgs 300

# 1D Viscous Burgers' Equation
python -m src.train --pde burgers --param 0.02 --epochs-adam 1500 --epochs-lbfgs 400

# Parametric mode (trains across a continuous parameter range)
python -m src.train --pde heat --parametric --epochs-adam 2000 --epochs-lbfgs 400
```

### 3. Launch the Interactive Dashboard
```bash
streamlit run app.py
```

### 4. Train on Free GPU (Google Colab)
Open `notebooks/PINN_PDE_Solver_Colab.ipynb` in Google Colab, switch runtime to **T4 GPU**, and run all cells to experiment with steeper shocks (e.g., $\nu = 0.01/\pi$) and parametric generalization.

---

## References

1. Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.* Journal of Computational Physics, 378, 686–707.
2. Tancik, M., et al. (2020). *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains.* NeurIPS 2020.

---

## Author

**Shivam Malik**  
B.Sc. in Physics, Statistics & Mathematics  
Portfolio: [shivamquantlab.github.io](https://shivamquantlab.github.io) • GitHub: [@shivamquantlab](https://github.com/shivamquantlab)
