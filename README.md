# Computational Physics Seminar Demos

This project contains three small Rust demos built with the Burn deep learning framework and Plotters.

## Requirements

- Rust toolchain installed
- Cargo available in your terminal

Dependencies are handled through `Cargo.toml`.

## Project Layout

- `src/bin/demo-1-sin-nn.rs`
  - A simple MLP that learns `y = sin(x)` from synthetic supervised data.
  - Saves the result to `sin_fit.png`.
- `src/bin/demo-2-ode-pinn.rs`
  - A simple ODE demo inspired by Physics-Informed Neural Networks for
    `dy/dx = -y` with `y(0) = 1`.
  - Saves the result to `pinn_solution.png`.
- `src/bin/demo-3-pde-nop.rs`
  - A simple heat-equation demo for
    `u_t = u_xx` on `x, t in [0, 1]`.
  - Saves the result to `pinn_heat.png`.

## How To Run

Check that the whole project compiles:

```bash
cargo check
```

Run the sine regression demo:

```bash
cargo run --bin demo-1-sin-nn
```

Output:

- `sin_fit.png`

Run the ODE / PINN demo:

```bash
cargo run --bin demo-2-ode-pinn
```

Output:

- `pinn_solution.png`

Run the heat-equation demo:

```bash
cargo run --bin demo-3-pde-nop
```

Output:

- `pinn_heat.png`

## Notes

- The sine demo is a standard supervised learning example.
- The ODE demo uses Burn autodiff for input-gradient inspection, but Burn 0.20 does not expose a clean higher-order autodiff workflow for a textbook PINN residual loss. Because of that, the file uses an explicit network derivative during training and Burn autodiff for derivative inspection after training.
- The heat-equation demo uses a trial-solution formulation to satisfy the boundary and initial conditions structurally and computes the needed PDE terms from the ReLU network analytically. Burn autodiff is still used there for post-training input-gradient inspection.
