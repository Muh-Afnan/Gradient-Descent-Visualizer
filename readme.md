# Day 11 — Gradient Descent Visualizer

Gradient descent implemented from scratch with 1D and 2D support. Three visualizations showing the optimization path on loss curves, contour maps, and 3D surfaces.

## What It Does

- Minimizes any differentiable function given its gradient
- Supports 1D (scalar) and 2D (list) inputs with unified interface
- Tracks full history of positions and loss values
- Three visualizations: loss curve, contour map, 3D surface

## Project Structure
day-11-gradient-descent-visualizer/
├── src/
│   ├── optimizer.py      # GradientDescent class
│   └── visualizer.py     # Three visualization functions
├── tests/
│   └── tests.py          # 7 tests
├── demo.py
├── problem_statement.md
├── approach.md
├── learnings.md
└── README.md

## Quick Start

```bash
python demo.py
```

## Core Class

```python
gd = GradientDescent(learning_rate=0.1, max_iters=100, tolerance=1e-6)

# 1D
result = gd.minimize(
    f=lambda x: x**2,
    grad_f=lambda x: 2*x,
    x0=10
)
print(result["x"][-1])   # → ~0.0
print(result["f"][-1])   # → ~0.0

# 2D
result = gd.minimize(
    f=lambda x: x[0]**2 + x[1]**2,
    grad_f=lambda x: [2*x[0], 2*x[1]],
    x0=[5, 3]
)
print(result["x"][-1])   # → ~[0.0, 0.0]
```

## Tests

```bash
python -m pytest tests/tests.py
```
7 passed in 0.03s

| Test | What It Verifies |
|---|---|
| `test_converges_to_minimum` | Final position close to [0,0] |
| `test_loss_decreases` | f values monotonically decreasing |
| `test_2d_converges` | 2D starting point converges to origin |
| `test_history_lengths_match` | x and f history same length |
| `test_tolerance_stops_early` | Stops before max_iters with tight tolerance |
| `test_learning_rate_effect` | Higher lr → fewer iterations |
| `test_start_price_in_history` | x0 is first entry in history |

## Math

**Update Rule:**
x_new = x_old - learning_rate × ∇f(x_old)

**Stopping Condition:**
‖∇f(x)‖ < tolerance

**Gradient Norm (2D):**
‖g‖ = sqrt(gx² + gy²)

## Key Insight

Gradient descent doesn't need to know the function's shape globally — it only needs the local gradient at the current point. This makes it scalable to millions of dimensions, which is why it's the engine behind all of deep learning.

## Dependencies

- `matplotlib` — visualizations
- `numpy` — meshgrid for contour and 3D plots only
- No scipy, no ML libraries
