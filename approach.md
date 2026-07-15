# Approach

## Core Design — GradientDescent

`GradientDescent` takes three hyperparameters at init: learning rate, max iterations, and tolerance. The `minimize` method takes the function, its gradient, and a starting point:
x = x0
record x0 and f(x0) in history
for each iteration:
g = grad_f(x)           ← gradient at current position
if |g| < tolerance:     ← gradient small enough → at minimum → stop
break
x = x - lr × g         ← step downhill
record x and f(x)

## 1D vs 2D — Unified Interface

The same `minimize` works for both 1D (float) and 2D (list) inputs via two helpers:

**`_step(x, g)`** — subtracts `lr × g` from x:
- If x is a list → element-wise subtraction
- If x is a float → scalar subtraction

**`_norm(g)`** — magnitude of gradient for stopping condition:
- If g is a list → Euclidean norm: `sqrt(Σ gi²)`
- If g is a float → `abs(g)`

No branching in `minimize` itself — helpers abstract the difference.

## History Tracking

Starting point is recorded before the loop so visualizations show the full path including x0. Both x and f(x) are tracked at every step.

## Three Visualizations

**`plot_2d_descent`** — loss curve over iterations. Shows the characteristic steep-then-flat shape as gradient descent approaches the minimum.

**`plot_contour`** — top-down contour map of the loss surface with the descent path overlaid. Circular contours for `x² + y²` show the bowl shape. Path walks straight toward center (0,0).

**`plot_3d_surface`** — same as contour but in 3D. The surface shows the bowl shape from the side. The descent path sits on the surface, stepping down from the starting point to the minimum.

## Learning Rate Effect

| Learning Rate | Behavior |
|---|---|
| Too small (0.01) | Many iterations, slow convergence |
| Good (0.1) | Fast convergence, stable |
| Too large (>1.0) | Overshoots minimum, may diverge |
