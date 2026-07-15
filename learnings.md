# Learnings

## Key Concepts

**Gradient is the direction of steepest ascent** — gradient descent goes the opposite direction. At the minimum, gradient = 0, so we stop.

**Learning rate controls step size** — too large overshoots, too small takes forever. The sweet spot depends on the curvature of the function.

**Tolerance stops early** — we don't need the gradient to be exactly zero. When it's smaller than tolerance (1e-6), we're close enough to the minimum.

**History starts at x0** — the starting point must be recorded before the loop. Without it, visualizations miss the first step and the path looks incomplete.

**1D and 2D are the same algorithm** — only the subtraction and norm operations differ. Abstracting them into helpers keeps minimize clean and unified.

## Bugs Fixed

- **`self.self.learning_rate`** — double self typo caused AttributeError
- **`_norm` broke on lists** — `abs([1,2])` throws TypeError; fixed with isinstance check
- **`x = self._step` after `break`** — step and history append were inside the if block after break, so they never executed; fixed indentation
- **grad_f returning numpy array** — `isinstance(g, list)` misses numpy arrays; fixed by keeping grad_f as plain Python lambda returning list
- **history missing x0** — first recorded position was after first step; fixed by initializing history with x0

## Surprises

- Gradient descent on `x² + y²` walks in a straight line toward (0,0) — because the gradient always points directly away from the origin on a bowl-shaped function
- 1D convergence from x0=10 takes only ~75 iterations at lr=0.1 — much faster than expected
- The 3D surface plot is the most visually impressive but least informative — contour plot is more useful for understanding the path
- Learning rate 0.5 converges faster than 0.1 for `x²` — the function is simple enough that aggressive steps work fine