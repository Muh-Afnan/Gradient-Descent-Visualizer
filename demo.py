from src.optimizer import GradientDescent
from src.visualizer import plot_2d_descent, plot_contour, plot_3d_surface

# --- 1D Gradient Descent ---
print("=== 1D Gradient Descent: f(x) = x² ===")
gd = GradientDescent(learning_rate=0.1, max_iters=100, tolerance=1e-6)
history_1d = gd.minimize(f=lambda x: x**2, grad_f=lambda x: 2 * x, x0=10)
print(f"  Starting x: 10")
print(f"  Final x:    {history_1d['x'][-1]:.8f}")
print(f"  Final loss: {history_1d['f'][-1]:.2e}")
print(f"  Iterations: {len(history_1d['x'])}")
plot_2d_descent(history_1d["f"])

# --- 2D Gradient Descent ---
print("\n=== 2D Gradient Descent: f(x,y) = x² + y² ===")
gd2 = GradientDescent(learning_rate=0.1, max_iters=100, tolerance=1e-6)
history_2d = gd2.minimize(
    f=lambda x: x[0] ** 2 + x[1] ** 2, grad_f=lambda x: [2 * x[0], 2 * x[1]], x0=[5, 3]
)
print(f"  Starting point: [5, 3]")
print(f"  Final point:    {[round(v, 8) for v in history_2d['x'][-1]]}")
print(f"  Final loss:     {history_2d['f'][-1]:.2e}")
print(f"  Iterations:     {len(history_2d['x'])}")

f_2d = lambda x: x[0] ** 2 + x[1] ** 2
plot_contour(history_2d["x"], f=f_2d, x_range=(-6, 6), y_range=(-6, 6))
plot_3d_surface(history_2d["x"], f=f_2d, x_range=(-6, 6), y_range=(-6, 6))

# --- Learning Rate Comparison ---
print("\n=== Learning Rate Effect ===")
for lr in [0.01, 0.1, 0.5]:
    gd_lr = GradientDescent(learning_rate=lr, max_iters=1000, tolerance=1e-6)
    result = gd_lr.minimize(f=lambda x: x**2, grad_f=lambda x: 2 * x, x0=10)
    print(f"  lr={lr}: {len(result['x'])} iterations to converge")
