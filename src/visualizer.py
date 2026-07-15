from src.optimizer import GradientDescent
from matplotlib import pyplot as plt
import numpy as np


def plot_2d_descent(history: list[int | float]):
    x = [i + 1 for i in range(len(history))]
    y = history
    plt.figure(figsize=(8, 5))
    plt.plot(x, y, color="blue")
    plt.title("Gradient Descent — Loss over Iterations")
    plt.xlabel("Iteration Number", fontsize=12)
    plt.ylabel("f(x) — Loss", fontsize=12)
    plt.grid()
    plt.show()


def plot_contour(
    history: list[int | float], f, x_range=(-10, 10), y_range=(-10, 10), levels=40
):
    x = np.linspace(x_range[0], x_range[1], 100)
    y = np.linspace(y_range[0], y_range[1], 100)
    X, Y = np.meshgrid(x, y)
    Z = f([X, Y])

    plt.figure(figsize=(8, 6))
    plt.contour(X, Y, Z, levels=levels, cmap="RdGy")
    plt.colorbar()
    plt.title("Contour Plot of f(x)")
    plt.xlabel("x-axis")
    plt.ylabel("y-axis")

    # Plot the descent path
    x_path = [pos[0] for pos in history]
    y_path = [pos[1] for pos in history]
    plt.plot(x_path, y_path, marker="o", color="blue", label="Descent Path")
    plt.legend()
    plt.show()


def plot_3d_surface(
    history: list[int | float], f, x_range=(-10, 10), y_range=(-10, 10), levels=40
):
    x = np.linspace(x_range[0], x_range[1], 100)
    y = np.linspace(y_range[0], y_range[1], 100)
    X, Y = np.meshgrid(x, y)
    Z = f([X, Y])

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, Z, cmap="RdGy", alpha=0.8)

    # Plot the descent path
    x_path = [pos[0] for pos in history]
    y_path = [pos[1] for pos in history]
    z_path = [f([x, y]) for x, y in zip(x_path, y_path)]
    ax.plot(x_path, y_path, z_path, marker="o", color="blue", label="Descent Path")
    ax.set_title("3D Surface Plot of f(x)")
    ax.set_xlabel("x-axis")
    ax.set_ylabel("y-axis")
    ax.set_zlabel("f(x) — Loss")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    gd = GradientDescent(0.1, 100, 1e-6)
    # history = gd.minimize(f=lambda x: x**2, grad_f=lambda x: 2 * x, x0=10)
    history = gd.minimize(
        f=lambda x: x[0] ** 2 + x[1] ** 2,
        grad_f=lambda x: [2 * x[0], 2 * x[1]],
        x0=[10, 10],
    )
    # plot_2d_descent(history["f"])
    # plot_contour(
    #     history["x"],
    #     f=lambda x: x[0] ** 2 + x[1] ** 2,
    #     x_range=(-5, 5),
    #     y_range=(-5, 5),
    #     levels=20,
    # )

    plot_3d_surface(
        history["x"],
        f=lambda x: x[0] ** 2 + x[1] ** 2,
        x_range=(-5, 5),
        y_range=(-5, 5),
        levels=20,
    )
