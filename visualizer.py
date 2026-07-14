from optimizer import GradientDescent
from matplotlib import pyplot as plt

def plot_2d_descent(history:list[int | float]):
    x = [i+1 for i in range(len(history))]
    y = history
    plt.figure(figsize=(8, 5))
    plt.plot(x,y, color='blue')
    plt.title("Gradient Descent — Loss over Iterations")
    plt.xlabel("Iteration Number", fontsize=12)
    plt.ylabel("f(x) — Loss", fontsize=12)
    plt.grid()
    plt.show()

def plot_contour(gradient: list[int | float]):
    pass


if __name__ == "__main__":
    gd = GradientDescent(0.1, 100, 1e-6)
    history = gd.minimize(
        f=lambda x: x**2,
        grad_f=lambda x: 2*x,
        x0=10
    )
    plot_2d_descent(history["f"])

