class GradientDescent:
    def __init__(self, learning_rate, max_iters, tolerance):
        self.learning_rate = learning_rate
        self.max_iters = max_iters
        self.tolerance = tolerance

    def _step(self, x, g):
        if isinstance(x, list):
            return [xi - self.learning_rate * gi for xi, gi in zip(x, g)]
        return x - self.learning_rate * g

    def _norm(self, g):
        if isinstance(g, list):
            return sum(gi**2 for gi in g) ** 0.5
        return abs(g)

    def minimize(self, f, grad_f, x0: int | list[int | float]) -> dict:
        x = x0
        x_his = [x0]
        f_his = [f(x0)]

        for _ in range(self.max_iters):
            g = grad_f(x)
            print(g)
            if self._norm(g) < self.tolerance:
                break
            x = self._step(x, g)
            x_his.append(x)
            f_his.append(f(x))
        return {"x": x_his, "f": f_his}

    def test(self, a=[1, 2, 3]):
        print(2 * a)


if __name__ == "__main__":
    # gd = GradientDescent(learning_rate=0.1, max_iters=100, tolerance=1e-6)
    # result = gd.minimize(f=lambda x: x**2, grad_f=lambda x: 2 * x, x0=10)
    # # gd.test()
    # print(result["x"][-1])  # should be close to 0
    # print(result["f"][-1])  # should be close to 0
    gd = GradientDescent(0.1, 100, 1e-6)
    result = gd.minimize(
        f=lambda x: x[0] ** 2 + x[1] ** 2,
        grad_f=lambda x: [2 * x[0], 2 * x[1]],
        x0=[5, 3],
    )
    print(result["x"][-1])  # should be close to [0, 0]
