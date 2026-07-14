class GradientDescent:
    def __init__(self, learning_rate, max_iters, tolerance):
        self.learning_rate = learning_rate
        self.max_iters = max_iters
        self.tolerance = tolerance
    
    def comprehension(self,arg =array,):
        pass

    def minimize(self, f, grad_f, x0: int | list[int | float]) -> dict:
        x_his = []
        f_his = []
        x = x0
        for _ in range(self.max_iters):
            g = grad_f(x)
            if abs(g) < self.tolerance:
                break
            x = x - self.learning_rate * g
            x_his.append(x)
            f_his.append(f(x))

        return {"x": x_his, "f": f_his}
    
    def test(self,a = [1,2,3]):
        print(2 * a)


if __name__ == "__main__":
    gd = GradientDescent(learning_rate=0.1, max_iters=100, tolerance=1e-6)
    result = gd.minimize(f=lambda x: x**2, grad_f=lambda x: 2 * x, x0=10)
    gd.test()
    print(result["x"][-1])  # should be close to 0
    print(result["f"][-1])  # should be close to 0
