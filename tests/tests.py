from src.optimizer import GradientDescent


def test_converges_to_minimum():
    gd = GradientDescent(learning_rate=0.1, max_iters=100, tolerance=1e-6)
    result = gd.minimize(
        f=lambda x: x[0] ** 2 + x[1] ** 2,
        grad_f=lambda x: [2 * x[0], 2 * x[1]],
        x0=[5, 3],
    )
    final_position = result["x"][-1]
    assert (
        abs(final_position[0]) < 1e-3 and abs(final_position[1]) < 1e-3
    ), "Final position not close to minimum"


def test_loss_decreases():
    gd = GradientDescent(learning_rate=0.1, max_iters=100, tolerance=1e-6)
    result = gd.minimize(
        f=lambda x: x[0] ** 2 + x[1] ** 2,
        grad_f=lambda x: [2 * x[0], 2 * x[1]],
        x0=[5, 3],
    )
    losses = result["f"]
    assert all(
        losses[i] >= losses[i + 1] for i in range(len(losses) - 1)
    ), "Loss did not decrease monotonically"


def test_2d_converges():
    gd = GradientDescent(learning_rate=0.1, max_iters=100, tolerance=1e-6)
    result = gd.minimize(
        f=lambda x: x[0] ** 2 + x[1] ** 2,
        grad_f=lambda x: [2 * x[0], 2 * x[1]],
        x0=[5, 3],
    )
    final_position = result["x"][-1]
    assert (
        abs(final_position[0]) < 1e-3 and abs(final_position[1]) < 1e-3
    ), "Final position not close to minimum in 2D"


def test_history_lengths_match():
    gd = GradientDescent(learning_rate=0.1, max_iters=100, tolerance=1e-6)
    result = gd.minimize(
        f=lambda x: x[0] ** 2 + x[1] ** 2,
        grad_f=lambda x: [2 * x[0], 2 * x[1]],
        x0=[5, 3],
    )
    assert len(result["x"]) == len(result["f"]), "History lengths do not match"


def test_tolerance_stops_early():
    gd = GradientDescent(learning_rate=0.1, max_iters=1000, tolerance=1e-6)
    result = gd.minimize(
        f=lambda x: x[0] ** 2 + x[1] ** 2,
        grad_f=lambda x: [2 * x[0], 2 * x[1]],
        x0=[5, 3],
    )
    assert len(result["x"]) < 1000, "Did not stop early based on tolerance"


def test_learning_rate_effect():
    gd_slow = GradientDescent(learning_rate=0.01, max_iters=100, tolerance=1e-6)
    result_slow = gd_slow.minimize(
        f=lambda x: x[0] ** 2 + x[1] ** 2,
        grad_f=lambda x: [2 * x[0], 2 * x[1]],
        x0=[5, 3],
    )

    gd_fast = GradientDescent(learning_rate=0.5, max_iters=100, tolerance=1e-6)
    result_fast = gd_fast.minimize(
        f=lambda x: x[0] ** 2 + x[1] ** 2,
        grad_f=lambda x: [2 * x[0], 2 * x[1]],
        x0=[5, 3],
    )

    assert len(result_slow["x"]) > len(
        result_fast["x"]
    ), "Learning rate effect not as expected"


def test_start_price_in_history():
    gd = GradientDescent(learning_rate=0.1, max_iters=100, tolerance=1e-6)
    result = gd.minimize(
        f=lambda x: x[0] ** 2 + x[1] ** 2,
        grad_f=lambda x: [2 * x[0], 2 * x[1]],
        x0=[5, 3],
    )
    assert result["x"][0] == [5, 3], "Starting position not in history"
