import pytest

from surmod.test_functions import simulate_data


@pytest.mark.parametrize("n_train, n_test", [(0, 10), (10, 0), (-1, 10)])
def test_simulate_data_rejects_empty_train_or_test_sets(n_train, n_test):
    with pytest.raises(ValueError, match="must each be at least 1"):
        simulate_data("parabola", n_train=n_train, n_test=n_test)


def test_simulate_data_returns_requested_split_sizes():
    x_train, x_test, y_train, y_test = simulate_data(
        "parabola", n_train=8, n_test=5, seed=0
    )

    assert x_train.shape[0] == y_train.shape[0] == 8
    assert x_test.shape[0] == y_test.shape[0] == 5


def test_simulate_data_uses_the_function_dimension(monkeypatch):
    from surmod import test_functions

    original = test_functions.load_test_function
    monkeypatch.setattr(
        test_functions,
        "load_test_function",
        lambda name: original(name, dim=3, bounds=[(-1.0, 1.0)] * 3),
    )

    x_train, x_test, _, _ = simulate_data("ackley", n_train=6, n_test=4, seed=0)

    assert x_train.shape == (6, 3)
    assert x_test.shape == (4, 3)


def test_parabola_reports_its_optimum_for_any_dimension():
    from surmod.test_functions import Parabola_synth_test_func

    for dim in (2, 4):
        function = Parabola_synth_test_func(dim=dim)

        assert function.optimal_value == 0.0
        assert function._optimizers == [(0.0,) * dim]
