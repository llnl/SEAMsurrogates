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
