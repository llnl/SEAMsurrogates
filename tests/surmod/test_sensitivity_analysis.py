import numpy as np
import pytest

from surmod.sensitivity_analysis import _index_ylim, simulate_sa_data


@pytest.mark.parametrize("name", ["otlcircuit", "piston", "wingweight", "borehole"])
def test_simulate_sa_data_needs_no_coefficients_for_other_functions(name):
    x_train, x_test, y_train, y_test = simulate_sa_data(name, 10, 4, seed=0)

    assert x_train.shape[0] == y_train.shape[0] == 10
    assert x_test.shape[0] == y_test.shape[0] == 4


def test_simulate_sa_data_passes_parabola_coefficients_through():
    kwargs = {"beta1": 2.0, "beta2": 1.5, "beta12": 0.5}
    x_train, _, y_train, _ = simulate_sa_data("parabola", 10, 4, seed=0, **kwargs)

    expected = (
        2.0 * x_train[:, 0] ** 2
        + 1.5 * x_train[:, 1] ** 2
        + 0.5 * np.sin(6 * x_train[:, 0] * x_train[:, 1] - 3)
    )
    np.testing.assert_allclose(y_train, expected)


def test_simulate_sa_data_requires_coefficients_for_the_parabola():
    with pytest.raises(TypeError, match="beta1"):
        simulate_sa_data("parabola", 10, 4)


def test_simulate_sa_data_rejects_coefficients_for_other_functions():
    with pytest.raises(TypeError):
        simulate_sa_data("piston", 10, 4, beta1=1.0)


def test_simulate_sa_data_seed_is_keyword_only():
    # An old call passing b1, b2, b12 positionally must not be read as the seed.
    with pytest.raises(TypeError):
        simulate_sa_data("parabola", 10, 4, 1.0, 1.0, 1.0)


@pytest.mark.parametrize("n_train, n_test", [(0, 4), (10, 0)])
def test_simulate_sa_data_rejects_empty_train_or_test_sets(n_train, n_test):
    with pytest.raises(ValueError, match="must each be at least 1"):
        simulate_sa_data("piston", n_train, n_test)


def test_index_ylim_in_range_starts_at_zero():
    low, high = _index_ylim([0.2, 0.6], [0.05, 0.1])
    assert low == 0.0
    assert 1.0 <= high < 1.1


def test_index_ylim_shows_negative_indices():
    low, _ = _index_ylim([-0.05, 0.5], [0.1, 0.1])
    assert low < -0.15


def test_index_ylim_shows_error_bars_above_one():
    _, high = _index_ylim([0.9], [0.3])
    assert high > 1.2
