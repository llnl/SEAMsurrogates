import numpy as np
import pytest
import torch

from surmod import bayesian_optimization as bo
from surmod.test_functions import load_test_function


def _initial_data(n_init=5):
    function = load_test_function("branin")
    bounds_low = [b[0] for b in function._bounds]
    bounds_high = [b[1] for b in function._bounds]
    return bo.sample_data(
        "branin", bounds_low, bounds_high, n_init, input_size=2, seed=42
    )


def _acquired_points(acquisition, global_seed, n_acquire=3):
    # Set the global generators to a known but different state before each run.
    np.random.seed(global_seed)
    torch.manual_seed(global_seed)
    x_init, y_init = _initial_data()
    optimizer = bo.SyntheticBayesianOptimizer(
        test_function="branin",
        x_init=x_init,
        y_init=y_init,
        acquisition_function=acquisition,
        n_acquire=n_acquire,
        optimization_restarts=2,
        seed=42,
    )
    return optimizer.bayes_opt()[0]


@pytest.mark.parametrize("acquisition", ["EI", "UCB", "PV"])
def test_bayesian_optimization_is_reproducible_for_a_given_seed(acquisition):
    # The GP restarts use random numbers, so the optimizer seed must reach them.
    first = _acquired_points(acquisition, global_seed=1)
    second = _acquired_points(acquisition, global_seed=2)

    np.testing.assert_array_equal(first, second)


def test_random_acquisition_is_reproducible_for_a_given_seed():
    first = _acquired_points("random", global_seed=1)
    second = _acquired_points("random", global_seed=2)

    np.testing.assert_array_equal(first, second)
