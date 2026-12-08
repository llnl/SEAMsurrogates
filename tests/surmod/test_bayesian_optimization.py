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


def _step_points(acquisition, diagnostics, n_steps=4):
    x_init, y_init = _initial_data(n_init=6)
    optimizer = bo.SyntheticBayesianOptimizer(
        test_function="branin",
        x_init=x_init,
        y_init=y_init,
        acquisition_function=acquisition,
        n_acquire=n_steps,
        optimization_restarts=2,
        seed=42,
    )
    grid = np.stack(
        np.meshgrid(np.linspace(-5, 10, 7), np.linspace(0, 15, 7)), axis=-1
    ).reshape(-1, 2)
    return np.array(
        [
            optimizer.step(
                x_grid=grid, grid_shape=(7, 7), return_diagnostics=diagnostics
            )["x_next"]
            for _ in range(n_steps)
        ]
    )


@pytest.mark.parametrize("acquisition", ["random", "EI"])
def test_requesting_diagnostics_does_not_change_the_acquired_points(acquisition):
    # Plots and logging must not alter the optimization path.
    without = _step_points(acquisition, diagnostics=False)
    with_diagnostics = _step_points(acquisition, diagnostics=True)

    np.testing.assert_array_equal(without, with_diagnostics)


def test_acquisition_surface_is_repeatable_and_leaves_the_optimizer_rng_alone():
    x_init, y_init = _initial_data(n_init=6)
    optimizer = bo.SyntheticBayesianOptimizer(
        test_function="branin",
        x_init=x_init,
        y_init=y_init,
        acquisition_function="random",
        seed=42,
    )
    grid = np.linspace(-5, 10, 12).reshape(-1, 2)

    state_before = optimizer._rng.get_state()[1].copy()
    first = optimizer.acquisition_surface(grid)
    second = optimizer.acquisition_surface(grid)

    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(optimizer._rng.get_state()[1], state_before)


def test_invalid_acquisition_name_is_rejected_at_construction():
    x_init, y_init = _initial_data()

    with pytest.raises(ValueError, match="Invalid acquisition function 'EIX'"):
        bo.SyntheticBayesianOptimizer(
            test_function="branin",
            x_init=x_init,
            y_init=y_init,
            acquisition_function="EIX",
        )


def test_random_baseline_does_not_fit_a_gp_unless_diagnostics_are_requested():
    x_init, y_init = _initial_data()
    optimizer = bo.SyntheticBayesianOptimizer(
        test_function="branin",
        x_init=x_init,
        y_init=y_init,
        acquisition_function="random",
        n_acquire=2,
        seed=42,
    )

    optimizer.bayes_opt()
    assert optimizer.gp_model is None

    grid = np.array([[0.0, 5.0], [1.0, 6.0]])
    optimizer.step(x_grid=grid, return_diagnostics=True)
    assert optimizer.gp_model is not None


@pytest.mark.parametrize(
    "values",
    [
        np.array([-3.0, -1.0, -0.398]),  # negated Branin: all negative
        np.array([1000.0, 1000.5, 1001.0]),  # large values, small spread
        np.array([2.0, 5.0, 11.0]),  # ordinary positive values
        np.array([-4.0, 0.0, 6.0]),  # spans zero
    ],
)
def test_padded_y_limits_contain_all_values_with_proportional_padding(values):
    low, high = bo._padded_y_limits(values)

    assert low < values.min()
    assert high > values.max()
    span = values.max() - values.min()
    # Padding scales with the spread, not with the magnitude of the values.
    assert (values.min() - low) == pytest.approx(0.05 * span)
    assert (high - values.max()) == pytest.approx(0.05 * span)


@pytest.mark.parametrize("values", [np.array([2.0, 2.0]), np.array([1.0, np.inf])])
def test_padded_y_limits_defers_to_matplotlib_without_a_finite_range(values):
    assert bo._padded_y_limits(values) is None


def test_bayesian_optimization_leaves_the_global_random_state_alone():
    x_init, y_init = _initial_data()
    optimizer = bo.SyntheticBayesianOptimizer(
        test_function="branin",
        x_init=x_init,
        y_init=y_init,
        n_acquire=2,
        optimization_restarts=2,
        seed=42,
    )
    np.random.seed(123)
    torch.manual_seed(123)
    expected_np = np.random.get_state()[1].copy()
    expected_torch = torch.get_rng_state().clone()

    optimizer.bayes_opt()

    assert np.array_equal(np.random.get_state()[1], expected_np)
    assert torch.equal(torch.get_rng_state(), expected_torch)


def test_each_iteration_uses_a_different_seed_but_runs_repeat():
    x_init, y_init = _initial_data()
    optimizer = bo.SyntheticBayesianOptimizer(
        test_function="branin",
        x_init=x_init,
        y_init=y_init,
        n_acquire=3,
        optimization_restarts=2,
        seed=42,
    )

    seeds = []
    for _ in range(3):
        seeds.append(optimizer._iteration_seed())
        optimizer.step()

    assert len(set(seeds)) == 3
    assert seeds[0] == 42


def _dataset(n_rows=40):
    import pandas as pd

    rng = np.random.default_rng(0)
    x = rng.uniform(size=(n_rows, 2))
    y = -np.sum((x - 0.5) ** 2, axis=1)
    return pd.DataFrame(np.column_stack([x, y]), columns=["x0", "x1", "y"])


def _dataset_optimizer(acquisition="EI", n_init=5, n_acquire=3, df=None):
    return bo.DatasetBayesianOptimizer(
        df=_dataset() if df is None else df,
        n_init=n_init,
        acquisition_function=acquisition,
        n_acquire=n_acquire,
        optimization_restarts=1,
        seed=3,
    )


@pytest.mark.parametrize("acquisition", ["EI", "random"])
def test_dataset_step_never_selects_the_same_row_twice(acquisition):
    optimizer = _dataset_optimizer(acquisition, n_acquire=6)
    initial_rows = {tuple(row) for row in optimizer.x_init}

    picked = [optimizer.step()["selected_index"] for _ in range(6)]

    assert len(set(picked)) == 6
    # Nothing acquired duplicates an initial row either.
    acquired_rows = {tuple(row) for row in optimizer.x_acquired}
    assert not acquired_rows & initial_rows
    assert len(optimizer.remaining_indices) == 40 - 5 - 6


def test_dataset_step_raises_once_the_dataset_is_exhausted():
    optimizer = _dataset_optimizer("random", n_init=3, df=_dataset(5), n_acquire=5)

    optimizer.step()
    optimizer.step()

    with pytest.raises(ValueError, match="No dataset rows remain"):
        optimizer.step()


def test_bayes_opt_stops_early_when_the_dataset_runs_out():
    optimizer = _dataset_optimizer("random", n_init=3, df=_dataset(5), n_acquire=10)

    _x_all, y_all, history = optimizer.bayes_opt()

    assert len(y_all) == 5
    assert len(history) == 3


def test_dataset_bayes_opt_can_be_repeated_from_the_initial_design():
    optimizer = _dataset_optimizer("random")

    first = optimizer.bayes_opt()[1].copy()
    second = optimizer.bayes_opt()[1].copy()

    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("n_init", [0, 41])
def test_dataset_optimizer_rejects_an_invalid_n_init(n_init):
    with pytest.raises(ValueError, match="n_init"):
        _dataset_optimizer(n_init=n_init)


def test_dataset_optimizer_rejects_an_invalid_acquisition_before_selecting_rows():
    with pytest.raises(ValueError, match="Invalid acquisition function 'EIX'"):
        _dataset_optimizer("EIX")


def test_step_driven_history_includes_the_initial_best_value():
    n_steps = 3
    dataset = _dataset_optimizer("random", n_acquire=n_steps)
    for _ in range(n_steps):
        dataset.step()

    x_init, y_init = _initial_data()
    synthetic = bo.SyntheticBayesianOptimizer(
        test_function="branin",
        x_init=x_init,
        y_init=y_init,
        acquisition_function="random",
        n_acquire=n_steps,
        seed=1,
    )
    for _ in range(n_steps):
        synthetic.step()

    for optimizer, y_start in ((dataset, dataset.y_init), (synthetic, y_init)):
        assert len(optimizer.y_max_history) == n_steps + 1
        assert optimizer.y_max_history[0] == np.max(y_start)
        assert np.all(np.diff(optimizer.y_max_history) >= 0)


def test_both_optimizers_share_the_step_snapshot_keys():
    x_init, y_init = _initial_data()
    synthetic = bo.SyntheticBayesianOptimizer(
        test_function="branin",
        x_init=x_init,
        y_init=y_init,
        acquisition_function="random",
        seed=1,
    )
    dataset = _dataset_optimizer("random")

    shared = {"x_next", "y_next", "y_max", "x_best"}
    synthetic_keys = set(synthetic.step())
    dataset_keys = set(dataset.step())

    assert shared <= synthetic_keys
    assert shared <= dataset_keys
    assert "acquired_max" not in synthetic_keys | dataset_keys
    assert dataset_keys - synthetic_keys == {"selected_index"}


@pytest.mark.parametrize(
    "name",
    ["ackley", "branin", "griewank", "holder_table", "parabola", "six_hump_camel"],
)
def test_global_optima_match_the_test_function_itself(name):
    locations, value = bo.get_synth_global_optima(name)
    function = load_test_function(name)

    assert len(locations) >= 1
    values_at_optima = function(torch.tensor(locations, dtype=torch.float64))
    np.testing.assert_allclose(values_at_optima.numpy(), value, atol=1e-3)

    # No point in the domain beats the reported optimum, since these are maximized.
    bounds = np.array(function._bounds)
    grid = np.random.default_rng(0).uniform(bounds[:, 0], bounds[:, 1], (2000, 2))
    assert function(torch.tensor(grid)).max().item() <= value + 1e-6


def test_global_optima_values_print_without_a_negative_zero():
    for name in ("ackley", "griewank", "parabola"):
        value = bo.get_synth_global_optima(name)[1]
        assert str(value) == "0.0"


def test_global_optima_rejects_an_unknown_function():
    with pytest.raises(ValueError, match="not found"):
        bo.get_synth_global_optima("not_a_function")
