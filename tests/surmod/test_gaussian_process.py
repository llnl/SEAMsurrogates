import numpy as np
import pytest
import torch

from surmod.gaussian_process import (
    GPSurrogate,
    MaternKernel,
    PeriodicKernel,
    RBFKernel,
    ScaleKernel,
    fit_gpytorch_mll_multistart,
)


@pytest.fixture
def train_data():
    x = np.linspace(0.0, 1.0, 8).reshape(-1, 1)
    y = np.sin(2 * np.pi * x).ravel()
    return x, y


@pytest.fixture
def test_data():
    x = np.linspace(0.1, 0.9, 4).reshape(-1, 1)
    y = np.sin(2 * np.pi * x).ravel()
    return x, y


@pytest.fixture
def surrogate(train_data, test_data):
    x_train, y_train = train_data
    x_test, y_test = test_data
    gp = GPSurrogate(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        kernel="rbf",
        optimization_restarts=1,
    )
    gp.fit()
    return gp


def test_init_shapes_and_types(train_data, test_data):
    x_train, y_train = train_data
    x_test, y_test = test_data

    gp = GPSurrogate(x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)

    assert isinstance(gp.x_train, torch.Tensor)
    assert isinstance(gp.y_train, torch.Tensor)
    assert gp.x_train.dtype == torch.float64
    assert gp.y_train.dtype == torch.float64
    assert gp.x_train.shape == (8, 1)
    assert gp.y_train.shape == (8, 1)
    assert gp.x_test.shape == (4, 1)
    assert gp.y_test.shape == (4, 1)
    assert gp.model is not None
    assert gp.mll is not None


@pytest.mark.parametrize(
    "kernel_name,expected_type",
    [
        ("rbf", RBFKernel),
        ("matern", MaternKernel),
        ("periodic", PeriodicKernel),
    ],
)
def test_get_covar_module_kernel_types(train_data, kernel_name, expected_type):
    x_train, y_train = train_data
    gp = GPSurrogate(x_train=x_train, y_train=y_train, kernel=kernel_name)
    covar = gp._get_covar_module()

    assert isinstance(covar, ScaleKernel)
    assert isinstance(covar.base_kernel, expected_type)


def test_invalid_kernel_raises(train_data):
    x_train, y_train = train_data
    with pytest.raises(ValueError, match="kernel must be"):
        GPSurrogate(x_train=x_train, y_train=y_train, kernel="bad_kernel")


def test_predict_uses_x_test_when_no_argument(surrogate):
    mean, std = surrogate.predict()

    assert isinstance(mean, np.ndarray)
    assert isinstance(std, np.ndarray)
    assert mean.shape == (4,)
    assert std.shape == (4,)
    assert np.all(std >= 0.0)


def test_predict_with_explicit_x_numpy(surrogate):
    x = np.array([[0.2], [0.4], [0.6]])
    mean, std = surrogate.predict(x)

    assert mean.shape == (3,)
    assert std.shape == (3,)


def test_predict_with_explicit_x_tensor(surrogate):
    x = torch.tensor([[0.2], [0.4]], dtype=torch.float64)
    mean, std = surrogate.predict(x)

    assert mean.shape == (2,)
    assert std.shape == (2,)


@pytest.mark.filterwarnings("ignore:The GP has not been fit")
def test_predict_raises_without_any_inputs(train_data):
    x_train, y_train = train_data
    gp = GPSurrogate(x_train=x_train, y_train=y_train)
    gp.model.eval()

    with pytest.raises(ValueError, match="No prediction data provided"):
        gp.predict()


def test_evaluate_returns_metrics(surrogate):
    results = surrogate.evaluate()

    assert set(results.keys()) == {"mse", "rmse", "coverage", "mean", "std"}
    assert isinstance(results["mse"], float)
    assert isinstance(results["rmse"], float)
    assert isinstance(results["coverage"], float)
    assert results["mean"].shape == (4,)
    assert results["std"].shape == (4,)
    assert 0.0 <= results["coverage"] <= 1.0


def test_evaluate_raises_without_test_data(train_data):
    x_train, y_train = train_data
    gp = GPSurrogate(x_train=x_train, y_train=y_train)

    with pytest.raises(ValueError, match="x_test and y_test must be provided"):
        gp.evaluate()


def test_compute_max_error():
    output = np.array([1.0, 4.0, 2.0])
    target = np.array([1.5, 1.0, 2.5])
    inputs = np.array([[10.0], [20.0], [30.0]])

    max_err, x_at_max = GPSurrogate.compute_max_error(output, target, inputs)

    assert max_err == pytest.approx(3.0)
    assert np.array_equal(x_at_max, np.array([20.0]))


def test_sample_posterior_shape_with_explicit_x(surrogate):
    x = np.array([[0.2], [0.5], [0.8]])
    samples = surrogate.sample_posterior(x=x, n_samples=5)

    assert isinstance(samples, np.ndarray)
    assert samples.shape == (5, 3)


def test_sample_posterior_uses_x_test(surrogate):
    samples = surrogate.sample_posterior(n_samples=2)
    assert samples.shape == (2, 4)


@pytest.mark.filterwarnings("ignore:The GP has not been fit")
def test_sample_posterior_raises_without_inputs(train_data):
    x_train, y_train = train_data
    gp = GPSurrogate(x_train=x_train, y_train=y_train)

    with pytest.raises(ValueError, match="No input data provided"):
        gp.sample_posterior()


def test_posterior_gradient_shape(surrogate):
    x = np.array([[0.25], [0.75]])
    grad = surrogate.posterior_gradient(x)

    assert isinstance(grad, np.ndarray)
    assert grad.shape == (2, 1)


def test_plot_test_predictions_saves_file(surrogate, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    surrogate.plot_test_predictions("unit_test_plot")

    plot_dir = tmp_path / "plots"
    files = list(plot_dir.glob("unit_test_plot_test_predictions_*.png"))

    assert plot_dir.exists()
    assert len(files) == 1


def test_plot_test_predictions_raises_without_test_data(train_data):
    x_train, y_train = train_data
    gp = GPSurrogate(x_train=x_train, y_train=y_train)

    with pytest.raises(ValueError, match="x_test and y_test must be provided"):
        gp.plot_test_predictions("test_dataset")


def test_fit_runs_on_small_dataset(train_data, test_data):
    x_train, y_train = train_data
    x_test, y_test = test_data

    gp = GPSurrogate(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        optimization_restarts=1,
    )
    gp.fit()

    mean, std = gp.predict()
    assert mean.shape == (4,)
    assert std.shape == (4,)


@pytest.mark.parametrize(
    "bounds_kwargs",
    [
        {"lengthscale_bounds": (0.5, 2.0)},
        {"lengthscale_bounds": (20.0, 50.0)},
        {"outputscale_bounds": (20.0, 50.0)},
        {"outputscale_bounds": (1e-6, 1e-5)},
        {"noise_bounds": (0.2, 0.5)},
    ],
)
def test_fit_works_with_bounds_outside_default_restart_range(train_data, bounds_kwargs):
    # Random restarts used to start from a hard-coded range and crashed when the
    # user's bounds did not contain it.
    x_train, y_train = train_data

    gp = GPSurrogate(
        x_train=x_train,
        y_train=y_train,
        optimization_restarts=2,
        seed=0,
        **bounds_kwargs,
    )
    gp.fit()

    params = gp.get_fitted_parameters()
    if "lengthscale_bounds" in bounds_kwargs:
        low, high = bounds_kwargs["lengthscale_bounds"]
        assert all(low <= value <= high for value in params["lengthscale"])
    if "outputscale_bounds" in bounds_kwargs:
        low, high = bounds_kwargs["outputscale_bounds"]
        assert low <= params["outputscale"] <= high
    if "noise_bounds" in bounds_kwargs:
        low, high = bounds_kwargs["noise_bounds"]
        assert low <= params["noise"] <= high


def test_fit_is_reproducible_for_a_given_seed(train_data):
    x_train, y_train = train_data

    def fitted_lengthscale():
        gp = GPSurrogate(
            x_train=x_train, y_train=y_train, optimization_restarts=2, seed=5
        )
        gp.fit()
        return gp.get_fitted_parameters()["lengthscale"]

    assert fitted_lengthscale() == fitted_lengthscale()


@pytest.mark.parametrize(
    "name", ["lengthscale_bounds", "noise_bounds", "outputscale_bounds"]
)
@pytest.mark.parametrize(
    "bounds",
    [
        (5.0, 1.0),
        (2.0, 2.0),
        (float("nan"), 1.0),
        (1.0, float("nan")),
        (0.0, 1.0),
        (-1.0, 1.0),
        (-5.0, -1.0),
    ],
)
def test_invalid_bounds_raise_clear_error(train_data, name, bounds):
    x_train, y_train = train_data

    with pytest.raises(ValueError, match=f"{name} must satisfy 0 < low < high"):
        GPSurrogate(x_train=x_train, y_train=y_train, **{name: bounds})


@pytest.mark.parametrize("restarts", [0, -1])
def test_non_positive_optimization_restarts_raise_clear_error(train_data, restarts):
    x_train, y_train = train_data

    with pytest.raises(ValueError, match="optimization_restarts must be at least 1"):
        GPSurrogate(x_train=x_train, y_train=y_train, optimization_restarts=restarts)


@pytest.mark.parametrize("restarts", [0, -1])
def test_multistart_fit_rejects_non_positive_restarts(restarts):
    with pytest.raises(ValueError, match="n_restarts must be at least 1"):
        fit_gpytorch_mll_multistart(lambda: None, n_restarts=restarts)


@pytest.mark.parametrize("bounds", [(1.0,), (1.0, 2.0, 3.0), 5.0])
def test_bounds_that_are_not_a_pair_raise_clear_error(train_data, bounds):
    x_train, y_train = train_data

    with pytest.raises(ValueError, match="lengthscale_bounds must be a"):
        GPSurrogate(x_train=x_train, y_train=y_train, lengthscale_bounds=bounds)


@pytest.mark.parametrize(
    "name, bounds",
    [
        ("lengthscale_bounds", (0.5, 2.0)),
        ("noise_bounds", (1e-6, 1e-2)),
        ("outputscale_bounds", (0.1, 100.0)),
    ],
)
def test_valid_bounds_are_accepted(train_data, name, bounds):
    x_train, y_train = train_data

    gp = GPSurrogate(x_train=x_train, y_train=y_train, **{name: bounds})

    assert getattr(gp, name) == bounds


def test_periodic_kernel_with_isotropic_raises_clear_error(train_data):
    x_train, y_train = train_data

    with pytest.raises(ValueError, match="periodic.*does not support isotropic"):
        GPSurrogate(x_train=x_train, y_train=y_train, kernel="periodic", isotropic=True)


@pytest.mark.parametrize(
    "kernel, isotropic",
    [
        ("rbf", False),
        ("rbf", True),
        ("matern", False),
        ("matern", True),
        ("periodic", False),
    ],
)
def test_supported_kernel_and_isotropy_combinations_build(
    train_data, kernel, isotropic
):
    x_train, y_train = train_data

    gp = GPSurrogate(
        x_train=x_train, y_train=y_train, kernel=kernel, isotropic=isotropic
    )

    assert gp.model is not None


@pytest.mark.parametrize("fixed_noise", [1e-14, 1e-10, 1e-3, 0.5])
def test_fixed_noise_is_used_whatever_the_noise_bounds(train_data, fixed_noise):
    # The noise is not optimized when fixed, so it need not lie inside the
    # default noise bounds of (1e-8, 1e-1).
    x_train, y_train = train_data

    gp = GPSurrogate(
        x_train=x_train,
        y_train=y_train,
        fixed_noise=fixed_noise,
        optimization_restarts=2,
        seed=0,
    )
    gp.fit()

    assert gp.get_fitted_parameters()["noise"] == pytest.approx(fixed_noise, rel=1e-6)


def test_fixed_noise_ignores_noise_bounds(train_data):
    x_train, y_train = train_data

    # Reversed bounds would normally be rejected.
    gp = GPSurrogate(
        x_train=x_train,
        y_train=y_train,
        fixed_noise=0.05,
        noise_bounds=(5.0, 1.0),
    )

    assert gp.fixed_noise == 0.05


@pytest.mark.parametrize("fixed_noise", [0.0, -1e-3, float("nan")])
def test_non_positive_fixed_noise_raises_clear_error(train_data, fixed_noise):
    x_train, y_train = train_data

    with pytest.raises(ValueError, match="fixed_noise must be positive"):
        GPSurrogate(x_train=x_train, y_train=y_train, fixed_noise=fixed_noise)


def test_noise_bounds_are_still_checked_when_noise_is_not_fixed(train_data):
    x_train, y_train = train_data

    with pytest.raises(ValueError, match="noise_bounds must satisfy"):
        GPSurrogate(x_train=x_train, y_train=y_train, noise_bounds=(5.0, 1.0))


def _max_error_case(n_samples=6, worst_row=4):
    inputs = np.arange(n_samples * 2, dtype=float).reshape(n_samples, 2)
    target = np.zeros(n_samples)
    output = np.zeros(n_samples)
    output[worst_row] = 5.0
    return inputs, output, target, worst_row


@pytest.mark.parametrize("output_shape", ["flat", "column"])
@pytest.mark.parametrize("target_shape", ["flat", "column"])
def test_compute_max_error_finds_the_right_row_for_any_vector_shape(
    output_shape, target_shape
):
    # A flat array and a column vector must line up row by row rather than
    # broadcasting against each other.
    inputs, output, target, worst_row = _max_error_case()
    if output_shape == "column":
        output = output.reshape(-1, 1)
    if target_shape == "column":
        target = target.reshape(-1, 1)

    max_err, x_at_max = GPSurrogate.compute_max_error(output, target, inputs)

    assert max_err == pytest.approx(5.0)
    assert np.array_equal(x_at_max, inputs[worst_row])


@pytest.mark.parametrize("worst_row, worst_col", [(1, 0), (4, 2), (5, 1)])
def test_compute_max_error_with_several_outputs_returns_the_input_row(
    worst_row, worst_col
):
    n_samples, n_outputs = 6, 3
    inputs = np.arange(n_samples * 2, dtype=float).reshape(n_samples, 2)
    target = np.zeros((n_samples, n_outputs))
    output = np.zeros((n_samples, n_outputs))
    output[worst_row, worst_col] = 7.0

    max_err, x_at_max = GPSurrogate.compute_max_error(output, target, inputs)

    assert max_err == pytest.approx(7.0)
    assert np.array_equal(x_at_max, inputs[worst_row])


def test_compute_max_error_uses_absolute_error():
    inputs = np.array([[1.0], [2.0], [3.0]])
    output = np.array([0.0, -9.0, 1.0])
    target = np.zeros(3)

    max_err, x_at_max = GPSurrogate.compute_max_error(output, target, inputs)

    assert max_err == pytest.approx(9.0)
    assert np.array_equal(x_at_max, np.array([2.0]))


def test_compute_max_error_rejects_output_and_target_of_different_size():
    inputs = np.zeros((4, 2))

    with pytest.raises(ValueError, match="same size"):
        GPSurrogate.compute_max_error(np.zeros(4), np.zeros(5), inputs)


def test_compute_max_error_rejects_row_count_that_does_not_match_inputs():
    inputs = np.zeros((4, 2))

    with pytest.raises(ValueError, match="not a multiple"):
        GPSurrogate.compute_max_error(np.zeros(6), np.zeros(6), inputs)


def test_fit_leaves_the_global_random_state_alone(train_data):
    x_train, y_train = train_data
    np.random.seed(123)
    torch.manual_seed(123)
    expected_np = np.random.get_state()[1].copy()
    expected_torch = torch.get_rng_state().clone()

    GPSurrogate(x_train=x_train, y_train=y_train, optimization_restarts=2, seed=5).fit()

    assert np.array_equal(np.random.get_state()[1], expected_np)
    assert torch.equal(torch.get_rng_state(), expected_torch)


def _coverage_from_plot(monkeypatch, gp, **plot_kwargs):
    """Run plot_test_predictions and return the coverage the plot would show."""
    captured = {}

    def fake_parity_plot(**kwargs):
        observed = np.asarray(kwargs["observed_values"])
        predicted = np.asarray(kwargs["predicted_values"])
        if kwargs.get("interval_bounds") is not None:
            lower, upper = (np.asarray(b) for b in kwargs["interval_bounds"])
        else:
            half_width = 1.96 * np.asarray(kwargs["uncertainty"])
            lower, upper = predicted - half_width, predicted + half_width
        captured["coverage"] = float(np.mean((observed >= lower) & (observed <= upper)))

    monkeypatch.setattr("surmod.gaussian_process.save_parity_plot", fake_parity_plot)
    gp.plot_test_predictions("unit_test_plot", **plot_kwargs)
    return captured["coverage"]


def test_logged_and_plotted_coverage_agree(train_data, test_data, monkeypatch):
    # Use noisy targets so the nugget changes the intervals.
    x_train, y_train = train_data
    x_test, y_test = test_data
    rng = np.random.default_rng(0)
    gp = GPSurrogate(
        x_train=x_train,
        y_train=y_train + rng.normal(scale=0.2, size=y_train.shape),
        x_test=x_test,
        y_test=y_test + rng.normal(scale=0.2, size=y_test.shape),
        optimization_restarts=2,
        seed=0,
    )
    gp.fit()

    assert _coverage_from_plot(monkeypatch, gp) == pytest.approx(
        gp.evaluate()["coverage"]
    )


def test_evaluate_intervals_include_the_nugget_by_default(surrogate):
    with_nugget = surrogate.evaluate()
    without_nugget = surrogate.evaluate(include_nugget=False)

    assert np.all(with_nugget["std"] >= without_nugget["std"])
    assert np.any(with_nugget["std"] > without_nugget["std"])


def test_plot_back_transforms_log_outputs_and_keeps_coverage(
    train_data, test_data, monkeypatch
):
    x_train, y_train = train_data
    x_test, y_test = test_data
    gp = GPSurrogate(
        x_train=x_train,
        y_train=np.log(y_train + 2.0),
        x_test=x_test,
        y_test=np.log(y_test + 2.0),
        optimization_restarts=1,
        seed=0,
    )
    gp.fit()

    # exp is increasing, so back-transforming the intervals must not change which
    # test points they contain.
    assert _coverage_from_plot(
        monkeypatch, gp, inverse_transform=np.exp
    ) == pytest.approx(gp.evaluate()["coverage"])


def test_gp_fit_without_a_seed_is_reproducible_and_uses_the_default_seed(train_data):
    x_train, y_train = train_data

    def fitted_lengthscale(**kwargs):
        gp = GPSurrogate(
            x_train=x_train, y_train=y_train, optimization_restarts=2, **kwargs
        )
        gp.fit()
        return gp.get_fitted_parameters()["lengthscale"]

    # Different global states, no seed given: the default seed makes the fit repeat.
    np.random.seed(1)
    torch.manual_seed(1)
    first = fitted_lengthscale()
    np.random.seed(2)
    torch.manual_seed(2)
    second = fitted_lengthscale()

    assert first == second
    assert first == fitted_lengthscale(seed=42)


def test_unfitted_gp_is_not_marked_fitted(train_data):
    x_train, y_train = train_data

    assert not GPSurrogate(x_train=x_train, y_train=y_train).is_fitted


@pytest.mark.parametrize(
    "method", ["predict", "sample_posterior", "posterior_gradient"]
)
def test_using_an_unfitted_gp_warns(train_data, method):
    x_train, y_train = train_data
    gp = GPSurrogate(x_train=x_train, y_train=y_train)

    with pytest.warns(UserWarning, match="has not been fit"):
        getattr(gp, method)(x_train)


@pytest.mark.parametrize(
    "method", ["predict", "sample_posterior", "posterior_gradient"]
)
def test_using_a_fitted_gp_does_not_warn(surrogate, method, recwarn):
    assert surrogate.is_fitted

    getattr(surrogate, method)(np.array([[0.25], [0.75]]))

    assert not [w for w in recwarn if "has not been fit" in str(w.message)]


def test_fitted_mll_is_attached_to_fitted_model(surrogate):
    assert surrogate.mll.model is surrogate.model
    assert surrogate.mll.likelihood is surrogate.model.likelihood
