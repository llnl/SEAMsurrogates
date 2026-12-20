"""
Gaussian process surrogate modeling with BoTorch and GPyTorch.
"""

import copy
import logging
import warnings
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from botorch.exceptions.errors import ModelFittingError
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from gpytorch.constraints import Interval, Positive
from gpytorch.kernels import MaternKernel, PeriodicKernel, RBFKernel, ScaleKernel
from gpytorch.mlls import ExactMarginalLogLikelihood
from numpy.typing import NDArray
from sklearn.metrics import mean_squared_error, root_mean_squared_error

from surmod import test_functions
from surmod.utils import save_figure, save_parity_plot

logger = logging.getLogger(__name__)


def _validate_bounds(name: str, bounds: tuple[float, float]) -> None:
    """
    Check that a pair of bounds is a valid interval for a positive parameter.

    Lengthscales, noise variances, and output scales must all be positive, so
    the lower bound has to be above zero.

    Args:
        name: Name of the argument, used in the error message.
        bounds: ``(low, high)`` pair to check.

    Raises:
        ValueError: If ``bounds`` is not a pair, or if ``0 < low < high`` does
            not hold, which also rejects equal bounds and NaN values.
    """
    try:
        low, high = bounds
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be a (low, high) pair, got {bounds!r}."
        ) from None

    if not 0 < low < high:
        raise ValueError(f"{name} must satisfy 0 < low < high, got ({low}, {high}).")


def _sample_log_uniform(
    constraint, default_range: tuple[float, float], rng: np.random.RandomState
) -> float:
    """
    Draw a random starting value log-uniformly within a parameter constraint.

    The draw uses the overlap of the constraint's bounds and ``default_range``,
    so constraints that contain the default range behave as they always did. If
    there is no overlap, for example when the user supplies narrow or shifted
    bounds, the constraint's own bounds are used so the value is always valid.

    Args:
        constraint: GPyTorch interval constraint with ``lower_bound`` and
            ``upper_bound``.
        default_range: Preferred ``(low, high)`` range for starting values.
        rng: Random number generator used for the draw.

    Returns:
        A starting value inside the constraint's bounds.
    """
    low = float(constraint.lower_bound.item())
    high = float(constraint.upper_bound.item())

    start_low = max(low, default_range[0])
    start_high = min(high, default_range[1])

    if start_high <= start_low:
        start_low, start_high = max(low, 1e-16), high

    if start_high <= start_low or not np.isfinite(start_high):
        return start_low

    return float(10 ** rng.uniform(np.log10(start_low), np.log10(start_high)))


def fit_gpytorch_mll_multistart(
    build_model_and_mll,
    n_restarts: int = 10,
    seed: int = 42,
) -> tuple[SingleTaskGP, ExactMarginalLogLikelihood, float]:
    """
    Fit a Gaussian process marginal log likelihood from multiple random starts.

    Each restart constructs a new model and marginal log likelihood, randomly
    initializes supported hyperparameters, fits the model, and evaluates its
    loss. The model with the lowest finite loss is returned.

    Args:
        build_model_and_mll: Callable that returns a newly initialized
            ``(model, mll)`` pair.
        n_restarts: Number of independent fitting attempts. Defaults to 10.
        seed: Random seed for reproducible initialization.

    Raises:
        ValueError: If ``n_restarts`` is less than 1.
        RuntimeError: If all fitting attempts fail or produce non-finite losses.

    Returns:
        A tuple containing the best fitted model, its marginal log likelihood,
        and the corresponding loss value.
    """
    if n_restarts < 1:
        raise ValueError(f"n_restarts must be at least 1, got {n_restarts}.")

    # Seed an isolated generator, and scope the torch seed to this call, so fitting
    # reproduces for a given seed without changing the caller's global random state.
    rng = np.random.RandomState(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return _multistart_fit(build_model_and_mll, n_restarts, rng)


def _multistart_fit(
    build_model_and_mll,
    n_restarts: int,
    rng: np.random.RandomState,
) -> tuple[SingleTaskGP, ExactMarginalLogLikelihood, float]:
    """Run the restarts for ``fit_gpytorch_mll_multistart`` and return the best fit."""
    best_model: SingleTaskGP | None = None
    best_mll: ExactMarginalLogLikelihood | None = None
    best_loss = float("inf")

    for i in range(n_restarts):
        model, mll = build_model_and_mll()
        model.train()
        mll.train()

        with torch.no_grad():
            if hasattr(model.covar_module.base_kernel, "lengthscale"):
                base_kernel: Any = model.covar_module.base_kernel
                model.covar_module.base_kernel.lengthscale = _sample_log_uniform(
                    base_kernel.raw_lengthscale_constraint, (1e-2, 10.0), rng
                )

            if hasattr(model.covar_module, "outputscale"):
                covar_module: Any = model.covar_module
                model.covar_module.outputscale = _sample_log_uniform(
                    covar_module.raw_outputscale_constraint, (1e-1, 10.0), rng
                )

            if hasattr(model.likelihood, "noise") and not _noise_is_fixed(model):
                noise_constraint = model.likelihood.noise_covar.raw_noise_constraint
                model.likelihood.noise = _sample_log_uniform(
                    noise_constraint, (1e-16, float("inf")), rng
                )

        abnormal = False
        fit_failed = False
        warning_msgs = []

        try:
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always")
                fit_gpytorch_mll(mll)

            for w in caught_warnings:
                msg = str(w.message)
                if "ABNORMAL" in msg or "OptimizationStatus.FAILURE" in msg:
                    abnormal = True
                    warning_msgs.append(msg)

        except (ModelFittingError, RuntimeError, ValueError) as e:
            fit_failed = True
            warning_msgs.append(f"{type(e).__name__}: {e}")

        model.train()
        mll.train()

        try:
            with torch.no_grad():
                output = model(model.train_inputs[0])
                loss = -mll(output, model.train_targets).item()
        except (RuntimeError, ValueError) as e:
            logger.warning(
                "restart %d/%d, failed to evaluate loss: %s", i + 1, n_restarts, e
            )
            for msg in warning_msgs:
                logger.warning("  warning: %s", msg)
            continue

        if not np.isfinite(loss):
            logger.warning(
                "restart %d/%d, loss is not finite, skipping", i + 1, n_restarts
            )
            for msg in warning_msgs:
                logger.warning("  warning: %s", msg)
            continue

        if fit_failed:
            status = "FIT_FAILED_BUT_SCORED"
        elif abnormal:
            status = "ABNORMAL"
        else:
            status = "OK"

        logger.info(
            "restart %d/%d, loss=%.6f, status=%s", i + 1, n_restarts, loss, status
        )

        for msg in warning_msgs:
            logger.warning("  warning: %s", msg)

        if loss < best_loss:
            best_loss = loss
            # Copy together so the MLL keeps pointing at the copied model.
            best_model, best_mll = copy.deepcopy((model, mll))

    if best_model is None or best_mll is None:
        raise RuntimeError("All multistart GP fits failed or produced invalid losses.")

    return best_model, best_mll, best_loss


def _noise_is_fixed(model) -> bool:
    """
    Determine whether the model's likelihood noise parameter is fixed.

    Args:
        model: Gaussian process model whose likelihood is checked.

    Returns:
        ``True`` if the likelihood noise parameter does not require gradients,
        indicating that it is fixed, otherwise ``False``.
    """
    return (
        hasattr(model.likelihood, "noise_covar")
        and not model.likelihood.noise_covar.raw_noise.requires_grad
    )


class GPSurrogate:
    """
    Gaussian Process surrogate model using BoTorch SingleTaskGP.

    This class stores training and optional test data, optionally applies
    input normalization and output standardization, fits a GP model with
    BoTorch, and provides prediction, evaluation, and plotting utilities.

    Args:
        x_train: Training input array of shape (n_train, n_features).
        y_train: Training target array of shape (n_train,) or (n_train, 1).
        x_test: Optional test input array of shape (n_test, n_features).
        y_test: Optional test target array of shape (n_test,) or (n_test, 1).
        kernel: Kernel type, one of "rbf", "matern", or "periodic".
        isotropic: If True, use a shared lengthscale. If False, use different lengthscales for each input.
        scale_x: Whether to normalize inputs to the unit cube.
        scale_outputs: Whether to standardize outputs.
        lengthscale_bounds: Bounds on the lengthscale parameter(s), current option is for inputs scaled to [0,1]. Defaults to [1e-2,10]
        noise_bounds: Bounds on the nugget parameter, default is assuming output scaled to mean 0, variance 1. Defaults to [1e-8,1e-1]
        seed: Random seed for reproducible hyperparameter optimization.
    """

    def __init__(
        self,
        x_train: NDArray,
        y_train: NDArray,
        x_test: NDArray | None = None,
        y_test: NDArray | None = None,
        kernel: str = "rbf",
        isotropic: bool = False,
        scale_x: bool = True,
        scale_outputs: bool = True,
        lengthscale_bounds: tuple[float, float] = (1e-2, 10.0),
        noise_bounds: tuple[float, float] = (1e-8, 1e-1),
        outputscale_bounds: tuple[float, float] = (1e-3, 1e3),
        optimization_restarts: int = 3,
        fixed_noise: float | None = None,
        seed: int = 42,
    ) -> None:
        """
        Initialize the GP surrogate model.

        Args:
            x_train: Training inputs.
            y_train: Training outputs.
            x_test: Optional test inputs.
            y_test: Optional test outputs.
            kernel: Covariance kernel type.
            isotropic: Whether to use isotropic lengthscales.
            scale_x: Whether to normalize inputs.
            scale_outputs: Whether to standardize outputs.
            lengthscale_bounds: Bounds on the lengthscale parameter(s). These
                defaults assume inputs scaled to ``[0, 1]``.
            noise_bounds: Bounds on the nugget parameter. These defaults assume
                outputs scaled to mean 0 and variance 1.
            outputscale_bounds: Bounds on the variance scale parameter. These
                defaults assume outputs scaled to mean 0 and variance 1.
            optimization_restarts: Number of random hyperparameter
                optimization restarts.
            fixed_noise: Optional fixed likelihood noise value. When given,
                the noise is not optimized and ``noise_bounds`` is ignored.
            seed: Random seed for reproducible hyperparameter optimization.

        Raises:
            ValueError: If ``lengthscale_bounds``, ``noise_bounds``, or
                ``outputscale_bounds`` is not a ``(low, high)`` pair with
                ``0 < low < high``, or if ``fixed_noise`` is not positive.
                ``noise_bounds`` is only checked when ``fixed_noise`` is not
                given. Also raised if ``optimization_restarts`` is less than 1.
        """
        if optimization_restarts < 1:
            raise ValueError(
                f"optimization_restarts must be at least 1, got {optimization_restarts}."
            )

        self.x_train: torch.Tensor = torch.as_tensor(x_train, dtype=torch.float64)
        self.y_train: torch.Tensor = torch.as_tensor(
            y_train, dtype=torch.float64
        ).reshape(-1, 1)

        self.x_test: torch.Tensor | None = (
            None if x_test is None else torch.as_tensor(x_test, dtype=torch.float64)
        )
        self.y_test: torch.Tensor | None = (
            None
            if y_test is None
            else torch.as_tensor(y_test, dtype=torch.float64).reshape(-1, 1)
        )

        self.kernel: str = kernel
        self.isotropic: bool = isotropic
        self.scale_x: bool = scale_x
        self.scale_outputs: bool = scale_outputs
        self.optimization_restarts: int = optimization_restarts
        self.seed: int = seed
        self.is_fitted: bool = False
        self.model: SingleTaskGP | None = None
        self.mll: ExactMarginalLogLikelihood | None = None
        _validate_bounds("lengthscale_bounds", lengthscale_bounds)
        if fixed_noise is None:
            _validate_bounds("noise_bounds", noise_bounds)
        elif not fixed_noise > 0:
            raise ValueError(f"fixed_noise must be positive, got {fixed_noise}.")
        _validate_bounds("outputscale_bounds", outputscale_bounds)
        self.lengthscale_bounds = lengthscale_bounds
        self.noise_bounds = noise_bounds
        self.outputscale_bounds = outputscale_bounds
        self.fixed_noise = fixed_noise
        self._build_model()

    def _get_covar_module(self) -> ScaleKernel:
        """
        Construct the covariance module for the GP model.

        Returns:
            A scaled kernel module.

        Raises:
            ValueError: If the kernel type is unsupported, or if the periodic
                kernel is requested with ``isotropic=True``.
        """
        if self.kernel == "periodic" and self.isotropic:
            # GPyTorch's PeriodicKernel cannot be built without ard_num_dims.
            raise ValueError("kernel='periodic' does not support isotropic=True.")

        input_dim = self.x_train.shape[1]
        ard_num_dims = None if self.isotropic else input_dim
        lengthscale_constraint = Interval(*self.lengthscale_bounds)

        if self.kernel == "rbf":
            base_kernel = RBFKernel(
                ard_num_dims=ard_num_dims, lengthscale_constraint=lengthscale_constraint
            )
        elif self.kernel == "matern":
            base_kernel = MaternKernel(
                nu=2.5,
                ard_num_dims=ard_num_dims,
                lengthscale_constraint=lengthscale_constraint,
            )
        elif self.kernel == "periodic":
            base_kernel = PeriodicKernel(
                ard_num_dims=ard_num_dims,
                lengthscale_constraint=lengthscale_constraint,
            )
        else:
            raise ValueError("kernel must be 'rbf', 'matern', or 'periodic'")

        outputscale_constraint = Interval(*self.outputscale_bounds)
        return ScaleKernel(
            base_kernel,
            outputscale_constraint=outputscale_constraint,
        )

    def _warn_if_unfitted(self) -> None:
        """Warn that the model still has its initial, unoptimized hyperparameters."""
        if not self.is_fitted:
            warnings.warn(
                "The GP has not been fit, so its predictions use the initial "
                "hyperparameters. Call fit() first.",
                UserWarning,
                stacklevel=3,
            )

    def _build_fresh_model_and_mll(self):
        self._build_model()
        return self.model, self.mll

    def _build_model(self) -> None:
        """
        Build the BoTorch SingleTaskGP model.

        Applies optional input and output transforms.

        Returns:
            None
        """
        input_transform = Normalize(d=self.x_train.shape[1]) if self.scale_x else None
        outcome_transform = Standardize(m=1) if self.scale_outputs else None

        self.model = SingleTaskGP(
            train_X=self.x_train,
            train_Y=self.y_train,
            covar_module=self._get_covar_module(),
            input_transform=input_transform,
            outcome_transform=outcome_transform,
        )
        likelihood: Any = self.model.likelihood
        if self.fixed_noise is None:
            noise_constraint = Interval(*self.noise_bounds)
        else:
            # The noise is not optimized, so noise_bounds do not apply.
            noise_constraint = Positive()
        likelihood.noise_covar.register_constraint("raw_noise", noise_constraint)

        if self.fixed_noise is not None:
            with torch.no_grad():
                likelihood.noise = float(self.fixed_noise)
            likelihood.raw_noise.requires_grad_(False)

        self.mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)

    def fit(self) -> None:
        """
        Fit the GP model by maximizing the exact marginal log likelihood.

        Returns:
            None
        """
        best_model, best_mll, best_loss = fit_gpytorch_mll_multistart(
            self._build_fresh_model_and_mll,
            n_restarts=self.optimization_restarts,
            seed=self.seed,
        )

        if best_model is None or best_mll is None:
            raise RuntimeError("Multistart fitting failed to produce a model.")

        self.model = best_model
        self.mll = best_mll
        self.is_fitted = True
        logger.info("best loss: %.6f", best_loss)
        self.model.eval()
        self.mll.eval()

    def predict(
        self,
        x: NDArray | torch.Tensor | None = None,
        include_nugget: bool = False,
    ) -> tuple[NDArray, NDArray]:
        """
        Predict posterior mean and standard deviation for input points.

        Args:
            x: Optional input points. If omitted, stored ``x_test`` values are
                used.
            include_nugget: If ``True``, include observation noise in the
                predictive uncertainty.

        Returns:
            A tuple ``(mean, std)`` of NumPy arrays.

        Warns:
            UserWarning: If ``fit()`` has not been called.
        """
        if self.model is None:
            raise ValueError("Model has not been built.")
        self._warn_if_unfitted()

        if x is None:
            if self.x_test is None:
                raise ValueError("No prediction data provided and x_test is not set.")
            x_tensor = self.x_test
        elif isinstance(x, torch.Tensor):
            x_tensor = x.to(dtype=torch.float64)
        else:
            x_tensor = torch.as_tensor(x, dtype=torch.float64)

        self.model.eval()

        with torch.no_grad():
            # observation_noise lets BoTorch add the likelihood noise and undo
            # any output standardization, so the noise is in the original units.
            posterior = self.model.posterior(x_tensor, observation_noise=include_nugget)
            mean = posterior.mean.squeeze(-1).cpu().numpy()
            std = posterior.variance.clamp_min(0.0).sqrt().squeeze(-1).cpu().numpy()

        return mean, std

    def evaluate(self, include_nugget: bool = True) -> dict[str, Any]:
        """
        Evaluate the GP model on the stored test dataset.

        Computes MSE, RMSE, and 95 percent interval coverage. Test targets are
        observations, so by default the intervals include the observation noise
        (nugget). This is the same setting ``plot_test_predictions`` uses, so
        logged and plotted coverage agree.

        Args:
            include_nugget: If ``True``, include observation noise in the
                predictive intervals used for coverage.

        Returns:
            Dictionary of evaluation metrics and predictions.

        Raises:
            ValueError: If test data is unavailable.
        """
        if self.x_test is None or self.y_test is None:
            raise ValueError("x_test and y_test must be provided for evaluation.")

        mean, std = self.predict(self.x_test, include_nugget=include_nugget)
        y_true = self.y_test.squeeze(-1).cpu().numpy()

        mse = mean_squared_error(y_true, mean)
        rmse = root_mean_squared_error(y_true, mean)
        lower = mean - 1.96 * std
        upper = mean + 1.96 * std
        coverage = np.mean((y_true >= lower) & (y_true <= upper))

        return {
            "mse": mse,
            "rmse": rmse,
            "coverage": coverage,
            "mean": mean,
            "std": std,
        }

    @staticmethod
    def compute_max_error(
        output: NDArray,
        target: NDArray,
        inputs: NDArray,
    ) -> tuple[float, NDArray]:
        """
        Compute the maximum absolute error and the corresponding input.

        Args:
            output: Predicted values, with one row per input row. Shape
                ``(n_samples,)`` or ``(n_samples, n_outputs)``.
            target: True values, with the same number of elements as ``output``.
            inputs: Inputs corresponding to predictions, shape
                ``(n_samples, n_features)``.

        Returns:
            Maximum absolute error and the input row where it occurs. With
            several outputs, the error of a row is its largest error across
            outputs.

        Raises:
            ValueError: If ``output`` and ``target`` differ in size, or their
                number of rows does not match ``inputs``.
        """
        output = np.asarray(output, dtype=float)
        target = np.asarray(target, dtype=float)
        n_samples = inputs.shape[0]

        if output.size != target.size:
            raise ValueError(
                f"output and target must have the same size, got {output.size} "
                f"and {target.size}."
            )
        if output.size % n_samples != 0:
            raise ValueError(
                f"output has {output.size} values, which is not a multiple of the "
                f"{n_samples} rows in inputs."
            )

        # One row per sample, so a column vector and a flat array line up
        # instead of broadcasting against each other.
        abs_errors = np.abs(
            output.reshape(n_samples, -1) - target.reshape(n_samples, -1)
        )
        row_errors = abs_errors.max(axis=1)
        sample_index = int(np.argmax(row_errors))
        return float(row_errors[sample_index]), inputs[sample_index]

    def sample_posterior(
        self,
        x: np.ndarray | None = None,
        n_samples: int = 1,
    ) -> np.ndarray:
        """
        Draw samples from the GP posterior at the given input points.

        Args:
            x: Optional prediction inputs of shape (n_points, n_features). If not
                provided, stored test inputs are used.
            n_samples: Number of posterior samples to draw.

        Returns:
            Posterior samples as a NumPy array of shape
            (n_samples, n_points).
        """
        if self.model is None:
            raise ValueError("Model has not been built.")
        self._warn_if_unfitted()

        if x is None:
            if self.x_test is None:
                raise ValueError("No input data provided and x_test is not set.")
            x_tensor = self.x_test
        else:
            x_tensor = torch.as_tensor(x, dtype=torch.float64)

        self.model.eval()

        with torch.no_grad():
            posterior = self.model.posterior(x_tensor)
            samples = posterior.rsample(torch.Size([n_samples]))
            samples = samples.squeeze(-1).cpu().numpy()

        return samples

    def posterior_gradient(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        """
        Compute the gradient of the posterior mean with respect to the inputs.

        Args:
            x: Input array of shape (n_points, n_features).

        Returns:
            Gradient of the posterior mean with respect to x, as a NumPy array
            of shape (n_points, n_features).
        """
        if self.model is None:
            raise ValueError("Model has not been built.")
        self._warn_if_unfitted()

        x_tensor = torch.as_tensor(x, dtype=torch.float64, device=self.x_train.device)
        x_tensor = x_tensor.clone().detach().requires_grad_(True)

        self.model.eval()

        posterior = self.model.posterior(x_tensor)
        mean = posterior.mean.squeeze(-1)

        grad = torch.autograd.grad(
            outputs=mean.sum(),
            inputs=x_tensor,
            create_graph=False,
            retain_graph=False,
        )[0]

        return grad.detach().cpu().numpy()

    def plot_test_predictions(
        self,
        dataset: str,
        plots_dir: Path = Path("plots"),
        inverse_transform: Callable[[NDArray], NDArray] | None = None,
    ) -> None:
        """
        Plot observed versus predicted test values with 95 percent intervals.

        Args:
            dataset: Dataset name used in the plot title and filename.
            plots_dir: Directory where plots are saved. Defaults to "plots".
            inverse_transform: Optional increasing function that maps values from
                the units the model was trained in back to the units to plot, for
                example ``np.exp`` when the outputs were log-transformed. It is
                applied to the observed values, the predictions, and the interval
                bounds, so the plot matches metrics reported in those units.
        """
        if self.x_test is None or self.y_test is None:
            raise ValueError("x_test and y_test must be provided for plotting.")

        results = self.evaluate()
        prediction_mean = results["mean"]
        std_dev = results["std"]
        observed = self.y_test.squeeze(-1).cpu().numpy()

        timestamp = datetime.now().strftime("%m%d_%H%M%S")
        path_to_plot = plots_dir / f"{dataset}_test_predictions_{timestamp}.png"
        title = dataset.replace("_", " ").capitalize()

        if inverse_transform is None:
            save_parity_plot(
                observed_values=observed,
                predicted_values=prediction_mean,
                uncertainty=std_dev,
                title=title,
                output_path=path_to_plot,
            )
            return

        save_parity_plot(
            observed_values=inverse_transform(observed),
            predicted_values=inverse_transform(prediction_mean),
            interval_bounds=(
                inverse_transform(prediction_mean - 1.96 * std_dev),
                inverse_transform(prediction_mean + 1.96 * std_dev),
            ),
            title=title,
            output_path=path_to_plot,
        )

    def plot_predictive_mean(
        self,
        test_rmse: float,
        test_function: str,
        plots_dir: Path = Path("plots"),
    ) -> None:
        """
        Plot the GP predictive mean surface for 2D inputs.

        Args:
            test_rmse: Test-set RMSE displayed in the figure title.
            test_function: Name of the underlying test function.
            plots_dir: Directory where plots are saved. Defaults to "plots".
        """
        if self.model is None:
            raise ValueError("Model has not been built.")

        if self.x_train.shape[1] != 2:
            raise ValueError("plot_predictive_mean only supports 2D inputs.")

        synthetic_function = test_functions.load_test_function(test_function)
        bounds_low = [b[0] for b in synthetic_function._bounds]
        bounds_high = [b[1] for b in synthetic_function._bounds]

        x1 = np.linspace(bounds_low[0], bounds_high[0], 100)
        x2 = np.linspace(bounds_low[1], bounds_high[1], 100)
        x1_grid, x2_grid = np.meshgrid(x1, x2)
        x_grid = np.vstack([x1_grid.ravel(), x2_grid.ravel()]).T

        y_grid = (
            synthetic_function(torch.as_tensor(x_grid))
            .detach()
            .cpu()
            .numpy()
            .reshape(x1_grid.shape)
        )

        mu, _ = self.predict(x_grid)
        mu = mu.reshape(x1_grid.shape)

        x_train_plot = self.x_train.detach().cpu().numpy()
        y_train_plot = self.y_train.squeeze(-1).detach().cpu().numpy()

        noise_line = self._noise_title_line()

        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")

        ax.plot_surface(x1_grid, x2_grid, mu, cmap="viridis", alpha=0.6)  # type: ignore
        ax.contour(
            x1_grid,
            x2_grid,
            y_grid,
            levels=20,
            cmap="inferno",
            linestyles="solid",
        )

        ax.scatter(
            x_train_plot[:, 0],
            x_train_plot[:, 1],
            y_train_plot,
            color="red",
            s=20,  # type: ignore
            label="Training Points",
            marker="o",
        )

        title_lines = [
            f"{test_function} Test Function and GP Mean",
            f"Training samples: {len(x_train_plot)}",
            noise_line,
            f"kernel: {self.get_fitted_kernel_label()}",
            f"Scale_x: {self.scale_x}",
            f"Normalize_y: {self.scale_outputs}",
            f"Test RMSE: {test_rmse:.5f}",
        ]

        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_zlabel("Value")  # type: ignore
        ax.set_title("\n".join(title_lines))
        ax.legend()

        timestamp = datetime.now().strftime("%m%d_%H%M%S")
        path_to_plot = plots_dir / f"{test_function}_gp_mean_{timestamp}.png"
        fig = plt.gcf()
        plt.tight_layout()
        save_figure(fig, path_to_plot)

    def plot_predictive_std_dev(
        self,
        test_rmse: float,
        test_function: str,
        plots_dir: Path = Path("plots"),
    ) -> None:
        """
        Plot the GP predictive standard deviation for 2D inputs.

        Args:
            test_rmse: Test-set RMSE displayed in the figure title.
            test_function: Name of the underlying test function.
            plots_dir: Directory where plots are saved. Defaults to "plots".
        """
        if self.model is None:
            raise ValueError("Model has not been built.")

        if self.x_train.shape[1] != 2:
            raise ValueError("plot_predictive_std_dev only supports 2D inputs.")

        synthetic_function = test_functions.load_test_function(test_function)
        bounds_low = [b[0] for b in synthetic_function._bounds]
        bounds_high = [b[1] for b in synthetic_function._bounds]

        x1 = np.linspace(bounds_low[0], bounds_high[0], 100)
        x2 = np.linspace(bounds_low[1], bounds_high[1], 100)
        x1_grid, x2_grid = np.meshgrid(x1, x2)
        x_grid = np.vstack([x1_grid.ravel(), x2_grid.ravel()]).T

        _, std = self.predict(x_grid)
        std_grid = std.reshape(x1_grid.shape)

        x_train_plot = self.x_train.detach().cpu().numpy()

        noise_line = self._noise_title_line()

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.grid(False)
        c = ax.imshow(
            std_grid,
            extent=(bounds_low[0], bounds_high[0], bounds_low[1], bounds_high[1]),
            origin="lower",
            cmap="viridis",
            aspect="auto",
        )

        ax.scatter(
            x_train_plot[:, 0],
            x_train_plot[:, 1],
            color="red",
            s=20,
            label="Training Points",
            marker="o",
            edgecolor="black",
        )

        title_lines = [
            f"{test_function} GP Predictive Standard Deviation",
            f"Training samples: {len(x_train_plot)}",
            noise_line,
            f"kernel: {self.get_fitted_kernel_label()}",
            f"Scale_x: {self.scale_x}",
            f"Normalize_y: {self.scale_outputs}",
            f"Test RMSE: {test_rmse:.5f}",
        ]

        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_title("\n".join(title_lines))
        # White text is readable on the dark colormap only without a legend frame.
        legend = ax.legend(loc="upper right", frameon=False)
        for text in legend.get_texts():
            text.set_color("white")

        fig.colorbar(c, ax=ax, label="Predictive Standard Deviation")

        timestamp = datetime.now().strftime("%m%d_%H%M%S")
        path_to_plot = plots_dir / f"{test_function}_gp_std_dev_{timestamp}.png"
        plt.tight_layout()
        save_figure(fig, path_to_plot)

    def _noise_title_line(self) -> str:
        """
        Return a plot-title line for the fitted likelihood noise variance.

        The likelihood noise is the variance of the Gaussian observation noise.
        It is in standardized output units when ``scale_outputs`` is True, so the
        line says so.
        """
        likelihood: Any = self.model.likelihood  # type: ignore[union-attr]
        noise = float(likelihood.noise.detach().cpu().item())
        units = " (standardized units)" if self.scale_outputs else ""
        return f"Noise variance{units}: {noise}"

    def get_fitted_parameters(self) -> dict[str, Any]:
        """
        Return fitted GP hyperparameters in a simple dictionary.
        """
        if self.model is None:
            raise ValueError("Model has not been built.")

        params: dict[str, Any] = {
            "kernel": self.kernel,
            "isotropic": self.isotropic,
        }

        covar_module: Any = self.model.covar_module
        likelihood: Any = self.model.likelihood

        with torch.no_grad():
            base_kernel: Any = covar_module.base_kernel
            params["lengthscale"] = (
                base_kernel.lengthscale.detach().cpu().numpy().reshape(-1).tolist()
                if hasattr(base_kernel, "lengthscale")
                else None
            )
            params["outputscale"] = (
                float(covar_module.outputscale.detach().cpu().item())
                if hasattr(covar_module, "outputscale")
                else None
            )
            params["noise"] = (
                float(likelihood.noise.detach().cpu().item())
                if hasattr(likelihood, "noise")
                else None
            )

            outcome_transform = getattr(self.model, "outcome_transform", None)
            if outcome_transform is not None:
                if hasattr(outcome_transform, "means"):
                    params["outcome_mean"] = (
                        outcome_transform.means.detach()
                        .cpu()
                        .numpy()
                        .reshape(-1)
                        .tolist()
                    )
                if hasattr(outcome_transform, "stdvs"):
                    params["outcome_std"] = (
                        outcome_transform.stdvs.detach()
                        .cpu()
                        .numpy()
                        .reshape(-1)
                        .tolist()
                    )

        return params

    def get_fitted_kernel_label(self) -> str:
        """
        Return a short label summarizing the fitted kernel parameters.

        Returns:
            Summary string describing the fitted model parameters.
        """
        params = self.get_fitted_parameters()

        outputscale = params.get("outputscale", None)
        lengthscale = params.get("lengthscale", None)
        noise = params.get("noise", None)

        outputscale_str = "None" if outputscale is None else f"{outputscale:.2e}"
        noise_str = "None" if noise is None else f"{noise:.2e}"

        if lengthscale is None:
            lengthscale_str = "None"
        else:
            lengthscale_str = (
                "[" + ", ".join(f"{float(v):.3g}" for v in lengthscale) + "]"
            )

        return (
            f"{self.kernel}, "
            f"outputscale={outputscale_str}, "
            f"lengthscale={lengthscale_str}, "
            f"noise={noise_str}"
        )
