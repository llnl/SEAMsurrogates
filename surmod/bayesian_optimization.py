"""
Bayesian optimization for sequential function optimization.
"""

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from botorch.acquisition.analytic import (
    LogExpectedImprovement,
    PosteriorStandardDeviation,
    ProbabilityOfImprovement,
    UpperConfidenceBound,
)
from botorch.optim import optimize_acqf

from surmod.gaussian_process import GPSurrogate
from surmod.space_fill_design import generate_initial_design
from surmod.test_functions import load_test_function, sample_parabola
from surmod.utils import save_figure


def sample_data(
    test_function: str,
    bounds_low: Sequence[float] | np.ndarray,
    bounds_high: Sequence[float] | np.ndarray,
    n_init: int,
    input_size: int = 2,
    init_design: str = "random",
    seed: int = 1,
    **design_kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate input and output samples from the specified synthetic test function.

    Args:
        test_function: Name of the test function.
        bounds_low: Lower bounds.
        bounds_high: Upper bounds.
        n_init: Number of initial points.
        input_size: Input dimension.
        init_design: One of 'random', 'lhd', 'maximin_lhd'.
        seed: Random seed (default: 1).
        design_kwargs: Extra kwargs forwarded to generate_initial_design().

    Returns:
        Tuple of:
            x_sample: shape (n_init, input_size)
            y_sample: shape (n_init,)
    """
    synthetic_function = load_test_function(test_function)

    if test_function == "parabola" and init_design == "random":
        x_data = sample_parabola(n_init, bounds_low, bounds_high, input_size, seed=seed)
    else:
        x_data = generate_initial_design(
            bounds_low=bounds_low,
            bounds_high=bounds_high,
            n_samples=n_init,
            method=init_design,
            seed=seed,
            **design_kwargs,
        )

    x_tensor = torch.as_tensor(x_data, dtype=torch.float64)
    y_tensor = synthetic_function(x_tensor)

    x_sample = x_tensor.detach().cpu().numpy()
    y_sample = y_tensor.detach().cpu().numpy().reshape(-1)

    return x_sample, y_sample


def get_synth_global_optima(
    test_function: str,
) -> tuple[list[list[float]], float]:
    global_optima = {
        "ackley": ([[0, 0]], 0.0),
        "branin": (
            [[-np.pi, 12.275], [np.pi, 2.275], [9.42478, 2.475]],
            -0.397887,
        ),
        "griewank": ([[0, 0]], 0.0),
        "holder_table": (
            [
                [8.05502, 9.66459],
                [-8.05502, -9.66459],
                [-8.05502, 9.66459],
                [8.05502, -9.66459],
            ],
            19.2085,
        ),
        "parabola": ([[0, 0]], 0.0),
        "six_hump_camel": (
            [[0.0898, -0.7126], [-0.0898, 0.7126]],
            1.0316,
        ),
    }

    if test_function not in global_optima:
        raise ValueError(f"Objective function '{test_function}' is not recognized.")

    return global_optima[test_function]


def select_initial_dataset_indices(
    x: np.ndarray,
    n_init: int,
    method: str = "random",
    seed: int = 42,
    **design_kwargs,
) -> np.ndarray:
    """
    Select initial dataset rows.

    For method='random', sample rows uniformly without replacement.
    For method='lhd' or 'maximin_lhd', generate a space-filling design in
    normalized [0,1]^d space and map each design point to the nearest
    available dataset row, enforcing uniqueness.

    Args:
        x: Dataset inputs, assumed already normalized to [0,1], shape (n, d)
        n_init: Number of initial points
        method: 'random', 'lhd', or 'maximin_lhd'
        seed: Random seed
        design_kwargs: Extra arguments forwarded to generate_initial_design()

    Returns:
        Array of selected row indices, shape (n_init,)
    """
    rng = np.random.default_rng(seed)
    n_rows, dim = x.shape

    if n_init > n_rows:
        raise ValueError("n_init cannot exceed number of available dataset rows.")

    method = method.lower()

    if method == "random":
        return rng.choice(n_rows, size=n_init, replace=False)

    targets = generate_initial_design(
        bounds_low=np.zeros(dim),
        bounds_high=np.ones(dim),
        n_samples=n_init,
        method=method,
        seed=seed,
        **design_kwargs,
    )

    remaining = set(range(n_rows))
    selected = []

    for target in targets:
        remaining_list = np.sort(list(remaining))
        x_remaining = x[remaining_list]
        dists = np.linalg.norm(x_remaining - target, axis=1)
        best_local_idx = np.argmin(dists)
        chosen_idx = int(remaining_list[best_local_idx])
        selected.append(chosen_idx)
        remaining.remove(chosen_idx)

    return np.array(selected, dtype=int)


ACQUISITION_FUNCTIONS = ("EI", "PI", "UCB", "PV", "random")


def _check_acquisition_function(name: str) -> None:
    """Raise ``ValueError`` if ``name`` is not a supported acquisition function."""
    if name.upper() not in {known.upper() for known in ACQUISITION_FUNCTIONS}:
        raise ValueError(
            f"Invalid acquisition function '{name}'. "
            f"Choose one of {', '.join(ACQUISITION_FUNCTIONS)}."
        )


class BaseBayesianOptimizer:
    def __init__(
        self,
        x_init: np.ndarray,
        y_init: np.ndarray,
        kernel: str = "matern",
        isotropic: bool = False,
        acquisition_function: str = "EI",
        n_acquire: int = 10,
        seed: int = 42,
        scale_x: bool = True,
        scale_outputs: bool = True,
        lengthscale_bounds: tuple[float, float] = (1e-2, 10.0),
        noise_bounds: tuple[float, float] = (1e-8, 1e-1),
        outputscale_bounds: tuple[float, float] = (1e-3, 1e3),
        optimization_restarts: int = 3,
        fixed_noise: float | None = None,
        init_design: str = "random",
        init_design_kwargs: dict | None = None,
        **acquisition_kwargs,
    ):
        """
        Perform Bayesian optimization using a Gaussian process surrogate model.

        Args:
            x_init: Initial input observations.
            y_init: Initial objective values corresponding to ``x_init``.
            kernel: Kernel used by the Gaussian process surrogate. Defaults to
                ``"matern"``.
            isotropic: Whether to use an isotropic kernel. Defaults to ``False``.
            acquisition_function: Acquisition strategy, such as ``"EI"``,
                ``"PI"``, ``"UCB"``, ``"PV"``, or ``"random"`` (uniform sampling
                baseline, does not use the surrogate). Defaults to ``"EI"``.
            n_acquire: Number of observations to acquire. Defaults to 10.
            seed: Random seed used for reproducible sampling. Defaults to 42.
            scale_x: Whether to normalize GP inputs to [0, 1].
            scale_outputs: Whether to standardize GP outputs.
            lengthscale_bounds: Lower and upper GP lengthscale parameter bounds.
            noise_bounds: Lower and upper GP nugget parameter bounds.
            outputscale_bounds: Lower and upper GP output variance scale bounds.
            optimization_restarts: Number of GP hyperparameter restarts.
            fixed_noise: Optional fixed noise value for the Gaussian process.
            init_design: Initial design strategy used for dataset optimization.
                Defaults to ``"random"``.
            init_design_kwargs: Additional keyword arguments for the initial design
                strategy.
            **acquisition_kwargs: Additional acquisition-function parameters, such
                as ``beta`` for UCB.

        Raises:
            ValueError: If ``acquisition_function`` is not recognized.
        """
        _check_acquisition_function(acquisition_function)

        self.x_init = np.asarray(x_init, dtype=float)
        self.y_init = np.asarray(y_init, dtype=float).reshape(-1)

        self.kernel = kernel
        self.isotropic = isotropic
        self.acquisition = acquisition_function
        self.n_acquire = n_acquire
        self.seed = seed
        self.scale_x = scale_x
        self.scale_outputs = scale_outputs
        self.lengthscale_bounds = lengthscale_bounds
        self.noise_bounds = noise_bounds
        self.outputscale_bounds = outputscale_bounds
        self.optimization_restarts = optimization_restarts
        self.fixed_noise = fixed_noise
        self.acquisition_kwargs = acquisition_kwargs

        self.gp_model: GPSurrogate | None = None
        self.init_design = init_design
        self.init_design_kwargs = init_design_kwargs or {}

        self._reset_state()

    def _reset_state(self) -> None:
        """
        Reset the observations to the initial data.

        ``y_max_history`` starts with the best initial value, so after ``k`` steps
        it holds ``k + 1`` entries. The random baseline's generator restarts too,
        so a repeated run reproduces the first.
        """
        self._rng = np.random.RandomState(self.seed)
        self.x_all_data = self.x_init.copy()
        self.y_all_data = self.y_init.copy()
        self.x_acquired = np.empty((0, self.x_init.shape[1]), dtype=float)
        self.y_acquired = np.empty((0,), dtype=float)
        self.y_max_history = np.array([np.max(self.y_init)], dtype=float)

    def _iteration_seed(self) -> int:
        """
        Return a seed that is fixed for this optimizer and iteration.

        It depends on the optimizer seed and the number of points acquired so
        far, so runs are reproducible while each iteration draws different random
        restarts and acquisition samples.
        """
        return self.seed + len(self.y_acquired)

    def gp_model_fit(self) -> GPSurrogate:
        """Fit and return the Gaussian process surrogate model."""
        self.gp_model = GPSurrogate(
            x_train=self.x_all_data,
            y_train=self.y_all_data,
            kernel=self.kernel,
            isotropic=self.isotropic,
            scale_x=self.scale_x,
            scale_outputs=self.scale_outputs,
            lengthscale_bounds=self.lengthscale_bounds,
            noise_bounds=self.noise_bounds,
            outputscale_bounds=self.outputscale_bounds,
            optimization_restarts=self.optimization_restarts,
            fixed_noise=self.fixed_noise,
            seed=self._iteration_seed(),
        )
        self.gp_model.fit()
        return self.gp_model

    def _fit_gp_if_needed(self, wants_diagnostics: bool) -> None:
        """Fit the GP unless the random baseline is run without diagnostics."""
        if self.acquisition.lower() != "random" or wants_diagnostics:
            self.gp_model_fit()

    def _build_analytic_acquisition(self):
        """Build and return the configured analytic acquisition function."""
        if self.gp_model is None or self.gp_model.model is None:
            raise ValueError(
                "GP model must be fit before building acquisition function."
            )

        model = self.gp_model.model
        acquisition_name = self.acquisition.upper()

        if acquisition_name == "EI":
            best_f = self.y_all_data.max()
            return LogExpectedImprovement(model=model, best_f=best_f)
        elif acquisition_name == "PI":
            best_f = self.y_all_data.max()
            return ProbabilityOfImprovement(model=model, best_f=best_f)
        elif acquisition_name == "UCB":
            beta = self.acquisition_kwargs.get("beta", 2.0)
            return UpperConfidenceBound(model=model, beta=beta)
        elif acquisition_name == "PV":
            return PosteriorStandardDeviation(model=model)
        else:
            raise ValueError(
                "Invalid acquisition function. Choose 'EI', 'PI', 'UCB', 'PV', or 'random'."
            )

    def _append_observation(
        self,
        x_next: np.ndarray,
        y_next_scalar: float,
    ) -> None:
        """Append a newly evaluated point and value to the optimizer state."""
        x_next = np.asarray(x_next, dtype=float).reshape(1, -1)

        self.x_all_data = np.vstack((self.x_all_data, x_next))
        self.y_all_data = np.append(self.y_all_data, y_next_scalar)
        self.x_acquired = np.vstack((self.x_acquired, x_next))
        self.y_acquired = np.append(self.y_acquired, y_next_scalar)
        self.y_max_history = np.append(self.y_max_history, np.max(self.y_all_data))

    def _score_candidates_discrete(
        self,
        x_candidates: np.ndarray,
        rng: np.random.RandomState | None = None,
    ) -> np.ndarray:
        """Score candidate points using the configured acquisition strategy."""
        if self.acquisition.lower() == "random":
            # Random baseline: uniform scores (does not use surrogate model)
            rng = self._rng if rng is None else rng
            return rng.uniform(size=x_candidates.shape[0])

        acq_func = self._build_analytic_acquisition()
        x_tensor = torch.as_tensor(x_candidates, dtype=torch.float64).unsqueeze(1)

        with torch.no_grad():
            values = acq_func(x_tensor).detach().cpu().numpy().reshape(-1)

        return values

    def score_candidates(
        self,
        x_candidates: np.ndarray,
    ) -> np.ndarray:
        """Return acquisition scores for a set of candidate points."""
        return self._score_candidates_discrete(x_candidates)

    def acquisition_surface(
        self,
        x_candidates: np.ndarray,
    ) -> np.ndarray:
        """Return acquisition values on their natural scale, for visualization.

        EI is computed in log space for numerical stability, so its scores are
        exponentiated here. Other acquisition functions are returned unchanged.
        Candidate selection should use ``score_candidates``, since the
        exponential does not change the argmax.

        This is for plotting and logging, so it never advances the optimizer's
        own random number generator: asking for it cannot change which points
        are acquired. For the random baseline the scores come from a separate
        generator seeded from the optimizer's seed.
        """
        values = self._score_candidates_discrete(
            x_candidates, rng=np.random.RandomState(self.seed)
        )
        if self.acquisition.upper() == "EI":
            values = np.exp(values)
        return values


class SyntheticBayesianOptimizer(BaseBayesianOptimizer):
    def __init__(
        self,
        test_function: str,
        x_init: np.ndarray,
        y_init: np.ndarray,
        kernel: str = "matern",
        isotropic: bool = False,
        acquisition_function: str = "EI",
        n_acquire: int = 10,
        seed: int = 42,
        scale_x: bool = True,
        scale_outputs: bool = True,
        lengthscale_bounds: tuple[float, float] = (1e-2, 10.0),
        noise_bounds: tuple[float, float] = (1e-8, 1e-1),
        outputscale_bounds: tuple[float, float] = (1e-3, 1e3),
        optimization_restarts: int = 3,
        fixed_noise: float | None = None,
        init_design: str = "random",
        init_design_kwargs: dict | None = None,
        **acquisition_kwargs,
    ):
        super().__init__(
            x_init=x_init,
            y_init=y_init,
            kernel=kernel,
            isotropic=isotropic,
            acquisition_function=acquisition_function,
            n_acquire=n_acquire,
            seed=seed,
            scale_x=scale_x,
            scale_outputs=scale_outputs,
            lengthscale_bounds=lengthscale_bounds,
            noise_bounds=noise_bounds,
            outputscale_bounds=outputscale_bounds,
            optimization_restarts=optimization_restarts,
            fixed_noise=fixed_noise,
            init_design=init_design,
            init_design_kwargs=init_design_kwargs,
            **acquisition_kwargs,
        )
        self.test_function = test_function

    def _get_objective_bounds(self) -> torch.Tensor:
        """Return the test function bounds as a two-row tensor."""
        synthetic_function = load_test_function(self.test_function)
        bounds_low = [b[0] for b in synthetic_function._bounds]
        bounds_high = [b[1] for b in synthetic_function._bounds]

        return torch.tensor([bounds_low, bounds_high], dtype=torch.float64)

    def evaluate_objective(self, x_next: np.ndarray) -> np.ndarray:
        """Evaluate the test function at a proposed point."""
        synthetic_function = load_test_function(self.test_function)

        bounds = self._get_objective_bounds().cpu().numpy()
        x_next = np.asarray(x_next, dtype=np.float64).reshape(-1)
        x_next = np.clip(x_next, bounds[0], bounds[1])

        x_tensor = torch.as_tensor(x_next, dtype=torch.float64).unsqueeze(0)

        try:
            y_tensor = synthetic_function(x_tensor)
        except ValueError:
            print("Objective bounds low :", bounds[0])
            print("Objective bounds high:", bounds[1])
            print("Tried x_next        :", x_next)
            raise

        return y_tensor.detach().cpu().numpy().reshape(-1)

    def propose_location(
        self,
        n_restarts: int = 30,
        raw_samples: int = 1000,
    ) -> np.ndarray:
        """Find the next point to evaluate using the configured strategy."""
        bounds_t = self._get_objective_bounds()
        bounds = bounds_t.cpu().numpy()

        if self.acquisition.lower() == "random":
            # Uniform random sampling baseline (does not use surrogate model)
            x_next = self._rng.uniform(bounds[0], bounds[1])
            return np.clip(
                np.asarray(x_next, dtype=np.float64).reshape(-1), bounds[0], bounds[1]
            )

        acq_func = self._build_analytic_acquisition()

        # optimize_acqf draws from the global torch generator. Seed it for this call
        # only, so the result is reproducible without altering the caller's state.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self._iteration_seed())
            candidate, _ = optimize_acqf(
                acq_function=acq_func,
                bounds=bounds_t,
                q=1,
                num_restarts=n_restarts,
                raw_samples=raw_samples,
            )

        x_next = candidate.detach().cpu().numpy().reshape(-1)
        x_next = np.clip(np.asarray(x_next, dtype=np.float64), bounds[0], bounds[1])
        return x_next

    def step(
        self,
        x_grid: np.ndarray | None = None,
        grid_shape: tuple[int, int] | None = None,
        return_diagnostics: bool = False,
    ) -> dict:
        """
        Perform one Bayesian optimization step.

        Fits the surrogate model, proposes the next point, evaluates the test
        function there, updates the optimizer state, and returns optimization
        results and optional diagnostics.

        Args:
            x_grid: Grid of points at which to compute diagnostics.
            grid_shape: Shape used to reshape grid diagnostics, e.g. for plotting.
            return_diagnostics: Whether to include GP mean and acquisition
                diagnostics on ``x_grid`` in the returned snapshot.

        Returns:
            Snapshot dictionary with the acquired point, its value, and the
            current best point and value, plus diagnostics if requested.

        Raises:
            ValueError: If the GP model fails to fit.
        """
        wants_diagnostics = return_diagnostics and x_grid is not None
        self._fit_gp_if_needed(wants_diagnostics)

        snapshot: dict = {}

        if wants_diagnostics:
            gp = self.gp_model
            if gp is None:
                raise ValueError("GP model failed to fit.")
            mu, _ = gp.predict(x_grid)

            acq_values = self.acquisition_surface(x_grid)

            snapshot["gp_mean_max_value"] = float(np.max(mu))
            snapshot["gp_mean_max_location"] = np.asarray(x_grid[np.argmax(mu), :])
            snapshot["mu"] = mu.reshape(grid_shape) if grid_shape is not None else mu
            snapshot["acq_values"] = (
                acq_values.reshape(grid_shape) if grid_shape is not None else acq_values
            )

        x_next = self.propose_location()
        y_next = self.evaluate_objective(x_next)
        y_next_scalar = float(y_next[0])

        self._append_observation(x_next, y_next_scalar)

        x_best = self.x_all_data[np.argmax(self.y_all_data), :]

        snapshot.update(
            {
                "x_next": np.asarray(x_next, dtype=float),
                "y_next": y_next_scalar,
                "y_max": float(np.max(self.y_all_data)),
                "x_best": x_best,
                "acquired_max": float(np.max(self.y_all_data)),
            }
        )

        return snapshot

    def bayes_opt(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run Bayesian optimization on the test function for ``n_acquire`` steps.

        Returns:
            Tuple of all observed inputs, all observed values, and the running
            maximum of observed values after each acquisition.
        """
        self._reset_state()

        for _ in range(self.n_acquire):
            self.step(return_diagnostics=False)

        return self.x_all_data, self.y_all_data, self.y_max_history


class DatasetBayesianOptimizer(BaseBayesianOptimizer):
    """Bayesian optimization over a fixed dataset.

    The initial design is chosen from the dataset when the optimizer is built.
    Each ``step()`` then acquires one more row and removes it from the rows that
    remain, so ``step()`` can be called repeatedly, or through ``bayes_opt()``.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        n_init: int = 10,
        kernel: str = "matern",
        isotropic: bool = False,
        acquisition_function: str = "EI",
        n_acquire: int = 10,
        seed: int = 42,
        scale_x: bool = True,
        scale_outputs: bool = True,
        lengthscale_bounds: tuple[float, float] = (1e-2, 10.0),
        noise_bounds: tuple[float, float] = (1e-8, 1e-1),
        outputscale_bounds: tuple[float, float] = (1e-3, 1e3),
        optimization_restarts: int = 3,
        fixed_noise: float | None = None,
        init_design: str = "random",
        init_design_kwargs: dict | None = None,
        **acquisition_kwargs,
    ):
        """
        Choose the initial design from a dataset, ready for optimization.

        Args:
            df: Dataset whose last column is the objective to maximize and whose
                other columns are the inputs.
            n_init: Number of rows chosen as the initial design.
            **: All other arguments are described on ``BaseBayesianOptimizer``.

        Raises:
            ValueError: If ``n_init`` is less than 1 or exceeds the number of
                rows in ``df``, or if ``acquisition_function`` is not recognized.
        """
        _check_acquisition_function(acquisition_function)

        x = df.iloc[:, :-1].to_numpy(dtype=float)
        y = df.iloc[:, -1].to_numpy(dtype=float).reshape(-1)

        if n_init < 1:
            raise ValueError(f"n_init must be at least 1, got {n_init}.")
        if n_init > len(df):
            raise ValueError("n_init cannot exceed the number of rows in df.")

        # Only for LHD / maximin-LHD matching, not for GP training
        x_min = x.min(axis=0)
        x_max = x.max(axis=0)
        x_range = np.where(x_max > x_min, x_max - x_min, 1.0)
        x_for_init = (x - x_min) / x_range

        initial_indices = select_initial_dataset_indices(
            x=x_for_init,
            n_init=n_init,
            method=init_design,
            seed=seed,
            **(init_design_kwargs or {}),
        )

        # The base constructor calls _reset_state(), which needs these.
        self._x_data = x
        self._y_data = y
        self._initial_indices = initial_indices

        super().__init__(
            x_init=x[initial_indices],
            y_init=y[initial_indices],
            kernel=kernel,
            isotropic=isotropic,
            acquisition_function=acquisition_function,
            n_acquire=n_acquire,
            seed=seed,
            scale_x=scale_x,
            scale_outputs=scale_outputs,
            lengthscale_bounds=lengthscale_bounds,
            noise_bounds=noise_bounds,
            outputscale_bounds=outputscale_bounds,
            optimization_restarts=optimization_restarts,
            fixed_noise=fixed_noise,
            init_design=init_design,
            init_design_kwargs=init_design_kwargs,
            **acquisition_kwargs,
        )

    def _reset_state(self) -> None:
        """Reset the observations and the rows still available to acquire."""
        super()._reset_state()
        self.remaining_indices: set[int] = set(range(len(self._y_data))) - set(
            self._initial_indices
        )

    def step(
        self,
        x_grid: np.ndarray | None = None,
        grid_shape: tuple[int, int] | None = None,
        return_diagnostics: bool = False,
    ) -> dict:
        """
        Perform one Bayesian optimization step over the remaining dataset rows.

        Fits the surrogate model, acquires the remaining row with the highest
        acquisition score, adds it to the observations, and removes it from the
        remaining rows.

        Args:
            x_grid: Grid of points at which to compute diagnostics.
            grid_shape: Shape used to reshape grid diagnostics, e.g. for plotting.
            return_diagnostics: Whether to include GP mean and acquisition
                diagnostics on ``x_grid`` in the returned snapshot.

        Returns:
            Snapshot dictionary with the acquired row's index, input and value,
            and the current best point and value, plus diagnostics if requested.

        Raises:
            ValueError: If no dataset rows remain, or if the GP model fails to fit.
        """
        if not self.remaining_indices:
            raise ValueError("No dataset rows remain to acquire.")

        wants_diagnostics = return_diagnostics and x_grid is not None
        self._fit_gp_if_needed(wants_diagnostics)

        snapshot: dict = {}

        if wants_diagnostics:
            gp = self.gp_model
            if gp is None:
                raise ValueError("GP model failed to fit.")
            mu, _ = gp.predict(x_grid)

            acq_values = self.acquisition_surface(x_grid)

            snapshot["gp_mean_max_value"] = float(np.max(mu))
            snapshot["gp_mean_max_location"] = np.asarray(x_grid[np.argmax(mu), :])
            snapshot["mu"] = mu.reshape(grid_shape) if grid_shape is not None else mu
            snapshot["acq_values"] = (
                acq_values.reshape(grid_shape) if grid_shape is not None else acq_values
            )

        remaining_list = list(self.remaining_indices)
        x_remaining = self._x_data[remaining_list]

        acquisition_values = self.score_candidates(x_remaining)
        next_idx_in_remaining = int(np.argmax(acquisition_values))
        next_index = remaining_list[next_idx_in_remaining]

        x_next = self._x_data[next_index]
        y_next_scalar = float(self._y_data[next_index])
        snapshot["selected_index"] = next_index

        self._append_observation(x_next, y_next_scalar)
        self.remaining_indices.remove(next_index)

        x_best = self.x_all_data[np.argmax(self.y_all_data), :]

        snapshot.update(
            {
                "x_next": np.asarray(x_next, dtype=float),
                "y_next": y_next_scalar,
                "y_max": float(np.max(self.y_all_data)),
                "x_best": x_best,
                "acquired_max": float(np.max(self.y_all_data)),
            }
        )

        return snapshot

    def bayes_opt(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run Bayesian optimization over the dataset for ``n_acquire`` steps.

        Starts again from the initial design each time it is called. Stops early
        if the dataset runs out of rows.

        Returns:
            Tuple of all observed inputs, all observed values, and the running
            maximum of observed values, starting with the best initial value.
        """
        self._reset_state()

        for _ in range(self.n_acquire):
            if not self.remaining_indices:
                break
            self.step(return_diagnostics=False)

        return self.x_all_data, self.y_all_data, self.y_max_history


def _padded_y_limits(
    values: np.ndarray, pad_fraction: float = 0.05
) -> tuple[float, float] | None:
    """
    Return y-axis limits that show all values with padding on both sides.

    The padding is a fraction of the data range, so it works for negative values
    and for values that are large compared with their spread.

    Args:
        values: Values to be shown on the axis.
        pad_fraction: Padding on each side, as a fraction of ``max - min``.

    Returns:
        ``(lower, upper)`` limits, or ``None`` if the values are not finite or
        have no spread, in which case matplotlib's automatic limits are fine.
    """
    y_min = float(np.min(values))
    y_max = float(np.max(values))
    if not (np.isfinite(y_min) and np.isfinite(y_max)) or y_min == y_max:
        return None
    pad = pad_fraction * (y_max - y_min)
    return y_min - pad, y_max + pad


def plot_acquisition_comparison(
    max_output_EI: np.ndarray,
    max_output_PI: np.ndarray,
    max_output_UCB: np.ndarray,
    max_output_PV: np.ndarray,
    max_output_random: np.ndarray,
    kernel: str = "rbf",
    n_iter: int = 10,
    n_init: int = 5,
    test_data: str = "objective",
    beta: float = 2.0,
    plots_dir: Path = Path("plots"),
) -> None:
    """
    Plot and save best observed value per iteration for each acquisition strategy.

    The figure is saved as a timestamped PNG in ``plots_dir``.

    Args:
        max_output_EI: Best observed values obtained using Expected Improvement.
        max_output_PI: Best observed values obtained using Probability of
            Improvement.
        max_output_UCB: Best observed values obtained using Upper Confidence
            Bound.
        max_output_PV: Best observed values obtained using the PV strategy.
        max_output_random: Best observed values obtained using uniform random
            sampling.
        kernel: Kernel name used in the experiment. Defaults to ``"rbf"``.
        n_iter: Number of optimization iterations. Defaults to 10.
        n_init: Number of initial samples. Defaults to 5.
        test_data: Name of the objective function or dataset used, included in
            the output filename.
        beta: Exploration parameter for the UCB strategy. Defaults to 2.0.
        plots_dir: Directory where plots are saved. Defaults to "plots".
    """
    plt.figure(figsize=(10, 6))
    plt.plot(max_output_EI, marker="o", c="blue", label="EI")
    plt.plot(max_output_PI, marker="o", c="orange", label="PI")
    plt.plot(max_output_UCB, marker="o", c="green", label=f"UCB (beta = {beta})")
    plt.plot(max_output_PV, marker="o", c="red", label="PV")
    plt.plot(max_output_random, marker="o", c="purple", label="Uniform Random")

    plt.title("Best Observed Value vs Iteration")
    plt.xlabel("Iteration")
    plt.ylabel("Best Observed Value")

    all_outputs = np.concatenate(
        [
            np.ravel(max_output_EI),
            np.ravel(max_output_PI),
            np.ravel(max_output_UCB),
            np.ravel(max_output_PV),
            np.ravel(max_output_random),
        ]
    )
    y_limits = _padded_y_limits(all_outputs)
    if y_limits is not None:
        plt.ylim(*y_limits)

    plt.legend()
    plt.grid()

    timestamp = datetime.now().strftime("%m%d_%H%M%S")
    filepath = (
        plots_dir
        / f"bo_{test_data}_{kernel}_maxit_{n_iter}_init_{n_init}_{timestamp}.png"
    )
    fig = plt.gcf()
    save_figure(fig, filepath)
