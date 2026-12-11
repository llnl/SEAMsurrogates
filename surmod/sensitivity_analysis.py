"""
Sensitivity analysis for surrogate models.
"""

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from surmod.test_functions import get_input_spec, sample_and_split
from surmod.utils import save_figure


def simulate_sa_data(
    test_function: str,
    n_train: int,
    n_test: int,
    *,
    seed: int = 42,
    **function_kwargs: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate training and testing data for sensitivity analysis.

    Args:
        test_function: Name of the test function to use.
            Must be one of 'parabola', 'otlcircuit', 'wingweight', or 'piston'.
        n_train: Number of training samples to generate.
        n_test: Number of testing samples to generate.
        seed: Random seed for reproducibility.
        **function_kwargs: Extra arguments for the test function. Only
            ``parabola`` takes any: ``beta1``, ``beta2`` and ``beta12``.

    Returns:
        A tuple ``(x_train, x_test, y_train, y_test)`` containing the training
        and testing inputs and outputs.

    Raises:
        ValueError: If n_train or n_test is less than 1.
        TypeError: If ``function_kwargs`` does not match the test function's
            parameters, for example when ``parabola`` is missing ``beta1``.
    """
    _, test_function_callable, bounds_list = get_input_spec(test_function)
    bounds = np.array(bounds_list, dtype=float)

    def evaluate(x: np.ndarray) -> np.ndarray:
        return test_function_callable(x, **function_kwargs)

    return sample_and_split(evaluate, bounds[:, 0], bounds[:, 1], n_train, n_test, seed)


def _index_ylim(values: Sequence[float], conf: Sequence[float]) -> tuple[float, float]:
    """
    Choose y-limits that show every index and its error bar.

    Args:
        values: Sensitivity indices.
        conf: Confidence intervals, drawn as symmetric error bars.

    Returns:
        (low, high) limits. The range always covers [0, 1]; a small pad is added
        at the top, and at the bottom only when something falls below 0.
    """
    values, conf = np.asarray(values), np.asarray(conf)
    low = min(0.0, float(np.min(values - conf)))
    high = max(1.0, float(np.max(values + conf)))
    pad = 0.05 * (high - low)
    return (low - pad if low < 0 else 0.0), high + pad


def sobol_plot(
    S1: Sequence[float],
    ST: Sequence[float],
    variables: list[str],
    S1_conf: Sequence[float],
    ST_conf: Sequence[float],
    test_function: str,
    plots_dir: Path = Path("plots"),
):
    """
    Plot first- and total-order Sobol sensitivity indices with confidence
    intervals and saves the figure.

    Args:
        S1: First-order sensitivity indices for each variable.
        ST: Total-order sensitivity indices for each variable.
        variables: Variable names.
        S1_conf: Confidence intervals for first-order indices.
        ST_conf: Confidence intervals for total-order indices.
        test_function: Test-function name used in the saved plot filename.
        plots_dir: Directory where plots are saved. Defaults to "plots".

    Returns:
        None. This function saves the visualization to disk.
    """
    # Define colors for each variable
    colors = sns.color_palette("husl", len(variables))

    # Create a figure with subplots
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(12, 6))

    # First Order Sensitivity Plot
    axes[0].bar(variables, S1, yerr=S1_conf, color=colors, alpha=0.7)
    axes[0].set_title("First Order Sensitivity Indices")
    axes[0].set_ylabel("Sensitivity Index")
    axes[0].set_ylim(*_index_ylim(S1, S1_conf))
    axes[0].axhline(0, color="k", linewidth=0.8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.7)

    # Total Order Sensitivity Plot
    axes[1].bar(variables, ST, yerr=ST_conf, color=colors, alpha=0.7)
    axes[1].set_title("Total Order Sensitivity Indices")
    axes[1].set_ylabel("Sensitivity Index")
    axes[1].set_ylim(*_index_ylim(ST, ST_conf))
    axes[1].axhline(0, color="k", linewidth=0.8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.7)

    # Adjust layout
    plt.tight_layout()

    timestamp = datetime.now().strftime("%m%d_%H%M%S")
    path_to_plot = plots_dir / f"sensitivity_{test_function}_{timestamp}.png"
    save_figure(fig, path_to_plot)
