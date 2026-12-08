"""Utility functions for the surmod package."""

import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

logger = logging.getLogger(__name__)


def setup_script_logging(level: int = logging.INFO) -> None:
    """
    Show the library's log messages on stdout, as plain lines.

    The library reports progress through ``logging`` and prints nothing itself.
    The command-line scripts call this once so their output looks as it always
    has. Code that imports the library controls logging in the usual way.

    Args:
        level: Lowest severity to show. Defaults to ``logging.INFO``.
    """
    logging.basicConfig(
        level=level, format="%(message)s", stream=sys.stdout, force=True
    )


def log_results(log_message: str, path_to_log: Path) -> None:
    """
    Append log message to file.

    Args:
        log_message: String to write to the log file.
        path_to_log: Path object pointing to the log file.
    """
    path_to_log.parent.mkdir(parents=True, exist_ok=True)
    with open(path_to_log, "a", encoding="utf-8") as f:
        f.write(log_message + "\n")


def save_figure(fig: Figure, output_path: Path, close: bool = True) -> None:
    """
    Save a matplotlib figure to disk.

    Args:
        fig: Matplotlib figure to save.
        output_path: Location where the plot image will be written.
        close: Whether to close the figure after saving.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    if close:
        plt.close(fig)
    logger.info("Figure saved to %s", output_path)


def save_parity_plot(
    observed_values: np.ndarray,
    predicted_values: np.ndarray,
    output_path: Path,
    uncertainty: np.ndarray | None = None,
    title: str | None = None,
    interval_bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    """
    Save a parity plot comparing observed and predicted values.

    Args:
        observed_values: Observed target values.
        predicted_values: Predicted target values.
        output_path: Location where the plot image will be written.
        uncertainty: Optional predictive standard deviations for symmetric 95
            percent intervals.
        title: Optional figure title.
        interval_bounds: Optional ``(lower, upper)`` interval bounds for each
            prediction, for intervals that are not symmetric about the
            prediction (for example after a back-transform). Cannot be combined
            with ``uncertainty``.

    Raises:
        ValueError: If the array shapes do not match, or if both ``uncertainty``
            and ``interval_bounds`` are given.
    """
    observed = np.asarray(observed_values).reshape(-1)
    predicted = np.asarray(predicted_values).reshape(-1)

    if observed.shape != predicted.shape:
        raise ValueError(
            "observed_values and predicted_values must have matching shapes."
        )

    if uncertainty is not None and interval_bounds is not None:
        raise ValueError("Pass either uncertainty or interval_bounds, not both.")

    metric_lines = [f"RMSE: {np.sqrt(np.mean(np.square(observed - predicted))):.5f}"]
    lower_bounds = upper_bounds = None

    if uncertainty is not None:
        std_dev = np.asarray(uncertainty).reshape(-1)
        if std_dev.shape != observed.shape:
            raise ValueError("uncertainty must have the same shape as observed_values.")
        lower_bounds = predicted - 1.96 * std_dev
        upper_bounds = predicted + 1.96 * std_dev
    elif interval_bounds is not None:
        lower_bounds = np.asarray(interval_bounds[0]).reshape(-1)
        upper_bounds = np.asarray(interval_bounds[1]).reshape(-1)
        if lower_bounds.shape != observed.shape or upper_bounds.shape != observed.shape:
            raise ValueError("interval_bounds must have the same shape as observed.")

    if lower_bounds is not None and upper_bounds is not None:
        coverage = np.mean((observed >= lower_bounds) & (observed <= upper_bounds))
        metric_lines.append(f"Coverage: {coverage:.2%}")

    # Scope the style to this figure so it does not change later plots.
    with plt.style.context("seaborn-v0_8-whitegrid"):
        fig, ax = plt.subplots(figsize=(8, 8))

        if lower_bounds is None or upper_bounds is None:
            ax.scatter(observed, predicted, color="blue", alpha=0.7)
            lower_extent = predicted
            upper_extent = predicted
        else:
            ax.errorbar(
                observed,
                predicted,
                yerr=np.vstack([predicted - lower_bounds, upper_bounds - predicted]),
                fmt="o",
                capsize=5,
                color="blue",
                alpha=0.7,
            )
            lower_extent = lower_bounds
            upper_extent = upper_bounds

        min_value = min(observed.min(), lower_extent.min())
        max_value = max(observed.max(), upper_extent.max())
        value_range = max_value - min_value
        padding = 0.05 * value_range if value_range > 0 else 0.5
        axis_limits = (min_value - padding, max_value + padding)

        ax.plot(axis_limits, axis_limits, "k-", linewidth=2)
        ax.set_xlim(axis_limits)
        ax.set_ylim(axis_limits)
        ax.set_aspect("equal", adjustable="box")
        ax.set_box_aspect(1)
        ax.set_xlabel("Observed", fontsize=14)
        ax.set_ylabel("Predicted", fontsize=14)

        if title:
            ax.set_title(title)

        ax.text(
            0.05,
            0.95,
            "\n".join(metric_lines),
            ha="left",
            va="top",
            fontsize=12,
            transform=ax.transAxes,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
    logger.info("Figure saved to %s", output_path)
