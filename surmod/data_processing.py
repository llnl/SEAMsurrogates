"""
Data loading and splitting utilities.

Loads datasets from data/ directory. Files are expected to be CSV format
with the naming pattern <dataset>.csv (e.g., jag_icf.csv, borehole.csv, hst_H.csv).
Column names and dimensions are read from CSV headers.
"""

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree  # type: ignore
from scipy.stats import qmc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# Paths relative to this file's location
_MODULE_DIR = Path(__file__).parent
_DATA_DIR = _MODULE_DIR / "data"


def load_data(
    dataset: str = "jag_icf",
    n_samples: int = 10000,
    random: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Load a subset of a dataset from CSV.

    Column names are read from the CSV header. All datasets assume a single
    output in the last column.

    Args:
        dataset: Dataset name (CSV file stem, e.g., 'jag_icf', 'borehole', 'hst_H').
        n_samples: Number of rows to load.
        random: If True, select rows randomly; else select first n_samples rows.
        seed: Random seed for reproducibility (used if random is True).

    Returns:
        pd.DataFrame with input features and output column for the selected dataset.
    """
    csv_path = _DATA_DIR / f"{dataset}.csv"

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"CSV file not found at: {csv_path}. "
            f"Expected file naming pattern: <dataset>.csv in {_DATA_DIR}"
        )

    df = pd.read_csv(csv_path)  # type: ignore

    # Check and warn if n_samples is too large
    if n_samples > len(df):
        warnings.warn(
            "n_samples is greater than the number of rows in the dataset "
            f"({len(df)}). Using the full dataset instead."
        )
        n_samples = len(df)

    # Select rows
    if random:
        logger.info(
            "Selecting %s random samples from the %s dataset.\n", n_samples, dataset
        )
        df = df.sample(n=n_samples, random_state=seed)
    else:
        logger.info(
            "Selecting the first %s samples from the %s dataset.\n", n_samples, dataset
        )
        df = df.iloc[:n_samples]

    return df


def nearest_unique_rows(x: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """
    Match each target point to the nearest row of ``x``, using each row once.

    Targets are matched in order, so an earlier target keeps its nearest row and a
    later one takes the nearest row that is still free.

    Args:
        x: Candidate rows of shape ``(n_rows, n_features)``.
        targets: Target points of shape ``(n_targets, n_features)``, in the same
            space as ``x``.

    Returns:
        Array of ``n_targets`` distinct row indices into ``x``.

    Raises:
        ValueError: If there are more targets than rows.
    """
    if len(targets) > len(x):
        raise ValueError(
            f"Cannot match {len(targets)} targets to {len(x)} rows without reuse."
        )

    tree = cKDTree(x)
    used: set[int] = set()
    selected = []

    for point in targets:
        # Only len(used) rows are taken, so at least one of the len(used) + 1
        # nearest neighbors is still free.
        _, indices = tree.query(point, k=len(used) + 1)
        for idx in np.atleast_1d(indices):
            if idx not in used:
                used.add(int(idx))
                selected.append(int(idx))
                break

    return np.array(selected, dtype=int)


def split_data(
    df: pd.DataFrame,
    method: str = "random",
    n_train: int = 100,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into train and test sets using a random split or a Latin
    hypercube design.

    Args:
        df: Input DataFrame where the last column is the output.
        method: How to choose the training rows. ``"random"`` picks them at random;
            ``"lhd"`` picks the rows closest to a Latin hypercube design. These
            are the same names ``init_design`` uses for Bayesian optimization.
        n_train: Number of training samples to select. Must leave at least one
            row for the test set.
        seed: Random seed for reproducibility.

    Returns:
        x_train: Training features array.
        x_test: Testing features array.
        y_train: Training labels array (1D).
        y_test: Testing labels array (1D).

    Raises:
        ValueError: If ``method`` is not ``"random"`` or ``"lhd"``, if n_train is
            less than 1, or if it is not smaller than the total number of samples
            in df (the test set cannot be empty).
    """
    # Split the data into features (x) and labels (y)
    data = df.to_numpy()
    x = data[:, :-1]
    y = data[:, -1]
    n_total, k = x.shape

    if method not in ("random", "lhd"):
        raise ValueError(f"method must be 'random' or 'lhd', got {method!r}.")

    if n_train < 1:
        raise ValueError(f"n_train must be at least 1, got {n_train}.")

    # The test set must be non-empty: downstream scaling, training, and metrics
    # all assume at least one test row.
    if n_train >= n_total:
        raise ValueError(
            f"n_train must be smaller than the total number of samples ({n_total}) "
            "so the test set is not empty."
        )

    if method == "lhd":
        logger.info(
            "Using n_train closest points to Latin Hypercube Design for "
            "training points.\n"
        )
        # Latin Hypercube Sampling for n_train points in k dimensions, in [0, 1]^k
        LHD_gen = qmc.LatinHypercube(d=k, seed=seed)  # type: ignore
        x_lhd = LHD_gen.random(n=n_train)

        # Match in unit space so inputs with large ranges do not dominate the
        # distance. Constant columns get a range of 1 to avoid dividing by zero.
        x_min = x.min(axis=0)
        x_range = np.where(np.ptp(x, axis=0) > 0, np.ptp(x, axis=0), 1.0)
        x_unit = (x - x_min) / x_range

        index = nearest_unique_rows(x_unit, x_lhd)

        x_train = x[index]
        y_train = y[index].reshape(-1)
        mask = np.ones(n_total, dtype=bool)
        mask[index] = False
        x_test = x[mask]
        y_test = y[mask].reshape(-1)
    else:
        # Standard random split with exact n_train samples
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            train_size=n_train,
            test_size=None,
            random_state=seed,
        )
        y_train = y_train.reshape(-1)
        y_test = y_test.reshape(-1)

    logger.info("x_train shape: %s", x_train.shape)
    logger.info("x_test shape:  %s", x_test.shape)
    logger.info("y_train shape: %s", y_train.shape)
    logger.info("y_test shape:  %s\n", y_test.shape)

    return x_train, x_test, y_train, y_test


def normalize_data(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Normalize features and targets using StandardScaler (zero mean, unit variance).

    Each X feature (column) is standardized separately, using its own mean and
    standard deviation, and the y targets are standardized the same way. The
    scalers are fit on the training data only and applied to both the train and
    test sets, so no test statistics leak into the scaling.

    Args:
        x_train: Training features array of shape (n_train, n_features).
        x_test: Testing features array of shape (n_test, n_features).
        y_train: Training labels array of shape (n_train,).
        y_test: Testing labels array of shape (n_test,).

    Returns:
        x_train_norm: Normalized training features.
        x_test_norm: Normalized testing features.
        y_train_norm: Normalized training labels.
        y_test_norm: Normalized testing labels.
        y_scaler: The fitted StandardScaler for y (for inverse transform).
    """
    # One scaler for all X features
    x_scaler = StandardScaler()
    x_train_norm = x_scaler.fit_transform(x_train)
    x_test_norm = x_scaler.transform(x_test)

    # One scaler for y target
    y_scaler = StandardScaler()
    y_train_reshaped = y_train.reshape(-1, 1)
    y_test_reshaped = y_test.reshape(-1, 1)
    y_train_norm = y_scaler.fit_transform(y_train_reshaped).reshape(-1)
    y_test_norm = y_scaler.transform(y_test_reshaped).reshape(-1)

    return x_train_norm, x_test_norm, y_train_norm, y_test_norm, y_scaler
