import numpy as np
import pandas as pd
import pytest
from scipy.stats import qmc

from surmod.data_processing import split_data


def _make_df(n_rows: int, n_features: int = 3, seed: int = 0) -> pd.DataFrame:
    """Build a dataset whose last column is the output."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n_rows, n_features))
    y = x.sum(axis=1)
    columns = [f"x{i}" for i in range(n_features)] + ["y"]
    return pd.DataFrame(np.column_stack([x, y]), columns=columns)


@pytest.mark.parametrize(
    "n_rows, n_train",
    [
        (200, 20),  # typical: few training points relative to the dataset
        (100, 90),  # large fraction of the dataset
        (100, 99),  # nearly all rows
        (60, 60),  # every row used for training
    ],
)
def test_split_data_lhd_returns_exactly_n_train_unique_points(n_rows, n_train):
    df = _make_df(n_rows)

    x_train, x_test, y_train, y_test = split_data(
        df, LHD=True, n_train=n_train, seed=42
    )

    assert x_train.shape[0] == n_train
    assert y_train.shape[0] == n_train
    assert np.unique(x_train, axis=0).shape[0] == n_train

    # The train and test sets partition the dataset with no overlap or loss.
    assert x_train.shape[0] + x_test.shape[0] == n_rows
    assert y_test.shape[0] == x_test.shape[0]
    all_rows = np.vstack([x_train, x_test])
    assert np.unique(all_rows, axis=0).shape[0] == n_rows


def test_split_data_lhd_keeps_inputs_paired_with_outputs():
    df = _make_df(100)

    x_train, x_test, y_train, y_test = split_data(df, LHD=True, n_train=80, seed=1)

    # y was built as the row sum of x, so any mismatched pairing would show up.
    np.testing.assert_allclose(y_train, x_train.sum(axis=1))
    np.testing.assert_allclose(y_test, x_test.sum(axis=1))


def test_split_data_lhd_is_reproducible_for_a_given_seed():
    df = _make_df(150)

    first = split_data(df, LHD=True, n_train=30, seed=7)[0]
    second = split_data(df, LHD=True, n_train=30, seed=7)[0]

    np.testing.assert_array_equal(first, second)


def test_split_data_rejects_n_train_larger_than_dataset():
    df = _make_df(20)

    with pytest.raises(ValueError, match="n_train cannot be greater"):
        split_data(df, LHD=True, n_train=21, seed=42)


def test_split_data_random_split_returns_exactly_n_train_points():
    df = _make_df(100)

    x_train, x_test, _, _ = split_data(df, LHD=False, n_train=70, seed=42)

    assert x_train.shape[0] == 70
    assert x_test.shape[0] == 30


def test_split_data_lhd_matches_targets_evenly_across_input_scales():
    # One input spans 1e5 times the range of the others. Matching targets in raw
    # units would let that input dominate and leave the others poorly matched.
    rng = np.random.default_rng(0)
    n_rows, n_train, seed = 2000, 40, 42
    x = rng.uniform(size=(n_rows, 3))
    x[:, 1] *= 1e5
    df = pd.DataFrame(np.column_stack([x, x.sum(axis=1)]), columns=list("abcy"))

    x_train = split_data(df, LHD=True, n_train=n_train, seed=seed)[0]

    x_min, x_range = x.min(axis=0), np.ptp(x, axis=0)
    targets = qmc.LatinHypercube(d=3, seed=seed).random(n=n_train)  # type: ignore
    per_dim_error = np.abs((x_train - x_min) / x_range - targets).mean(axis=0)

    # The large-range input is matched well, so the others must be as well.
    assert per_dim_error.max() < 2 * per_dim_error.min()


def test_split_data_lhd_handles_constant_input_column():
    df = _make_df(100)
    df["x1"] = 5.0

    x_train, x_test, _, _ = split_data(df, LHD=True, n_train=30, seed=42)

    assert x_train.shape[0] == 30
    assert x_train.shape[0] + x_test.shape[0] == 100


@pytest.mark.parametrize("lhd", [False, True])
def test_split_data_allows_using_every_row_for_training(lhd):
    df = _make_df(30)

    x_train, x_test, y_train, y_test = split_data(df, LHD=lhd, n_train=30, seed=3)

    assert x_train.shape == (30, 3)
    assert y_train.shape == (30,)
    assert x_test.shape == (0, 3)
    assert y_test.shape == (0,)
    # Every row is used exactly once, and each input is still paired with its output.
    assert np.unique(x_train, axis=0).shape[0] == 30
    np.testing.assert_allclose(y_train, x_train.sum(axis=1))


def test_split_data_random_full_split_is_reproducible_for_a_given_seed():
    df = _make_df(30)

    first = split_data(df, LHD=False, n_train=30, seed=5)[0]
    second = split_data(df, LHD=False, n_train=30, seed=5)[0]
    other = split_data(df, LHD=False, n_train=30, seed=6)[0]

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)


def test_split_data_random_split_still_leaves_a_test_set_below_the_total():
    df = _make_df(30)

    x_train, x_test, _, _ = split_data(df, LHD=False, n_train=29, seed=1)

    assert x_train.shape[0] == 29
    assert x_test.shape[0] == 1


@pytest.mark.parametrize("lhd", [False, True])
@pytest.mark.parametrize("n_train", [0, -5])
def test_split_data_rejects_n_train_below_one(lhd, n_train):
    df = _make_df(20)

    with pytest.raises(ValueError, match="n_train must be at least 1"):
        split_data(df, LHD=lhd, n_train=n_train, seed=42)


@pytest.mark.parametrize("lhd", [False, True])
def test_split_data_accepts_a_single_training_point(lhd):
    df = _make_df(20)

    x_train, x_test, _, _ = split_data(df, LHD=lhd, n_train=1, seed=42)

    assert x_train.shape[0] == 1
    assert x_test.shape[0] == 19
