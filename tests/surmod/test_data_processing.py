import numpy as np
import pandas as pd
import pytest
from scipy.stats import qmc

from surmod.data_processing import nearest_unique_rows, split_data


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
    ],
)
def test_split_data_lhd_returns_exactly_n_train_unique_points(n_rows, n_train):
    df = _make_df(n_rows)

    x_train, x_test, y_train, y_test = split_data(
        df, method="lhd", n_train=n_train, seed=42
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

    x_train, x_test, y_train, y_test = split_data(df, method="lhd", n_train=80, seed=1)

    # y was built as the row sum of x, so any mismatched pairing would show up.
    np.testing.assert_allclose(y_train, x_train.sum(axis=1))
    np.testing.assert_allclose(y_test, x_test.sum(axis=1))


def test_split_data_lhd_is_reproducible_for_a_given_seed():
    df = _make_df(150)

    first = split_data(df, method="lhd", n_train=30, seed=7)[0]
    second = split_data(df, method="lhd", n_train=30, seed=7)[0]

    np.testing.assert_array_equal(first, second)


def test_split_data_rejects_n_train_larger_than_dataset():
    df = _make_df(20)

    with pytest.raises(ValueError, match="n_train must be smaller"):
        split_data(df, method="lhd", n_train=21, seed=42)


def test_split_data_random_split_returns_exactly_n_train_points():
    df = _make_df(100)

    x_train, x_test, _, _ = split_data(df, method="random", n_train=70, seed=42)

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

    x_train = split_data(df, method="lhd", n_train=n_train, seed=seed)[0]

    x_min, x_range = x.min(axis=0), np.ptp(x, axis=0)
    targets = qmc.LatinHypercube(d=3, seed=seed).random(n=n_train)  # type: ignore
    per_dim_error = np.abs((x_train - x_min) / x_range - targets).mean(axis=0)

    # The large-range input is matched well, so the others must be as well.
    assert per_dim_error.max() < 2 * per_dim_error.min()


def test_split_data_lhd_handles_constant_input_column():
    df = _make_df(100)
    df["x1"] = 5.0

    x_train, x_test, _, _ = split_data(df, method="lhd", n_train=30, seed=42)

    assert x_train.shape[0] == 30
    assert x_train.shape[0] + x_test.shape[0] == 100


@pytest.mark.parametrize("lhd", [False, True])
@pytest.mark.parametrize("n_train", [30, 31])
def test_split_data_rejects_an_empty_test_set(lhd, n_train):
    df = _make_df(30)

    with pytest.raises(ValueError, match="test set is not empty"):
        split_data(df, method="lhd" if lhd else "random", n_train=n_train, seed=3)


def test_split_data_random_split_still_leaves_a_test_set_below_the_total():
    df = _make_df(30)

    x_train, x_test, _, _ = split_data(df, method="random", n_train=29, seed=1)

    assert x_train.shape[0] == 29
    assert x_test.shape[0] == 1


@pytest.mark.parametrize("lhd", [False, True])
@pytest.mark.parametrize("n_train", [0, -5])
def test_split_data_rejects_n_train_below_one(lhd, n_train):
    df = _make_df(20)

    with pytest.raises(ValueError, match="n_train must be at least 1"):
        split_data(df, method="lhd" if lhd else "random", n_train=n_train, seed=42)


@pytest.mark.parametrize("lhd", [False, True])
def test_split_data_accepts_a_single_training_point(lhd):
    df = _make_df(20)

    x_train, x_test, _, _ = split_data(
        df, method="lhd" if lhd else "random", n_train=1, seed=42
    )

    assert x_train.shape[0] == 1
    assert x_test.shape[0] == 19


def test_nearest_unique_rows_matches_each_target_to_its_nearest_row():
    x = np.array([[0.0], [1.0], [2.0], [10.0]])
    targets = np.array([[0.1], [9.0], [1.9]])

    np.testing.assert_array_equal(nearest_unique_rows(x, targets), [0, 3, 2])


def test_nearest_unique_rows_never_reuses_a_row():
    # Both targets are nearest to row 0, so the second must take the next free row.
    x = np.array([[0.0], [1.0], [5.0]])
    targets = np.array([[0.0], [0.1]])

    selected = nearest_unique_rows(x, targets)

    np.testing.assert_array_equal(selected, [0, 1])


def test_nearest_unique_rows_can_use_every_row():
    rng = np.random.default_rng(0)
    x = rng.uniform(size=(25, 3))
    targets = rng.uniform(size=(25, 3))

    selected = nearest_unique_rows(x, targets)

    assert sorted(selected.tolist()) == list(range(25))


def test_nearest_unique_rows_rejects_more_targets_than_rows():
    with pytest.raises(ValueError, match="without reuse"):
        nearest_unique_rows(np.zeros((2, 1)), np.zeros((3, 1)))


def test_split_data_reports_shapes_through_logging_not_print(caplog, capsys):
    import logging

    with caplog.at_level(logging.INFO, logger="surmod.data_processing"):
        split_data(_make_df(30), method="random", n_train=10, seed=0)

    assert "x_train shape" in caplog.text
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("method", ["LHD", "lhd ", "maximin_lhd", "", True])
def test_split_data_rejects_an_unknown_method(method):
    with pytest.raises(ValueError, match="method must be 'random' or 'lhd'"):
        split_data(_make_df(20), method=method, n_train=5, seed=0)
