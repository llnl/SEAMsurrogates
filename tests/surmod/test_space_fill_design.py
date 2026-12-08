import numpy as np
import pytest

from surmod.space_fill_design import (
    generate_initial_design,
    maximin_sa_lhd,
    phi_p_criterion,
)

METHODS = ["random", "lhd", "maximin_lhd"]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n_samples", [1, 2, 3, 10])
def test_generate_initial_design_returns_requested_shape(method, n_samples):
    bounds_low, bounds_high = [0.0, -5.0], [1.0, 5.0]

    design = generate_initial_design(
        bounds_low, bounds_high, n_samples, seed=42, method=method
    )

    assert isinstance(design, np.ndarray)
    assert design.shape == (n_samples, 2)
    assert np.all(design >= bounds_low)
    assert np.all(design <= bounds_high)


@pytest.mark.parametrize("method", METHODS)
def test_generate_initial_design_is_reproducible_for_a_given_seed(method):
    first = generate_initial_design([0, 0], [1, 1], 8, seed=3, method=method)
    second = generate_initial_design([0, 0], [1, 1], 8, seed=3, method=method)

    np.testing.assert_array_equal(first, second)


def test_maximin_sa_lhd_is_a_latin_hypercube():
    n_samples = 12

    design = maximin_sa_lhd([0, 0, 0], [1, 1, 1], n_samples, seed=1)

    assert isinstance(design, np.ndarray)
    # Each column puts exactly one point in each of the n_samples equal strata.
    strata = np.floor(design * n_samples).astype(int)
    for column in strata.T:
        assert sorted(column) == list(range(n_samples))


@pytest.mark.parametrize("n_samples", [1, 2])
def test_maximin_sa_lhd_history_has_every_key_for_small_designs(n_samples):
    full = maximin_sa_lhd([0, 0], [1, 1], 10, seed=1, return_history=True)
    small = maximin_sa_lhd([0, 0], [1, 1], n_samples, seed=1, return_history=True)

    assert isinstance(full, dict)
    assert isinstance(small, dict)
    assert set(small) == set(full)
    assert small["design"].shape == (n_samples, 2)


@pytest.mark.parametrize("jitter", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_maximin_sa_lhd_reports_the_score_of_the_design_it_returns(jitter, seed):
    # With jitter, the points used to score a design must be the ones returned.
    result = maximin_sa_lhd(
        [0, 0], [1, 1], 15, seed=seed, jitter=jitter, it=300, return_history=True
    )

    assert isinstance(result, dict)
    assert phi_p_criterion(result["design"]) == pytest.approx(result["phi_p_best"])
    assert phi_p_criterion(result["initial_design"]) == pytest.approx(
        result["crit_values"][0]
    )


def test_maximin_sa_lhd_with_jitter_stays_a_latin_hypercube():
    n_samples = 12

    design = maximin_sa_lhd(
        [0, 0, 0], [1, 1, 1], n_samples, seed=4, jitter=True, it=200
    )

    assert isinstance(design, np.ndarray)
    strata = np.floor(design * n_samples).astype(int)
    for column in strata.T:
        assert sorted(column) == list(range(n_samples))


def test_maximin_sa_lhd_does_not_make_the_design_worse():
    result = maximin_sa_lhd(
        [0, 0, 0], [1, 1, 1], 20, seed=3, jitter=True, it=500, return_history=True
    )

    assert isinstance(result, dict)
    assert result["phi_p_best"] <= result["crit_values"][0]


def test_generate_initial_design_rejects_return_history():
    # The history is a dict, but this function always returns an array.
    with pytest.raises(ValueError, match="maximin_sa_lhd"):
        generate_initial_design(
            [0, 0], [1, 1], 5, seed=1, method="maximin_lhd", return_history=True
        )


def test_generate_initial_design_ignores_return_history_false():
    design = generate_initial_design(
        [0, 0], [1, 1], 5, seed=1, method="maximin_lhd", it=20, return_history=False
    )

    assert design.shape == (5, 2)


@pytest.mark.parametrize("method", ["random", "lhd", "maximin_lhd"])
@pytest.mark.parametrize(
    "bounds_low, bounds_high",
    [(0.0, 1.0), ([0, 0], [1, 1, 1])],
)
def test_generate_initial_design_rejects_scalar_or_mismatched_bounds(
    method, bounds_low, bounds_high
):
    with pytest.raises(ValueError, match="one-dimensional sequences"):
        generate_initial_design(bounds_low, bounds_high, 5, seed=1, method=method)
