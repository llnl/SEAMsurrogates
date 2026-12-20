import numpy as np
import pytest

from surmod.utils import save_parity_plot


def test_parity_plot_accepts_asymmetric_interval_bounds(tmp_path):
    observed = np.array([1.0, 2.0, 3.0])
    predicted = np.array([1.1, 2.1, 2.9])
    bounds = (predicted - np.array([0.1, 0.5, 0.2]), predicted + np.array([1, 1, 1]))

    path = tmp_path / "parity.png"
    save_parity_plot(observed, predicted, path, interval_bounds=bounds)

    assert path.exists()


def test_parity_plot_rejects_both_uncertainty_and_interval_bounds(tmp_path):
    values = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="either uncertainty or interval_bounds"):
        save_parity_plot(
            values,
            values,
            tmp_path / "parity.png",
            uncertainty=np.array([0.1, 0.1]),
            interval_bounds=(values - 1, values + 1),
        )


def test_parity_plot_rejects_interval_bounds_with_wrong_shape(tmp_path):
    values = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="same shape"):
        save_parity_plot(
            values,
            values,
            tmp_path / "parity.png",
            interval_bounds=(np.array([0.0]), np.array([3.0, 3.0])),
        )


def test_parity_plot_does_not_change_global_matplotlib_style(tmp_path):
    import matplotlib.pyplot as plt

    values = np.arange(5.0)
    before = dict(plt.rcParams)

    save_parity_plot(values, values + 0.1, tmp_path / "parity.png")

    assert dict(plt.rcParams) == before


def test_library_modules_log_through_logging_instead_of_printing(
    tmp_path, caplog, capsys
):
    import logging

    values = np.arange(5.0)
    with caplog.at_level(logging.INFO, logger="surmod.utils"):
        save_parity_plot(values, values + 0.1, tmp_path / "parity.png")

    assert "Figure saved to" in caplog.text
    assert capsys.readouterr().out == ""
