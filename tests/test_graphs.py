import numpy as np
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.stats import norm
from unittest.mock import MagicMock, patch
from ecoff_fitter.graphs import plot_cumulative_mic_distribution, plot_mic_distribution


@patch("ecoff_fitter.graphs.plt")
def test_plot_mic_distribution_all_branches(mock_plt):
    """Covers: single comp, mixture comp, ECOFF line, custom proportions,
    clipping, tick relabeling, and provided axis"""

    low = np.array([1, 1, 2], float)
    high = np.array([2, 2, 3], float)
    weights = np.array([1, 2, 3], float)

    # -------- Case 1: Single component + ECOFF + clipping --------
    fake_fig = MagicMock()
    ax1 = MagicMock()
    mock_plt.subplots.return_value = (fake_fig, ax1)

    plot_mic_distribution(
        low, high, weights,
        dilution_factor=2,
        mus=[1], sigmas=[0.5],       # replaces mu1/sigma1
        pis=[1.0],                   # single component
        log2_ecoff=1.5,              # tests ECOFF line
        global_x_min=0, global_x_max=3,  # tests clipping
        ax=None
    )

    # Bars plotted
    ax1.bar.assert_called_once()
    # ECOFF vertical line used
    ax1.axvline.assert_called_once()
    # Tick relabeling (called at least once)
    assert ax1.set_xticklabels.called


    # -------- Case 2: Two-component mixture + custom proportions --------
    ax2 = MagicMock()
    mock_plt.subplots.return_value = (fake_fig, ax2)

    plot_mic_distribution(
        low, high, weights,
        dilution_factor=2,
        mus=[1, 3],                  # replaces mu1/mu2
        sigmas=[0.4, 1.0],           # replaces sigma1/sigma2
        pis=[2, 1],                  # tests normalization
        ax=None
    )

    # Should plot comp1, comp2, mixture → ≥ 3 curves
    assert ax2.plot.call_count >= 3


    # -------- Case 3: Provided axis should be used --------
    provided_ax = MagicMock()
    out_ax = plot_mic_distribution(
        low, high, weights,
        dilution_factor=2,
        mus=[0], sigmas=[1], pis=[1],
        ax=provided_ax
    )

    assert out_ax is provided_ax
    provided_ax.bar.assert_called_once()


def test_plot_cumulative_mic_distribution_groups_counts_at_each_threshold():
    fig, ax = plt.subplots()
    try:
        result = plot_cumulative_mic_distribution(
            mic=[4, 0.25, 1, 0.25],
            weights=[5, 6, 15, 4],
            dilution_factor=4,
            log2_ecoff=3,
            ax=ax,
        )

        assert result is ax
        observed, ecoff = ax.get_lines()
        np.testing.assert_array_equal(observed.get_xdata(), [-4, -2, 0, 2, 5])
        np.testing.assert_array_equal(observed.get_ydata(), [0, 10, 25, 30, 30])
        assert observed.get_drawstyle() == "steps-post"
        np.testing.assert_array_equal(ecoff.get_xdata(), [3, 3])
        assert ax.get_xlim()[1] > 3
        assert [tick.get_text() for tick in ax.get_xticklabels()] == [
            "0.062", "0.25", "1", "4", "16",
        ]
    finally:
        plt.close(fig)


def test_plot_cumulative_mic_distribution_overlays_scaled_mixture_cdf():
    ax = plot_cumulative_mic_distribution(
        mic=[0.25, 1, 4],
        weights=[10, 15, 5],
        dilution_factor=4,
        mus=[0, 1],
        sigmas=[0.5, 1],
        pis=[1, 3],
        model_count=40,
    )
    try:
        fitted, observed = ax.get_lines()
        log4_mic = fitted.get_xdata() / 2
        expected = 10 * norm.cdf(log4_mic, loc=0, scale=0.5) + 30 * norm.cdf(
            log4_mic, loc=1, scale=1
        )
        np.testing.assert_allclose(fitted.get_ydata(), expected)
        np.testing.assert_array_equal(observed.get_ydata(), [0, 10, 25, 30, 30])
    finally:
        plt.close(ax.figure)


def test_plot_cumulative_mic_distribution_normalizes_to_observed_total():
    ax = plot_cumulative_mic_distribution(
        mic=[0.25, 1, 4],
        weights=[10, 50, 40],
        mus=[0],
        sigmas=[0.5],
        model_count=80,
        percentage=True,
    )
    try:
        fitted, observed = ax.get_lines()
        np.testing.assert_allclose(
            fitted.get_ydata(), 80 * norm.cdf(fitted.get_xdata(), scale=0.5)
        )
        np.testing.assert_array_equal(observed.get_ydata(), [0, 10, 60, 100, 100])
        assert ax.get_ylabel() == "Cumulative percentage"
        assert ax.yaxis.get_major_formatter().xmax == 100
    finally:
        plt.close(ax.figure)
