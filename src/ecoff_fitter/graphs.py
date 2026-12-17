import numpy as np
from typing import Optional
from numpy.typing import NDArray
import matplotlib.axes
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.stats import norm


def plot_mic_distribution(
    low_log: NDArray[np.floating],
    high_log: NDArray[np.floating],
    weights: NDArray[np.floating],
    dilution_factor: float | int,
    mus: NDArray[np.floating] | list[float],
    sigmas: NDArray[np.floating] | list[float],
    pis: Optional[NDArray[np.floating] | list[float]] = None,
    log2_ecoff: Optional[float] = None,
    global_x_min: Optional[float] = None,
    global_x_max: Optional[float] = None,
    density: bool = False,
    ax: Optional[matplotlib.axes.Axes] = None,
) -> matplotlib.axes.Axes:
    """Plot MIC observation intervals and their fitted normal component curves.

    Supports left- and right-censoring with visual tail extensions.

    If global_x_min and/or global_x_max are supplied, these are used
    as the plotting limits. This allows all distributions belonging
    to the same drug to use the same x-axis range.

    Args:
        low_log (NDArray[np.floating]): Lower interval bounds in log dilution
            space.
        high_log (NDArray[np.floating]): Upper interval bounds in log dilution
            space.
        weights (NDArray[np.floating]): Observation weight for each interval.
        dilution_factor (float | int): Ratio between adjacent MIC steps; used
            to format x-axis labels.
        mus (NDArray[np.floating] | list[float]): Component means.
        sigmas (NDArray[np.floating] | list[float]): Component standard
            deviations.
        pis (Optional[NDArray[np.floating] | list[float]]): Component weights;
            equal weights are used when omitted.
        log2_ecoff (Optional[float]): ECOFF position to mark on the x-axis.
        global_x_min (Optional[float]): Optional left plot bound in log
            dilution space.
        global_x_max (Optional[float]): Optional right plot bound in log
            dilution space.
        density (bool): Whether to show density heights and density curves.
        ax (Optional[matplotlib.axes.Axes]): Axes to draw on; created if omitted.

    Returns:
        matplotlib.axes.Axes: Axes containing the plot."""

    tail_steps = 3.0
    arrow_offset = 0

    mus = np.asarray(mus, float)
    sigmas = np.asarray(sigmas, float)

    if pis is None:
        pis = np.ones_like(mus) / len(mus)
    else:
        pis = np.asarray(pis, float)
        pis = pis / pis.sum()

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 3))

    # ---------------------------------------------------
    # Identify censoring
    # ---------------------------------------------------
    left_censored = (low_log <= -19) | np.isinf(low_log)
    right_censored = np.isinf(high_log)

    # ---------------------------------------------------
    # Determine finite bounds
    # ---------------------------------------------------
    finite_high_vals = high_log[np.isfinite(high_log)]
    finite_low_vals = low_log[np.isfinite(low_log)]

    finite_high = 0.0
    if finite_high_vals.size > 0:
        finite_high = float(np.max(finite_high_vals))

    finite_low = 0.0
    if finite_low_vals.size > 0:
        finite_low = float(np.min(finite_low_vals))

    # ---------------------------------------------------
    # Determine local plotting bounds
    # ---------------------------------------------------

    # Left bound:
    # extend by tail_steps if this distribution is
    # left-censored.
    if np.any(left_censored):
        plot_xmin = finite_low - tail_steps
    else:
        plot_xmin = finite_low

    # Right bound:
    # extend by tail_steps if this distribution is
    # right-censored.
    if np.any(right_censored):
        plot_xmax = finite_high + tail_steps
    else:
        plot_xmax = finite_high

    # ---------------------------------------------------
    # Override with global drug-level bounds
    # ---------------------------------------------------
    # These should already include the 3-step censoring
    # extension where required at the drug level.
    if global_x_min is not None and np.isfinite(global_x_min):
        plot_xmin = global_x_min

    if global_x_max is not None and np.isfinite(global_x_max):
        plot_xmax = global_x_max

    # ---------------------------------------------------
    # Construct plotting intervals
    # ---------------------------------------------------
    plot_low = low_log.copy()
    plot_high = high_log.copy()

    # RIGHT CENSOR
    #
    # Keep the censored bar as a 3-step extension from the
    # finite boundary for this distribution. The overall
    # axis itself may extend further because another
    # distribution for the same drug is censored.
    plot_high[right_censored] = finite_high + tail_steps

    # LEFT CENSOR
    #
    # Exactly 3 steps below the true high bound.
    plot_low[left_censored] = high_log[left_censored] - tail_steps
    plot_high[left_censored] = high_log[left_censored]

    # Clip intervals to the common plotting region
    plot_low = np.clip(
        plot_low,
        plot_xmin,
        plot_xmax,
    )

    plot_high = np.clip(
        plot_high,
        plot_xmin,
        plot_xmax,
    )

    # ---------------------------------------------------
    # Deduplicate plotting intervals and compute counts
    # ---------------------------------------------------
    plot_intervals = list(zip(plot_low, plot_high))
    unique_intervals = sorted(set(plot_intervals))

    counts = [
        weights[(plot_low == lo) & (plot_high == hi)].sum()
        for lo, hi in unique_intervals
    ]

    mids = np.array(
        [(lo + hi) / 2 for lo, hi in unique_intervals],
        dtype=float,
    )

    widths = np.array(
        [hi - lo for lo, hi in unique_intervals],
        dtype=float,
    )

    total_weight = weights.sum()

    print(density)

    if density:
        heights = np.divide(
            np.asarray(counts, dtype=float),
            total_weight * widths,
            out=np.zeros_like(widths, dtype=float),
            where=widths > 0,
        )
        ylabel = "Probability density"
    else:
        heights = np.asarray(
            counts,
            dtype=float,
        )
        ylabel = "Counts"

    # ---------------------------------------------------
    # Draw histogram bars
    # ---------------------------------------------------
    ax.bar(
        mids,
        heights,
        width=widths,
        align="center",
        edgecolor="darkgrey",
        color="lightgrey",
        label="Observed intervals",
    )

    # IMPORTANT:
    # Use the plotting bounds rather than the observed
    # intervals. This preserves the common drug-level
    # x-axis range.
    axis_min = plot_xmin
    axis_max = plot_xmax

    # ---------------------------------------------------
    # Censoring arrows
    # ---------------------------------------------------
    if np.any(right_censored):

        count_inf = weights[right_censored].sum()

        # Arrow belongs to the end of this distribution's
        # censored bar, rather than necessarily the global
        # axis maximum.
        right_edge = min(
            finite_high + tail_steps,
            plot_xmax,
        )

        ax.annotate(
            "",
            xy=(
                right_edge + arrow_offset,
                count_inf / 2,
            ),
            xytext=(
                right_edge - 0.7,
                count_inf / 2,
            ),
            arrowprops=dict(
                arrowstyle="->",
                lw=1.8,
                color="darkgrey",
            ),
        )

    if np.any(left_censored):

        count_low = weights[left_censored].sum()
        mid_y = count_low / 2

        # Use the actual censored bar edge, not necessarily
        # the global axis minimum.
        left_edge = plot_low[left_censored].min()

        ax.annotate(
            "",
            xy=(
                left_edge,
                mid_y,
            ),
            xytext=(
                left_edge + 0.7,
                mid_y,
            ),
            arrowprops=dict(
                arrowstyle="->",
                lw=1.8,
                color="darkgrey",
            ),
        )

    # ---------------------------------------------------
    # ECOFF line
    # ---------------------------------------------------
    if log2_ecoff is not None:
        ax.axvline(
            x=log2_ecoff,
            linestyle="--",
            color="blue",
            lw=1.5,
            label="ECOFF",
        )

    # ---------------------------------------------------
    # Mixture model PDF curves
    # ---------------------------------------------------
    # The model is now evaluated across the complete
    # drug-level plotting range.
    x_values = np.linspace(
        plot_xmin,
        plot_xmax,
        600,
    )

    component_pdfs = [
        pi
        * norm.pdf(
            x_values,
            mu,
            sigma,
        )
        for pi, mu, sigma in zip(pis, mus, sigmas)
    ]

    mixture_pdf = np.sum(
        component_pdfs,
        axis=0,
    )

    if density:

        for i, comp in enumerate(
            component_pdfs,
            start=1,
        ):
            ax.plot(
                x_values,
                comp,
                lw=2,
                label=f"Component {i}",
            )

        ax.plot(
            x_values,
            mixture_pdf,
            "k--",
            lw=1.2,
            label="Model",
        )

    else:

        scale = max(heights) / np.max(mixture_pdf) if np.max(mixture_pdf) > 0 else 1.0

        if len(component_pdfs) > 1:

            for i, comp in enumerate(
                component_pdfs,
                start=1,
            ):
                ax.plot(
                    x_values,
                    comp * scale,
                    lw=2,
                    label=f"Component {i}",
                )

            ax.plot(
                x_values,
                mixture_pdf * scale,
                "k--",
                lw=1.2,
                label="Model",
            )

        else:

            ax.plot(
                x_values,
                mixture_pdf * scale,
                "k--",
                lw=1.2,
                label="Model",
            )

    # ---------------------------------------------------
    # Axis formatting
    # ---------------------------------------------------

    if np.any(left_censored):
        ax.margins(x=0)

    ax.set_ylabel(ylabel)
    _format_mic_axes(ax, axis_min, axis_max, dilution_factor)
    return ax


def plot_cumulative_mic_distribution(
    mic: NDArray[np.floating] | list[float],
    weights: NDArray[np.floating] | list[float],
    dilution_factor: float | int = 2,
    log2_ecoff: Optional[float] = None,
    ax: Optional[matplotlib.axes.Axes] = None,
    *,
    mus: NDArray[np.floating] | list[float] | None = None,
    sigmas: NDArray[np.floating] | list[float] | None = None,
    pis: NDArray[np.floating] | list[float] | None = None,
    model_count: float | None = None,
    global_x_min: float | None = None,
    global_x_max: float | None = None,
    percentage: bool = False,
) -> matplotlib.axes.Axes:
    """Plot a cumulative MIC step line with an optional fitted CDF and ECOFF marker.

    Pass numeric MIC values in mg/L and their per-MIC counts. Repeated MIC
    values are combined before cumulating. The line steps up at each reported
    MIC to show the count at or below that value. Supply `mus` and `sigmas`
    in log base dilution_factor space to draw the fitted curve. Components
    have equal weight unless `pis` is
    supplied. The curve scales to the total observed count by default, or
    to `model_count` if supplied. `log2_ecoff` is the base-2 logarithm of the
    cutoff in mg/L. Optional global x-axis bounds use log2(MIC) coordinates.
    Set `percentage` to express both series as a share of the observed total.
    """
    mic = np.asarray(mic, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if mic.ndim != 1 or mic.size == 0 or mic.shape != weights.shape:
        raise ValueError(
            "MIC values and counts must be nonempty 1D arrays of the same length."
        )
    if not np.all(np.isfinite(mic) & (mic > 0)):
        raise ValueError("MIC values must be finite and positive.")
    if not np.all(np.isfinite(weights) & (weights >= 0)):
        raise ValueError("Counts must be finite and nonnegative.")
    if not np.isfinite(dilution_factor) or dilution_factor <= 1:
        raise ValueError("Dilution factor must be finite and greater than 1.")
    if log2_ecoff is not None and not np.isfinite(log2_ecoff):
        raise ValueError("The log2 ECOFF must be finite.")
    if (mus is None) != (sigmas is None):
        raise ValueError("Supply both mus and sigmas to plot a fitted curve.")
    if mus is None and (pis is not None or model_count is not None):
        raise ValueError("Supply mus and sigmas when setting pis or model_count.")

    mic_values, bin_indices = np.unique(mic, return_inverse=True)
    log2_mic = np.log2(mic_values)
    cumulative_counts = np.bincount(bin_indices, weights=weights).cumsum()
    observed_total = float(cumulative_counts[-1])
    if percentage and observed_total == 0:
        raise ValueError("Cumulative percentages require a positive observed total.")
    y_scale = 100 / observed_total if percentage else 1.0
    step = float(np.log2(dilution_factor))
    axis_min = float(log2_mic[0]) - step
    axis_max = float(log2_mic[-1]) + step
    if log2_ecoff is not None:
        axis_min = min(axis_min, log2_ecoff - step)
        axis_max = max(axis_max, log2_ecoff + step)
    if global_x_min is not None:
        axis_min = global_x_min
    if global_x_max is not None:
        axis_max = global_x_max
    if not np.isfinite(axis_min) or not np.isfinite(axis_max) or axis_min >= axis_max:
        raise ValueError("Plot bounds must be finite and increasing.")

    if mus is not None and sigmas is not None:
        means = np.asarray(mus, dtype=float)
        scales = np.asarray(sigmas, dtype=float)
        if means.ndim != 1 or means.size == 0 or means.shape != scales.shape:
            raise ValueError(
                "mus and sigmas must be nonempty 1D arrays of the same length."
            )
        if not np.all(np.isfinite(means) & np.isfinite(scales) & (scales > 0)):
            raise ValueError(
                "Means must be finite and standard deviations must be finite and positive."
            )
        proportions = (
            np.ones_like(means) if pis is None else np.asarray(pis, dtype=float)
        )
        if (
            proportions.shape != means.shape
            or not np.all(np.isfinite(proportions) & (proportions >= 0))
            or proportions.sum() <= 0
        ):
            raise ValueError(
                "pis must supply a nonnegative finite weight for each component with a positive sum."
            )

        if model_count is None:
            model_count = observed_total
        if not np.isfinite(model_count) or model_count < 0:
            raise ValueError("The fitted count must be finite and nonnegative.")
        curve_x = np.linspace(axis_min, axis_max, 600)
        component_cdfs = norm.cdf(curve_x[:, None] / step, loc=means, scale=scales)
        curve_y = model_count * np.average(component_cdfs, axis=1, weights=proportions)

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 3))

    if mus is not None and sigmas is not None:
        ax.plot(
            curve_x,
            curve_y * y_scale,
            color="tab:blue",
            lw=2,
            label="Fitted cumulative curve",
        )
    ax.step(
        np.r_[min(axis_min, log2_mic[0]), log2_mic, max(axis_max, log2_mic[-1])],
        np.r_[0.0, cumulative_counts, observed_total] * y_scale,
        where="post",
        color="dimgray",
        lw=1.6,
        label="Observed cumulative percentage" if percentage else "Observed cumulative counts",
        zorder=3,
    )
    if log2_ecoff is not None:
        ax.axvline(
            x=log2_ecoff,
            linestyle="--",
            color="blue",
            lw=1.5,
            label="ECOFF",
        )

    ax.set_ylim(bottom=0)
    ax.set_ylabel("Cumulative percentage" if percentage else "Cumulative count")
    if percentage:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    _format_mic_axes(ax, axis_min, axis_max, dilution_factor)
    return ax


def _format_mic_axes(
    ax: matplotlib.axes.Axes,
    axis_min: float,
    axis_max: float,
    dilution_factor: float | int,
) -> None:
    ax.set_xlim(axis_min, axis_max)

    step = float(np.log2(dilution_factor))
    first_tick = int(np.ceil(axis_min / step))
    last_tick = int(np.floor(axis_max / step))
    xticks = np.arange(first_tick, last_tick + 1, dtype=float) * step
    mic_labels = [f"{dilution_factor ** (x / step):.2g}" for x in xticks]

    ax.set_xticks(xticks)
    ax.set_xticklabels(mic_labels)

    ax.set_xlabel("MIC (mg/L)")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        fontsize=7,
        frameon=False,
    )
