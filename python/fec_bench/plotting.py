"""BER vs SNR plots."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np

from .sweep import SweepResult
from .theory import uncoded_ber

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# Fixed order, checked for colour-blind separation between neighbours.
_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
_MARKERS = ["o", "s", "D", "^", "v", "P", "X", "h"]
_INK, _MUTED, _GRID, _SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
_THEORY_DASHES = {2: (6, 3), 4: (2, 2)}


def plot_ber(
    results: SweepResult | Sequence[SweepResult],
    *,
    metric: Literal["ber", "fer"] = "ber",
    pre_fec: bool = False,
    uncoded: bool = True,
    axes: Axes | None = None,
    title: str | None = None,
) -> Axes:
    """Plot post-FEC BER (or FER) against Eb/N0, with 95% intervals.

    Points without any error have no estimate. FER plots draw them as a hollow
    triangle at their 95% upper limit. BER plots leave them out, as the only safe
    limit there is the FER, far above the true BER.

    Args:
        results: One sweep or several, up to eight.
        metric: Whether to plot the BER or the frame error rate.
        pre_fec: Whether to add the channel BER of each sweep, as a thin dotted line.
        uncoded: Whether to add the theory curve of each modulation. BER plots only.
        axes: Axes to draw on. By default, those of a new figure.
        title: Title of the plot.

    Returns:
        The axes with the plot.

    Raises:
        ValueError: If there is nothing to plot, there are too many sweeps, or the
            metric is not valid.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415 - slow, and only plots need it

    results = [results] if isinstance(results, SweepResult) else list(results)
    if not results or not all(result.points for result in results):
        raise ValueError("nothing to plot")
    if len(results) > len(_COLORS):
        raise ValueError(
            f"at most {len(_COLORS)} sweeps fit in one plot; split them over several axes"
        )
    if metric not in ("ber", "fer"):
        raise ValueError("metric must be 'ber' or 'fer'")
    if axes is None:
        _, axes = plt.subplots(figsize=(8, 5.5), layout="constrained")

    floor = 0.1  # lowest rate to show
    for result, color, marker in zip(results, _COLORS, _MARKERS, strict=False):
        points = sorted(result.points, key=lambda point: point.eb_n0_db)
        rate = [point.post_fec_ber if metric == "ber" else point.fer for point in points]
        interval = [point.post_fec_ber_ci if metric == "ber" else point.fer_ci for point in points]
        seen = [index for index, value in enumerate(rate) if value > 0]
        clean = [index for index, value in enumerate(rate) if value == 0 and metric == "fer"]
        snr = [point.eb_n0_db for point in points]
        # The lower whisker stays on the log axis even when its limit is zero.
        errors = [
            [rate[index] - max(interval[index][0], rate[index] / 100) for index in seen],
            [interval[index][1] - rate[index] for index in seen],
        ]
        axes.errorbar(
            [snr[index] for index in seen],
            [rate[index] for index in seen],
            yerr=errors,
            color=color,
            marker=marker,
            markersize=7,
            markeredgecolor=_SURFACE,
            markeredgewidth=1,
            linewidth=2,
            elinewidth=1.2,
            capsize=3,
            label=result.label,
            zorder=3,
        )
        axes.plot(
            [snr[index] for index in clean],
            [interval[index][1] for index in clean],
            linestyle="none",
            marker="v",
            markersize=8,
            markerfacecolor=_SURFACE,
            markeredgecolor=color,
            markeredgewidth=1.5,
            zorder=3,
        )
        floor = min([
            floor,
            *(rate[index] for index in seen),
            *(interval[index][1] for index in clean),
        ])
        if pre_fec:
            axes.plot(
                snr,
                [point.pre_fec_ber or np.nan for point in points],
                color=color,
                linewidth=1.2,
                linestyle=":",
                label=f"{result.label}, pre-FEC",
                zorder=2,
            )

    floor = 10.0 ** math.floor(math.log10(floor))
    if uncoded and metric == "ber":
        every_snr = [point.eb_n0_db for result in results for point in result.points]
        snr = np.linspace(min(every_snr), max(every_snr), 300)
        modulations = {(result.bits_per_modulation_symbol, result.modulation) for result in results}
        for bits, name in sorted(modulations):
            if bits not in _THEORY_DASHES:
                continue
            axes.plot(
                snr,
                uncoded_ber(snr + 10 * math.log10(bits), bits),
                color=_MUTED,
                linewidth=1.5,
                dashes=_THEORY_DASHES[bits],
                label=f"Uncoded {name}, theory",
                zorder=1,
            )

    axes.set_yscale("log")
    axes.set_ylim(floor, 1.0)
    axes.set_xlabel("Eb/N0 per information bit (dB)", color=_INK)
    axes.set_ylabel("Post-FEC BER" if metric == "ber" else "Frame error rate", color=_INK)
    if title:
        axes.set_title(title, loc="left", color=_INK, fontsize=13)
    axes.set_facecolor(_SURFACE)
    axes.grid(visible=True, which="major", color=_GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.minorticks_off()
    axes.tick_params(colors=_MUTED, length=0)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(_GRID)
    axes.legend(frameon=False, labelcolor=_INK, fontsize=9)
    return axes
