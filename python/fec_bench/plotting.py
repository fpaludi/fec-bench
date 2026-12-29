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
    ax: Axes | None = None,
    title: str | None = None,
) -> Axes:
    """Plot post-FEC BER (or FER) against Eb/N0, with 95% intervals.

    Points without any error have no estimate. FER plots draw them as a hollow
    triangle at their 95% upper limit. BER plots leave them out, as the only safe
    limit there is the FER, far above the true BER.

    `pre_fec` adds the channel BER of each sweep as a thin dotted line. `uncoded`
    adds the theory curve of each modulation.
    """
    import matplotlib.pyplot as plt

    results = [results] if isinstance(results, SweepResult) else list(results)
    if not results or not all(r.points for r in results):
        raise ValueError("nothing to plot")
    if len(results) > len(_COLORS):
        raise ValueError(f"at most {len(_COLORS)} sweeps fit in one plot; split them over several axes")
    if metric not in ("ber", "fer"):
        raise ValueError("metric must be 'ber' or 'fer'")
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")

    floor = 0.1  # lowest rate to show
    for result, color, marker in zip(results, _COLORS, _MARKERS):
        points = sorted(result.points, key=lambda p: p.eb_n0_db)
        rate = [p.post_fec_ber if metric == "ber" else p.fer for p in points]
        interval = [p.post_fec_ber_ci if metric == "ber" else p.fer_ci for p in points]
        seen = [i for i, r in enumerate(rate) if r > 0]
        clean = [i for i, r in enumerate(rate) if r == 0 and metric == "fer"]
        x = [p.eb_n0_db for p in points]
        # The lower whisker stays on the log axis even when its limit is zero.
        errors = [[rate[i] - max(interval[i][0], rate[i] / 100) for i in seen],
                  [interval[i][1] - rate[i] for i in seen]]
        ax.errorbar([x[i] for i in seen], [rate[i] for i in seen], yerr=errors, color=color,
                    marker=marker, markersize=7, markeredgecolor=_SURFACE, markeredgewidth=1,
                    linewidth=2, elinewidth=1.2, capsize=3, label=result.label, zorder=3)
        ax.plot([x[i] for i in clean], [interval[i][1] for i in clean], linestyle="none", marker="v",
                markersize=8, markerfacecolor=_SURFACE, markeredgecolor=color, markeredgewidth=1.5,
                zorder=3)
        floor = min([floor, *(rate[i] for i in seen), *(interval[i][1] for i in clean)])
        if pre_fec:
            ax.plot(x, [p.pre_fec_ber or np.nan for p in points], color=color, linewidth=1.2,
                    linestyle=":", label=f"{result.label}, pre-FEC", zorder=2)

    floor = 10.0 ** math.floor(math.log10(floor))
    if uncoded and metric == "ber":
        low = min(p.eb_n0_db for r in results for p in r.points)
        high = max(p.eb_n0_db for r in results for p in r.points)
        x = np.linspace(low, high, 300)
        for bits, name in sorted({(r.bits_per_modulation_symbol, r.modulation) for r in results}):
            if bits not in _THEORY_DASHES:
                continue
            ax.plot(x, uncoded_ber(x + 10 * math.log10(bits), bits), color=_MUTED, linewidth=1.5,
                    dashes=_THEORY_DASHES[bits], label=f"Uncoded {name}, theory", zorder=1)

    ax.set_yscale("log")
    ax.set_ylim(floor, 1.0)
    ax.set_xlabel("Eb/N0 per information bit (dB)", color=_INK)
    ax.set_ylabel("Post-FEC BER" if metric == "ber" else "Frame error rate", color=_INK)
    if title:
        ax.set_title(title, loc="left", color=_INK, fontsize=13)
    ax.set_facecolor(_SURFACE)
    ax.grid(True, which="major", color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.minorticks_off()
    ax.tick_params(colors=_MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(_GRID)
    ax.legend(frameon=False, labelcolor=_INK, fontsize=9)
    return ax
