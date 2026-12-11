"""Draw the paired effect-equivalence and original-orientation PC1 evidence."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator

from three_nt_plot import VISITS, or_label, set_or_axis


PAIRS = (("ABS_POS", "ABS–POS"), ("ABS_NEG", "ABS–NEG"), ("POS_NEG", "POS–NEG"))
METRICS = (
    ("pearson", "Pearson r", "#2166a5", "o"),
    ("spearman", "Spearman ρ", "#a64f22", "s"),
    ("cosine", "Loading cosine", "#087a6c", "D"),
)
INK = "#192936"
MUTED = "#5c6b78"
FIGURE_NAME = "fdc_direction_consistency"


def _panel(fig, grid, row, limits):
    labels = fig.add_subplot(grid[row, 0])
    forest = fig.add_subplot(grid[row, 1], sharey=labels)
    values = fig.add_subplot(grid[row, 2], sharey=labels)
    labels.set_ylim(*limits)
    labels.set_axis_off()
    values.set_axis_off()
    forest.yaxis.set_visible(False)
    for spine in ("left", "right", "top"):
        forest.spines[spine].set_visible(False)
    forest.spines["bottom"].set_color("#8795a3")
    forest.tick_params(axis="x", labelsize=9, length=3, color=MUTED)
    return labels, forest, values


def _draw_interval(axis, row, estimate, low, high, color, marker):
    axis.hlines(row, low, high, color=color, linewidth=1.45, zorder=2)
    axis.vlines([low, high], row - 0.10, row + 0.10, color=color, linewidth=1.1, zorder=2)
    axis.plot(estimate, row, marker=marker, color=color, markersize=5.8, zorder=3)


def plot_evidence(
    equivalence: pd.DataFrame,
    similarity: pd.DataFrame,
    output_dir: Path,
    *,
    ratio_margin: float,
) -> None:
    """Write one PNG and PDF with equivalence bounds and paired PC1 comparisons."""
    if not np.isfinite(ratio_margin) or ratio_margin <= 1:
        raise ValueError("The OR-ratio equivalence margin must be finite and greater than 1.")
    lower_margin = 1.0 / ratio_margin
    visit_order = [visit for visit, _ in VISITS]
    pair_order = pd.MultiIndex.from_product(
        [[key for key, _ in PAIRS], [key for key, *_ in METRICS]], names=["pair", "metric"]
    )
    effects = equivalence.set_index("timepoint", verify_integrity=True).reindex(visit_order)
    shape = similarity.set_index(["pair", "metric"], verify_integrity=True).reindex(pair_order)
    effect_columns = ["or_ratio", "ci90_low", "ci90_high"]
    shape_columns = ["estimate", "ci95_low", "ci95_high"]
    effect_numbers = effects[effect_columns].apply(pd.to_numeric, errors="coerce").astype(float)
    shape_numbers = shape[shape_columns].apply(pd.to_numeric, errors="coerce").astype(float)
    valid_effect = (np.isfinite(effect_numbers).all(axis=1) & effect_numbers.gt(0).all(axis=1)
                    & effect_numbers.ci90_low.le(effect_numbers.ci90_high))
    valid_shape = (np.isfinite(shape_numbers).all(axis=1)
                   & shape_numbers.ci95_low.le(shape_numbers.ci95_high))
    limits = [lower_margin, ratio_margin, *effect_numbers.loc[valid_effect].to_numpy().ravel()]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(10.5, 7.5), facecolor="white")
        try:
            grid = fig.add_gridspec(2, 3, left=0.07, right=0.95, bottom=0.15, top=0.83,
                                   hspace=0.60, wspace=0.12, height_ratios=(1.05, 2.05),
                                   width_ratios=(1.45, 3.2, 2.6))
            visits, effect_axis, effect_text = _panel(fig, grid, 0, (0.3, 3.95))
            pairs, shape_axis, shape_text = _panel(fig, grid, 1, (-0.7, 11.95))
            effect_axis.axvspan(lower_margin, ratio_margin, color="#e8f2ed", zorder=0)
            effect_axis.axvline(1, color=MUTED, linewidth=1, linestyle="--", zorder=1)
            set_or_axis(effect_axis, limits)
            tick_spacing = 0.12 * np.ptp(np.log(effect_axis.get_xlim()))
            reference_ticks = [lower_margin, 1.0, ratio_margin] if np.log(ratio_margin) > tick_spacing else [1.0]
            ticks = [value for value in effect_axis.get_xticks()
                     if np.min(np.abs(np.log(value / np.asarray(reference_ticks)))) > tick_spacing]
            ticks = sorted([*reference_ticks, *ticks])
            effect_axis.set_xticks(ticks)
            effect_axis.set_xticklabels([f"{tick:.4g}" for tick in ticks])
            effect_axis.set_xlabel("Adjusted OR ratio (ABS / POS)", labelpad=5)
            shape_axis.axvline(0, color=MUTED, linewidth=1, linestyle="--", zorder=1)
            shape_axis.set_xlim(-1.06, 1.06)
            shape_axis.xaxis.set_major_locator(FixedLocator([-1, -0.5, 0, 0.5, 1]))
            shape_axis.set_xlabel("Patient-score correlation or loading-vector cosine", labelpad=5)

            fig.text(0.07, 0.955, "FDC–NT direction consistency", fontsize=17, fontweight="bold", va="top")
            fig.text(0.07, 0.912, "C3 4S156  |  Fixed nine-map PC1  |  Paired patient bootstrap",
                     color=MUTED, va="top")
            visits.text(0, 1.13, "A   ABS–POS effect equivalence", transform=visits.transAxes,
                        fontweight="bold", va="bottom")
            pairs.text(0, 1.095, "B   PC1 similarity across FDC directions", transform=pairs.transAxes,
                       fontweight="bold", va="bottom")

            elab, etxt = visits.get_yaxis_transform(), effect_text.get_yaxis_transform()
            effect_text.text(0, 3.68, "OR ratio (90% CI)", transform=etxt, va="center", fontweight="bold")
            effect_text.text(1, 3.68, "Equivalence", transform=etxt, ha="right", va="center", fontweight="bold")
            for y, (key, label) in enumerate(reversed(VISITS), start=1):
                visits.text(0, y, label, transform=elab, va="center")
                if not valid_effect.at[key]:
                    effect_text.text(0, y, "Unavailable", transform=etxt, va="center", color=MUTED, fontsize=9)
                    continue
                estimate, lower, upper = effect_numbers.loc[key]
                equivalent = effects["equivalent"].loc[key]
                status = "Inconclusive"
                color = "#a64f22"
                if pd.notna(equivalent) and bool(equivalent):
                    status, color = "Supported", "#087a6c"
                _draw_interval(effect_axis, y, estimate, lower, upper, color, "o")
                interval = f"{or_label(estimate)}  ({or_label(lower)}, {or_label(upper)})"
                effect_text.text(0, y, interval, transform=etxt, va="center", fontsize=9)
                effect_text.text(1, y, status, transform=etxt, ha="right", va="center", fontsize=9, color=color)

            slab, stxt = pairs.get_yaxis_transform(), shape_text.get_yaxis_transform()
            shape_text.text(0, 11.62, "Estimate (95% CI)", transform=stxt, va="center", fontweight="bold")
            for group, (pair, label) in enumerate(PAIRS):
                first = 10 - 4 * group
                pairs.text(0, first + 0.87, label, transform=slab, fontweight="bold", va="center")
                if group:
                    for panel in (pairs, shape_axis, shape_text):
                        panel.axhline(first + 1.43, color="#e1e6ea", linewidth=0.7, zorder=0)
                for offset, (metric, name, color, marker) in enumerate(METRICS):
                    y = first - offset
                    key = (pair, metric)
                    pairs.text(0.06, y, name, transform=slab, va="center", fontsize=9, color=color)
                    if valid_shape.at[key]:
                        estimate, lower, upper = shape_numbers.loc[key]
                        _draw_interval(shape_axis, y, estimate, lower, upper, color, marker)
                        interval = f"{estimate:.3f}  ({lower:.3f}, {upper:.3f})"
                    else:
                        interval = "Unavailable"
                    shape_text.text(0, y, interval, transform=stxt, va="center", fontsize=9,
                                    color=INK if valid_shape.at[key] else MUTED)

            fig.text(0.07, 0.047,
                     f"Shading shows the equivalence bounds ({or_label(lower_margin)} to {or_label(ratio_margin)}). "
                     "Equivalence requires the 90% CI to lie within both bounds.\n"
                     "PC1 similarity uses the original equal-positive loading anchor for every direction.",
                     fontsize=8.5, color=MUTED, va="bottom", linespacing=1.45)
            for extension in ("png", "pdf"):
                fig.savefig(output_dir / f"{FIGURE_NAME}.{extension}", dpi=320)
        finally:
            plt.close(fig)
