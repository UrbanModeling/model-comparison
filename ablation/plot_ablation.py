"""Create the Fig. S7-style ablation plot from experiment summaries."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ORDER = ["full", "no_id", "no_prov", "county_only"]
CONFIG_LABELS = ["Full", "No ID", "No prov.", "County"]
N_FEATURES = {"full": 41, "no_id": 38, "no_prov": 16, "county_only": 13}
MODELS = {"XGBoost": "xgb", "LightGBM": "lgb", "CatBoost": "catboost"}
COLORS = {"XGBoost": "#2a78d6", "LightGBM": "#eb6834", "CatBoost": "#1baf7a"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "data" / "ablation")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "ablation" / "fig_s7.png")
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def marker_sizes() -> np.ndarray:
    counts = np.array([N_FEATURES[key] for key in CONFIG_ORDER], dtype=float)
    fraction = (counts - counts.min()) / (counts.max() - counts.min())
    return 18 + fraction * (95 - 18)


def style_panel(axis, x_values) -> None:
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    axis.tick_params(direction="out", length=2.5, width=0.7)
    axis.set_xticks(x_values)
    axis.set_xlim(x_values[0] - 0.45, x_values[-1] + 0.45)


def main() -> None:
    args = parse_args()
    frames = {
        label: pd.read_csv(args.results_dir / f"{stem}_ablation_summary.csv")
        .set_index("feature_set")
        .loc[CONFIG_ORDER]
        for label, stem in MODELS.items()
    }
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    x_values = np.arange(len(CONFIG_ORDER))
    sizes = marker_sizes()
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.35), sharex=True)
    letters = iter("abcdef")

    for column, (model, frame) in enumerate(frames.items()):
        color = COLORS[model]
        for row, (metric, ylabel, limits, decimals) in enumerate([
            ("r2", "Test-set R²", (0.74, 0.885), 3),
            ("median_pe", "Median PE (%)", (0, 17.5), 1),
        ]):
            axis = axes[row, column]
            values = frame[metric].to_numpy()
            axis.axhline(values[0], color=color, linewidth=0.6, linestyle=(0, (2, 2)), alpha=0.5)
            axis.plot(x_values, values, color=color, linewidth=1.1)
            axis.scatter(x_values, values, s=sizes, color=color, edgecolor="white", linewidth=0.6, zorder=3)
            delta = values[2] - values[0]
            suffix = " pp" if metric == "median_pe" else ""
            axis.annotate(
                f"{delta:+.{decimals}f}{suffix}", (x_values[2], values[2]),
                xytext=(0, 8), textcoords="offset points", ha="center",
                color=color, fontsize=6.2, fontweight="bold",
            )
            style_panel(axis, x_values)
            axis.set_ylim(*limits)
            axis.text(-0.24, 1.12, next(letters), transform=axis.transAxes, fontsize=9, fontweight="bold")
            if column == 0:
                axis.set_ylabel(ylabel)
            else:
                axis.tick_params(labelleft=False)
            if row == 0:
                axis.set_title(model, color=color, fontsize=8.5, fontweight="bold", pad=14)
            else:
                axis.set_xticklabels(CONFIG_LABELS)
                for position, key in zip(x_values, CONFIG_ORDER):
                    axis.text(
                        position, -0.135, f"n={N_FEATURES[key]}",
                        transform=axis.get_xaxis_transform(), ha="center", va="top", fontsize=5.6,
                    )

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#c3c2b7", markersize=4.2, label="13 feat."),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#c3c2b7", markersize=9.7, label="41 feat."),
    ]
    axes[0, 2].legend(handles=handles, loc="lower left", frameon=False, fontsize=5.6, title="marker size = n features", title_fontsize=5.6)
    figure.tight_layout(h_pad=1.8, w_pad=1.0)
    figure.subplots_adjust(bottom=0.16)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=args.dpi, facecolor="white", bbox_inches="tight")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
