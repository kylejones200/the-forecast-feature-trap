"""Simple ablation bar chart."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_us_ablation(df: pd.DataFrame, path: Path) -> None:
    labels = {
        "broken_trend_separate_origins": "broken timeline\n(trend only)",
        "aligned_trend_only": "aligned timeline\n(trend only)",
        "aligned_yearly": "aligned +\nyearly cycle",
        "aligned_yearly_plus_month": "aligned +\nyearly + month",
        "aligned_seasonal_plus_exog": "aligned seasonal\n+ exogenous",
    }
    order = list(labels)
    plot_df = df.set_index("scenario").reindex(order)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = ["#8b8880", "#8b8880", "#2a78d6", "#2a78d6", "#56544c"]
    bars = ax.bar(range(len(plot_df)), plot_df["r2"].to_numpy(), color=colors, width=0.7)
    ax.axhline(0, color="#1c1b17", linewidth=0.8)
    ax.set_xticks(range(len(plot_df)))
    ax.set_xticklabels([labels[s] for s in order], fontsize=9)
    ax.set_ylabel("R² (holdout)")
    ax.set_title("U.S. monthly generation — Gaussian Process feature ablations")
    for bar, val in zip(bars, plot_df["r2"].to_numpy()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + (0.04 if val >= 0 else -0.08),
            f"{val:.4f}",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=9,
        )
    ax.set_ylim(-1.8, 1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
