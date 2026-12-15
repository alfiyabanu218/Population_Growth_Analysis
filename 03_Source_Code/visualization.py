"""Reusable visualization helpers for population growth exploratory data analysis."""

from pathlib import Path
import sys
from typing import Optional
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import pandas as pd

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from data_preprocessing import YEAR_COLUMNS, get_project_root


sns.set_theme(style="whitegrid", context="notebook")


def _lakhs_formatter(x, pos):
    """Format population counts in Lakhs (1 Lakh = 100,000) for readable axes."""
    return f"{x / 100_000:.1f}L"


def _millions_formatter(x, pos):
    """Format state-level totals in Millions for readable axes."""
    return f"{x / 1_000_000:.1f}M"


def plot_histograms(
    df_taluks: pd.DataFrame, save_path: Optional[Path] = None, show: bool = False
) -> Path:
    """Create and save histograms comparing taluk/district population distributions."""
    root = get_project_root()
    out_path = Path(save_path) if save_path else root / "04_Visualizations" / "histograms.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left panel: 2023 full distribution (showing right-skew due to urban taluks)
    sns.histplot(df_taluks["2023"], bins=30, kde=True, color="#2563eb", ax=axes[0])
    axes[0].set_title("2023 Projected Population Distribution Across Taluks/Districts")
    axes[0].set_xlabel("Projected Population in 2023 (Lakhs)")
    axes[0].set_ylabel("Number of Taluks/Districts")
    axes[0].xaxis.set_major_formatter(ticker.FuncFormatter(_lakhs_formatter))
    axes[0].axvline(
        df_taluks["2023"].median(),
        color="#dc2626",
        linestyle="--",
        linewidth=1.5,
        label=f"Median: {df_taluks['2023'].median():,.0f}",
    )
    axes[0].axvline(
        df_taluks["2023"].mean(),
        color="#16a34a",
        linestyle="-.",
        linewidth=1.5,
        label=f"Mean: {df_taluks['2023'].mean():,.0f}",
    )
    axes[0].legend()

    # Right panel: 2017 vs 2023 comparison for taluks under 10 Lakhs
    sub_2017 = df_taluks.loc[df_taluks["2017"] <= 1_000_000, "2017"]
    sub_2023 = df_taluks.loc[df_taluks["2023"] <= 1_000_000, "2023"]
    axes[1].hist(sub_2017, bins=25, alpha=0.55, color="#64748b", label="2017 (<= 10 Lakhs)")
    axes[1].hist(sub_2023, bins=25, alpha=0.55, color="#0ea5e9", label="2023 (<= 10 Lakhs)")
    axes[1].set_title("Population Distribution Comparison: 2017 vs 2023 (<= 10 Lakhs)")
    axes[1].set_xlabel("Projected Population (Lakhs)")
    axes[1].set_ylabel("Number of Taluks/Districts")
    axes[1].xaxis.set_major_formatter(ticker.FuncFormatter(_lakhs_formatter))
    axes[1].legend()

    fig.suptitle(
        "Histograms of Taluk/District Projected Population (Excluding State_Total)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def plot_boxplots(
    df_taluks: pd.DataFrame, save_path: Optional[Path] = None, show: bool = False
) -> Path:
    """Create and save side-by-side box plots for 2017-2023 projected populations."""
    root = get_project_root()
    out_path = Path(save_path) if save_path else root / "04_Visualizations" / "boxplots.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    melted = df_taluks.melt(
        id_vars="Taluk_District",
        value_vars=YEAR_COLUMNS,
        var_name="Year",
        value_name="Population",
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Left panel: All taluks (highlights major urban outliers)
    sns.boxplot(data=melted, x="Year", y="Population", color="#38bdf8", ax=axes[0])
    axes[0].set_title("Year-Wise Box Plot (All 235 Taluks/Districts)")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Projected Population (Lakhs)")
    axes[0].yaxis.set_major_formatter(ticker.FuncFormatter(_lakhs_formatter))

    # Right panel: Zoomed in under 10 Lakhs for clearer IQR and median inspection
    melted_zoom = melted[melted["Population"] <= 1_000_000]
    sns.boxplot(data=melted_zoom, x="Year", y="Population", color="#34d399", ax=axes[1])
    axes[1].set_title("Year-Wise Box Plot (Zoomed <= 10 Lakhs)")
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Projected Population (Lakhs)")
    axes[1].yaxis.set_major_formatter(ticker.FuncFormatter(_lakhs_formatter))

    fig.suptitle(
        "Box Plots of Projected Population Across Years (2017–2023)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def plot_scatterplots(
    df_taluks: pd.DataFrame, save_path: Optional[Path] = None, show: bool = False
) -> Path:
    """Create and save scatter plots comparing 2017 vs 2023 and 2022 vs 2023 populations."""
    root = get_project_root()
    out_path = Path(save_path) if save_path else root / "04_Visualizations" / "scatterplots.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    has_zero = (df_taluks[YEAR_COLUMNS] == 0).any(axis=1)
    regular = df_taluks[~has_zero]
    newly_formed = df_taluks[has_zero]

    # Left panel: 2017 vs 2023
    axes[0].scatter(
        regular["2017"],
        regular["2023"],
        alpha=0.7,
        color="#2563eb",
        edgecolors="white",
        s=45,
        label="Existing Taluks (Non-Zero 2017–2023)",
    )
    axes[0].scatter(
        newly_formed["2017"],
        newly_formed["2023"],
        alpha=0.9,
        color="#dc2626",
        marker="^",
        s=75,
        label="Newly Formed Taluks (0 in 2017)",
    )
    max_val = max(df_taluks["2017"].max(), df_taluks["2023"].max())
    axes[0].plot([0, max_val], [0, max_val], "k--", linewidth=1.2, label="No-Change Line (y = x)")
    axes[0].set_title("2017 vs 2023 Projected Population")
    axes[0].set_xlabel("2017 Projected Population (Lakhs)")
    axes[0].set_ylabel("2023 Projected Population (Lakhs)")
    axes[0].xaxis.set_major_formatter(ticker.FuncFormatter(_lakhs_formatter))
    axes[0].yaxis.set_major_formatter(ticker.FuncFormatter(_lakhs_formatter))
    axes[0].legend(fontsize=8.5)

    # Right panel: 2022 vs 2023
    axes[1].scatter(
        regular["2022"],
        regular["2023"],
        alpha=0.7,
        color="#059669",
        edgecolors="white",
        s=45,
        label="Existing Taluks",
    )
    axes[1].scatter(
        newly_formed["2022"],
        newly_formed["2023"],
        alpha=0.9,
        color="#dc2626",
        marker="^",
        s=75,
        label="Zero-Transition Taluks",
    )
    max_22_23 = max(df_taluks["2022"].max(), df_taluks["2023"].max())
    axes[1].plot([0, max_22_23], [0, max_22_23], "k--", linewidth=1.2, label="No-Change Line (y = x)")
    axes[1].set_title("2022 vs 2023 Projected Population")
    axes[1].set_xlabel("2022 Projected Population (Lakhs)")
    axes[1].set_ylabel("2023 Projected Population (Lakhs)")
    axes[1].xaxis.set_major_formatter(ticker.FuncFormatter(_lakhs_formatter))
    axes[1].yaxis.set_major_formatter(ticker.FuncFormatter(_lakhs_formatter))
    axes[1].legend(fontsize=8.5)

    fig.suptitle(
        "Scatter Plots of Taluk/District Projected Population Relationships",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(
    df_taluks: pd.DataFrame, save_path: Optional[Path] = None, show: bool = False
) -> Path:
    """Create and save a Pearson correlation heatmap across 2017-2023 population columns."""
    root = get_project_root()
    out_path = (
        Path(save_path) if save_path else root / "04_Visualizations" / "correlation_heatmap.png"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    corr_matrix = df_taluks[YEAR_COLUMNS].corr()

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        linewidths=0.5,
        vmin=0.95,
        vmax=1.0,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Projected Population (2017–2023)")
    ax.set_xlabel("Projection Year")
    ax.set_ylabel("Projection Year")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def generate_all_visualizations(df_taluks: pd.DataFrame) -> dict:
    """Generate and save all four required EDA graphs into 04_Visualizations/."""
    return {
        "histograms": plot_histograms(df_taluks, show=False),
        "boxplots": plot_boxplots(df_taluks, show=False),
        "scatterplots": plot_scatterplots(df_taluks, show=False),
        "correlation_heatmap": plot_correlation_heatmap(df_taluks, show=False),
    }


if __name__ == "__main__":
    from data_preprocessing import load_raw_dataset, separate_state_total

    raw = load_raw_dataset()
    taluks, _ = separate_state_total(raw)
    outputs = generate_all_visualizations(taluks)
    for name, path in outputs.items():
        print(f"Generated {name}: {path}")
