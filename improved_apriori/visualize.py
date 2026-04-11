"""
Visualization module for Improved Apriori safety signal detection results.
Produces plots comparable to Sarkar & Sun (2024).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

PALETTE = {
    "confidence": "#E74C3C",
    "PRR":        "#3498DB",
    "RR":         "#2ECC71",
    "ROR":        "#9B59B6",
}

LABELS = {
    "confidence": "Confidence",
    "PRR":        "PRR",
    "RR":         "RR",
    "ROR":        "ROR",
}


def plot_selected_pairs_by_threshold(
    all_results: dict,
    output_dir: str,
    title: str = "VAERS Data (2010–2019)",
) -> str:
    """
    Bar/line chart showing count of selected vaccine-AE pairs
    at each threshold for all four parameters (Table 4 equiv.).
    """
    # Build thresholds dynamically from the actual results dict
    thresholds = {param: sorted(thresh_dict.keys())
                  for param, thresh_dict in all_results.items()}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor="#1a1a2e")
    fig.suptitle(f"Selected Vaccine-AE Pairs at Varying Thresholds\n{title}",
                 color="white", fontsize=14, fontweight="bold", y=1.02)

    # Left: disproportionality measures (PRR, RR, ROR)
    ax1 = axes[0]
    ax1.set_facecolor("#16213e")
    for param in ["PRR", "RR", "ROR"]:
        counts = [len(all_results[param][t]) for t in thresholds[param]]
        ax1.plot(thresholds[param], counts, marker="o", linewidth=2.5,
                 label=LABELS[param], color=PALETTE[param])
    ax1.set_xlabel("Threshold", color="white", fontsize=11)
    ax1.set_ylabel("Number of Selected Pairs", color="white", fontsize=11)
    ax1.set_title("Disproportionality Measures (PRR, RR, ROR)", color="white")
    ax1.tick_params(colors="white")
    ax1.spines[:].set_color("#444")
    ax1.legend(facecolor="#0f3460", labelcolor="white")
    ax1.grid(alpha=0.2, color="white")

    # Right: Confidence
    ax2 = axes[1]
    ax2.set_facecolor("#16213e")
    counts = [len(all_results["confidence"][t]) for t in thresholds["confidence"]]
    ax2.bar([str(t) for t in thresholds["confidence"]], counts,
            color=PALETTE["confidence"], alpha=0.85, edgecolor="white", linewidth=0.5)
    ax2.set_xlabel("Threshold", color="white", fontsize=11)
    ax2.set_ylabel("Number of Selected Pairs", color="white", fontsize=11)
    ax2.set_title("Classical Confidence", color="white")
    ax2.tick_params(colors="white")
    ax2.spines[:].set_color("#444")
    ax2.grid(alpha=0.2, color="white", axis="y")
    for bar, count in zip(ax2.patches, counts):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 str(count), ha="center", va="bottom", color="white", fontsize=10)

    plt.tight_layout()
    out_path = str(Path(output_dir) / "selected_pairs_by_threshold.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


def plot_top_associations(
    results_df: pd.DataFrame,
    output_dir: str,
    param: str = "ROR",
    threshold: float = 2.0,
    top_n: int = 20,
) -> str:
    """Horizontal bar chart of top N vaccine-AE pairs sorted by ROR."""
    if results_df.empty:
        print("  [!] No results to plot.")
        return ""

    df = results_df.head(top_n).copy()
    df["Label"] = df["Vaccine"].str[:8] + " → " + df["AE"].str[:25]

    fig, ax = plt.subplots(figsize=(13, max(6, len(df) * 0.55)), facecolor="#1a1a2e")
    ax.set_facecolor("#16213e")

    colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(df)))
    bars = ax.barh(range(len(df)), df["ROR"].values, color=colors, edgecolor="#1a1a2e", height=0.75)

    for i, (bar, row) in enumerate(zip(bars, df.itertuples())):
        ax.text(bar.get_width() + 0.02, i, f"ROR={row.ROR:.2f}  Sup={row.Support}",
                va="center", color="white", fontsize=8)

    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["Label"], color="white", fontsize=9)
    ax.set_xlabel("Reporting Odds Ratio (ROR)", color="white", fontsize=11)
    ax.set_title(f"Top {len(df)} Vaccine–AE Pairs  (Improved Apriori: {param} ≥ {threshold})",
                 color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333")
    ax.grid(axis="x", alpha=0.2, color="white")
    ax.axvline(x=1.0, color="yellow", linestyle="--", alpha=0.6, label="ROR=1 (baseline)")
    ax.legend(facecolor="#0f3460", labelcolor="white", fontsize=9)

    plt.tight_layout()
    out_path = str(Path(output_dir) / f"top_{param}_associations.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


def plot_measure_comparison_heatmap(
    matrix: pd.DataFrame,
    vax_cols: list,
    ae_cols: list,
    top_pairs: pd.DataFrame,
    output_dir: str,
) -> str:
    """Heatmap of PRR, RR, ROR, Confidence for top associated pairs."""
    if top_pairs.empty:
        return ""

    metrics = ["Confidence", "PRR", "RR", "ROR"]
    display_df = top_pairs[["Vaccine", "AE"] + metrics].copy()
    display_df["VaxAE"] = display_df["Vaccine"].str[:8] + "\n→ " + display_df["AE"].str[:22]
    heat = display_df.set_index("VaxAE")[metrics]

    fig, ax = plt.subplots(figsize=(10, max(5, len(heat) * 0.6 + 1)), facecolor="#1a1a2e")
    ax.set_facecolor("#16213e")

    sns.heatmap(
        heat,
        ax=ax,
        cmap="plasma",
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        linecolor="#1a1a2e",
        cbar_kws={"label": "Measure Value"},
    )
    ax.set_title("Disproportionality Measures for Top Associations",
                 color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white", labelsize=8)
    ax.set_ylabel("")
    ax.set_xlabel("")
    fig.axes[-1].yaxis.label.set_color("white")
    fig.axes[-1].tick_params(colors="white")
    plt.xticks(color="white", fontsize=11)
    plt.yticks(color="white")

    plt.tight_layout()
    out_path = str(Path(output_dir) / "measure_comparison_heatmap.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


def plot_venn_overlap(
    all_results: dict,
    threshold: float = 2.0,
    conf_threshold: float = 0.4,
    output_dir: str = ".",
) -> str:
    """
    Venn-style overlap: pairs found by Confidence vs ROR.
    Uses a UpSet-style count plot since exact Venn for 4 sets is complex.
    """
    def pair_set(df):
        if df.empty:
            return set()
        return set(zip(df["Vaccine"], df["AE"]))

    conf_pairs = pair_set(all_results["confidence"].get(conf_threshold, pd.DataFrame()))
    pRR_pairs  = pair_set(all_results["PRR"].get(threshold, pd.DataFrame()))
    rr_pairs   = pair_set(all_results["RR"].get(threshold, pd.DataFrame()))
    ror_pairs  = pair_set(all_results["ROR"].get(threshold, pd.DataFrame()))

    all_union = conf_pairs | pRR_pairs | rr_pairs | ror_pairs

    labels = {
        f"Confidence only\n(≥{conf_threshold})": len(conf_pairs - pRR_pairs - rr_pairs - ror_pairs),
        f"PRR only\n(≥{threshold})":             len(pRR_pairs - conf_pairs - rr_pairs - ror_pairs),
        f"RR only\n(≥{threshold})":              len(rr_pairs - conf_pairs - pRR_pairs - ror_pairs),
        f"ROR only\n(≥{threshold})":             len(ror_pairs - conf_pairs - pRR_pairs - rr_pairs),
        "Conf∩PRR∩RR∩ROR":                       len(conf_pairs & pRR_pairs & rr_pairs & ror_pairs),
        "PRR∩RR∩ROR only":                       len((pRR_pairs & rr_pairs & ror_pairs) - conf_pairs),
        "Total union":                            len(all_union),
    }

    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#1a1a2e")
    ax.set_facecolor("#16213e")
    keys = list(labels.keys())
    vals = list(labels.values())
    colors_bar = [PALETTE["confidence"], PALETTE["PRR"], PALETTE["RR"], PALETTE["ROR"]] + ["#F39C12", "#1ABC9C", "#BDC3C7"]

    bars = ax.bar(range(len(keys)), vals, color=colors_bar, edgecolor="#1a1a2e", linewidth=0.5)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, str(val),
                ha="center", color="white", fontsize=9)

    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys, color="white", fontsize=8, rotation=15, ha="right")
    ax.set_ylabel("Number of Pairs", color="white", fontsize=11)
    ax.set_title(f"Overlap of Selected Pairs Across Methods\n(minsup=3, thresholds: Conf≥{conf_threshold}, PRR/RR/ROR≥{threshold})",
                 color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333")
    ax.grid(axis="y", alpha=0.2, color="white")

    plt.tight_layout()
    out_path = str(Path(output_dir) / "method_overlap.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


def plot_ae_frequency_distribution(
    matrix: pd.DataFrame,
    ae_cols: list,
    output_dir: str,
) -> str:
    """Log-scale histogram of AE frequency across reports."""
    ae_counts = matrix[ae_cols].sum().sort_values(ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor="#1a1a2e")

    ax1 = axes[0]
    ax1.set_facecolor("#16213e")
    ax1.bar(range(len(ae_counts)), ae_counts.values, color="#3498DB", alpha=0.7)
    ax1.set_yscale("log")
    ax1.set_xlabel("AE Rank (sorted by frequency)", color="white")
    ax1.set_ylabel("Report Count (log scale)", color="white")
    ax1.set_title("AE Frequency Distribution (all AEs)", color="white", fontweight="bold")
    ax1.tick_params(colors="white")
    ax1.spines[:].set_color("#333")
    ax1.grid(alpha=0.15, color="white")

    ax2 = axes[1]
    ax2.set_facecolor("#16213e")
    top20 = ae_counts.head(20)
    colors = plt.cm.Blues(np.linspace(0.4, 1.0, len(top20)))
    ax2.barh(range(len(top20)), top20.values[::-1], color=colors[::-1])
    ax2.set_yticks(range(len(top20)))
    ax2.set_yticklabels(top20.index[::-1], color="white", fontsize=8)
    ax2.set_xlabel("Report Count", color="white")
    ax2.set_title("Top 20 Most Frequent AEs", color="white", fontweight="bold")
    ax2.tick_params(colors="white")
    ax2.spines[:].set_color("#333")
    ax2.grid(axis="x", alpha=0.15, color="white")

    plt.tight_layout()
    out_path = str(Path(output_dir) / "ae_frequency_distribution.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close(fig)
    print(f"  Saved: {out_path}")
    return out_path
