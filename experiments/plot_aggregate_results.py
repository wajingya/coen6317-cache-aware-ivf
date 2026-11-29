
"""Generate cross-dataset aggregate plots for the final report."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DATASETS = ("sift", "gist", "deep", "glove", "cohere")
POLICIES = ("LRU", "LFU", "Random")
WORKLOADS = ("uniform", "zipf")
CACHE_RATIOS = (0.1, 0.2, 0.4, 0.8)

METRICS = {
    "cache_hit_rate": (
        "Cache Hit Rate (%)",
        "cache_hit_rate_comparison.png",
    ),
    "avg_latency_ms": (
        "Average Query Latency (ms)",
        "average_latency_comparison.png",
    ),
}

STYLES = {
    "LRU": {"color": "#2563eb", "marker": "o", "linestyle": "-"},
    "LFU": {"color": "#059669", "marker": "s", "linestyle": "--"},
    "Random": {"color": "#d97706", "marker": "^", "linestyle": ":"},
}


def load_results(results_dir: Path) -> pd.DataFrame:
    """Load and validate the five dataset benchmark CSV files."""
    frames = []

    required_columns = {
        "dataset",
        "policy",
        "cache_ratio",
        "workload",
        "cache_hit_rate",
        "avg_latency_ms",
    }

    for dataset in DATASETS:
        csv_path = (
            results_dir / dataset / "csv" / "benchmark_results.csv"
        )

        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing CSV: {csv_path}")

        frame = pd.read_csv(csv_path)

        missing = required_columns - set(frame.columns)
        if missing:
            raise ValueError(
                f"{csv_path} is missing columns: {sorted(missing)}"
            )

        if not frame["dataset"].eq(dataset).all():
            raise ValueError(
                f"Unexpected dataset values in {csv_path}"
            )

        frames.append(frame)

    results = pd.concat(frames, ignore_index=True)

    # Each dataset must contain exactly 24 configurations.
    expected = pd.MultiIndex.from_product(
        [DATASETS, POLICIES, CACHE_RATIOS, WORKLOADS],
        names=["dataset", "policy", "cache_ratio", "workload"],
    )

    keys = [
        "dataset", "policy", "cache_ratio", "workload"
    ]

    actual = pd.MultiIndex.from_frame(results[keys])

    if len(results) != len(expected):
        raise ValueError(
            f"Expected {len(expected)} rows, found {len(results)}"
        )

    if actual.has_duplicates:
        raise ValueError("Duplicate benchmark configurations found")

    if len(expected.difference(actual)) > 0:
        raise ValueError("Some benchmark configurations are missing")

    if len(actual.difference(expected)) > 0:
        raise ValueError("Unexpected benchmark configurations found")

    for metric in METRICS:
        results[metric] = pd.to_numeric(
            results[metric], errors="raise"
        )
        if results[metric].isna().any():
            raise ValueError(f"Missing values in {metric}")

    return results


def aggregate_results(results: pd.DataFrame) -> pd.DataFrame:
    """Calculate unweighted means across the five datasets."""
    return (
        results.groupby(
            ["workload", "policy", "cache_ratio"],
            as_index=False,
        )[list(METRICS)]
        .mean()
    )


def plot_metric(
    aggregated: pd.DataFrame,
    metric: str,
    output_dir: Path,
) -> None:
    """Plot Uniform and Zipf results in two stacked panels."""
    ylabel, filename = METRICS[metric]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
    })

    fig, axes = plt.subplots(
        2, 1, figsize=(3.45, 4.6),
        sharex=True, constrained_layout=True
    )

    for ax, workload in zip(axes, WORKLOADS):
        for policy in POLICIES:
            subset = aggregated.loc[
                (aggregated["workload"] == workload)
                & (aggregated["policy"] == policy)
            ].sort_values("cache_ratio")

            x = subset["cache_ratio"].to_numpy() * 100
            y = subset[metric].to_numpy()

            if metric == "cache_hit_rate":
                y = y * 100

            ax.plot(
                x, y,
                label=policy,
                linewidth=1.5,
                markersize=4,
                **STYLES[policy],
            )

        ax.set_title(workload.capitalize() + " Workload")
        ax.set_ylabel(ylabel)
        ax.set_xticks([10, 20, 40, 80])
        ax.grid(axis="y", alpha=0.25)

        if metric == "cache_hit_rate":
            ax.set_ylim(0, 100)

    axes[-1].set_xlabel("Cache Capacity (%)")
    axes[-1].tick_params(axis="x", labelbottom=True)

    # Use one shared legend to save space in the ACM column.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="outside upper center",
        ncol=3,
        frameon=False,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    png_path = output_dir / filename
    pdf_path = png_path.with_suffix(".pdf")

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot aggregate benchmark results."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Root directory containing dataset result folders",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/report_figures"),
        help="Directory for generated report figures",
    )

    args = parser.parse_args()

    results = load_results(args.results_dir)
    aggregated = aggregate_results(results)

    print(f"Loaded {len(results)} benchmark configurations")
    print(f"Aggregated into {len(aggregated)} data points")

    for metric in METRICS:
        plot_metric(aggregated, metric, args.output_dir)


if __name__ == "__main__":
    main()
