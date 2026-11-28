import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from experiments.dataset_configs import DATASET_CONFIGS


def plot_policy_comparison(
    grouped_results,
    workload,
    metric,
    ylabel,
    dataset,
    plots_dir
):
    # Filter results by workload.
    workload_results = grouped_results[
        grouped_results["workload"] == workload
    ]

    if workload_results.empty:
        print(f"No results for {workload}; skipping {metric}.")
        return

    plt.figure(figsize=(8, 5))

    # Compare three cache replacement policies.
    for policy in ["LRU", "LFU", "Random"]:
        policy_results = workload_results[
            workload_results["policy"] == policy
        ].sort_values("cache_ratio")

        if policy_results.empty:
            continue

        plt.plot(
            policy_results["cache_ratio"],
            policy_results[metric],
            marker="o",
            label=policy
        )

    plt.xlabel("Cache Ratio")
    plt.ylabel(ylabel)

    plt.xticks(
        [0.1, 0.2, 0.4, 0.8],
        ["10%", "20%", "40%", "80%"]
    )
    plt.xlim(0.05, 0.85)

    plt.title(f"{dataset.upper()} - {workload.capitalize()} - {ylabel}")
    plt.legend()
    plt.grid(True, alpha=0.3)

    output_path = plots_dir / f"{workload}_{metric}.png"

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Plot saved to:", output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Plot cache-aware IVF benchmark results."
    )

    parser.add_argument(
        "--dataset",
        type=str,
        choices=list(DATASET_CONFIGS.keys()),
        required=True
    )

    args = parser.parse_args()
    config = DATASET_CONFIGS[args.dataset]

    csv_path = Path(config["results_csv_path"])
    plots_dir = Path(config["plots_dir"])

    if not csv_path.is_file():
        raise FileNotFoundError(f"Benchmark results not found: {csv_path}")

    results = pd.read_csv(csv_path)

    print("Dataset:", args.dataset)
    print("Number of Records:", len(results))
    print("Plots Directory:", plots_dir)

    # Group the results
    grouped_results = (
        results.groupby(
            ["workload", "policy", "cache_ratio"],
            as_index=False
        )[
            # ["cache_hit_rate", "avg_latency_ms", "qps", "disk_accesses"]
            [
                "cache_hit_rate",
                "avg_latency_ms",
                "qps",
                "disk_accesses",
                "mean_recall_at_k",
                "p95_latency_ms",
                "p99_latency_ms",
            ]
        ]
        .mean()
    )

    print(grouped_results)

    # Step 3: Generate performance comparison plots.
    plots_dir.mkdir(parents=True, exist_ok=True)

    # metrics = {
    #     "cache_hit_rate": "Cache Hit Rate",
    #     "avg_latency_ms": "Average Query Latency (ms)",
    #     "qps": "Throughput (QPS)",
    #     "disk_accesses": "Disk Accesses",
    # }
    metrics = {
        "cache_hit_rate": "Cache Hit Rate",
        "avg_latency_ms": "Average Query Latency (ms)",
        "qps": "Throughput (QPS)",
        "disk_accesses": "Disk Accesses",
        "mean_recall_at_k": "Mean Recall@10",
        "p95_latency_ms": "P95 Query Latency (ms)",
        "p99_latency_ms": "P99 Query Latency (ms)",
    }

    for workload in ["uniform", "zipf"]:
        for metric, ylabel in metrics.items():
            plot_policy_comparison(
                grouped_results,
                workload,
                metric,
                ylabel,
                args.dataset,
                plots_dir
            )


if __name__ == "__main__":
    main()