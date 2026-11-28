
#!/usr/bin/env bash
set -euo pipefail

# Run from the project root.
cd "$(dirname "$0")/.."

# Use the active virtual environment.
PYTHON="${PYTHON:-python}"

DATASETS=(sift gist deep glove cohere)
POLICIES=(LRU LFU Random)
CACHE_RATIOS=(0.1 0.2 0.4 0.8)
WORKLOADS=(uniform zipf)

total=120
completed=0

for dataset in "${DATASETS[@]}"; do
    for policy in "${POLICIES[@]}"; do
        for cache_ratio in "${CACHE_RATIOS[@]}"; do
            for workload in "${WORKLOADS[@]}"; do
                completed=$((completed + 1))

                echo "========================================"
                echo "Experiment ${completed}/${total}"
                echo "Dataset: ${dataset}"
                echo "Policy: ${policy}"
                echo "Cache Ratio: ${cache_ratio}"
                echo "Workload: ${workload}"
                echo "========================================"

                "$PYTHON" -m experiments.run_benchmark \
                    --dataset "$dataset" \
                    --policy "$policy" \
                    --cache-ratio "$cache_ratio" \
                    --workload "$workload"
            done
        done
    done
done

echo "All ${total} benchmark configurations completed."
