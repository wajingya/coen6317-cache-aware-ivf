import argparse
from src.ivf_index import IVFIndex
from src.posting_list_storage import PostingListStorage
from src.cache_manager import CacheManager
from src.cache_aware_search import CacheAwareSearch
from src.workload_generator import WorkloadGenerator
from src.benchmark_runner import BenchmarkRunner

from src.dataset_loader import load_vectors
from experiments.dataset_configs import DATASET_CONFIGS


import numpy as np
from pathlib import Path
import csv
from datetime import datetime
# import faiss

from experiments.evaluate_recall import (
    calculate_recall_at_k,
    load_ground_truth,
)

def main():
    parser = argparse.ArgumentParser(
        description="Run a cache-aware IVF benchmark."
    )

    parser.add_argument(
        "--dataset",
        type=str,
        choices=["dev", "sift", "gist", "deep", "glove", "cohere"],
        required=True,
        help="Dataset used for the benchmark."
    )

    parser.add_argument(
        "--policy",
        type=str,
        choices=["LRU", "LFU", "Random"],
        required=True,
        help="Cache replacement policy."
    )

    parser.add_argument(
        "--cache-ratio",
        type=float,
        choices=[0.1, 0.2, 0.4, 0.8],
        required=True,
        help="Cache capacity ratio."
    )

    parser.add_argument(
        "--workload",
        type=str,
        choices=["uniform", "zipf"],
        required=True,
        help="Query workload distribution."
    )

    args = parser.parse_args()

    if args.dataset not in DATASET_CONFIGS:
        parser.error(f"Dataset '{args.dataset}' is not configured yet.")

    config = DATASET_CONFIGS[args.dataset]

    print("Dataset:", args.dataset)
    print("Policy:", args.policy)
    print("Cache Ratio:", args.cache_ratio)
    print("Workload:", args.workload)
    print("Dataset Configuration:", config)

    # Step 1: Initialize IVFIndex
    base_vectors = np.load(config["base_vectors_path"])

    ivf_index = IVFIndex(
        dimension=base_vectors.shape[1],
        nlist=config["nlist"]
    )

    print("IVF Dimension:", ivf_index.dimension)
    print("IVF Number of Clusters:", ivf_index.nlist)

    # Step 2: Build and save the development IVF index.
    index_path = Path(config["index_path"]) # Get the save path of index document

    index_path.parent.mkdir(parents=True, exist_ok=True) # Create the index storing directory

    if index_path.exists():
        # Load the previously built IVF index.
        ivf_index.load(str(index_path))
        print("Loaded existing IVF Index.")
    else:
        # Build and save the IVF index for first-time use.
        # Train the IVF index and add all base vectors.
        ivf_index.build(base_vectors)

        # Save the trained IVF index to disk.
        ivf_index.save(str(index_path))

    # Step 3: Initialize PostingListStorage
    posting_list_storage = PostingListStorage(
        storage_dir=config["posting_list_dir"]
    )

    print("Posting List Directory:", posting_list_storage.storage_dir)

    posting_list_dir = Path(config["posting_list_dir"])

    posting_list_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Step 4: Store each cluster as a .npz file
    for cluster_id in range(ivf_index.nlist):
        posting_list_path = posting_list_dir / f"cluster_{cluster_id}.npz"

        if posting_list_path.exists():
            continue

        # Extract the Vector_IDs and Vectors of the target cluster from FAISS IVF index
        vector_ids, vectors = posting_list_storage.extract_posting_list(
            ivf_index.index,
            cluster_id
        )
        # Store the clusters into local disk
        posting_list_storage.save_posting_list(
            cluster_id,
            vector_ids,
            vectors
        )

    # Step 5: Initialize CacheManager.
    cache_manager = CacheManager(
        policy=args.policy,
        random_seed=config["seed"]
    )

    # Step 6: Calculate the total serialized size of all posting lists.
    total_posting_list_bytes = 0

    for cluster_id in range(ivf_index.nlist):
        vector_ids, vectors = posting_list_storage.load_posting_list(cluster_id)

        serialized_data = cache_manager.serialize_posting_list(
            vector_ids,
            vectors
        )

        total_posting_list_bytes += len(serialized_data)

    print("Total Serialized Posting List Bytes:", total_posting_list_bytes)


    # Step 7: Calculate cache capacity based on the selected ratio.
    capacity_bytes = int(total_posting_list_bytes * args.cache_ratio)

    if capacity_bytes <= 0:
        raise ValueError("Calculated cache capacity must be positive.")

    # Step 8: Update the cache capacity before benchmark execution.
    cache_manager.capacity_bytes = capacity_bytes

    print("Cache Capacity Bytes:", cache_manager.capacity_bytes)
    print("Cache Policy:", cache_manager.policy)

    # Step 9: Initialize CacheAwareSearch.
    search_engine = CacheAwareSearch(
        ivf_index=ivf_index,
        posting_list_storage=posting_list_storage,
        cache_manager=cache_manager
    )

    print("CacheAwareSearch initialized successfully.")

    # Step 10: Load development query vectors.
    query_vectors = load_vectors(
        config["query_vectors_path"],
        expected_dim=ivf_index.dimension
    )

    print("Query Vectors Shape:", query_vectors.shape)

    # Step 11: Initialize WorkloadGenerator.
    workload_generator = WorkloadGenerator(
        num_queries=query_vectors.shape[0],
        seed=config["seed"]
    )

    print("WorkloadGenerator initialized successfully.")
    print("Number of Queries:", workload_generator.num_queries)

    # Step 12: Initialize BenchmarkRunner.
    benchmark_runner = BenchmarkRunner(
        search_engine=search_engine,
        workload_generator=workload_generator,
        query_vectors=query_vectors
    )

    print("BenchmarkRunner initialized successfully.")

    # Step 13: Execute the benchmark.
    search_results = benchmark_runner.run(
        num_accesses=config["num_accesses"],
        workload=args.workload,
        k=config["k"],
        nprobe=config["nprobe"]
    )

    # print("Query Access Sequence:", benchmark_runner.query_access_sequence)
    # print("Sequence Length:", len(benchmark_runner.query_access_sequence))
    print("Benchmark completed successfully.")
    print("Total Queries Executed:", len(search_results))
    print("First Query Result:", search_results[0])

    # # Temporary validation: compare CacheAwareSearch with FAISS IVF.
    # first_query_id = int(benchmark_runner.query_access_sequence[0])
    # first_query = query_vectors[first_query_id:first_query_id + 1]

    # ivf_index.index.nprobe = config["nprobe"]
    # _, faiss_ids = ivf_index.index.search(first_query, config["k"])

    # cache_ids = [item["id"] for item in search_results[0]]

    # print("FAISS IVF IDs:", faiss_ids[0].tolist())
    # print("CacheAwareSearch IDs:", cache_ids)
    # print("Top-k ID Sets Match:", set(faiss_ids[0].tolist()) == set(cache_ids))

    # Step 13.1: Calculate Recall@k against exact ground truth.
    mean_recall_at_k = None

    if "ground_truth_path" in config:
        ground_truth = load_ground_truth(config["ground_truth_path"])
        query_sequence = benchmark_runner.query_access_sequence

        if len(ground_truth) != len(query_vectors):
            raise ValueError("Ground Truth query count does not match query vectors.")

        recalls = []

        for query_id, predicted_results in zip(query_sequence, search_results):
            predicted_ids = [item["id"] for item in predicted_results]
            exact_ids = ground_truth[int(query_id)].tolist()

            recall = calculate_recall_at_k(
                predicted_ids,
                exact_ids,
                config["k"],
            )
            recalls.append(recall)

        mean_recall_at_k = float(np.mean(recalls))
        print(f"Mean Recall@{config['k']}:", mean_recall_at_k)

    # Step 14: Get the Disk Accesses and Calculate the Cache Hit Rate
    print("Cache Hits:", search_engine.cache_hits)
    print("Cache Misses:", search_engine.cache_misses)
    print("Disk Accesses:", search_engine.disk_accesses)

    disk_accesses = search_engine.disk_accesses
    total_accesses = search_engine.cache_hits + search_engine.cache_misses

    cache_hit_rate = (
        search_engine.cache_hits / total_accesses
        if total_accesses > 0 else 0.0
    )

    print("Cache Hit Rate:", cache_hit_rate)

    # Step 15: Display the query latencies
    query_latencies = benchmark_runner.query_latencies
    total_search_time = sum(query_latencies)
    average_query_latency = total_search_time / len(query_latencies) * 1000

    # Calculate tail latency percentiles in milliseconds.
    latencies_ms = np.asarray(query_latencies) * 1000

    p95_latency_ms = float(np.percentile(latencies_ms, 95))
    p99_latency_ms = float(np.percentile(latencies_ms, 99))

    print("Number of Latency Records:", len(query_latencies))
    print("Average Query Latency (ms):", average_query_latency)
    print("Total Search Time (s):", total_search_time)
    print("P95 Query Latency (ms):", p95_latency_ms)
    print("P99 Query Latency (ms):", p99_latency_ms)

    # Step 16: Calculate the QPS
    qps = (
        len(search_results) / total_search_time
        if total_search_time > 0 else 0.0
    )

    print("Throughput (QPS):", qps)

    # Step 17: Store all performance metrics as a CSV file
    results_path = Path(config["results_csv_path"])
    results_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "run_id",
        "dataset",
        "policy",
        "cache_ratio",
        "workload",
        "nlist",
        "nprobe",
        "k",
        "seed",
        "num_accesses",
        "cache_hit_rate",
        "avg_latency_ms",
        "qps",
        "disk_accesses",
        "mean_recall_at_k",
        "p95_latency_ms",
        "p99_latency_ms",
    ]

    # Generate the run_id based on the execution time
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    result_row = {
        "run_id": run_id,
        "dataset": args.dataset,
        "policy": args.policy,
        "cache_ratio": args.cache_ratio,
        "workload": args.workload,
        "cache_hit_rate": cache_hit_rate,
        "nlist": config["nlist"],
        "nprobe": config["nprobe"],
        "k": config["k"],
        "seed": config["seed"],
        "num_accesses": config["num_accesses"],
        "avg_latency_ms": average_query_latency,
        "qps": qps,
        "disk_accesses": disk_accesses,
        "mean_recall_at_k": mean_recall_at_k,
        "p95_latency_ms": p95_latency_ms,
        "p99_latency_ms": p99_latency_ms,
    }

    file_exists = results_path.exists() and results_path.stat().st_size > 0

    with results_path.open(mode="a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(result_row)

    print("Benchmark results saved to:", results_path)

if __name__ == "__main__":
    main()