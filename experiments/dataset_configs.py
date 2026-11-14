DATASET_CONFIGS = {
    "dev": {
        "nlist": 10,
        "nprobe": 2,
        "k": 10,
        "num_accesses": 1000,
        "seed": 42,
        "base_vectors_path": "data/processed/dev_vectors.npy",
        "query_vectors_path": "data/processed/dev_queries.npy",
        "index_path": "data/indexes/dev.index",
        "posting_list_dir": "data/posting_lists/dev",
        "results_csv_path": "results/dev/csv/benchmark_results.csv",
        "plots_dir": "results/dev/plots",
    },
}