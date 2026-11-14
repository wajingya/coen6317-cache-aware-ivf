import argparse
from src.ivf_index import IVFIndex
from src.posting_list_storage import PostingListStorage
from src.cache_manager import CacheManager
from src.cache_aware_search import CacheAwareSearch
from src.workload_generator import WorkloadGenerator
from src.benchmark_runner import BenchmarkRunner
from experiments.dataset_configs import DATASET_CONFIGS

import numpy as np
from pathlib import Path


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

    # Initialize IVFIndex
    base_vectors = np.load(config["base_vectors_path"])

    ivf_index = IVFIndex(
        dimension=base_vectors.shape[1],
        nlist=config["nlist"]
    )

    print("IVF Dimension:", ivf_index.dimension)
    print("IVF Number of Clusters:", ivf_index.nlist)

    # Build and save the development IVF index.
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

    # Initialize PostingListStorage
    posting_list_storage = PostingListStorage(
        storage_dir=config["posting_list_dir"]
    )

    print("Posting List Directory:", posting_list_storage.storage_dir)

    posting_list_dir = Path(config["posting_list_dir"])

    posting_list_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Store each cluster as a .npz file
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

if __name__ == "__main__":
    main()