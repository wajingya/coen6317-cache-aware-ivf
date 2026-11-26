import argparse
from pathlib import Path

import faiss
import numpy as np

from experiments.dataset_configs import DATASET_CONFIGS


def generate_ground_truth(dataset_name: str) -> None:
    """Generate exact Top-k ground truth using FAISS IndexFlatL2."""

    config = DATASET_CONFIGS[dataset_name]

    base_vectors = np.load(config["base_vectors_path"])
    query_vectors = np.load(config["query_vectors_path"])

    k = config["k"]

    # TODO: Build the exact FAISS index.

    # TODO: Add all base vectors.

    # TODO: Search all query vectors for exact Top-k neighbors.

    # TODO: Save neighbor IDs as a NumPy array.

    # Build an exact L2 nearest-neighbor index.
    exact_index = faiss.IndexFlatL2(base_vectors.shape[1])

    # Add the base vectors to the index.
    exact_index.add(
        np.ascontiguousarray(base_vectors, dtype=np.float32)
    )

    # Generate exact Top-k neighbors for all queries.
    _, ground_truth_ids = exact_index.search(
        np.ascontiguousarray(query_vectors, dtype=np.float32),
        k,
    )

    # Save the ground truth IDs.
    output_path = Path("data/ground_truth") / f"{dataset_name}_ground_truth.npy"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.save(output_path, ground_truth_ids)

    print(f"Ground Truth generation completed: {dataset_name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["gist", "glove", "cohere"],
    )
    args = parser.parse_args()

    generate_ground_truth(args.dataset)


if __name__ == "__main__":
    main()