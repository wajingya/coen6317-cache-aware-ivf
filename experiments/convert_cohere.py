import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

def convert_cohere(
    input_path: Path,
    output_dir: Path,
    num_queries: int,
    seed: int,
) -> None:
    """Covert Cohere embedding into reproducible base/query datasets."""

    # TODO: Read embeddings and validate dimensions.
    # TODO: Split vectors into disjoint base and query sets.
    # TODO: Save NumPy arrarys and split indices.
    # Open the Parquet file without loading it entriely into memory.
    parquet_file = pq.ParquetFile(input_path)

    total_rows = parquet_file.metadata.num_rows
    dimension = 1024

    # Allocate the output arrary
    vectors = np.empty((total_rows, dimension), dtype=np.float32)

    current_row = 0

    # Read only the embedding column in batches.
    for batch in parquet_file.iter_batches(
        batch_size=1000,
        columns=["emb"],
    ):
        embeddings = batch.column("emb").to_pylist()

        for embedding in embeddings:
            if embedding is None or len(embedding) != dimension:
                raise ValueError("Invalid embedding dimension.")

            vector = np.asarray(embedding, dtype=np.float32)

            if not np.isfinite(vector).all():
                raise ValueError("Embedding contains NaN or infinity.")

            vectors[current_row] = vector
            current_row += 1

    # Verify that all rows were read successfully.
    if current_row != total_rows:
        raise ValueError(
            f"Expected {total_rows} vectors, but read {current_row}."
        )

    print(f"Total vectors: {current_row}")
    print(f"Shape: {vectors.shape}")
    print(f"Dtype: {vectors.dtype}")

    # Validate the requested number of queries.
    if not 0 < num_queries < current_row:
        raise ValueError("Invalid number of queries.")

    # Generate a reproducible random permutation.
    rng = np.random.default_rng(seed)
    shuffled_indices = rng.permutation(current_row)

    # Split into disjoint query and base sets.
    query_indices = shuffled_indices[:num_queries]
    base_indices = shuffled_indices[num_queries:]

    query_vectors = vectors[query_indices]
    base_vectors = vectors[base_indices]

    print(f"Base vectors shape: {base_vectors.shape}")
    print(f"Query vectors shape: {query_vectors.shape}")
    print(f"Overlap: {len(np.intersect1d(base_indices, query_indices))}")

    # Create the output directory.
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save base and query vectors.
    np.save(output_dir / "cohere_vectors.npy", base_vectors)
    np.save(output_dir / "cohere_queries.npy", query_vectors)

    # Save original row indices for reproducibility.
    np.save(output_dir / "cohere_base_indices.npy", base_indices)
    np.save(output_dir / "cohere_query_indices.npy", query_indices)

    print("Cohere vectors and split indices saved successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Cohere Parquet embeddings to NumPy datasets."
    )

    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-queries", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    convert_cohere(
        input_path=args.input,
        output_dir=args.output_dir,
        num_queries=args.num_queries,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()