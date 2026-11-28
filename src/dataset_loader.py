
from pathlib import Path

import numpy as np


def load_vectors(file_path: str | Path, expected_dim: int | None = None) -> np.ndarray:
    """
    Load and validate a NumPy vector dataset.

    Args:
        file_path: Path to a .npy file.
        expected_dim: Optional expected vector dimension.

    Returns:
        A contiguous float32 array with shape (N, d).
    """
    # ========================================
    # Stage 1 — Dataset Loading
    # ========================================
    # Convert the input file path into a Path object
    path = Path(file_path)

    # Verify that the specified path exists
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    # Verify that the dataset uses the supported .npy file format.
    if path.suffix.lower() != ".npy":
        raise ValueError(f"Unsupported dataset format: {path.suffix}")


    # ========================================
    # Stage 2 — Dataset Validation
    # ========================================
    # Load the vector dataset from disk into a NumPy array.
    vectors = np.load(path, allow_pickle=False)

    # Verify that the dataset is a two-dimensional array,
    if vectors.ndim != 2:
        raise ValueError(
            f"Expected a 2D array, got shape {vectors.shape}"
        )

    # Verify that the dataset contains at least one vector
    # and that each vector has at least one dimension.
    if vectors.shape[0] == 0 or vectors.shape[1] == 0:
        raise ValueError("Dataset must contain non-empty vectors")

    # Verify that the array contains numeric data.
    if not np.issubdtype(vectors.dtype, np.number):
        raise ValueError(f"Expected numeric data, got {vectors.dtype}")

    # Verify rejected complex-valued vectors because the vector search
    # system operates on real-valued vectors.
    if np.iscomplexobj(vectors):
        raise ValueError("Complex-valued vectors are not supported")

    # Verify the expected vector dimentsion is provided.
    # Verify the actual vector dimentsion matches the expected vector dimension
    if expected_dim is not None and vectors.shape[1] != expected_dim:
        raise ValueError(
            f"Expected dimension {expected_dim}, got {vectors.shape[1]}"
        )

    # ========================================
    # Stage 3 — Dataset Standardization
    # ========================================
    # Convert the array to float32 and ensure that its elements
    # are stored contiguously in row-major order in memory
    # for compatibility with the underlying FAISS C++ implementation.
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    # Verify all vector elements are finite numerical values.
    if not np.isfinite(vectors).all():
        raise ValueError("Dataset contains NaN or infinite values")

    # Return the validated and standardized vector dataset.
    return vectors
