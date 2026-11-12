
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
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if path.suffix.lower() != ".npy":
        raise ValueError(f"Unsupported dataset format: {path.suffix}")

    vectors = np.load(path, allow_pickle=False)

    if vectors.ndim != 2:
        raise ValueError(
            f"Expected a 2D array, got shape {vectors.shape}"
        )

    if vectors.shape[0] == 0 or vectors.shape[1] == 0:
        raise ValueError("Dataset must contain non-empty vectors")

    if not np.issubdtype(vectors.dtype, np.number):
        raise ValueError(f"Expected numeric data, got {vectors.dtype}")

    if np.iscomplexobj(vectors):
        raise ValueError("Complex-valued vectors are not supported")

    if expected_dim is not None and vectors.shape[1] != expected_dim:
        raise ValueError(
            f"Expected dimension {expected_dim}, got {vectors.shape[1]}"
        )

    vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    if not np.isfinite(vectors).all():
        raise ValueError("Dataset contains NaN or infinite values")

    return vectors
