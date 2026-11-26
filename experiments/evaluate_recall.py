from pathlib import Path
import numpy as np


def calculate_recall_at_k(
    predicted_ids: list[int],
    ground_truth_ids: list[int],
    k: int,
) -> float:
    """Calculate Recall@k from predicted and exact nearest-neighbor IDs."""
    if k <= 0:
        raise ValueError("k must be positive.")

    if len(ground_truth_ids) < k:
        raise ValueError("Ground truth must contain at least k neighbors.")

    predicted = set(predicted_ids[:k])
    excepted = set(ground_truth_ids[:k])

    return len(predicted & excepted) / k


def load_ground_truth(path: str) -> np.ndarray:
    """Load exact nearest-neighbor IDs from .npy or .ivecs."""

    path = Path(path)

    if path.suffix == ".npy":
        ground_truth = np.load(path)

    elif path.suffix == ".ivecs":
        raw = np.fromfile(path, dtype=np.int32)
        width = int(raw[0])
        ground_truth = raw.reshape(-1, width + 1)[:, 1:]

    else:
        raise ValueError(f"Unsupported ground truth format: {path.suffix}")

    return ground_truth