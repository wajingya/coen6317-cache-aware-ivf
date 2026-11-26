import faiss
import numpy as np

from experiments.evaluate_recall import calculate_recall_at_k


def test_exact_knn_ground_truth():
    # Load the development dataset.
    base_vectors = np.load("data/processed/dev_vectors.npy")
    query_vectors = np.load("data/processed/dev_queries.npy")

    # Build an exact nearest-neighbor index.
    exact_index = faiss.IndexFlatL2(base_vectors.shape[1])
    exact_index.add(base_vectors)

    # Generate exact Top-10 neighbors for the first three queries.
    distances, indices = exact_index.search(query_vectors[:3], 10)

    # Validate the ground truth structure.
    assert indices.shape == (3, 10)
    assert distances.shape == (3, 10)
    assert np.all(indices >= 0)
    assert np.all(np.isfinite(distances))
    assert np.all(np.diff(distances, axis=1) >= -1e-5)

    print("Ground Truth shape:", indices.shape)
    print("First Query Ground Truth IDs:", indices[0])
    print("First Query Distances:", distances[0])


def test_ivf_recall_at_10():
    base_vectors = np.load("data/processed/dev_vectors.npy")
    query_vectors = np.load("data/processed/dev_queries.npy")

    # Exact search provides the ground truth.
    exact_index = faiss.IndexFlatL2(base_vectors.shape[1])
    exact_index.add(base_vectors)
    _, ground_truth_ids = exact_index.search(query_vectors[:3], 10)

    # Approximate search using IVF.
    ivf_index = faiss.read_index("data/indexes/dev.index")
    ivf_index.nprobe = 2
    _, predicted_ids = ivf_index.search(query_vectors[:3], 10)

    # Calculate Recall@10 for each query.
    recalls = [
        calculate_recall_at_k(
            predicted_ids[i].tolist(),
            ground_truth_ids[i].tolist(),
            10,
        )
        for i in range(3)
    ]

    print("Recall@10 per query:", recalls)
    print("Mean Recall@10:", np.mean(recalls))

    assert all(0.0 <= recall <= 1.0 for recall in recalls)


if __name__ == "__main__":
    test_exact_knn_ground_truth()
    test_ivf_recall_at_10()