
import numpy as np

from src.dataset_loader import load_vectors
from src.ivf_index import IVFIndex
import faiss

def test_ivf_index_build():
    """
    Verify that the IVF index is correctly initialized,
    trained, and populated with dataset vectors.
    """

    # Load the development dataset with 128-dimensional vectors.
    vectors = load_vectors(
        "data/processed/dev_vectors.npy",
        expected_dim=128
    )

     # Initialize an IVF index with 100 clusters.
    ivf = IVFIndex(dimension=128, nlist=100)

    # Before training
    # Verify that the index has not been trained.
    assert ivf.index.is_trained is False
    # Verify that no vectors have been added to the index.
    assert ivf.index.ntotal == 0
    # Verify that the number of inverted lists is 100.
    assert ivf.index.nlist == 100

    # Train the IVF index and add the dataset vectors.
    ivf.build(vectors)

    # After training and adding vectors
    # Verify that the index has been successfully trained.
    assert ivf.index.is_trained is True
    # Verify that all 10,000 vectors have been added.
    assert ivf.index.ntotal == 10000
    # Verify that the vector dimension is 128.
    assert ivf.index.d == 128
    # Verify that the number of inverted lists remains unchanged.
    assert ivf.index.nlist == 100



def test_ivf_index_save_load(tmp_path):
    """
    Verify that an IVF index can be saved to disk and restored
    without losing its configuration, indexed vectors, or search consistency.
    """
    # Load the development dataset.
    vectors = load_vectors(
        "data/processed/dev_vectors.npy",
        expected_dim=128
    )

    # Initialize and build the original IVF index.
    original = IVFIndex(dimension=128, nlist=100)
    original.build(vectors)

    # Configure the index to search five clusters per query.
    original.index.nprobe = 5

    # Select the first five vectors as query vectors.
    query = vectors[:5]

    # Retrieve the top 10 nearest neighbors for each query.
    original_distances, original_ids = original.index.search(query, 10)

    # Construct the index file path within the temporary directory.
    file_path = tmp_path / "indexes" / "ivf.index"

    # Serialize and save the original IVF index to disk.
    original.save(str(file_path))

    # Verify that the index file has been successfully created.
    assert file_path.is_file()

    # Load into another IVFIndex instance
    restored = IVFIndex(dimension=32, nlist=10)
    restored.load(str(file_path))
    restored.index.nprobe = 5

    # Validate restored index
    assert restored.index.is_trained
    assert restored.index.ntotal == 10000
    assert restored.dimension == 128
    assert restored.nlist == 100
    assert restored.index.d == 128
    assert restored.index.nlist == 100
    assert restored.quantizer.ntotal == 100

    # Compare search results
    restored_distances, restored_ids = restored.index.search(query, 10)

    np.testing.assert_array_equal(original_ids, restored_ids)
    np.testing.assert_allclose(
        original_distances,
        restored_distances,
        rtol=1e-5,
        atol=1e-6
    )


def test_ivf_index_select_clusters():
    """
    Verify that select_clusters() returns valid and unique
    cluster IDs and distances consistent with FAISS quantizer search.
    """
    vectors = load_vectors(
        "data/processed/dev_vectors.npy",
        expected_dim=128
    )

    ivf = IVFIndex(dimension=128, nlist=100)
    ivf.build(vectors)

    queries = vectors[:5]
    nprobe = 3

    distances, cluster_ids = ivf.select_clusters(
        queries, nprobe
    )

    # Check output shapes
    assert distances.shape == (5, 3)
    assert cluster_ids.shape == (5, 3)

    # Check cluster ID range
    assert np.all(cluster_ids >= 0)
    assert np.all(cluster_ids < ivf.nlist)

    # Check that selected clusters are unique per query
    for row in cluster_ids:
        assert len(np.unique(row)) == nprobe

    # Compare with direct quantizer search
    expected_distances, expected_ids = (
        ivf.index.quantizer.search(queries, nprobe)
    )

    np.testing.assert_array_equal(
        cluster_ids, expected_ids
    )
    np.testing.assert_allclose(
        distances, expected_distances
    )


def test_cluster_assignment_consistency():
    """
    Verify that every vector stored in an inverted list
    is assigned to its nearest cluster centroid.
    """
    vectors = load_vectors(
        "data/processed/dev_vectors.npy",
        expected_dim=128
    )

    ivf = IVFIndex(dimension=128, nlist=100)
    ivf.build(vectors)

    # Obtain the nearest centroid for every vector.
    _, nearest_ids = ivf.index.quantizer.search(vectors, 1)
    nearest_ids = nearest_ids.ravel()

    # Check actual cluster membership in inverted lists.
    invlists = ivf.index.invlists

    for cluster_id in range(ivf.nlist):
        size = invlists.list_size(cluster_id)

        if size == 0:
            continue

        ids = faiss.rev_swig_ptr(
            invlists.get_ids(cluster_id), size
        ).copy()

        assert np.all(nearest_ids[ids] == cluster_id)


def test_nearest_centroid_correctness():
    """
    Independently verify that select_clusters() returns
    the nearest cluster centroids and their correct squared
    Euclidean distances using NumPy calculations.
    """
    vectors = load_vectors(
        "data/processed/dev_vectors.npy",
        expected_dim=128
    )

    ivf = IVFIndex(dimension=128, nlist=100)
    ivf.build(vectors)

    queries = vectors[:5]
    nprobe = 3

    distances, cluster_ids = ivf.select_clusters(
        queries, nprobe
    )

    # Reconstruct all cluster centroids.
    centroids = np.vstack([
        ivf.index.quantizer.reconstruct(i)
        for i in range(ivf.nlist)
    ])

    # Independently calculate squared L2 distances.
    squared_l2 = np.sum(
        (queries[:, None, :] - centroids[None, :, :]) ** 2,
        axis=2
    )

    # Find nearest centroids using NumPy.
    expected_ids = np.argsort(squared_l2, axis=1)[:, :nprobe]
    expected_distances = np.take_along_axis(
        squared_l2, expected_ids, axis=1
    )

    np.testing.assert_array_equal(cluster_ids, expected_ids)
    np.testing.assert_allclose(
        distances,
        expected_distances,
        rtol=1e-4,
        atol=1e-5
    )


def test_posting_list_integrity():
    """
    Verify that every indexed vector appears in exactly one
    posting list, with no missing or duplicated vector IDs.
    """
    vectors = load_vectors(
        "data/processed/dev_vectors.npy",
        expected_dim=128
    )

    ivf = IVFIndex(dimension=128, nlist=100)
    ivf.build(vectors)

    invlists = ivf.index.invlists
    all_ids = []

    for cluster_id in range(ivf.nlist):
        size = invlists.list_size(cluster_id)

        if size == 0:
            continue

        ids = faiss.rev_swig_ptr(
            invlists.get_ids(cluster_id), size
        ).copy()

        all_ids.append(ids)

    all_ids = np.concatenate(all_ids)

    # Total entries must match index.ntotal.
    assert len(all_ids) == ivf.index.ntotal

    # Each vector ID must appear exactly once.
    np.testing.assert_array_equal(
        np.sort(all_ids),
        np.arange(ivf.index.ntotal)
    )
