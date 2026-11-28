
import numpy as np
import pytest

from src.dataset_loader import load_vectors
from src.ivf_index import IVFIndex
from src.posting_list_storage import PostingListStorage


def test_extract_posting_list(tmp_path):
    """
    Verify that a posting list is correctly extracted from the
    IVF index with valid vector IDs, shapes, and data types,
    and that the extracted vectors match the original dataset.
    """
    vectors = load_vectors(
        "data/processed/dev_vectors.npy",
        expected_dim=128
    )

    ivf = IVFIndex(dimension=128, nlist=100)
    ivf.build(vectors)

    storage = PostingListStorage(str(tmp_path))

    # Extract Cluster 0
    vector_ids, vector_data = storage.extract_posting_list(
        ivf.index, cluster_id=0
    )

    # Validate shapes and data types
    assert vector_ids.ndim == 1
    assert vector_data.shape == (len(vector_ids), 128)
    assert vector_ids.dtype == np.int64
    assert vector_data.dtype == np.float32

    # Validate IDs and corresponding original vectors
    assert np.all(vector_ids >= 0)
    assert np.all(vector_ids < len(vectors))

    np.testing.assert_array_equal(
        vector_data,
        vectors[vector_ids]
    )


def test_extract_all_posting_lists(tmp_path):
    """
    Verify that all posting lists are correctly extracted
    and that every vector in the original dataset appears
    exactly once across all posting lists.
    """
    vectors = load_vectors(
        "data/processed/dev_vectors.npy",
        expected_dim=128
    )

    ivf = IVFIndex(dimension=128, nlist=100)
    ivf.build(vectors)

    storage = PostingListStorage(str(tmp_path))
    all_ids = []

    for cluster_id in range(ivf.nlist):
        vector_ids, vector_data = storage.extract_posting_list(
            ivf.index, cluster_id
        )

        assert vector_data.shape == (len(vector_ids), 128)

        np.testing.assert_array_equal(
            vector_data,
            vectors[vector_ids]
        )

        all_ids.append(vector_ids)

    all_ids = np.concatenate(all_ids)

    assert len(all_ids) == len(vectors)

    np.testing.assert_array_equal(
        np.sort(all_ids),
        np.arange(len(vectors))
    )


def test_save_posting_list(tmp_path):
    """
    Verify that a posting list is correctly saved to a .npz
    file with its vector IDs and vector data preserved.
    """
    vectors = load_vectors(
        "data/processed/dev_vectors.npy",
        expected_dim=128
    )

    ivf = IVFIndex(dimension=128, nlist=100)
    ivf.build(vectors)

    storage_dir = tmp_path / "posting_lists"
    storage = PostingListStorage(str(storage_dir))

    # Extract Cluster 7
    vector_ids, vector_data = storage.extract_posting_list(
        ivf.index, cluster_id=7
    )

    # Save Posting List
    storage.save_posting_list(
        cluster_id=7,
        vector_ids=vector_ids,
        vectors=vector_data
    )

    # Check file location
    file_path = storage_dir / "cluster_7.npz"
    assert file_path.is_file()

    # Check saved arrays
    with np.load(file_path) as data:
        assert set(data.files) == {"vector_ids", "vectors"}

        np.testing.assert_array_equal(
            data["vector_ids"], vector_ids
        )
        np.testing.assert_array_equal(
            data["vectors"], vector_data
        )

    # Verify original arrays were not modified
    np.testing.assert_array_equal(
        vector_data, vectors[vector_ids]
    )


def test_load_posting_list(tmp_path):
    """
    Verify that a posting list is correctly loaded from disk
    with its original vector IDs, vector data, and data types.
    """
    storage = PostingListStorage(str(tmp_path))

    # Prepare sample posting list
    vector_ids = np.array([3, 7, 9], dtype=np.int64)
    vectors = np.array(
        [[0.1, 0.2], [0.5, 0.8], [0.3, 0.6]],
        dtype=np.float32
    )

    # Save to disk
    storage.save_posting_list(
        cluster_id=7,
        vector_ids=vector_ids,
        vectors=vectors
    )

    # Load from disk
    loaded_ids, loaded_vectors = storage.load_posting_list(7)

    # Verify data integrity
    np.testing.assert_array_equal(loaded_ids, vector_ids)
    np.testing.assert_array_equal(loaded_vectors, vectors)

    assert loaded_ids.dtype == np.int64
    assert loaded_vectors.dtype == np.float32


def test_load_missing_posting_list(tmp_path):
    """
    Verify that loading a nonexistent posting list
    raises FileNotFoundError.
    """
    storage = PostingListStorage(str(tmp_path))

    with pytest.raises(FileNotFoundError):
        storage.load_posting_list(cluster_id=999)


def test_all_posting_lists_disk_roundtrip(tmp_path):
    """
    Verify the complete extraction, saving, and loading workflow
    for all posting lists, ensuring data integrity and that
    every original vector is preserved exactly once.
    """
    vectors = load_vectors(
        "data/processed/dev_vectors.npy",
        expected_dim=128
    )

    ivf = IVFIndex(dimension=128, nlist=100)
    ivf.build(vectors)

    storage = PostingListStorage(str(tmp_path / "posting_lists"))
    all_loaded_ids = []

    for cluster_id in range(ivf.nlist):
        # Step 1: Extract from FAISS
        original_ids, original_vectors = (
            storage.extract_posting_list(ivf.index, cluster_id)
        )

        # Step 2: Save to disk
        storage.save_posting_list(
            cluster_id, original_ids, original_vectors
        )

        file_path = (
            tmp_path / "posting_lists" / f"cluster_{cluster_id}.npz"
        )
        assert file_path.is_file()

        # Step 3: Load from disk
        loaded_ids, loaded_vectors = (
            storage.load_posting_list(cluster_id)
        )

        # Step 4: Verify exact equality
        np.testing.assert_array_equal(loaded_ids, original_ids)
        np.testing.assert_array_equal(
            loaded_vectors, original_vectors
        )

        np.testing.assert_array_equal(
            loaded_vectors, vectors[loaded_ids]
        )

        all_loaded_ids.append(loaded_ids)

    # Verify all 100 posting list files were created
    files = list((tmp_path / "posting_lists").glob("cluster_*.npz"))
    assert len(files) == ivf.nlist

    # Verify all vectors are present exactly once
    all_loaded_ids = np.concatenate(all_loaded_ids)

    assert len(all_loaded_ids) == len(vectors)

    np.testing.assert_array_equal(
        np.sort(all_loaded_ids),
        np.arange(len(vectors))
    )
