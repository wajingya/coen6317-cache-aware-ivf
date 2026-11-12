
import numpy as np
import pytest

from src.dataset_loader import load_vectors


def test_valid_dataset(tmp_path):
    path = tmp_path / "vectors.npy"
    np.save(path, np.ones((100, 32), dtype=np.float32))

    vectors = load_vectors(path, expected_dim=32)

    assert vectors.shape == (100, 32)
    assert vectors.dtype == np.float32
    assert vectors.flags.c_contiguous


def test_missing_file(tmp_path):
    path = tmp_path / "missing.npy"

    with pytest.raises(FileNotFoundError):
        load_vectors(path)


def test_unsupported_format(tmp_path):
    path = tmp_path / "vectors.csv"
    path.write_text("1,2,3")

    with pytest.raises(ValueError, match="Unsupported"):
        load_vectors(path)


def test_invalid_dimension(tmp_path):
    path = tmp_path / "vectors.npy"
    np.save(path, np.ones((100, 32), dtype=np.float32))

    with pytest.raises(ValueError, match="Expected dimension"):
        load_vectors(path, expected_dim=128)


def test_invalid_shape(tmp_path):
    path = tmp_path / "vectors.npy"
    np.save(path, np.ones(32, dtype=np.float32))

    with pytest.raises(ValueError, match="Expected a 2D"):
        load_vectors(path)


def test_empty_dataset(tmp_path):
    path = tmp_path / "vectors.npy"
    np.save(path, np.empty((0, 32), dtype=np.float32))

    with pytest.raises(ValueError, match="non-empty"):
        load_vectors(path)


def test_nan_values(tmp_path):
    path = tmp_path / "vectors.npy"
    vectors = np.ones((100, 32), dtype=np.float32)
    vectors[0, 0] = np.nan
    np.save(path, vectors)

    with pytest.raises(ValueError, match="NaN or infinite"):
        load_vectors(path)


def test_float64_conversion(tmp_path):
    path = tmp_path / "vectors.npy"
    np.save(path, np.ones((100, 32), dtype=np.float64))

    vectors = load_vectors(path)

    assert vectors.dtype == np.float32
    assert vectors.flags.c_contiguous
