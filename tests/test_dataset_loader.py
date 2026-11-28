
import numpy as np
import pytest

from src.dataset_loader import load_vectors

# tmp_path is a built-in pytest fixture that provides
# a unique temporary directory for each test function.
def test_valid_dataset(tmp_path):
    """
    Verify that a valid dataset is loaded with the expected
    shape, data type, and C-contiguous memory layout.
    """
    # Construct the file path within the temporary directory.
    path = tmp_path / "vectors.npy"

    # Create a dataset containing 100 vectors with 32 dimensions.
    np.save(path, np.ones((100, 32), dtype=np.float32))
    # Load and validate a NumPy vector dataset.
    vectors = load_vectors(path, expected_dim=32)

    # Verify the number of vectors and their dimensionality.
    assert vectors.shape == (100, 32)
    # Verify that the vectors use the float32 data type.
    assert vectors.dtype == np.float32
     # Verify that the vectors are stored in C-contiguous memory.
    assert vectors.flags.c_contiguous


def test_missing_file(tmp_path):
    """
    Verify that loading a nonexistent file raises FileNotFoundError.
    """
    path = tmp_path / "missing.npy"

    with pytest.raises(FileNotFoundError):
        load_vectors(path)


def test_unsupported_format(tmp_path):
    """
    Verify that unsupported file formats are rejected.
    """
    # Construct a file path with an unsupported extension.
    path = tmp_path / "vectors.csv"

    # Create the file and write sample text content into it.
    path.write_text("1,2,3")

    # Verify that loading an unsupported file format raises ValueError.
    with pytest.raises(ValueError, match="Unsupported"):
        load_vectors(path)


def test_invalid_dimension(tmp_path):
    """
    Verify that a dataset with an unexpected vector dimension
    raises ValueError.
    """
    path = tmp_path / "vectors.npy"
    np.save(path, np.ones((100, 32), dtype=np.float32))

    with pytest.raises(ValueError, match="Expected dimension"):
        load_vectors(path, expected_dim=128)


def test_invalid_shape(tmp_path):
    """
    Verify that a non-2D array is rejected.
    """
    path = tmp_path / "vectors.npy"

    # Create a 1D array containing 32 elements and save it to a .npy file.
    np.save(path, np.ones(32, dtype=np.float32))
    # Verify that ValueError is raised with the expected error message.
    with pytest.raises(ValueError, match="Expected a 2D"):
        load_vectors(path)


def test_empty_dataset(tmp_path):
    """
    Verify that load_vectors() raises ValueError when
    the input dataset contains no vectors.
    """
    path = tmp_path / "vectors.npy"

    # Create a 2D array with zero vectors and 32 dimensions
    # per vector, and save it to a .npy file.
    np.save(path, np.empty((0, 32), dtype=np.float32))

    # Verify that ValueError is raised with the expected error message.
    with pytest.raises(ValueError, match="non-empty"):
        load_vectors(path)


def test_nan_values(tmp_path):
    """
    Verify that load_vectors() raises ValueError when
    the input dataset contains NaN values.
    """
    path = tmp_path / "vectors.npy"
    # Create a dataset containing 100 vectors with 32 dimensions.
    vectors = np.ones((100, 32), dtype=np.float32)

    # Replace the first element of the first vector with NaN.
    vectors[0, 0] = np.nan

    # Save the dataset containing a NaN value to a .npy file.
    np.save(path, vectors)

    # Verify that ValueError is raised with the expected error message.
    with pytest.raises(ValueError, match="NaN or infinite"):
        load_vectors(path)


def test_float64_conversion(tmp_path):
    """
    Verify that load_vectors() converts float64 vectors to float32
    and returns a C-contiguous array.
    """
    path = tmp_path / "vectors.npy"
    # Create a dataset containing 100 vectors with 32 dimensions
    # using the float64 data type, and save it to a .npy file.
    np.save(path, np.ones((100, 32), dtype=np.float64))

    # Load the dataset using load_vectors().
    vectors = load_vectors(path)

    # Verify that the data type has been converted from float64 to float32.
    assert vectors.dtype == np.float32
    # Verify that the array elements are stored contiguously
    # in row-major order.
    assert vectors.flags.c_contiguous
