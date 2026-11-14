
import numpy as np
import pytest

from src.workload_generator import WorkloadGenerator


def test_uniform_output_length():
    generator = WorkloadGenerator(num_queries=100, seed=42)

    result = generator.generate_uniform(num_accesses=1000)

    assert isinstance(result, np.ndarray)
    assert result.shape == (1000,)


def test_uniform_query_id_range():
    generator = WorkloadGenerator(num_queries=10, seed=42)

    result = generator.generate_uniform(num_accesses=1000)

    assert np.issubdtype(result.dtype, np.integer)
    assert np.all(result >= 0)
    assert np.all(result < 10)


def test_uniform_single_query():
    generator = WorkloadGenerator(num_queries=1, seed=42)

    result = generator.generate_uniform(num_accesses=100)

    assert np.all(result == 0)


def test_uniform_seed_reproducibility():
    generator1 = WorkloadGenerator(num_queries=100, seed=42)
    generator2 = WorkloadGenerator(num_queries=100, seed=42)

    result1 = generator1.generate_uniform(num_accesses=1000)
    result2 = generator2.generate_uniform(num_accesses=1000)

    assert np.array_equal(result1, result2)


def test_uniform_distribution():
    generator = WorkloadGenerator(num_queries=10, seed=42)

    result = generator.generate_uniform(num_accesses=100_000)

    counts = np.bincount(result, minlength=10)

    expected_count = 100_000 / 10

    # Allow a 5% deviation from the expected frequency.
    assert np.all(
        np.abs(counts - expected_count) <= expected_count * 0.05
    )


@pytest.mark.parametrize("num_queries,num_accesses", [
    (0, 100),
    (-1, 100),
    (10, 0),
    (10, -1),
])
def test_uniform_invalid_parameters(num_queries, num_accesses):
    if num_queries <= 0:
        with pytest.raises(ValueError):
            WorkloadGenerator(num_queries=num_queries, seed=42)
    else:
        generator = WorkloadGenerator(num_queries=num_queries, seed=42)

        with pytest.raises(ValueError):
            generator.generate_uniform(num_accesses=num_accesses)



# ============================================================
# Zipf Workload Generator Tests
# ============================================================

def test_zipf_output_length():
    generator = WorkloadGenerator(num_queries=100, seed=42)

    result = generator.generate_zipf(num_accesses=1000, skew=1.0)

    assert isinstance(result, np.ndarray)
    assert result.shape == (1000,)


def test_zipf_query_id_range():
    generator = WorkloadGenerator(num_queries=10, seed=42)

    result = generator.generate_zipf(num_accesses=1000, skew=1.0)

    assert np.issubdtype(result.dtype, np.integer)
    assert np.all(result >= 0)
    assert np.all(result < 10)


def test_zipf_single_query():
    generator = WorkloadGenerator(num_queries=1, seed=42)

    result = generator.generate_zipf(num_accesses=100, skew=1.0)

    assert np.all(result == 0)


def test_zipf_seed_reproducibility():
    generator1 = WorkloadGenerator(num_queries=100, seed=42)
    generator2 = WorkloadGenerator(num_queries=100, seed=42)

    result1 = generator1.generate_zipf(num_accesses=1000, skew=1.0)
    result2 = generator2.generate_zipf(num_accesses=1000, skew=1.0)

    assert np.array_equal(result1, result2)


def test_zipf_distribution():
    generator = WorkloadGenerator(num_queries=10, seed=42)

    num_accesses = 100_000
    skew = 1.0

    result = generator.generate_zipf(
        num_accesses=num_accesses,
        skew=skew,
    )

    counts = np.bincount(result, minlength=10)
    observed_probabilities = counts / num_accesses

    ranks = np.arange(1, 11)
    weights = 1.0 / (ranks ** skew)
    expected_probabilities = weights / np.sum(weights)

    # Compare observed frequencies with theoretical Zipf probabilities.
    assert np.allclose(
        observed_probabilities,
        expected_probabilities,
        atol=0.01,
    )


def test_zipf_skew_effect():
    num_queries = 10
    num_accesses = 100_000

    low_skew_generator = WorkloadGenerator(
        num_queries=num_queries,
        seed=42,
    )
    high_skew_generator = WorkloadGenerator(
        num_queries=num_queries,
        seed=42,
    )

    low_skew_result = low_skew_generator.generate_zipf(
        num_accesses=num_accesses,
        skew=0.5,
    )

    high_skew_result = high_skew_generator.generate_zipf(
        num_accesses=num_accesses,
        skew=2.0,
    )

    low_skew_top_frequency = np.mean(low_skew_result == 0)
    high_skew_top_frequency = np.mean(high_skew_result == 0)

    # Higher skew should increase the most popular query's frequency.
    assert high_skew_top_frequency > low_skew_top_frequency


@pytest.mark.parametrize("invalid_skew", [
    0,
    -1.0,
    float("nan"),
    float("inf"),
    float("-inf"),
])
def test_zipf_invalid_skew(invalid_skew):
    generator = WorkloadGenerator(num_queries=10, seed=42)

    with pytest.raises(ValueError):
        generator.generate_zipf(
            num_accesses=100,
            skew=invalid_skew,
        )


@pytest.mark.parametrize("invalid_accesses", [
    0,
    -1,
])
def test_zipf_invalid_accesses(invalid_accesses):
    generator = WorkloadGenerator(num_queries=10, seed=42)

    with pytest.raises(ValueError):
        generator.generate_zipf(
            num_accesses=invalid_accesses,
            skew=1.0,
        )



def test_uniform_reset_reproducibility():
    generator = WorkloadGenerator(num_queries=100, seed=42)

    first_sequence = generator.generate_uniform(1000)

    # Advance the random generator state.
    generator.generate_uniform(1000)

    generator.reset()

    reset_sequence = generator.generate_uniform(1000)

    assert np.array_equal(first_sequence, reset_sequence)


def test_zipf_reset_reproducibility():
    generator = WorkloadGenerator(num_queries=100, seed=42)

    first_sequence = generator.generate_zipf(
        num_accesses=1000,
        skew=1.5
    )

    # Advance the random generator state.
    generator.generate_zipf(
        num_accesses=1000,
        skew=1.5
    )

    generator.reset()

    reset_sequence = generator.generate_zipf(
        num_accesses=1000,
        skew=1.5
    )

    assert np.array_equal(first_sequence, reset_sequence)
