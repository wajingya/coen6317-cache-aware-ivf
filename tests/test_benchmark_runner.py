
import numpy as np
import pytest
from unittest.mock import Mock

from src.benchmark_runner import BenchmarkRunner
from src.workload_generator import WorkloadGenerator


@pytest.fixture
def runner_environment():
    """Create a small query pool and mock search engine."""
    query_vectors = np.array([
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
        [0.7, 0.8, 0.9],
        [1.0, 1.1, 1.2],
        [1.3, 1.4, 1.5],
    ], dtype=np.float32)

    search_engine = Mock()
    search_engine.ivf_index.dimension = 3
    search_engine.search.return_value = [
        {"id": 0, "distance": 0.0}
    ]

    workload_generator = WorkloadGenerator(
        num_queries=5,
        seed=42
    )

    runner = BenchmarkRunner(
        search_engine,
        workload_generator,
        query_vectors
    )

    return runner, search_engine, workload_generator, query_vectors


@pytest.mark.parametrize("workload", ["uniform", "zipf"])
def test_runner_executes_all_queries(runner_environment, workload):
    runner, search_engine, _, _ = runner_environment

    results = runner.run(
        num_accesses=20,
        workload=workload,
        k=3,
        nprobe=2
    )

    assert len(results) == 20
    assert search_engine.search.call_count == 20


def test_uniform_query_mapping(runner_environment, monkeypatch):
    runner, search_engine, generator, query_vectors = runner_environment

    expected_sequence = np.array([2, 0, 4, 2, 1])

    monkeypatch.setattr(
        generator,
        "generate_uniform",
        lambda num_accesses: expected_sequence
    )

    runner.run(
        num_accesses=5,
        workload="uniform",
        k=3,
        nprobe=2
    )

    assert search_engine.search.call_count == 5

    for call, query_id in zip(
        search_engine.search.call_args_list,
        expected_sequence
    ):
        actual_query = call.args[0]
        expected_query = query_vectors[query_id]

        assert np.array_equal(actual_query, expected_query)


def test_search_parameters_forwarded(runner_environment):
    runner, search_engine, _, _ = runner_environment

    runner.run(
        num_accesses=10,
        workload="uniform",
        k=7,
        nprobe=3
    )

    for call in search_engine.search.call_args_list:
        assert call.kwargs["k"] == 7
        assert call.kwargs["nprobe"] == 3


def test_zipf_skew_forwarded(runner_environment, monkeypatch):
    runner, _, generator, _ = runner_environment

    captured = {}

    def fake_zipf(num_accesses, skew):
        captured["num_accesses"] = num_accesses
        captured["skew"] = skew
        return np.array([0, 1, 0, 2])

    monkeypatch.setattr(generator, "generate_zipf", fake_zipf)

    runner.run(
        num_accesses=4,
        workload="zipf",
        k=3,
        nprobe=2,
        skew=1.5
    )

    assert captured["num_accesses"] == 4
    assert captured["skew"] == 1.5


def test_runner_returns_search_results(runner_environment):
    runner, search_engine, _, _ = runner_environment

    expected_result = [{"id": 10, "distance": 1.25}]
    search_engine.search.return_value = expected_result

    results = runner.run(
        num_accesses=5,
        workload="uniform",
        k=1,
        nprobe=2
    )

    assert len(results) == 5
    assert all(result == expected_result for result in results)


@pytest.mark.parametrize("invalid_workload", [
    "normal",
    "random",
    "",
    "Uniform",
])
def test_invalid_workload(runner_environment, invalid_workload):
    runner, search_engine, _, _ = runner_environment

    with pytest.raises(ValueError):
        runner.run(
            num_accesses=10,
            workload=invalid_workload,
            k=3,
            nprobe=2
        )

    search_engine.search.assert_not_called()


@pytest.mark.parametrize("invalid_query_vectors", [
    [0.1, 0.2, 0.3],
    np.array([0.1, 0.2, 0.3]),
    np.zeros((2, 3, 4), dtype=np.float32),
])
def test_invalid_query_pool_structure(invalid_query_vectors):
    search_engine = Mock()
    search_engine.ivf_index.dimension = 3
    generator = WorkloadGenerator(num_queries=5, seed=42)

    with pytest.raises(ValueError):
        BenchmarkRunner(
            search_engine,
            generator,
            invalid_query_vectors
        )


def test_query_pool_size_mismatch():
    search_engine = Mock()
    search_engine.ivf_index.dimension = 3

    generator = WorkloadGenerator(num_queries=10, seed=42)
    query_vectors = np.zeros((5, 3), dtype=np.float32)

    with pytest.raises(ValueError):
        BenchmarkRunner(search_engine, generator, query_vectors)


def test_query_dimension_mismatch():
    search_engine = Mock()
    search_engine.ivf_index.dimension = 8

    generator = WorkloadGenerator(num_queries=5, seed=42)
    query_vectors = np.zeros((5, 3), dtype=np.float32)

    with pytest.raises(ValueError):
        BenchmarkRunner(search_engine, generator, query_vectors)



def test_runner_resets_cache_before_search(runner_environment):
    runner, search_engine, _, _ = runner_environment

    # Verify that cache reset occurs before the first search.
    events = []

    search_engine.cache_manager.reset_cache.side_effect = (
        lambda: events.append("reset")
    )

    search_engine.search.side_effect = (
        lambda *args, **kwargs: (
            events.append("search") or []
        )
    )

    runner.run(
        num_accesses=5,
        workload="uniform",
        k=3,
        nprobe=2
    )

    assert events[0] == "reset"
    assert events.count("reset") == 1
    assert events.count("search") == 5


@pytest.mark.parametrize("workload", ["uniform", "zipf"])
def test_runner_repeated_runs_use_same_queries(
    runner_environment, workload
):
    runner, search_engine, _, _ = runner_environment

    runner.run(
        num_accesses=20,
        workload=workload,
        k=3,
        nprobe=2,
        skew=1.5
    )

    first_queries = [
        call.args[0].copy()
        for call in search_engine.search.call_args_list
    ]

    search_engine.search.reset_mock()

    runner.run(
        num_accesses=20,
        workload=workload,
        k=3,
        nprobe=2,
        skew=1.5
    )

    second_queries = [
        call.args[0].copy()
        for call in search_engine.search.call_args_list
    ]

    assert len(first_queries) == len(second_queries) == 20

    for first, second in zip(first_queries, second_queries):
        assert np.array_equal(first, second)

    assert search_engine.cache_manager.reset_cache.call_count == 2
