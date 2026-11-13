
import numpy as np
import pytest

from src.ivf_index import IVFIndex
from src.posting_list_storage import PostingListStorage
from src.cache_manager import CacheManager
from src.cache_aware_search import CacheAwareSearch


@pytest.fixture
def search_environment(tmp_path):
    """Build a small real IVF index, disk storage, and Redis cache."""
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(300, 8)).astype(np.float32)

    index = IVFIndex(dimension=8, nlist=6)
    index.build(vectors)

    storage = PostingListStorage(str(tmp_path / "posting_lists"))

    for cluster_id in range(index.nlist):
        ids, cluster_vectors = storage.extract_posting_list(
            index.index, cluster_id
        )
        storage.save_posting_list(cluster_id, ids, cluster_vectors)

    cache = CacheManager(
        host="localhost",
        port=6379,
        db=15,
        capacity_bytes=1_000_000,
        policy="LRU",
    )

    cache.reset_cache()

    yield index, storage, cache, vectors

    cache.reset_cache()


def test_cache_miss_populates_redis(search_environment):
    index, storage, cache, vectors = search_environment
    search = CacheAwareSearch(index, storage, cache)

    query = vectors[0]
    _, cluster_ids = index.select_clusters(query.reshape(1, -1), 2)

    for cid in cluster_ids[0]:
        assert cache.get(int(cid)) is None

    results = search.search(query, k=5, nprobe=2)

    assert len(results) == 5

    for cid in cluster_ids[0]:
        assert cache.get(int(cid)) is not None


def test_cache_hit_skips_disk(search_environment, monkeypatch):
    index, storage, cache, vectors = search_environment
    search = CacheAwareSearch(index, storage, cache)

    query = vectors[0]

    first_results = search.search(query, k=5, nprobe=2)

    def fail_if_disk_read(cluster_id):
        raise AssertionError("Disk read occurred on cache hit.")

    monkeypatch.setattr(
        storage, "load_posting_list", fail_if_disk_read
    )

    second_results = search.search(query, k=5, nprobe=2)

    assert first_results == second_results


def test_topk_matches_faiss(search_environment):
    index, storage, cache, vectors = search_environment
    search = CacheAwareSearch(index, storage, cache)

    query = vectors[10]
    k = 5
    nprobe = index.nlist

    actual = search.search(query, k=k, nprobe=nprobe)

    reference = [
        {
            "id": int(i),
            "distance": float(
                np.sum((vector - query) ** 2)
            ),
        }
        for i, vector in enumerate(vectors)
    ]

    reference.sort(key=lambda x: (x["distance"], x["id"]))

    assert [x["id"] for x in actual] == [
        x["id"] for x in reference[:k]
    ]

    assert np.allclose(
        [x["distance"] for x in actual],
        [x["distance"] for x in reference[:k]],
        rtol=1e-4,
        atol=1e-5,
    )


def test_tie_breaking(search_environment, monkeypatch):
    index, storage, cache, vectors = search_environment
    search = CacheAwareSearch(index, storage, cache)

    query = np.zeros(8, dtype=np.float32)

    monkeypatch.setattr(
        index,
        "select_clusters",
        lambda queries, nprobe: (
            np.array([[0.0]], dtype=np.float32),
            np.array([[0]], dtype=np.int64),
        ),
    )

    monkeypatch.setattr(
        storage,
        "load_posting_list",
        lambda cid: (
            np.array([30, 10, 20], dtype=np.int64),
            np.array([
                [1.0] + [0.0] * 7,
                [-1.0] + [0.0] * 7,
                [0.0, 1.0] + [0.0] * 6,
            ], dtype=np.float32),
        ),
    )

    results = search.search(query, k=3, nprobe=1)

    assert [x["id"] for x in results] == [10, 20, 30]
    assert [x["distance"] for x in results] == [1.0, 1.0, 1.0]


@pytest.mark.parametrize(
    "query,k,nprobe",
    [
        (np.zeros(8, dtype=np.float32), 0, 2),
        (np.zeros(8, dtype=np.float32), -1, 2),
        (np.zeros(8, dtype=np.float32), 5, 0),
        (np.zeros(8, dtype=np.float32), 5, 7),
        (np.zeros(4, dtype=np.float32), 5, 2),
        (np.zeros((1, 8), dtype=np.float32), 5, 2),
        ([0.0] * 8, 5, 2),
    ],
)
def test_invalid_search_parameters(
    search_environment, query, k, nprobe
):
    index, storage, cache, vectors = search_environment
    search = CacheAwareSearch(index, storage, cache)

    with pytest.raises(ValueError):
        search.search(query, k=k, nprobe=nprobe)


def test_oversized_posting_list_still_searches(
    search_environment
):
    index, storage, cache, vectors = search_environment

    # Every serialized posting list exceeds this capacity.
    tiny_cache = CacheManager(
        host="localhost",
        port=6379,
        db=15,
        capacity_bytes=1,
        policy="LRU",
    )
    tiny_cache.reset_cache()

    search = CacheAwareSearch(index, storage, tiny_cache)

    results = search.search(vectors[0], k=5, nprobe=2)

    assert len(results) == 5
    assert tiny_cache.client.hlen("ivf:metadata:sizes") == 0


def test_empty_posting_list(search_environment, monkeypatch):
    index, storage, cache, vectors = search_environment
    search = CacheAwareSearch(index, storage, cache)

    monkeypatch.setattr(
        index,
        "select_clusters",
        lambda queries, nprobe: (
            np.array([[0.0]], dtype=np.float32),
            np.array([[0]], dtype=np.int64),
        ),
    )

    monkeypatch.setattr(
        storage,
        "load_posting_list",
        lambda cid: (
            np.empty(0, dtype=np.int64),
            np.empty((0, 8), dtype=np.float32),
        ),
    )

    results = search.search(
        np.zeros(8, dtype=np.float32), k=5, nprobe=1
    )

    assert results == []


@pytest.mark.parametrize("policy", ["LRU", "LFU", "Random"])
def test_same_results_across_policies(
    search_environment, policy
):
    index, storage, cache, vectors = search_environment

    policy_cache = CacheManager(
        host="localhost",
        port=6379,
        db=15,
        capacity_bytes=1_000_000,
        policy=policy,
        random_seed=42,
    )
    policy_cache.reset_cache()

    search = CacheAwareSearch(index, storage, policy_cache)

    query = vectors[5]
    actual = search.search(query, k=5, nprobe=3)

    expected = search.search(query, k=5, nprobe=3)

    assert actual == expected



def test_cross_policy_search_consistency(search_environment):
    index, storage, cache, vectors = search_environment

    # Use a limited cache capacity to trigger eviction.
    sample_ids, sample_vectors = storage.load_posting_list(0)
    sample_size = len(
        cache.serialize_posting_list(sample_ids, sample_vectors)
    )

    capacity = 2 * sample_size

    queries = vectors[:20]
    k = 5
    nprobe = 3

    policy_results = {}

    for policy in ("LRU", "LFU", "Random"):
        policy_cache = CacheManager(
            host="localhost",
            port=6379,
            db=15,
            capacity_bytes=capacity,
            policy=policy,
            random_seed=42,
        )

        # Start each policy with a clean cache.
        policy_cache.reset_cache()

        search = CacheAwareSearch(index, storage, policy_cache)

        results = [
            search.search(query, k=k, nprobe=nprobe)
            for query in queries
        ]

        policy_results[policy] = results

    # Compare all policies against the LRU reference.
    reference = policy_results["LRU"]

    assert policy_results["LFU"] == reference
    assert policy_results["Random"] == reference
