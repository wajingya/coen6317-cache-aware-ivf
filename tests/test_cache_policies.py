
import random

import numpy as np
import pytest
import redis

from src.cache_manager import (
    CacheManager,
    SIZES_KEY,
    USED_KEY,
    LRU_KEY,
    LRU_SEQUENCE_KEY,
    LFU_KEY,
)


TEST_DB = 15


@pytest.fixture
def make_cache():
    client = redis.Redis(host="localhost", port=6379, db=TEST_DB)

    def cleanup():
        # Only delete keys belonging to this project.
        keys = list(client.scan_iter(match="ivf:*"))
        if keys:
            client.delete(*keys)

    cleanup()

    def factory(policy="LRU", capacity_bytes=10_000, random_seed=42):
        return CacheManager(
            host="localhost",
            port=6379,
            db=TEST_DB,
            capacity_bytes=capacity_bytes,
            policy=policy,
            random_seed=random_seed,
        )

    yield factory

    cleanup()


def posting_list(cluster_id, count=4):
    ids = np.arange(
        cluster_id * 100,
        cluster_id * 100 + count,
        dtype=np.int64,
    )
    vectors = np.full((count, 8), cluster_id, dtype=np.float32)
    return ids, vectors


def payload_size(cache, cluster_id=1, count=4):
    ids, vectors = posting_list(cluster_id, count)
    return len(cache.serialize_posting_list(ids, vectors))


def insert(cache, cluster_id, count=4):
    ids, vectors = posting_list(cluster_id, count)
    cache.put(cluster_id, ids, vectors)


def assert_consistent(cache):
    sizes = cache.client.hgetall(SIZES_KEY)
    used = int(cache.client.get(USED_KEY) or 0)

    actual_total = sum(int(value) for value in sizes.values())
    assert used == actual_total
    assert used <= cache.capacity_bytes

    for cluster_id, size in sizes.items():
        payload = cache.client.get(f"ivf:cluster:{cluster_id.decode()}")
        assert payload is not None
        assert len(payload) == int(size)

    if cache.policy == "LRU":
        members = set(cache.client.zrange(LRU_KEY, 0, -1))
        assert members == set(sizes.keys())

    if cache.policy == "LFU":
        members = set(cache.client.zrange(LFU_KEY, 0, -1))
        assert members == set(sizes.keys())


def test_lru_evicts_least_recently_used(make_cache):
    probe = make_cache()
    size = payload_size(probe)
    cache = make_cache("LRU", 3 * size)

    for cid in (10, 20, 30):
        insert(cache, cid)

    assert cache.get(10) is not None
    insert(cache, 40)

    assert cache.get(20) is None
    assert cache.get(10) is not None
    assert cache.get(30) is not None
    assert cache.get(40) is not None
    assert_consistent(cache)


def test_lfu_evicts_least_frequently_used(make_cache):
    probe = make_cache()
    size = payload_size(probe)
    cache = make_cache("LFU", 3 * size)

    for cid in (10, 20, 30):
        insert(cache, cid)

    cache.get(10)
    cache.get(10)
    cache.get(20)

    insert(cache, 40)

    assert cache.get(30) is None
    assert cache.get(10) is not None
    assert cache.get(20) is not None
    assert cache.get(40) is not None
    assert_consistent(cache)


def test_random_reproducibility(make_cache):
    cache = make_cache("Random", random_seed=42)

    for cid in (10, 20, 30, 40):
        insert(cache, cid)

    expected = random.Random(42).choice([10, 20, 30, 40])
    assert cache.select_victim() == expected
    assert_consistent(cache)


def test_automatic_eviction(make_cache):
    probe = make_cache()
    size = payload_size(probe)
    cache = make_cache("LRU", 2 * size)

    insert(cache, 10)
    insert(cache, 20)
    insert(cache, 30)

    assert cache.get(10) is None
    assert cache.get(20) is not None
    assert cache.get(30) is not None
    assert_consistent(cache)


def test_multiple_evictions(make_cache):
    probe = make_cache()
    small = payload_size(probe, count=4)
    large = payload_size(probe, count=12)
    cache = make_cache("LRU", 3 * small)

    for cid in (10, 20, 30):
        insert(cache, cid)

    insert(cache, 40, count=12)

    assert cache.get(10) is None
    assert cache.get(20) is None
    assert cache.get(40) is not None
    assert_consistent(cache)


def test_overwrite_preserves_target(make_cache):
    probe = make_cache()
    small = payload_size(probe, count=4)
    large = payload_size(probe, count=8)
    cache = make_cache("LRU", 2 * small)

    insert(cache, 10)
    insert(cache, 20)
    insert(cache, 10, count=8)

    assert cache.get(10) is not None
    assert cache.get(20) is None
    assert int(cache.client.hget(SIZES_KEY, "10")) == large
    assert_consistent(cache)


def test_oversized_posting_list(make_cache):
    probe = make_cache()
    size = payload_size(probe)
    cache = make_cache("LRU", size - 1)

    with pytest.raises(MemoryError):
        insert(cache, 10)

    assert cache.client.hget(SIZES_KEY, "10") is None
    assert_consistent(cache)


@pytest.mark.parametrize("policy", ["LRU", "LFU", "Random"])
def test_metadata_consistency_after_eviction(make_cache, policy):
    probe = make_cache()
    size = payload_size(probe)
    cache = make_cache(policy, 2 * size)

    for cid in (10, 20, 30, 40):
        insert(cache, cid)
        assert_consistent(cache)


def test_lfu_overwrite_preserves_frequency(make_cache):
    cache = make_cache(policy="LFU", capacity_bytes=10000)

    insert(cache, 10)

    # New insertion initializes frequency to 1.
    assert cache.client.zscore(LFU_KEY, "10") == 1.0

    # Cache hits increment frequency.
    cache.get(10)
    cache.get(10)

    assert cache.client.zscore(LFU_KEY, "10") == 3.0

    # Overwrite the existing posting list.
    insert(cache, 10, count=8)

    # Overwriting must not count as an additional access.
    assert cache.client.zscore(LFU_KEY, "10") == 3.0

    # Verify that the new payload was actually stored.
    result = cache.get(10)
    assert result is not None
    assert len(result[0]) == 8

    # The GET above should increment frequency.
    assert cache.client.zscore(LFU_KEY, "10") == 4.0

    assert_consistent(cache)


def test_policy_isolation_after_reset(make_cache):
    # Experiment 1: LRU
    lru_cache = make_cache(policy="LRU")
    insert(lru_cache, 10)
    insert(lru_cache, 20)

    assert lru_cache.client.zcard(LRU_KEY) == 2
    assert lru_cache.client.hlen(SIZES_KEY) == 2

    # Reset only project-owned Redis keys.
    keys = list(lru_cache.client.scan_iter(match="ivf:*"))
    if keys:
        lru_cache.client.delete(*keys)

    # Verify complete reset.
    assert list(lru_cache.client.scan_iter(match="ivf:*")) == []

    # Experiment 2: LFU
    lfu_cache = make_cache(policy="LFU")

    assert lfu_cache.client.hlen(SIZES_KEY) == 0
    assert lfu_cache.client.get(USED_KEY) is None
    assert lfu_cache.client.zcard(LRU_KEY) == 0
    assert lfu_cache.client.zcard(LFU_KEY) == 0
    assert lfu_cache.client.get(LRU_SEQUENCE_KEY) is None

    insert(lfu_cache, 30)

    assert lfu_cache.client.zscore(LFU_KEY, "30") == 1.0
    assert lfu_cache.client.zcard(LRU_KEY) == 0
    assert lfu_cache.client.hlen(SIZES_KEY) == 1

    assert_consistent(lfu_cache)


def test_random_state_resets_with_new_manager(make_cache):
    first = make_cache(policy="Random", random_seed=42)

    for cid in (10, 20, 30, 40):
        insert(first, cid)

    first_choices = [first.select_victim() for _ in range(5)]

    # Clear project-owned keys before starting another experiment.
    keys = list(first.client.scan_iter(match="ivf:*"))
    if keys:
        first.client.delete(*keys)

    second = make_cache(policy="Random", random_seed=42)

    for cid in (10, 20, 30, 40):
        insert(second, cid)

    second_choices = [second.select_victim() for _ in range(5)]

    assert first_choices == second_choices
    assert_consistent(second)



def test_reset_clears_project_keys_only(make_cache):
    cache = make_cache(policy="LRU")
    cache.client.set("unrelated:test:key", "keep")

    try:
        insert(cache, 10)
        insert(cache, 20)

        assert list(cache.client.scan_iter(match="ivf:*"))

        cache.reset_cache()

        assert list(cache.client.scan_iter(match="ivf:*")) == []
        assert cache.client.get("unrelated:test:key") == b"keep"

        # Verify that the cache remains usable after reset.
        insert(cache, 30)
        assert cache.get(30) is not None
        assert_consistent(cache)
    finally:
        cache.client.delete("unrelated:test:key")


def test_reset_is_idempotent(make_cache):
    cache = make_cache(policy="LFU")

    insert(cache, 10)

    cache.reset_cache()
    cache.reset_cache()

    assert list(cache.client.scan_iter(match="ivf:*")) == []

    insert(cache, 20)

    assert cache.client.zscore(LFU_KEY, "20") == 1.0
    assert_consistent(cache)


def test_reset_restores_random_sequence(make_cache):
    cache = make_cache(policy="Random", random_seed=42)

    for cid in (10, 20, 30, 40):
        insert(cache, cid)

    first_choices = [cache.select_victim() for _ in range(5)]

    cache.reset_cache()

    for cid in (10, 20, 30, 40):
        insert(cache, cid)

    second_choices = [cache.select_victim() for _ in range(5)]

    assert first_choices == second_choices
    assert_consistent(cache)
