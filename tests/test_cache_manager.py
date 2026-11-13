
from src.cache_manager import CacheManager
import numpy as np
import pytest

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

def test_redis_connection():
    cache = CacheManager()

    assert cache.client is not None
    assert cache.ping() is True


def test_posting_list_serialization():
    cache = CacheManager()

    vector_ids = np.array([3, 7, 9], dtype=np.int64)
    vectors = np.array(
        [[0.1, 0.2], [0.5, 0.8], [0.3, 0.6]],
        dtype=np.float32
    )

    serialized_data = cache.serialize_posting_list(
        vector_ids, vectors
    )

    assert isinstance(serialized_data, bytes)
    assert len(serialized_data) > 0

    restored_ids, restored_vectors = (
        cache.deserialize_posting_list(serialized_data)
    )

    np.testing.assert_array_equal(restored_ids, vector_ids)
    np.testing.assert_array_equal(restored_vectors, vectors)

    assert restored_ids.dtype == np.int64
    assert restored_vectors.dtype == np.float32
    assert restored_ids.shape == (3,)
    assert restored_vectors.shape == (3, 2)


def test_empty_posting_list_serialization():
    cache = CacheManager()

    vector_ids = np.empty(0, dtype=np.int64)
    vectors = np.empty((0, 128), dtype=np.float32)

    serialized_data = cache.serialize_posting_list(
        vector_ids, vectors
    )

    restored_ids, restored_vectors = (
        cache.deserialize_posting_list(serialized_data)
    )

    np.testing.assert_array_equal(restored_ids, vector_ids)
    np.testing.assert_array_equal(restored_vectors, vectors)

    assert restored_ids.shape == (0,)
    assert restored_vectors.shape == (0, 128)
    assert restored_ids.dtype == np.int64
    assert restored_vectors.dtype == np.float32


def test_redis_cache_hit_and_miss():
    cache = CacheManager()
    cluster_id = 987654
    key = f"ivf:cluster:{cluster_id}"

    vector_ids = np.array([3, 7, 9], dtype=np.int64)
    vectors = np.array(
        [[0.1, 0.2], [0.5, 0.8], [0.3, 0.6]],
        dtype=np.float32
    )

    try:
        # Ensure this test starts with a Cache Miss
        cache.client.delete(key)

        assert cache.get(cluster_id) is None

        # Store the Posting List in Redis
        cache.put(cluster_id, vector_ids, vectors)

        # Verify Cache Hit
        result = cache.get(cluster_id)
        assert result is not None

        loaded_ids, loaded_vectors = result

        np.testing.assert_array_equal(loaded_ids, vector_ids)
        np.testing.assert_array_equal(loaded_vectors, vectors)

        # Verify Redis stores binary data
        raw_data = cache.client.get(key)
        assert isinstance(raw_data, bytes)
        assert len(raw_data) > 0

    finally:
        cache.client.delete(key)


def test_redis_cache_overwrite():
    cache = CacheManager()
    cluster_id = 987655
    key = f"ivf:cluster:{cluster_id}"

    original_ids = np.array([1, 2], dtype=np.int64)
    original_vectors = np.array(
        [[1.0, 2.0], [3.0, 4.0]],
        dtype=np.float32
    )

    updated_ids = np.array([5], dtype=np.int64)
    updated_vectors = np.array(
        [[5.0, 6.0]],
        dtype=np.float32
    )

    try:
        cache.put(cluster_id, original_ids, original_vectors)
        cache.put(cluster_id, updated_ids, updated_vectors)

        loaded_ids, loaded_vectors = cache.get(cluster_id)

        np.testing.assert_array_equal(loaded_ids, updated_ids)
        np.testing.assert_array_equal(
            loaded_vectors, updated_vectors
        )

    finally:
        cache.client.delete(key)


def test_payload_size_tracking():
    cache = CacheManager(db=15)

    cluster_id = 987656
    payload_key = f"ivf:cluster:{cluster_id}"
    sizes_key = "ivf:metadata:sizes"
    used_key = "ivf:metadata:used_bytes"

    # Require a clean test namespace.
    assert cache.client.exists(payload_key) == 0
    assert cache.client.exists(sizes_key) == 0
    assert cache.client.exists(used_key) == 0

    ids = np.array([1, 2], dtype=np.int64)
    vectors = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    try:
        # First insertion
        cache.put(cluster_id, ids, vectors)

        size1 = len(cache.serialize_posting_list(ids, vectors))

        assert int(cache.client.hget(sizes_key, str(cluster_id))) == size1
        assert int(cache.client.get(used_key)) == size1

        # Overwrite with a larger posting list
        new_ids = np.array([1, 2, 3], dtype=np.int64)
        new_vectors = np.array(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            dtype=np.float32
        )

        cache.put(cluster_id, new_ids, new_vectors)

        size2 = len(cache.serialize_posting_list(new_ids, new_vectors))

        assert int(cache.client.hget(sizes_key, str(cluster_id))) == size2
        assert int(cache.client.get(used_key)) == size2

        # Repeat same insertion: total must not increase
        cache.put(cluster_id, new_ids, new_vectors)

        assert int(cache.client.get(used_key)) == size2

        # Check actual stored payload
        raw_data = cache.client.get(payload_key)
        assert len(raw_data) == size2

    finally:
        cache.client.delete(payload_key, used_key)
        cache.client.hdel(sizes_key, str(cluster_id))

def test_cache_capacity_initialization():
    cache = CacheManager(capacity_bytes=1024)

    assert cache.capacity_bytes == 1024


@pytest.mark.parametrize(
    "invalid_capacity",
    [0, -1, 1.5, "1024", True, None]
)
def test_invalid_cache_capacity(invalid_capacity):
    with pytest.raises(ValueError):
        CacheManager(capacity_bytes=invalid_capacity)

def test_cache_capacity_boundaries():
    cache = CacheManager(db=15, capacity_bytes=1024)

    cluster_id = 987657
    payload_key = f"ivf:cluster:{cluster_id}"
    sizes_key = "ivf:metadata:sizes"
    used_key = "ivf:metadata:used_bytes"

    assert cache.client.exists(payload_key) == 0
    assert cache.client.exists(sizes_key) == 0
    assert cache.client.exists(used_key) == 0

    ids = np.array([1, 2], dtype=np.int64)
    vectors = np.array(
        [[1.0, 2.0], [3.0, 4.0]],
        dtype=np.float32
    )

    payload_size = len(cache.serialize_posting_list(ids, vectors))

    try:
        # Case 1: Capacity larger than payload
        cache.capacity_bytes = payload_size + 100
        cache.put(cluster_id, ids, vectors)

        assert int(cache.client.get(used_key)) == payload_size

        # Case 2: Capacity exactly equals payload
        cache.capacity_bytes = payload_size
        cache.put(cluster_id, ids, vectors)

        assert int(cache.client.get(used_key)) == payload_size

    finally:
        cache.client.delete(payload_key, used_key)
        cache.client.hdel(sizes_key, str(cluster_id))


def test_cache_rejects_oversized_posting_list():
    cache = CacheManager(db=15, capacity_bytes=1)

    cluster_id = 987658
    payload_key = f"ivf:cluster:{cluster_id}"
    sizes_key = "ivf:metadata:sizes"
    used_key = "ivf:metadata:used_bytes"

    assert cache.client.exists(payload_key) == 0
    assert cache.client.exists(sizes_key) == 0
    assert cache.client.exists(used_key) == 0

    ids = np.array([1], dtype=np.int64)
    vectors = np.array([[1.0, 2.0]], dtype=np.float32)

    try:
        with pytest.raises(MemoryError):
            cache.put(cluster_id, ids, vectors)

        assert cache.client.get(payload_key) is None
        assert cache.client.hget(sizes_key, str(cluster_id)) is None
        assert cache.client.get(used_key) is None

    finally:
        cache.client.delete(payload_key, used_key)
        cache.client.hdel(sizes_key, str(cluster_id))


def test_cache_capacity_overwrite():
    cache = CacheManager(db=15)

    cluster_id = 987659
    payload_key = f"ivf:cluster:{cluster_id}"
    sizes_key = "ivf:metadata:sizes"
    used_key = "ivf:metadata:used_bytes"

    assert cache.client.exists(payload_key) == 0
    assert cache.client.exists(sizes_key) == 0
    assert cache.client.exists(used_key) == 0

    ids1 = np.array([1], dtype=np.int64)
    vectors1 = np.array([[1.0, 2.0]], dtype=np.float32)

    ids2 = np.array([1, 2], dtype=np.int64)
    vectors2 = np.array(
        [[1.0, 2.0], [3.0, 4.0]],
        dtype=np.float32
    )

    size1 = len(cache.serialize_posting_list(ids1, vectors1))
    size2 = len(cache.serialize_posting_list(ids2, vectors2))

    try:
        # First insertion
        cache.capacity_bytes = size2
        cache.put(cluster_id, ids1, vectors1)

        assert int(cache.client.get(used_key)) == size1

        # Overwrite with larger payload, exactly filling capacity
        cache.put(cluster_id, ids2, vectors2)

        assert int(cache.client.get(used_key)) == size2
        assert int(cache.client.hget(sizes_key, str(cluster_id))) == size2

        # Attempt an overwrite that exceeds capacity
        ids3 = np.array([1, 2, 3], dtype=np.int64)
        vectors3 = np.array(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            dtype=np.float32
        )

        with pytest.raises(MemoryError):
            cache.put(cluster_id, ids3, vectors3)

        # Failed overwrite must preserve existing data
        assert int(cache.client.get(used_key)) == size2
        assert int(cache.client.hget(sizes_key, str(cluster_id))) == size2

        stored_ids, stored_vectors = cache.get(cluster_id)
        np.testing.assert_array_equal(stored_ids, ids2)
        np.testing.assert_array_equal(stored_vectors, vectors2)

    finally:
        cache.client.delete(payload_key, used_key)
        cache.client.hdel(sizes_key, str(cluster_id))


def test_concurrent_cache_capacity():
    db = 15

    cluster_a = 987660
    cluster_b = 987661

    key_a = f"ivf:cluster:{cluster_a}"
    key_b = f"ivf:cluster:{cluster_b}"
    sizes_key = "ivf:metadata:sizes"
    used_key = "ivf:metadata:used_bytes"

    ids_a = np.array([1, 2], dtype=np.int64)
    vectors_a = np.array(
        [[1.0, 2.0], [3.0, 4.0]], dtype=np.float32
    )

    ids_b = np.array([3, 4], dtype=np.int64)
    vectors_b = np.array(
        [[5.0, 6.0], [7.0, 8.0]], dtype=np.float32
    )

    probe = CacheManager(db=db)

    size_a = len(probe.serialize_posting_list(ids_a, vectors_a))
    size_b = len(probe.serialize_posting_list(ids_b, vectors_b))

    # Enough for either payload, but not both.
    capacity = max(size_a, size_b)

    cache_a = CacheManager(db=db, capacity_bytes=capacity)
    cache_b = CacheManager(db=db, capacity_bytes=capacity)

    assert cache_a.client.exists(key_a, key_b) == 0
    assert cache_a.client.exists(sizes_key, used_key) == 0

    barrier = Barrier(2)

    def write_payload(cache, cluster_id, ids, vectors):
        barrier.wait(timeout=5)

        try:
            cache.put(cluster_id, ids, vectors)
            return "success"
        except MemoryError:
            return "capacity_rejected"

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_a = executor.submit(
                write_payload, cache_a, cluster_a, ids_a, vectors_a
            )
            future_b = executor.submit(
                write_payload, cache_b, cluster_b, ids_b, vectors_b
            )

            results = [future_a.result(), future_b.result()]

        assert results.count("success") == 1
        assert results.count("capacity_rejected") == 1

        used_bytes = int(cache_a.client.get(used_key))

        assert used_bytes <= capacity

        stored_a = cache_a.client.get(key_a)
        stored_b = cache_a.client.get(key_b)

        assert (stored_a is not None) != (stored_b is not None)

        expected_size = size_a if stored_a is not None else size_b
        assert used_bytes == expected_size

    finally:
        cache_a.client.delete(key_a, key_b, used_key)
        cache_a.client.hdel(sizes_key, str(cluster_a), str(cluster_b))


def test_cache_eviction():
    cache = CacheManager(db=15)

    cluster_id = 987662
    payload_key = f"ivf:cluster:{cluster_id}"
    sizes_key = "ivf:metadata:sizes"
    used_key = "ivf:metadata:used_bytes"

    # Ensure test keys do not already exist
    assert cache.client.exists(payload_key) == 0
    assert cache.client.exists(sizes_key, used_key) == 0

    ids = np.array([1, 2], dtype=np.int64)
    vectors = np.array(
        [[1.0, 2.0], [3.0, 4.0]],
        dtype=np.float32
    )

    try:
        # Step 1: Insert a posting list
        cache.put(cluster_id, ids, vectors)

        payload_size = len(
            cache.serialize_posting_list(ids, vectors)
        )

        assert cache.get(cluster_id) is not None
        assert int(cache.client.get(used_key)) == payload_size

        # Step 2: Evict the posting list
        cache.evict(cluster_id)

        # Step 3: Verify payload removal
        assert cache.get(cluster_id) is None

        # Step 4: Verify size metadata removal
        assert cache.client.hget(sizes_key, str(cluster_id)) is None

        # Step 5: Verify total used bytes
        assert int(cache.client.get(used_key)) == 0

    finally:
        cache.client.delete(payload_key, used_key)
        cache.client.hdel(sizes_key, str(cluster_id))


def test_repeated_cache_eviction():
    cache = CacheManager(db=15)

    cluster_id = 987663
    payload_key = f"ivf:cluster:{cluster_id}"
    sizes_key = "ivf:metadata:sizes"
    used_key = "ivf:metadata:used_bytes"

    assert cache.client.exists(payload_key, sizes_key, used_key) == 0

    ids = np.array([1, 2], dtype=np.int64)
    vectors = np.array(
        [[1.0, 2.0], [3.0, 4.0]],
        dtype=np.float32
    )

    try:
        cache.put(cluster_id, ids, vectors)

        payload_size = len(cache.serialize_posting_list(ids, vectors))
        assert int(cache.client.get(used_key)) == payload_size

        # First eviction
        cache.evict(cluster_id)
        assert int(cache.client.get(used_key)) == 0

        # Second eviction: must not subtract again
        cache.evict(cluster_id)

        assert cache.get(cluster_id) is None
        assert cache.client.hget(sizes_key, str(cluster_id)) is None
        assert int(cache.client.get(used_key)) == 0

    finally:
        cache.client.delete(payload_key, used_key)
        cache.client.hdel(sizes_key, str(cluster_id))


def test_multiple_clusters_eviction():
    cache = CacheManager(db=15)

    cluster_a = 987664
    cluster_b = 987665

    key_a = f"ivf:cluster:{cluster_a}"
    key_b = f"ivf:cluster:{cluster_b}"

    sizes_key = "ivf:metadata:sizes"
    used_key = "ivf:metadata:used_bytes"

    assert cache.client.exists(key_a, key_b, sizes_key, used_key) == 0

    ids_a = np.array([1, 2], dtype=np.int64)
    vectors_a = np.array(
        [[1.0, 2.0], [3.0, 4.0]],
        dtype=np.float32
    )

    ids_b = np.array([3, 4, 5], dtype=np.int64)
    vectors_b = np.array(
        [[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]],
        dtype=np.float32
    )

    size_a = len(cache.serialize_posting_list(ids_a, vectors_a))
    size_b = len(cache.serialize_posting_list(ids_b, vectors_b))

    try:
        # Insert two posting lists
        cache.put(cluster_a, ids_a, vectors_a)
        cache.put(cluster_b, ids_b, vectors_b)

        assert int(cache.client.get(used_key)) == size_a + size_b

        # Evict Cluster A
        cache.evict(cluster_a)

        # Cluster A must be removed
        assert cache.get(cluster_a) is None
        assert cache.client.hget(sizes_key, str(cluster_a)) is None

        # Cluster B must remain unchanged
        stored_ids, stored_vectors = cache.get(cluster_b)

        np.testing.assert_array_equal(stored_ids, ids_b)
        np.testing.assert_array_equal(stored_vectors, vectors_b)

        assert int(cache.client.hget(sizes_key, str(cluster_b))) == size_b
        assert int(cache.client.get(used_key)) == size_b

    finally:
        cache.client.delete(key_a, key_b, used_key)
        cache.client.hdel(sizes_key, str(cluster_a), str(cluster_b))


def test_eviction_missing_payload():
    cache = CacheManager(db=15)

    cluster_id = 987666
    payload_key = f"ivf:cluster:{cluster_id}"
    sizes_key = "ivf:metadata:sizes"
    used_key = "ivf:metadata:used_bytes"

    assert cache.client.exists(payload_key, sizes_key, used_key) == 0

    ids = np.array([1, 2], dtype=np.int64)
    vectors = np.array(
        [[1.0, 2.0], [3.0, 4.0]],
        dtype=np.float32
    )

    try:
        cache.put(cluster_id, ids, vectors)

        original_size = int(
            cache.client.hget(sizes_key, str(cluster_id))
        )
        original_used = int(cache.client.get(used_key))

        # Simulate an inconsistent cache state:
        # Payload is missing, but metadata still exists.
        cache.client.delete(payload_key)

        with pytest.raises(RuntimeError, match="inconsistent"):
            cache.evict(cluster_id)

        # Metadata must remain unchanged.
        assert int(
            cache.client.hget(sizes_key, str(cluster_id))
        ) == original_size

        assert int(cache.client.get(used_key)) == original_used

    finally:
        cache.client.delete(payload_key, used_key)
        cache.client.hdel(sizes_key, str(cluster_id))


def test_eviction_missing_size_metadata():
    cache = CacheManager(db=15)

    cluster_id = 987667
    payload_key = f"ivf:cluster:{cluster_id}"
    sizes_key = "ivf:metadata:sizes"
    used_key = "ivf:metadata:used_bytes"

    assert cache.client.exists(payload_key, sizes_key, used_key) == 0

    ids = np.array([1, 2], dtype=np.int64)
    vectors = np.array(
        [[1.0, 2.0], [3.0, 4.0]],
        dtype=np.float32
    )

    try:
        # Insert posting list
        cache.put(cluster_id, ids, vectors)

        original_payload = cache.client.get(payload_key)
        original_used = int(cache.client.get(used_key))

        # Fault injection: remove size metadata only
        cache.client.hdel(sizes_key, str(cluster_id))

        with pytest.raises(RuntimeError, match="inconsistent"):
            cache.evict(cluster_id)

        # Payload must remain unchanged
        assert cache.client.get(payload_key) == original_payload

        # Used bytes must remain unchanged
        assert int(cache.client.get(used_key)) == original_used

        # Missing metadata must not be recreated
        assert cache.client.hget(sizes_key, str(cluster_id)) is None

    finally:
        cache.client.delete(payload_key, used_key)
        cache.client.hdel(sizes_key, str(cluster_id))


@pytest.mark.parametrize("fault_type", ["missing", "insufficient"])
def test_eviction_invalid_used_bytes(fault_type):
    cache = CacheManager(db=15)

    cluster_id = 987668
    payload_key = f"ivf:cluster:{cluster_id}"
    sizes_key = "ivf:metadata:sizes"
    used_key = "ivf:metadata:used_bytes"

    assert cache.client.exists(payload_key, sizes_key, used_key) == 0

    ids = np.array([1, 2], dtype=np.int64)
    vectors = np.array(
        [[1.0, 2.0], [3.0, 4.0]],
        dtype=np.float32
    )

    try:
        cache.put(cluster_id, ids, vectors)

        original_payload = cache.client.get(payload_key)
        original_size = int(
            cache.client.hget(sizes_key, str(cluster_id))
        )

        # Inject invalid used_bytes metadata
        if fault_type == "missing":
            cache.client.delete(used_key)
            expected_used = None
        else:
            cache.client.set(used_key, original_size - 1)
            expected_used = str(original_size - 1).encode()

        with pytest.raises(RuntimeError):
            cache.evict(cluster_id)

        # Payload and size metadata must remain unchanged
        assert cache.client.get(payload_key) == original_payload
        assert int(
            cache.client.hget(sizes_key, str(cluster_id))
        ) == original_size

        # The injected invalid used_bytes state must remain unchanged
        assert cache.client.get(used_key) == expected_used

    finally:
        cache.client.delete(payload_key, used_key)
        cache.client.hdel(sizes_key, str(cluster_id))
