
import io
from pathlib import Path

import numpy as np
import redis

# Configuration
cluster_id = 0
# Specify the disk location of the validated posting list.
# .npz is a file format provided by NumPy that allows multiple NumPy arrays to be stored in a single file.
# A single .npz file can store a complete posting list, including both vector IDs and vector data.
file_path = Path(f"data/posting_lists/validated_cluster_{cluster_id}.npz")
# Define a Redis key to identify the selected posting list.
cache_key = f"cachecraft:poc:cluster:{cluster_id}"
# Initialize a Redis client for the local Redis server.
client = redis.Redis(host="localhost", port=6379)

assert client.ping(), "Redis connection failed"
assert file_path.exists(), f"Posting list file not found: {file_path}"


def load_posting_list():
    """Retrieve a posting list from Redis or disk."""
    cached_data = client.get(cache_key)

    if cached_data is not None:
        source = "CACHE HIT"
        data = cached_data
    else:
        # Record a cache miss.
        source = "CACHE MISS"
        # Read the posting list file as binary data from disk.
        data = file_path.read_bytes()
        # Store the binary data in the Redis cache.
        client.set(cache_key, data)

    # Wrap the binary data in an in-memory file-like object
    # and load the NumPy arrays without accessing the disk again.
    with np.load(io.BytesIO(data), allow_pickle=False) as loaded:
        # Extract independent copies of vector IDs and vector data.
        ids = loaded["ids"].copy()
        vectors = loaded["vectors"].copy()

    return source, ids, vectors


try:
    # Start with an empty cache entry
    client.delete(cache_key)

    # First access: should read from disk
    source1, ids1, vectors1 = load_posting_list()
    print("First access:", source1)

    # Second access: should read from Redis
    source2, ids2, vectors2 = load_posting_list()
    print("Second access:", source2)

    # Validate retrieved data
    ids_match = np.array_equal(ids1, ids2)
    vectors_match = np.array_equal(vectors1, vectors2)

    print("IDs identical:", ids_match)
    print("Vectors identical:", vectors_match)
    print("Loaded vector shape:", vectors2.shape)

    assert source1 == "CACHE MISS"
    assert source2 == "CACHE HIT"
    assert ids_match and vectors_match

    print("Redis posting list cache validation: PASS")

finally:
    # Clean up the temporary cache entry
    client.delete(cache_key)
