import redis
import io
import numpy as np
import random

SIZES_KEY = "ivf:metadata:sizes"
USED_KEY = "ivf:metadata:used_bytes"

POLICIES = {"LRU", "LFU", "Random"}

LRU_KEY = "ivf:metadata:lru"
LRU_SEQUENCE_KEY = "ivf:metadata:lru_sequence"
LFU_KEY = "ivf:metadata:lfu"


class CacheManager:
    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        capacity_bytes: int = 10 * 1024 * 1024,
        policy: str = "LRU",
        random_seed: int = 42,
    ):
        """Initialize the redis client to build the cache interface"""
        if type(capacity_bytes) is not int or capacity_bytes <= 0:
            raise ValueError("capacity_bytes should be a positive integer.")

        if policy not in POLICIES:
            raise ValueError("policy must be one of: LRU, LFU, Random. ")


        self.capacity_bytes = capacity_bytes
        self.client = redis.Redis(
            host=host,
            port = port,
            db=db
        )
        self.policy = policy
        # Use an independent random generator to avoid interference
        # from other modules and ensure reproducible eviction decisions.
        self.random_seed = random_seed
        self.rng = random.Random(random_seed)
            

    def ping(self) -> bool:
        """Check the connection to Redis"""
        response = self.client.ping()
        return response

    def serialize_posting_list(self, vector_ids, vectors) -> bytes:
        """Convert the vector_ids and vectors to Binary Bytes"""
        binary_buffer = io.BytesIO()
        np.savez(binary_buffer, vector_ids=vector_ids, vectors=vectors)

        serialized_data = binary_buffer.getvalue()

        return serialized_data

    def deserialize_posting_list(self, data: bytes):
        """Restore the Binary Bytes to NumPy Arrarys"""
        restored_data = io.BytesIO(data)

        with np.load(restored_data, allow_pickle=False) as numarray_data:
                    vector_ids = numarray_data["vector_ids"]
                    vectors = numarray_data["vectors"]

        return vector_ids, vectors

    def get(self, cluster_id: int):
        """Get Posting list according to Cluster ID from Redis"""
        index_key = f"ivf:cluster:{cluster_id}"

        serialized_data = self.client.get(index_key)

        if serialized_data is None:
            return None

        vector_ids, vectors = self.deserialize_posting_list(serialized_data)

        # if cache hit, update policy metadata
        # update the access order when policy used LRU
        # update the access frquency when policy used LFU
        self.record_access(cluster_id, is_new=False)

        return vector_ids, vectors

    def put(self, cluster_id: int, vector_ids, vectors) -> None:
        """Stored the serialized posting list into Redis"""
        index_key = f"ivf:cluster:{cluster_id}"

        serialized_data = self.serialize_posting_list(
             vector_ids=vector_ids, vectors=vectors)

        new_size = len(serialized_data)

        # Check if the new posting list size exceeds the total cache capacity
        if new_size > self.capacity_bytes:
            raise MemoryError(
                "Posting list size exceeds the total cache capacity."
            )

        while True:
            # Step 1: Read current cache metadata.
            old_size = self.client.hget(SIZES_KEY, str(cluster_id))
            is_new = old_size is None

            if old_size is None:
                old_size = 0

            # Step 2: Calculate required_usage.
            used_bytes = self.client.get(USED_KEY)
            if used_bytes is None:
                used_bytes = 0
            
            size_delta = new_size - int(old_size)
            required_usage = int(used_bytes) + size_delta

            if required_usage > self.capacity_bytes:
                # Step 3: Select and evict a victim.
                # For new insertion, it is not necessary to exclude any cluster
                # When overwriting an existing posting list,
                # exclude the target cluster from eviction candidates.
                victim_id = self.select_victim(
                    exclude_cluster_id=cluster_id if not is_new else None
                )
                self.evict(victim_id)
                continue

            # Step 4: Enough capacity is available.
            break


        # Step 5: Capacity is sufficient.
        # Use pipeline to keep Atomicity, and use transaction model to protect all three actions 
        # will execute continuously.
        # Use Optimistic Concurrency Control to avoid multi CacheManager write Posting list to Redis
        # at same time.
        with self.client.pipeline(transaction=True) as pipe:
            while True:
                try:
                    # Step 1: Watch metadata keys
                    pipe.watch(SIZES_KEY, USED_KEY)

                    # Step 5: Begin transaction
                    pipe.multi()

                    # Step 6: Queue Redis updates
                    # Update the corresponding cluster size record
                    pipe.hset(SIZES_KEY, str(cluster_id), new_size)

                    # Update the total used_bytes
                    pipe.incrby(USED_KEY, size_delta)

                    # Update the serialized vector record
                    pipe.set(index_key, serialized_data)

                    # Step 7: Commit transaction, submit and execute the commands
                    pipe.execute()

                    # Update the policy relating metadata
                    if is_new:
                        self.record_access(cluster_id, is_new=True)
                    elif self.policy == "LRU":
                        self.record_access(cluster_id, is_new=False)

                    break

                except redis.WatchError:
                    # Another client modified watched metadata.
                    # Retry with fresh values.
                    continue


    def evict(self, cluster_id: int) -> None:
        """Remove a cached posting list and update Redis metadata."""
        index_key = f"ivf:cluster:{cluster_id}"

        with self.client.pipeline(transaction=True) as pipe:
            while True:
                try:
                    # Step 1: WATCH three keys
                    pipe.watch(index_key, SIZES_KEY, USED_KEY, LRU_KEY, LFU_KEY)

                    # Step 2: Check whether payload exists
                    payload_exists = pipe.exists(index_key)
                    victim_cache_size = pipe.hget(SIZES_KEY, str(cluster_id))

                    # Step 3: Handle missing victim
                    if not payload_exists and victim_cache_size is None:
                        return

                    if not payload_exists or victim_cache_size is None:
                        raise RuntimeError(
                            "Cache payload and size metadata are inconsistent."
                        )

                    # Step 4: Convert victim size to int
                    victim_size = int(victim_cache_size)
                    used_bytes = pipe.get(USED_KEY)

                    if used_bytes is None:
                        raise RuntimeError(
                            "Cache used_bytes metadata is missing."
                        )

                    if int(used_bytes) < victim_size:
                        raise RuntimeError(
                            "Cache used_bytes metadata is inconsistent."
                        )

                    # Step 5: MULTI
                    pipe.multi()

                    # Step 6: DELETE payload
                    pipe.delete(index_key) # DELETE payload
                    pipe.hdel(SIZES_KEY, str(cluster_id)) # HDEL size metadata
                    pipe.incrby(USED_KEY, -int(victim_cache_size)) # INCRBY used_bytes (-victim_size)
                    if self.policy == 'LRU':
                        pipe.zrem(LRU_KEY, str(cluster_id))
                    if self.policy == 'LFU':
                        pipe.zrem(LFU_KEY, str(cluster_id))

                    # Step 7: EXEC and break
                    pipe.execute()
                    break
                except redis.WatchError:
                    # Retry if another client modifies the watched keys. 
                    continue


    def record_access(self, cluster_id: int, is_new: bool = False) -> None:
        if self.policy == 'LRU':
            access_order = self.client.incr(LRU_SEQUENCE_KEY)
            self.client.zadd(LRU_KEY, {str(cluster_id): access_order})

        if self.policy == 'LFU':
            if is_new:
                self.client.zadd(LFU_KEY, {str(cluster_id): 1})
            else:
                self.client.zincrby(LFU_KEY, 1, str(cluster_id))


    def select_victim(self, exclude_cluster_id: int | None = None) -> int:
        if self.policy == 'LRU':
            # Return the sorted candidates in score asending order
            # which corresponding to the least recently accessed cluster
            candidates_ids= self.client.zrange(LRU_KEY, 0, -1)

            if not candidates_ids:
                raise RuntimeError("The sorted set is empty.")

            for candidate in candidates_ids:
                victim_id = int(candidate)

                if victim_id != exclude_cluster_id:
                    return victim_id

            raise MemoryError("No eligible cluster available for eviction.")

        if self.policy == 'LFU':
            # Return the sorted candidates in frequency asending order
            # Tie-breaking: If multiple clusters have the same frequency,
            # Redis ZRANGE selects the member with the smallest
            # lexicographical order (not numerical Cluster ID order).
            candidates_ids = self.client.zrange(LFU_KEY, 0, -1)

            if not candidates_ids:
                raise RuntimeError("The sorted set is empty.")

            for candidate in candidates_ids:
                victim_id = int(candidate)

                if victim_id != exclude_cluster_id:
                    return victim_id

            raise MemoryError("No eligible cluster available for eviction.")

        if self.policy == 'Random':
            candidates_ids = self.client.hkeys(SIZES_KEY)

            if not candidates_ids:
                raise RuntimeError("No cached cluster available for Random eviction.")
            
            # Redis HKEYS does not guarantee a consistent ordering.
            # Sort cluster IDs to ensure reproducible victim selection
            # when using the same random seed and cache state.
            sorted_candidates_ids = sorted(int(cid) for cid in candidates_ids)

            eligible_ids = [
                cid for cid in sorted_candidates_ids
                if cid != exclude_cluster_id
            ]

            if not eligible_ids:
                raise MemoryError("No eligible cluster available for eviction.")

            return self.rng.choice(eligible_ids)


    def reset_cache(self) -> None:
        """Reset project cache data and policy metadata."""

        # Clean all Keys
        keys = list(self.client.scan_iter(match="ivf:*"))

        if keys:
            self.client.delete(*keys)

        # Reset the Random Genrator
        self.rng.seed(self.random_seed)