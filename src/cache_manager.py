import redis
import io
import numpy as np

class CacheManager:
    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        capacity_bytes: int = 10 * 1024 * 1024
    ):
        """Initialize the redis client to build the cache interface"""
        if type(capacity_bytes) is not int or capacity_bytes <= 0:
            raise ValueError("capacity_bytes should be a positive integer.")

        self.capacity_bytes = capacity_bytes
        self.client = redis.Redis(
            host=host,
            port = port,
            db=db
        )
            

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
        return vector_ids, vectors

    def put(self, cluster_id: int, vector_ids, vectors) -> None:
        """Stored the serialized posting list into Redis"""
        index_key = f"ivf:cluster:{cluster_id}"
        sizes_key = "ivf:metadata:sizes"
        used_key = "ivf:metadata:used_bytes"

        serialized_data = self.serialize_posting_list(
             vector_ids=vector_ids, vectors=vectors)

        new_size = len(serialized_data)

        # Use pipeline to keep Atomicity, and use transaction model to protect all three actions 
        # will execute continuously.
        # Use Optimistic Concurrency Control to avoid multi CacheManager write Posting list to Redis
        # at same time.
        with self.client.pipeline(transaction=True) as pipe:
            while True:
                try:
                    # Step 1: Watch metadata keys
                    pipe.watch(sizes_key, used_key)

                    # Step 2: Read current metadata
                    old_size = pipe.hget(sizes_key, str(cluster_id))
                    
                    if old_size is None:
                        old_size = 0

                    used_bytes = pipe.get(used_key)

                    if used_bytes is None:
                        used_bytes = 0

                    # Step 3: Calculate projected usage
                    size_delta = new_size - int(old_size)
                    required_usage = int(used_bytes) + size_delta

                    # Step 4: Check capacity
                    if required_usage > self.capacity_bytes:
                        raise MemoryError("The newly added serialized posting list exceeds the cache capacity.")

                    # Step 5: Begin transaction
                    pipe.multi()

                    # Step 6: Queue Redis updates
                    # Update the corresponding cluster size record
                    pipe.hset(sizes_key, str(cluster_id), new_size)

                    # Update the total used_bytes
                    pipe.incrby(used_key, size_delta)

                    # Update the serialized vector record
                    pipe.set(index_key, serialized_data)

                    # Step 7: Commit transaction, submit and execute the commands
                    pipe.execute()

                    break

                except redis.WatchError:
                    # Another client modified watched metadata.
                    # Retry with fresh values.
                    continue

    def evict(self, cluster_id: int) -> None:
        """Remove a cached posting list and update Redis metadata."""
        index_key = f"ivf:cluster:{cluster_id}"
        sizes_key = "ivf:metadata:sizes"
        used_key = "ivf:metadata:used_bytes"

        with self.client.pipeline(transaction=True) as pipe:
            while True:
                try:
                    # Step 1: WATCH three keys
                    pipe.watch(index_key, sizes_key, used_key)

                    # Step 2: Check whether payload exists
                    payload_exists = pipe.exists(index_key)
                    victim_cache_size = pipe.hget(sizes_key, str(cluster_id))

                    # Step 3: Handle missing victim
                    if not payload_exists and victim_cache_size is None:
                        return

                    if not payload_exists or victim_cache_size is None:
                        raise RuntimeError(
                            "Cache payload and size metadata are inconsistent."
                        )

                    # Step 4: Convert victim size to int
                    victim_size = int(victim_cache_size)
                    used_bytes = pipe.get(used_key)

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
                    pipe.hdel(sizes_key, str(cluster_id)) # HDEL size metadata
                    pipe.incrby(used_key, -int(victim_cache_size)) # INCRBY used_bytes (-victim_size)

                    # Step 7: EXEC and break
                    pipe.execute()
                    break
                except redis.WatchError:
                    # Retry if another client modifies the watched keys. 
                    continue
