import numpy as np
from scipy.spatial.distance import sqeuclidean

class CacheAwareSearch:
    def __init__(self, ivf_index, posting_list_storage, cache_manager):
        self.ivf_index = ivf_index
        self.posting_list_storage = posting_list_storage
        self.cache_manager = cache_manager
        # Performance metrics counters.
        self.cache_hits = 0
        self.cache_misses = 0
        self.disk_accesses = 0

    def search(self, query, k: int, nprobe: int):
        """Search for the k nearest neighbors."""

        # Step 1: Validate search parameters.
        if k <= 0:
            raise ValueError("k should be positive value.")
        if nprobe < 1 or nprobe >self.ivf_index.nlist:
            raise ValueError("nprobe should be within the range of [1, nlist]")
        if not isinstance(query, np.ndarray) or query.ndim != 1:
            raise ValueError("Query must be a one-dimensional NumPy array.")

        # Step 2: Normalize query shape and dtype.
        query_batch = query.reshape(1, -1).astype(np.float32)
        if query_batch.shape[1] != self.ivf_index.dimension:
            raise ValueError(
                "Query dimension does not match IVF Index dimension."
            )

        # Step 3: Select the nearest IVF clusters.
        _, cluster_ids = self.ivf_index.select_clusters(query_batch, nprobe)

        # Step 4: Load posting lists through cache/disk.
        vectors_lists = []
        for cluster_id in cluster_ids[0]:
            cluster_id = int(cluster_id)
            posting_list = self.cache_manager.get(cluster_id)
            if posting_list is None:
                self.cache_misses += 1 # Cache Missing counter

                vector_ids, vectors = self.posting_list_storage.load_posting_list(cluster_id)

                self.disk_accesses += 1 # Disk Access counter
                try:
                    self.cache_manager.put(cluster_id, vector_ids, vectors)
                except MemoryError:
                    # The posting list cannot fit into the cache.
                    # Search should continue using disk-loaded vectors.
                    pass
            else:
                self.cache_hits += 1 # Cache Hit counter
                vector_ids, vectors = posting_list

            vectors_lists.append([vector_ids, vectors])

        # Step 5: Compute squared L2 distances.
        squared_L2_distances = []
        # For squared L2 distance calculation.
        normalized_query = query_batch[0]
        for vector_ids, vectors in vectors_lists:
            for vector_id, vector in zip(vector_ids, vectors):
                squared_L2_distance = sqeuclidean(normalized_query, vector)
                squared_L2_distances.append({"id": int(vector_id), "distance": float(squared_L2_distance)})

        # Step 6: Return top-k results.
        # Tie-breaking: If distances are equal, sort by Vector ID in ascending order.
        sorted_results = sorted(
            squared_L2_distances,
            key=lambda item: (item["distance"], item["id"])
        )
        return sorted_results[:k]