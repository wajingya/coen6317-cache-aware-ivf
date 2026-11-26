import numpy as np
import time


VALID_WORKLOAD_TYPE = ["uniform", "zipf"]

class BenchmarkRunner:
    def __init__(self, search_engine, workload_generator, query_vectors):
        # Validate query pool structure.
        if not isinstance(query_vectors, np.ndarray) or query_vectors.ndim != 2:
            raise ValueError("query_vectors must be a two-dimensional NumPy array.")

        # Validate query pool size.
        if query_vectors.shape[0] != workload_generator.num_queries:
            raise ValueError("Query pool size does not match workload generator.")

        # Validate query vector dimension.
        if query_vectors.shape[1] != search_engine.ivf_index.dimension:
            raise ValueError("Query vector dimension does not match IVF index dimension.")
        
        self.search_engine = search_engine
        self.workload_generator = workload_generator
        self.query_vectors = query_vectors
        # Store per-query search latency in seconds.
        self.query_latencies = []
        # Store the query access sequence for recall evaluation
        self.query_access_sequence = None


    def run(self, num_accesses: int, workload: str, k: int, nprobe: int, skew: float = 1.0):
        # Step 1: Validate Workload Type
        if workload not in VALID_WORKLOAD_TYPE:
            raise ValueError("The workload type only allow 'uniform' and 'zipf' so far.")

        # Step 2: Generate the query access sequence to simulate the workload.
        # Reset the workload generator for reproducible experiments.
        self.workload_generator.reset()

        if workload == "uniform":
            query_access_sequence = self.workload_generator.generate_uniform(num_accesses)
        elif workload == "zipf":
            query_access_sequence = self.workload_generator.generate_zipf(num_accesses, skew)

        # Preserve the exact query IDs used in this benchmark run.
        self.query_access_sequence = query_access_sequence.copy()

        # Step 3: Execute Search
        search_results = [] # Record the search results
        self.query_latencies = [] # Record the latency for each query

        # Cache Reset
        self.search_engine.cache_manager.reset_cache()

        # Reset performance metrics for each benchmark run.
        self.search_engine.cache_hits = 0
        self.search_engine.cache_misses = 0
        self.search_engine.disk_accesses = 0

        for query_id in query_access_sequence:
            query = self.query_vectors[int(query_id)]

            start_time = time.perf_counter() # Set start time
            search_result = self.search_engine.search(
                query,
                k=k,
                nprobe=nprobe
            )
            end_time = time.perf_counter() # Set end time

            search_results.append(search_result)
            self.query_latencies.append(end_time - start_time) # Add to query latency

        return search_results