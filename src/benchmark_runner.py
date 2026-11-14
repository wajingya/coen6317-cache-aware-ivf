import numpy as np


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

        # Step 3: Execute Search
        search_results = []

        # Cache Reset
        self.search_engine.cache_manager.reset_cache()

        for query_id in query_access_sequence:
            query = self.query_vectors[int(query_id)]

            search_result = self.search_engine.search(
                query,
                k=k,
                nprobe=nprobe
            )

            search_results.append(search_result)

        return search_results