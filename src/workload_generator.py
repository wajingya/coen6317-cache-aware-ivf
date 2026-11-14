import numpy as np


class WorkloadGenerator:
    def __init__(self, num_queries: int, seed: int = 42):
        if num_queries <= 0:
            raise ValueError("num_queries should be larger than 0.")
        self.num_queries = num_queries
        self.random_seed = seed
        self.rng = np.random.default_rng(seed)

    def generate_uniform(self, num_accesses: int):
        """Uniform Workload Generator"""
        if num_accesses <= 0:
            raise ValueError("num_accesses should be larger than 0.")

        # Return a one-dimensional NumPy array.
        # The minimum query ID is 0 (inclusive).
        # The maximum query ID is num_queries - 1 (inclusive).
        # Generate a total of num_accesses query IDs.
        query_access_sequence = self.rng.integers(
            low=0,
            high=self.num_queries,
            size=num_accesses
        )

        return query_access_sequence
        

    def generate_zipf(self, num_accesses: int, skew: float = 1.0):
        """Zipf Workload Generator"""
        if num_accesses <= 0:
            raise ValueError("num_accesses should be larger than 0.")
        if skew <= 0 or not np.isfinite(skew):
            raise ValueError("skew must be a positive finite number.")

        # Assign ranks from 1 (most popular) to num_queries (least popular).
        ranked_array = np.arange(1, self.num_queries + 1)

        # Calculate Zipf weights, where higher skew favors higher-ranked queries.
        weights = 1.0 / (ranked_array ** skew)

        # Normalize the weights into probabilities that sum to 1.
        probabilities = weights / np.sum(weights)

        # Sample query IDs according to their Zipf probabilities.
        query_access_sequence = self.rng.choice(
            a=self.num_queries,
            size=num_accesses,
            replace=True,
            p=probabilities
        )

        return query_access_sequence

    def reset(self):
        """Reset the random generator to its initial seed."""
        self.rng = np.random.default_rng(self.random_seed)

