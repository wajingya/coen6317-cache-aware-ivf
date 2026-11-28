import faiss
import numpy as np
from pathlib import Path

# Step 1: Build a small IVF index
dimension = 32
num_vectors = 1000
num_clusters = 10

# Initialize a random number generator with a fixed seed to ensure reproducibility.
rng = np.random.default_rng(42)
# Generate synthetic vectors with the specified number and dimensionality, using 32-bit floating-point values.
vectors = rng.random((num_vectors, dimension), dtype=np.float32)

# Create a coarse quantizer for centroid search using squared Euclidean distance.
quantizer = faiss.IndexFlatL2(dimension)
# Initialize an empty IVFFlat index with the specified
# quantizer, vector dimensionality, and number of clusters.
index = faiss.IndexIVFFlat(quantizer, dimension, num_clusters)

# Train the IVF index to learn cluster centroids.
index.train(vectors)
# Assign vectors to their nearest centroids and store
# the uncompressed vectors in the corresponding posting lists.
index.add(vectors)

# Step 2: Extract a posting list
cluster_id = 0
list_size = index.invlists.list_size(cluster_id)

vector_ids = faiss.rev_swig_ptr(
    index.invlists.get_ids(cluster_id),
    list_size
).copy()

# Step 3: Save to disk
storage_dir = Path("data/posting_lists")
storage_dir.mkdir(parents=True, exist_ok=True)

file_path = storage_dir / f"cluster_{cluster_id}.npy"
np.save(file_path, vector_ids)

# Step 4: Load from disk
loaded_ids = np.load(file_path)

# Step 5: Validate
print("Cluster ID:", cluster_id)
print("Original list size:", len(vector_ids))
print("Loaded list size:", len(loaded_ids))
print("Data identical:", np.array_equal(vector_ids, loaded_ids))
print("Saved file:", file_path)