"""
# Objective:
# Verify that both vector IDs and vector data from a selected
# IVF posting list can be extracted, saved to disk, and loaded
# without data loss.
# Validate the extracted vectors against the original dataset.
"""

import faiss
import numpy as np
from pathlib import Path

# Step 1: Build a small IVF index
dimension = 32
num_vectors = 1000
num_clusters = 10

rng = np.random.default_rng(42)
vectors = rng.random((num_vectors, dimension), dtype=np.float32)

quantizer = faiss.IndexFlatL2(dimension)
index = faiss.IndexIVFFlat(quantizer, dimension, num_clusters)
index.train(vectors)
index.add(vectors)

# Step 2: Extract vector IDs and vector data

# Select the first posting list and obtain its vector count.
cluster_id = 0
list_size = index.invlists.list_size(cluster_id)

# Extract vector IDs from the selected posting list
# and create an independent NumPy array.
vector_ids = faiss.rev_swig_ptr(
    index.invlists.get_ids(cluster_id),
    list_size
).copy()

# Extract the raw vector data from the selected posting list.
# code_size represents the number of bytes per encoded vector.
vector_data = faiss.rev_swig_ptr(
    index.invlists.get_codes(cluster_id),
    list_size * index.code_size
).copy()

# Step 3: Convert raw bytes into float32 vectors
# -1 represents Automatically Infer the Dimension
cluster_vectors = vector_data.view(np.float32).reshape(-1, dimension)

# Step 4: Save both IDs and vectors
storage_dir = Path("data/posting_lists")
storage_dir.mkdir(parents=True, exist_ok=True)

file_path = storage_dir / f"full_cluster_{cluster_id}.npz"

np.savez(
    file_path,
    ids=vector_ids,
    vectors=cluster_vectors
)

# Step 5: Load from disk
with np.load(file_path) as loaded:
    loaded_ids = loaded["ids"]
    loaded_vectors = loaded["vectors"]

# Step 6: Validate
print("Cluster ID:", cluster_id)
print("Original list size:", list_size)
print("Loaded IDs:", len(loaded_ids))
print("Loaded vector shape:", loaded_vectors.shape)
print("IDs identical:", np.array_equal(vector_ids, loaded_ids))
print("Vectors identical:", np.array_equal(cluster_vectors, loaded_vectors))
print("Saved file:", file_path)

# Step 7: Compare extracted vectors with original dataset
original_vectors = vectors[loaded_ids]

print("\nOriginal Vector Validation:")
print("Original vector shape:", original_vectors.shape)
print(
    "Extracted vectors match original:",
    np.array_equal(original_vectors, loaded_vectors)
)