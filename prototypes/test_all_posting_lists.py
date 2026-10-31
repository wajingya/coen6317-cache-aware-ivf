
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

# Step 2: Prepare external storage
storage_dir = Path("data/posting_lists")
storage_dir.mkdir(parents=True, exist_ok=True)

total_vectors_checked = 0
all_valid = True
all_ids = []

# Step 3: Validate every posting list
for cluster_id in range(index.nlist):
    list_size = index.invlists.list_size(cluster_id)

    if list_size == 0:
        vector_ids = np.empty(0, dtype=np.int64)
        cluster_vectors = np.empty((0, dimension), dtype=np.float32)
    else:
        vector_ids = faiss.rev_swig_ptr(
            index.invlists.get_ids(cluster_id),
            list_size
        ).copy()

        raw_codes = faiss.rev_swig_ptr(
            index.invlists.get_codes(cluster_id),
            list_size * index.code_size
        ).copy()

        cluster_vectors = raw_codes.view(np.float32).reshape(
            -1, dimension
        ).copy()

    # Step 4: Save to disk
    file_path = storage_dir / f"validated_cluster_{cluster_id}.npz"

    np.savez(
        file_path,
        ids=vector_ids,
        vectors=cluster_vectors
    )

    # Step 5: Load from disk
    with np.load(file_path) as loaded:
        loaded_ids = loaded["ids"]
        loaded_vectors = loaded["vectors"]

    # Step 6: Check data integrity
    ids_match = np.array_equal(vector_ids, loaded_ids)
    vectors_match = np.array_equal(cluster_vectors, loaded_vectors)

    original_vectors = vectors[loaded_ids]
    original_match = np.array_equal(original_vectors, loaded_vectors)

    cluster_valid = ids_match and vectors_match and original_match

    if not cluster_valid:
        all_valid = False

    total_vectors_checked += len(loaded_ids)
    all_ids.extend(loaded_ids.tolist())

    status = "PASS" if cluster_valid else "FAIL"
    print(f"Cluster {cluster_id}: {status} ({list_size} vectors)")

# Step 7: Check all vector IDs are present exactly once
unique_ids = len(set(all_ids)) == num_vectors
complete_ids = set(all_ids) == set(range(num_vectors))

all_valid = (
    all_valid
    and total_vectors_checked == num_vectors
    and unique_ids
    and complete_ids
)

print("\nValidation Summary:")
print("Total clusters checked:", index.nlist)
print("Total vectors checked:", total_vectors_checked)
print("All vector IDs accounted for:", unique_ids and complete_ids)
print("All posting lists validated:", all_valid)

assert all_valid, "Posting list validation failed"
