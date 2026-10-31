import faiss
import numpy as np

# Step 1: Generate sample vectors
dimension = 32
num_vectors = 1000
num_clusters = 10

rng = np.random.default_rng(42)
vectors = rng.random((num_vectors, dimension), dtype=np.float32)

# Step 2: Create IVF index
quantizer = faiss.IndexFlatL2(dimension)

index = faiss.IndexIVFFlat(
    quantizer,
    dimension,
    num_clusters,
    faiss.METRIC_L2
)

# Step 3: Train and populate the index
index.train(vectors)
index.add(vectors)

# Step 4: Query the index
index.nprobe = 3

distances, indices = index.search(vectors[:1], k=5)

print("Index trained:", index.is_trained)
print("Total vectors:", index.ntotal)
print("Number of clusters:", index.nlist)
print("Search result IDs:", indices[0])
print("Search distances:", distances[0])

# Step 5: Inspect IVF posting lists
inverted_lists = index.invlists

print("\nIVF Posting Lists:")

total_entries = 0

for cluster_id in range(index.nlist):
    list_size = inverted_lists.list_size(cluster_id)

    vector_ids = faiss.rev_swig_ptr(
        inverted_lists.get_ids(cluster_id),
        list_size
    ).copy()

    print(f"Cluster {cluster_id}: {list_size} vectors")
    print(f"Vector IDs: {vector_ids[:10]}")

    total_entries += list_size

print("\nTotal entries across posting lists:", total_entries)