import faiss
import numpy as np

# Step 1: Generate sample vectors
dimension = 32
num_vectors = 1000
num_clusters = 10

# Create a random number generator
# Why set Random Seed as 42? Reproducibility, Pseudorandom Numbers
# Using the same random number generation algorithm and 
# the same seed allows us to reproduce the same sequence of random numbers.
rng = np.random.default_rng(42)
# Create a Numpy Arrary contains 1000 32D random vectors
vectors = rng.random((num_vectors, dimension), dtype=np.float32)

# Step 2: Create IVF index
# Create a coarse quantizer
quantizer = faiss.IndexFlatL2(dimension)
# Create the IVF index: 
# quantizer: IndexFlatL2 object, used to find the nearest cluster centroids
# faiss.METRIC_L2: Squared Euclidean Distance. Specify the distance metric used by the index.
index = faiss.IndexIVFFlat(
    quantizer,
    dimension,
    num_clusters,
    faiss.METRIC_L2
)

# Step 3: Train and populate the index
# Find the 10 cluster centroids
index.train(vectors)
# Grouped all the vectors and stored the vectors in the Posting List of corresponding cluster
index.add(vectors)

# Step 4: Query the index
index.nprobe = 3

# Execute the top-k search and receive the results
# vectors[:1]: slicing, extract the first vector as the query vector.
# distance: search the distance between the query vector to the returned nearest vector
# indices: the corresponding vector IDs for the returned nearest vector
distances, indices = index.search(vectors[:1], k=5)

print("Index trained:", index.is_trained) # Check whether the IVF index finished training
print("Total vectors:", index.ntotal) # the total vectors number contained in the index
print("Number of clusters:", index.nlist) # the total cluster number for the IVF index, should be 10
print("Search result IDs:", indices[0]) # The Top-5 vector IDs for the first query
print("Search distances:", distances[0]) # The Top-5 distance for the first query

# Step 5: Inspect IVF posting lists
inverted_lists = index.invlists

print("\nIVF Posting Lists:")

total_entries = 0

# Iterate over all 10 clusters and extract the vector ids for each cluster,
# Check and verified where these 1000 vectors being assigned.
for cluster_id in range(index.nlist):
    # Returns an FAISS inner data pointer
    list_size = inverted_lists.list_size(cluster_id)

    # When we call certain low-level FAISS interfaces from Python, 
    # they may return a pointer to a C++ memory address rather than a Python list or a NumPy array.
    # SWIG: Simplified Wrapper and Interface Generator
    # It used to convert the interface bounds between different languages
    # Enveloed the FAISS inner C++ data pointer as a Numpy Arrary View which can be accessed by Python
    vector_ids = faiss.rev_swig_ptr(
        inverted_lists.get_ids(cluster_id), # The pointer whch points to the vector IDs in the Posting List
        list_size # Check how many IDs needed to be read
    ).copy()

    print(f"Cluster {cluster_id}: {list_size} vectors")
    print(f"Vector IDs: {vector_ids[:10]}")
    # Count the total posting list in one cluster
    total_entries += list_size

print("\nTotal entries across posting lists:", total_entries)