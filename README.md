# Cache-Aware IVF Search

**Course:** COEN 6317 — Cloud Vector Databases for AI  
**Team:** CacheCraft  
**Project:** Evaluating Cache Replacement Strategies for Vector Search

## 1. Project Overview

This project investigates the performance of cache replacement strategies for IVF-based vector search under limited memory capacity.

The system uses FAISS for IVF indexing, Redis for in-memory caching, and disk-based storage for posting lists.

The project compares three cache replacement policies:

- Least Recently Used (LRU)
- Least Frequently Used (LFU)
- Random Replacement

## 2. Experimental Configuration

| Component | Configuration |
|---|---|
| Vector Index | FAISS IVF |
| Cache System | Redis |
| Backing Storage | Disk |
| Cache Policies | LRU, LFU, Random |
| Cache Capacities | 10%, 20%, 40%, 80% |
| Workloads | Uniform, Zipf |
| Datasets | SIFT, GIST, Deep, GloVe, Cohere |
| Metrics | Cache Hit Rate, Average Latency, P95/P99 Latency, Throughput (QPS), Disk Accesses, Recall@10 |


## 3. Project Structure

```text
coen6317-cache-aware-ivf/
├── src/                              # Core system implementation
│   ├── benchmark_runner.py           # Executes query workloads and collects performance metrics
│   ├── cache_aware_search.py         # Performs IVF search with cache-aware posting list retrieval
│   ├── cache_manager.py              # Manages Redis caching and LRU, LFU, and Random replacement
│   ├── dataset_loader.py             # Loads and validates vector datasets
│   ├── ivf_index.py                  # Builds, loads, and queries FAISS IVF indexes
│   ├── posting_list_storage.py       # Stores and retrieves disk-backed IVF posting lists
│   └── workload_generator.py         # Generates Uniform and Zipf query workloads
│
├── experiments/                      # Experimental evaluation and data preparation
│   ├── convert_cohere.py             # Converts Cohere embeddings into the required data format
│   ├── convert_dataset.py            # Converts supported datasets into NumPy-compatible formats
│   ├── dataset_configs.py            # Defines dataset paths and benchmark configurations
│   ├── evaluate_recall.py            # Evaluates Recall@k against ground-truth neighbors
│   ├── generate_ground_truth.py      # Generates exact nearest-neighbor ground truth
│   ├── plot_results.py               # Generates performance comparison plots from benchmark CSVs
│   ├── run_all_benchmarks.sh         # Runs all 120 formal benchmark configurations
│   ├── run_benchmark.py              # Executes an individual benchmark configuration
│   └── sample_dataset.py             # Creates dataset subsets for experiments
│
├── data/                             # Local datasets and index storage (not tracked by Git)
│   ├── ground_truth/                 # Ground-truth neighbors for Recall@k evaluation
│   ├── indexes/                      # Generated FAISS IVF indexes
│   ├── posting_lists/                # Disk-backed IVF posting lists
│   ├── processed/                    # Preprocessed vectors and queries
│   └── raw/                          # Original downloaded datasets
│
├── results/                          # Experimental outputs
│   ├── sift/                         # SIFT formal benchmark results and plots
│   ├── gist/                         # GIST formal benchmark results and plots
│   ├── deep/                         # Deep formal benchmark results and plots
│   ├── glove/                        # GloVe formal benchmark results and plots
│   ├── cohere/                       # Cohere formal benchmark results and plots
│   ├── smoke_tests/                  # Preliminary functional benchmark results
│   ├── pilot_runs/                   # Pilot experiments for configuration validation
│   └── dev/                          # Development-stage benchmark results
│
├── tests/                            # Functional and correctness tests
├── prototypes/                       # Proof-of-concept validation scripts
├── docs/                             # Project documentation
├── requirements.txt                  # Python dependencies
└── README.md                         # Project overview and reproduction instructions
```

**Note:** Large datasets, generated indexes, and posting lists are stored locally and are not included in the GitHub repository. The five dataset-specific directories under `results/` contain the formal experimental outputs, while `smoke_tests/`, `pilot_runs/`, and `dev/` are used for preliminary validation and development. Some generated or intermediate results may also be excluded from Git tracking.


## 4. Development Environment

The project is developed in Python and uses FAISS for IVF-based vector indexing, Redis for posting-list caching, and NumPy for numerical computation.

### 4.1 Runtime Environment

- **Programming Language:** Python 3.12
- **Development Platform:** macOS (Apple Silicon)
- **Vector Indexing:** FAISS (CPU)
- **Cache Backend:** Redis Server
- **Testing Framework:** pytest

### 4.2 Python Dependencies

The main Python dependencies are:

| Package | Version | Purpose |
|---|---|---|
| faiss-cpu | 1.15.1 | IVF index construction and vector search |
| numpy | 2.5.4 | Vector representation and numerical operations |
| redis | 8.1.0 | Python client for Redis cache operations |
| scipy | 1.18.1 | Scientific computing utilities |
| pandas | 3.1.1 | Benchmark result processing and analysis |
| matplotlib | 3.11.2 | Experimental result visualization |
| pyarrow | 26.0.1 | Columnar data format support |
| pytest | 9.2.0 | Automated testing |

Additional dependencies and their exact versions are specified in `requirements.txt`.

### 4.3 External Services

**Redis Server** is required to run the cache-aware search system. The Redis Python package provides the client interface but does not install or start the Redis Server itself.

The installation and setup procedures are described in the following section.


## 5. Installation and Experiment Reproduction

All commands below should be executed from the project root directory.

### 5.1 Environment Setup

Create and activate a Python 3.12 virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Install Redis Server using Homebrew (if it is not already installed):

```bash
brew install redis
```

Start Redis Server and verify the connection:

```bash
brew services start redis
redis-cli ping
```

**Expected Result:**

```text
PONG
```

### 5.2 Dataset Preparation

The experiments use five vector dataset families selected from the approved dataset list provided in the course project description: SIFT, GIST, Deep, GloVe, and Cohere.

The original datasets are not included in this repository because of their size. They must be downloaded and preprocessed before running the benchmarks.

#### 5.2.1 Dataset Sources

| Dataset | Source | Dataset Used |
|---|---|---|
| SIFT | [TEXMEX / ANN Benchmark Datasets](http://corpus-texmex.irisa.fr/) | ANN_SIFT1M |
| GIST | [TEXMEX / ANN Benchmark Datasets](http://corpus-texmex.irisa.fr/) | ANN_GIST1M |
| Deep | [ANN Benchmark Collections](https://www.cse.cuhk.edu.hk/systems/hash/gqr/datasets.html) | Deep1M |
| GloVe | [CUHK Benchmark Dataset Collection](https://www.cse.cuhk.edu.hk/systems/hash/gqr/datasets.html) | GloVe1.2M |
| Cohere | [Cohere Wikipedia Embeddings](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3) | Cohere subset (approximately 99K vectors) |

#### 5.2.2 Dataset Preprocessing

#### 5.2.2.1 SIFT1M Dataset Preparation

SIFT1M contains 1,000,000 base vectors with 128 dimensions. The dataset also provides query vectors and official ground-truth nearest neighbors.

**Step 1 — Download the dataset**

Create the directory if necessary:

```bash
mkdir -p data/raw/sift
```

Open the [TEXMEX ANN Benchmark Datasets](http://corpus-texmex.irisa.fr/) and select **ANN_SIFT1M** (`sift.tar.gz`, approximately 161 MB).

Download the SIFT1M dataset archive (`sift.tar.gz`) from the source above and place it in the above folder:

```text
data/raw/sift/sift.tar.gz
```

**Step 2 — Extract the dataset**

From the project root directory, run:

```bash
tar -xzf data/raw/sift/sift.tar.gz -C data/raw/sift/
```

The extracted files should include:

```text
data/raw/sift/sift/
├── sift_base.fvecs
├── sift_query.fvecs
├── sift_learn.fvecs
└── sift_groundtruth.ivecs
```

**Step 3 — Convert and Verify Base and Query Vectors**

Convert the original `.fvecs` files into NumPy arrays:

```bash
python -m experiments.convert_dataset \
  --input data/raw/sift/sift/sift_base.fvecs \
  --output data/processed/sift_vectors.npy

python -m experiments.convert_dataset \
  --input data/raw/sift/sift/sift_query.fvecs \
  --output data/processed/sift_queries.npy
```

**Expected Output:**

```text
data/processed/
├── sift_vectors.npy
└── sift_queries.npy
```

Verify the dimensions of the converted arrays:

```bash
python - <<'PY'
import numpy as np

base = np.load("data/processed/sift_vectors.npy")
queries = np.load("data/processed/sift_queries.npy")

print("Base vectors:", base.shape)
print("Query vectors:", queries.shape)
PY
```

**Expected Result:**

```text
Base vectors: (1000000, 128)
Query vectors: (10000, 128)
```

**Step 4 — Prepare ground truth**

SIFT1M provides official ground-truth nearest neighbors in:

```text
data/raw/sift/sift/sift_groundtruth.ivecs
```

No additional ground-truth generation is required. The benchmark reads this file directly to evaluate Recall@10.

**Step 5 — IVF Index and Posting List Generation**

The FAISS IVF index and disk-backed posting lists are automatically generated during the first benchmark execution if they do not already exist. No additional preparation commands are required.

The generated files are stored at:

```text
data/indexes/sift.index
data/posting_lists/sift/
```

Subsequent benchmark executions reuse the existing index and posting lists.


---


#### 5.2.2.2 GIST100K Dataset Preparation

The experiments use a subset of 100,000 base vectors sampled from the original GIST1M dataset. Each vector has 960 dimensions. The original 1,000 query vectors are retained.

To reduce local disk usage, the base vectors are sampled directly from the compressed archive without extracting the complete GIST1M base dataset.

**Step 1 — Download the Dataset**

Create the raw data directory:

```bash
mkdir -p data/raw/gist
```

Open the [TEXMEX ANN Benchmark Datasets](http://corpus-texmex.irisa.fr/) and select **ANN_GIST1M** (`gist.tar.gz`, approximately 2.6 GB).

Download the GIST1M dataset archive (`gist.tar.gz`) from the source above and place it in the above folder:

```text
data/raw/gist/gist.tar.gz
```

**Step 2 — Sample 100,000 Base Vectors**

The original GIST1M dataset contains 1,000,000 base vectors. For this experiment, 100,000 vectors are selected using reproducible random sampling without replacement.

Run:

```bash
python -m experiments.sample_dataset \
  --archive data/raw/gist/gist.tar.gz \
  --member gist/gist_base.fvecs \
  --output data/processed/gist_vectors.npy \
  --sample-size 100000 \
  --seed 42
```

The script reads the compressed archive directly and saves both the sampled vectors and their original row indices.

**Expected Output:**

```text
data/processed/
├── gist_vectors.npy
└── gist_vectors_indices.npy
```

The index file records the original positions of the sampled vectors in GIST1M for reproducibility.

**Step 3 — Extract and Convert Query Vectors**

Extract only the query vector file from the original archive:

```bash
tar -xzf data/raw/gist/gist.tar.gz \
  -C data/raw/gist \
  gist/gist_query.fvecs
```

Convert the extracted `.fvecs` file to NumPy format:

```bash
python -m experiments.convert_dataset \
  --input data/raw/gist/gist/gist_query.fvecs \
  --output data/processed/gist_queries.npy
```

**Expected Output:**

```text
data/processed/gist_queries.npy
```

Verify the processed arrays:

```bash
python - <<'PY'
import numpy as np

base = np.load("data/processed/gist_vectors.npy")
queries = np.load("data/processed/gist_queries.npy")
indices = np.load("data/processed/gist_vectors_indices.npy")

print("Base vectors:", base.shape)
print("Query vectors:", queries.shape)
print("Sample indices:", indices.shape)
PY
```

**Expected Result:**

```text
Base vectors: (100000, 960)
Query vectors: (1000, 960)
Sample indices: (100000,)
```

**Step 4 — Generate Ground Truth**

Since the experiments use a sampled subset of GIST1M, the official ground-truth neighbors for the full dataset are not directly applicable.

Generate exact Top-10 nearest neighbors using FAISS `IndexFlatL2`:

```bash
python -m experiments.generate_ground_truth --dataset gist
```

The script computes exact squared Euclidean-distance nearest neighbors between the 1,000 query vectors and the sampled 100,000 base vectors.

**Expected Output:**

```text
data/ground_truth/gist_ground_truth.npy
```

Verify the generated ground truth:

```bash
python - <<'PY'
import numpy as np

gt = np.load("data/ground_truth/gist_ground_truth.npy")
print("Ground truth:", gt.shape)
PY
```

**Expected Result:**

```text
Ground truth: (1000, 10)
```

**Step 5 — IVF Index and Posting List Generation**

The FAISS IVF index and disk-backed posting lists are automatically generated during the first benchmark execution if they do not already exist. No additional preparation commands are required.

The GIST configuration uses `nlist=100`, `nprobe=10`, and `k=10`.

The generated files are stored at:

```text
data/indexes/gist.index
data/posting_lists/gist/
```

Subsequent benchmark executions reuse the existing index and posting lists.


---

#### 5.2.2.3 Deep1M Dataset Preparation

The experiments use the Deep1M dataset, containing 1,000,000 base vectors and 1,000 query vectors, each with 256 dimensions.

**Step 1 — Download the Dataset**

Download the Deep1M dataset archive (`deep1M.tar.gz`) from the [ANN Benchmark Dataset Collection](https://www.cse.cuhk.edu.hk/systems/hash/gqr/datasets.html), as referenced in the course project description.

Create the raw data directory:

```bash
mkdir -p data/raw/deep
```

Place the downloaded archive at:

```text
data/raw/deep/deep1M.tar.gz
```

**Step 2 — Extract the Dataset**

Extract the Base Vectors, Query Vectors, and official Ground Truth:

```bash
tar -xzf data/raw/deep/deep1M.tar.gz \
  -C data/raw/deep \
  deep1M/deep1M_base.fvecs \
  deep1M/deep1M_query.fvecs \
  deep1M/deep1M_groundtruth.ivecs
```

**Expected Output:**

```text
data/raw/deep/deep1M/
├── deep1M_base.fvecs
├── deep1M_query.fvecs
└── deep1M_groundtruth.ivecs
```

The archive also contains additional files, including training vectors and `.lshbox` files, which are not required by the current benchmark.

**Step 3 — Convert and Verify Base and Query Vectors**

Convert the original `.fvecs` files into NumPy arrays:

```bash
python -m experiments.convert_dataset \
  --input data/raw/deep/deep1M/deep1M_base.fvecs \
  --output data/processed/deep_vectors.npy

python -m experiments.convert_dataset \
  --input data/raw/deep/deep1M/deep1M_query.fvecs \
  --output data/processed/deep_queries.npy
```

**Expected Output:**

```text
data/processed/
├── deep_vectors.npy
└── deep_queries.npy
```

Verify the converted arrays:

```bash
python - <<'PY'
import numpy as np

base = np.load("data/processed/deep_vectors.npy", mmap_mode="r")
queries = np.load("data/processed/deep_queries.npy", mmap_mode="r")

print("Base vectors:", base.shape, base.dtype)
print("Query vectors:", queries.shape, queries.dtype)
PY
```

**Expected Result:**

```text
Base vectors: (1000000, 256) float32
Query vectors: (1000, 256) float32
```

**Step 4 — Prepare Ground Truth**

Deep1M provides official ground-truth nearest neighbors at:

```text
data/raw/deep/deep1M/deep1M_groundtruth.ivecs
```

No additional ground-truth generation is required. The benchmark reads this file directly to evaluate Recall@10.

**Step 5 — IVF Index and Posting List Generation**

The FAISS IVF index and disk-backed posting lists are automatically generated during the first benchmark execution if they do not already exist. No additional preparation commands are required.

The Deep1M configuration uses `nlist=1000`, `nprobe=10`, and `k=10`.

The generated files are stored at:

```text
data/indexes/deep.index
data/posting_lists/deep/
```

Subsequent benchmark executions reuse the existing index and posting lists.

---

#### 5.2.2.4 GloVe1.2M Dataset Preparation

The experiments use the GloVe1.2M benchmark dataset, containing 1,193,514 base vectors and 1,000 query vectors, each with 200 dimensions.

The dataset is obtained from the CUHK Benchmark Dataset Collection in `.fvecs` format, rather than from the original Stanford GloVe text embeddings.

**Step 1 — Download the Dataset**

Open the [CUHK Benchmark Dataset Collection](https://www.cse.cuhk.edu.hk/systems/hash/gqr/datasets.html).

Under the **FVECS** dataset table, download `glove1.2m`.

Create the raw data directory:

```bash
mkdir -p data/raw/glove
```

Place the downloaded archive at:

```text
data/raw/glove/glove1.2m.tar.gz
```

**Step 2 — Extract the Dataset**

Extract the Base and Query Vectors:

```bash
tar -xzf data/raw/glove/glove1.2m.tar.gz \
  -C data/raw/glove
```

**Expected Output:**

```text
data/raw/glove/glove1.2m/
├── glove1.2m_base.fvecs
└── glove1.2m_query.fvecs
```

**Step 3 — Convert and Verify Base and Query Vectors**

Convert the original `.fvecs` files into NumPy arrays:

```bash
python -m experiments.convert_dataset \
  --input data/raw/glove/glove1.2m/glove1.2m_base.fvecs \
  --output data/processed/glove_vectors.npy

python -m experiments.convert_dataset \
  --input data/raw/glove/glove1.2m/glove1.2m_query.fvecs \
  --output data/processed/glove_queries.npy
```

**Expected Output:**

```text
data/processed/
├── glove_vectors.npy
└── glove_queries.npy
```

Verify the processed arrays:

```bash
python - <<'PY'
import numpy as np

base = np.load("data/processed/glove_vectors.npy", mmap_mode="r")
queries = np.load("data/processed/glove_queries.npy", mmap_mode="r")

print("Base vectors:", base.shape, base.dtype)
print("Query vectors:", queries.shape, queries.dtype)
PY
```

**Expected Result:**

```text
Base vectors: (1193514, 200) float32
Query vectors: (1000, 200) float32
```

**Step 4 — Generate Ground Truth**

The downloaded GloVe1.2M archive does not include ground-truth nearest neighbors. Therefore, exact Top-10 ground truth must be generated using FAISS `IndexFlatL2`.

Run:

```bash
python -m experiments.generate_ground_truth --dataset glove
```

**Expected Output:**

```text
data/ground_truth/glove_ground_truth.npy
```

Verify the generated ground truth:

```bash
python - <<'PY'
import numpy as np

gt = np.load("data/ground_truth/glove_ground_truth.npy", mmap_mode="r")
print("Ground truth:", gt.shape, gt.dtype)
PY
```

**Expected Result:**

```text
Ground truth: (1000, 10) int64
```

**Step 5 — IVF Index and Posting List Generation**

The FAISS IVF index and disk-backed posting lists are automatically generated during the first benchmark execution if they do not already exist. No additional preparation commands are required.

The GloVe configuration uses `nlist=1000`, `nprobe=10`, and `k=10`.

The generated files are stored at:

```text
data/indexes/glove.index
data/posting_lists/glove/
```

Subsequent benchmark executions reuse the existing index and posting lists.


---


#### 5.2.2.5 Cohere Dataset Preparation

The experiments use a subset of the Cohere Wikipedia multilingual embeddings dataset hosted on Hugging Face.

To limit storage and computational requirements, only the first English-language Parquet shard (`en/0000.parquet`) is used. This shard contains 100,000 embedding records with 1,024 dimensions.

The records are split into 99,000 base vectors and 1,000 query vectors using a fixed random seed.

**Step 1 — Download the Dataset**

Open the [Cohere Wikipedia Embeddings dataset](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3).

Navigate to **Files and versions → en → 0000.parquet**, and download only this Parquet shard.

Create the raw data directory:

```bash
mkdir -p data/raw/cohere
```

Place the downloaded file at:

```text
data/raw/cohere/0000.parquet
```

The complete multilingual dataset is not required for reproducing these experiments.


**Step 2 — Inspect the Parquet Dataset**

The Parquet file contains Wikipedia metadata and a column named `emb`, which stores the embedding vectors.

Inspect the dataset metadata and schema:

```bash
python - <<'PY'
import pyarrow.parquet as pq

parquet = pq.ParquetFile("data/raw/cohere/0000.parquet")

print("Number of rows:", parquet.metadata.num_rows)
print("Schema:")
print(parquet.schema_arrow)
PY
```

**Expected Result:**

The file contains 100,000 rows, and the schema includes the `emb` column.

The embedding vectors have 1,024 dimensions.

**Step 3 — Convert, Split, and Verify the Dataset**

Use the Cohere conversion script to extract the embedding vectors and split them into separate base and query sets:

```bash
python -m experiments.convert_cohere \
  --input data/raw/cohere/0000.parquet \
  --output-dir data/processed \
  --num-queries 1000 \
  --seed 42
```

The conversion script:

- Reads only the `emb` column in batches of 1,000 records.
- Converts the embeddings into `float32` NumPy arrays.
- Validates vector dimensions and checks for NaN or infinite values.
- Uses a reproducible random permutation with Seed 42 to select 1,000 query vectors.
- Assigns the remaining 99,000 vectors to the base dataset, ensuring the two sets contain no overlapping source records.
- Saves the vectors and their original row indices.

In summary, 1,000 embeddings are assigned to the query set, while the remaining 99,000 embeddings are assigned to the base set.

**Expected Output:**

```text
data/processed/
├── cohere_vectors.npy
├── cohere_queries.npy
├── cohere_base_indices.npy
└── cohere_query_indices.npy
```

Verify the output files and confirm that the base and query sets do not overlap:

```bash
python - <<'PY'
import numpy as np

directory = "data/processed"

for name in [
    "cohere_vectors.npy",
    "cohere_queries.npy",
    "cohere_base_indices.npy",
    "cohere_query_indices.npy",
]:
    arr = np.load(f"{directory}/{name}", mmap_mode="r")
    print(f"{name}: {arr.shape}, {arr.dtype}")

base_indices = np.load(f"{directory}/cohere_base_indices.npy")
query_indices = np.load(f"{directory}/cohere_query_indices.npy")

print("Overlap:", len(np.intersect1d(base_indices, query_indices)))
PY
```

**Expected Result:**

```text
cohere_vectors.npy: (99000, 1024), float32
cohere_queries.npy: (1000, 1024), float32
cohere_base_indices.npy: (99000,), int64
cohere_query_indices.npy: (1000,), int64
Overlap: 0
```

**Step 4 — Generate Ground Truth**

The selected Cohere Parquet shard does not provide ground-truth nearest-neighbor IDs for the custom base/query split.

Generate exact Top-10 nearest neighbors using FAISS `IndexFlatL2`:

```bash
python -m experiments.generate_ground_truth --dataset cohere
```

**Expected Output:**

```text
data/ground_truth/cohere_ground_truth.npy
```

Verify the generated ground truth:

```bash
python - <<'PY'
import numpy as np

gt = np.load("data/ground_truth/cohere_ground_truth.npy", mmap_mode="r")
print("Ground truth:", gt.shape, gt.dtype)
PY
```

**Expected Result:**

```text
Ground truth: (1000, 10) int64
```

**Step 5 — IVF Index and Posting List Generation**

The FAISS IVF index and disk-backed posting lists are automatically generated during the first benchmark execution if they do not already exist. No additional preparation commands are required.

The Cohere configuration uses `nlist=100`, `nprobe=10`, and `k=10`.

The generated files are stored at:

```text
data/indexes/cohere.index
data/posting_lists/cohere/
```

Subsequent benchmark executions reuse the existing index and posting lists.

**Dataset Scope and Limitations**

This experiment uses only one English-language Parquet shard from the larger multilingual Cohere Wikipedia dataset. Therefore, the results characterize this selected subset and should not be interpreted as representative of the entire multilingual dataset.

--------

### 5.3 Benchmark Execution

**Prerequisites**

Before running the benchmarks, ensure that:

- The Python virtual environment is activated and all dependencies are installed (Section 5.1).
- Redis Server is running (`redis-cli ping` should return `PONG`).
- All required dataset files have been prepared (Section 5.2).

**Execution Notes**

- Run all commands from the project root directory.
- Missing FAISS IVF indexes and posting lists are automatically generated during the first benchmark execution and reused in subsequent runs.
- Benchmark results are appended to dataset-specific CSV files. Back up existing results before rerunning experiments.

Two execution modes are available: **Single Benchmark Execution** for an individual configuration and **Full Benchmark Execution** for reproducing the complete experimental suite.


#### 5.3.1 Single Benchmark Execution

To run an individual benchmark configuration, specify the dataset, cache replacement policy, cache capacity ratio, and query workload.

**Example:**

```bash
python -m experiments.run_benchmark \
  --dataset gist \
  --policy LFU \
  --cache-ratio 0.2 \
  --workload uniform
```

This example evaluates the LFU replacement policy on the GIST100K dataset, using a cache capacity of 20% and a Uniform query workload.

**Supported Options:**

| Parameter | Available Values |
|---|---|
| `--dataset` | `dev`, `sift`, `gist`, `deep`, `glove`, `cohere` |
| `--policy` | `LRU`, `LFU`, `Random` |
| `--cache-ratio` | `0.1`, `0.2`, `0.4`, `0.8` |
| `--workload` | `uniform`, `zipf` |

The benchmark records cache hit rate, average query latency, P95/P99 latency, throughput (QPS), disk accesses, and Recall@10.

**Expected Output:**

The results are appended to the dataset-specific CSV file. For example:

```text
results/gist/csv/benchmark_results.csv
```

#### 5.3.2 Full Benchmark Execution

To reproduce the complete experimental evaluation used in the final report, run:

```bash
bash experiments/run_all_benchmarks.sh
```

The script executes every combination of:

- 5 datasets: SIFT, GIST, Deep, GloVe, Cohere
- 3 cache replacement policies: LRU, LFU, Random
- 4 cache ratios: 10%, 20%, 40%, 80%
- 2 query workloads: Uniform, Zipf

This produces a total of **120 benchmark configurations**, with 24 configurations per dataset.

Each configuration executes 1,000 query accesses using a fixed random seed of 42. The IVF search uses `k=10` and `nprobe=10`.

**Expected Output:**

```text
results/
├── sift/csv/benchmark_results.csv
├── gist/csv/benchmark_results.csv
├── deep/csv/benchmark_results.csv
├── glove/csv/benchmark_results.csv
└── cohere/csv/benchmark_results.csv
```

Each CSV file contains 24 benchmark records when starting from an empty results file.

**Important:** The benchmark runner appends results to existing CSV files rather than overwriting them. To obtain a clean 120-configuration result set, ensure the corresponding benchmark CSV files are absent or backed up before running the full suite. Do not delete existing experimental results without preserving a backup.

--------

### 5.4 Result Visualization

The plotting script reads the benchmark CSV files and generates performance comparison plots for the three cache replacement policies.

**Single Dataset Visualization**

Generate plots for one dataset:

```bash
python -m experiments.plot_results --dataset gist
```

**Full Visualization**

Generate plots for all five datasets:

```bash
for dataset in sift gist deep glove cohere; do
    python -m experiments.plot_results --dataset "$dataset"
done
```

**Generated Plots**

Each dataset produces 14 plots: seven evaluation metrics under two query workloads (Uniform and Zipf).

| Plot Filename | Evaluation Metric | Description |
|---|---|---|
| `{workload}_cache_hit_rate.png` | Cache Hit Rate | Fraction of posting-list accesses served by the cache |
| `{workload}_avg_latency_ms.png` | Average Query Latency | Average query execution time in milliseconds |
| `{workload}_p95_latency_ms.png` | P95 Query Latency | 95th percentile of query execution times |
| `{workload}_p99_latency_ms.png` | P99 Query Latency | 99th percentile of query execution times |
| `{workload}_qps.png` | Throughput (QPS) | Number of queries processed per second |
| `{workload}_disk_accesses.png` | Disk Accesses | Number of posting-list loads from disk |
| `{workload}_mean_recall_at_k.png` | Mean Recall@10 | Average proportion of exact Top-10 neighbors retrieved |

Replace `{workload}` with `uniform` or `zipf`.

**Plot Interpretation**

- **X-axis:** Cache Capacity Ratio (10%, 20%, 40%, 80%).
- **Y-axis:** The corresponding evaluation metric.
- **Comparison:** Each plot contains three curves representing LRU, LFU, and Random replacement policies.

**Expected Output**

The plots are saved under the dataset-specific `plots/` directory. For example:

```text
results/gist/plots/
├── uniform_cache_hit_rate.png
├── uniform_avg_latency_ms.png
├── uniform_p95_latency_ms.png
├── uniform_p99_latency_ms.png
├── uniform_qps.png
├── uniform_disk_accesses.png
├── uniform_mean_recall_at_k.png
├── zipf_cache_hit_rate.png
├── zipf_avg_latency_ms.png
├── zipf_p95_latency_ms.png
├── zipf_p99_latency_ms.png
├── zipf_qps.png
├── zipf_disk_accesses.png
└── zipf_mean_recall_at_k.png
```

A complete visualization run produces **70 plots across five datasets**, with 14 plots per dataset.

### 5.5 Experiment Cleanup

After completing the experiments, stop Redis Server if it is no longer needed:

```bash
brew services stop redis
```

Deactivate the Python virtual environment:

```bash
deactivate
```

Generated benchmark results and plots remain in the `results/` directory unless explicitly removed.