# Cache-Aware IVF Search

**Course:** COEN 6317 — Cloud Vector Databases for AI  
**Team:** CacheCraft  
**Project:** Evaluating Cache Replacement Strategies for Vector Search

## 1. Project Overview

This project investigates the performance of cache replacement strategies for IVF-based vector search under limited memory capacity.

The system will use FAISS for IVF indexing, Redis for in-memory caching, and disk-based storage for posting lists.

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
| Metrics | Cache Hit Rate, Query Latency, Throughput (QPS), Storage Accesses |

## 3. Project Structure

```text
coen6317-cache-aware-ivf/
├── src/             # Core system implementation
├── tests/           # Functional and correctness tests
├── prototypes/      # Proof-of-concept validation scripts
├── experiments/     # Performance evaluation scripts
├── data/            # Datasets and posting lists
├── results/         # Experimental results
├── docs/            # Project documentation and timeline
├── requirements.txt
└── README.md
```

## 4. Development Environment

- Python 3.12
- FAISS
- NumPy
- Redis Server
- redis-py
- pytest
- scipy
- pandas
- matplotlib

### Setup

Create and activate a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Start Redis on macOS (Homebrew):

```bash
brew services start redis
redis-cli ping
```

Expected Redis response: `PONG`.

## 5. Implementation Progress

### Environment and Feasibility Validation

- [x] Initialize project structure and Git repository.
- [x] Configure Python virtual environment.
- [x] Install project dependencies.
- [x] Configure Redis Server.
- [x] Validate FAISS IVF index construction and search.
- [x] Extract and inspect IVF posting lists.
- [x] Validate posting list storage and retrieval.
- [x] Validate all posting lists.
- [x] Validate Redis cache hit and miss behavior.

### Core Implementation

- [x] Implement dataset loading and validation.
- [x] Implement FAISS IVF indexing and cluster selection.
- [x] Implement disk-based posting list storage.
- [x] Implement Redis Cache Manager.
- [x] Implement LRU, LFU, and Random cache replacement policies.
- [x] Implement end-to-end cache-aware IVF search.
- [x] Implement Uniform and Zipf workload generation.
- [x] Implement BenchmarkRunner core execution logic.
- [x] Implement four-argument benchmark CLI.
- [x] Implement dataset-specific configuration management.
- [x] Build and validate the development IVF index.
- [x] Generate development posting lists on local disk.
- [x] Complete Redis cache capacity initialization.
- [x] Complete end-to-end benchmark integration.
- [x] Implement performance metrics and structured result export.
- [x] Validate all 24 experimental configurations using the development dataset.
- [x] Generate eight performance comparison plots for the development dataset.
- [ ] Run experiments on five official datasets.

## 6. Project Timeline

See `docs/PROJECT_TIMELINE.md`.

**Internal Completion Deadline:** November 26, 2026  
**Final Report and Presentation:** December 3, 2026

## 7. Notes

The scripts in `prototypes/` are preliminary feasibility checks. They are not the final system implementation.

The core system will be developed separately in `src/`.

Large datasets, generated posting lists, and temporary experiment outputs are excluded from Git tracking by default.