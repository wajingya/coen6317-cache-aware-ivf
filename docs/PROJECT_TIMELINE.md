# COEN 6317 — Cache-Aware IVF Search Project Timeline

**Project:** Evaluating Cache Replacement Strategies for Vector Search  
**Team:** CacheCraft  
**Repository:** `coen6317-cache-aware-ivf`  
**Project Start Date:** October 30, 2026  
**Timeline Updated:** November 13, 2026
**Original Internal Deadline:** November 26, 2026  
**Final Report Deadline:** December 3, 2026  
**Project Presentation:** December 3, 2026

---

## 1. Project Objectives

Develop and evaluate a cache-aware IVF vector search prototype under limited memory capacity.

The project compares three cache replacement policies (LRU, LFU, and Random Replacement) under different cache capacities and query workload distributions.

### Experimental Configuration

| Component | Configuration |
|---|---|
| Programming Language | Python |
| Vector Index | FAISS IVF |
| Cache System | Redis |
| Backing Storage | Disk-based Posting Lists |
| Cache Policies | LRU, LFU, Random |
| Cache Capacities | 10%, 20%, 40%, 80% |
| Workload Distributions | Uniform, Zipf |
| Dataset Families | SIFT, GIST, Deep, GloVe, Cohere |
| Performance Metrics | Cache Hit Rate, Query Latency, Throughput (QPS), Storage Accesses |

---

## 2. Updated Development Timeline

### Phase 1 — Project Initialization and Architecture Validation

**Period:** October 30 – November 5, 2026

**Status:** Completed

#### Tasks

- [x] Create the local project workspace.
- [x] Initialize the Git repository and GitHub repository.
- [x] Establish the project directory structure.
- [x] Create the project timeline and README.
- [x] Configure the Python virtual environment.
- [x] Install and verify FAISS, NumPy, and redis-py.
- [x] Configure and test the Redis server.
- [x] Build and validate a minimal FAISS IVF index.
- [x] Investigate FAISS posting list extraction.
- [x] Verify external posting list retrieval.
- [x] Push the initial project structure to GitHub.

**Milestone:** Development environment and architecture feasibility validated.

---

### Phase 2 — Core Storage and Cache Infrastructure

**Period:** November 6 – November 12, 2026

**Status:** Completed — Core storage and cache infrastructure validated.

#### WP1 — Dataset Loader

- [x] Implement NumPy dataset loading.
- [x] Validate vector dimensions and data types.
- [x] Prepare the synthetic development dataset.
- [x] Pass dataset loader unit tests.

#### WP2 — FAISS IVF Index

- [x] Implement IVF index initialization.
- [x] Implement index training and vector insertion.
- [x] Implement index save/load operations.
- [x] Implement IVF cluster selection.
- [x] Validate posting list assignments.
- [x] Pass IVF index unit tests.

#### WP3 — Posting List Storage

- [x] Extract posting lists from the FAISS IVF index.
- [x] Implement disk-based posting list serialization.
- [x] Implement posting list loading.
- [x] Validate disk storage round-trip correctness.
- [x] Pass posting list storage tests.

#### WP4 — Redis Cache Manager: Completed Components

- [x] Establish Redis connection.
- [x] Implement posting list serialization and deserialization.
- [x] Implement Redis GET and PUT operations.
- [x] Implement payload size tracking.
- [x] Implement byte-based cache capacity configuration.
- [x] Implement capacity enforcement.
- [x] Implement WATCH and MULTI/EXEC transaction handling.
- [x] Implement `evict(cluster_id)`.
- [x] Validate normal and repeated eviction.
- [x] Validate multi-cluster eviction isolation.
- [x] Validate missing payload and metadata handling.
- [x] Pass 24 Cache Manager tests.

**Milestone:** IVF index, disk storage, and Redis cache infrastructure validated.

---

### Phase 3 — Cache Replacement Policies

**Target Date:** November 13, 2026

**Status:** Completed — November 13, 2026

#### WP4 — Remaining Implementation

- [x] Implement LRU victim selection.
- [x] Implement LFU victim selection.
- [x] Implement Random victim selection.
- [x] Maintain policy-specific access metadata.
- [x] Integrate victim selection with `evict()`.
- [x] Integrate automatic eviction with `put()`.
- [x] Ensure cache hits update policy metadata correctly.
- [x] Validate cache capacity enforcement after eviction.
- [x] Complete policy correctness and integration tests.
- [x] Ensure independent experiment configurations do not share stale cache state.

**Deliverable:** A configurable Redis Cache Manager supporting LRU, LFU, and Random Replacement.

**Acceptance Criteria:**

- [x] All three policies select valid eviction victims.
- [x] Cache capacity remains within the configured byte limit.
- [x] Eviction correctly updates payload and metadata.
- [x] All three policies pass basic correctness tests.

**Milestone:** WP4 completed.

---

### Phase 4 — Cache-Aware IVF Vector Search

**Target Date:** November 18, 2026

**Status:** Completed — November 13, 2026

#### WP5 — Search Implementation

- [x] Integrate FAISS IVF cluster selection.
- [x] Implement cache-aware posting list retrieval.
- [x] Handle Redis Cache Hits.
- [x] Handle Cache Misses and disk reads.
- [x] Integrate cache insertion and automatic eviction.
- [x] Implement squared Euclidean distance computation.
- [x] Implement Top-k result selection.
- [x] Validate search results against a reference implementation.
- [x] Complete end-to-end search correctness tests.

**Deliverable:** Functional Cache-Aware IVF Vector Search.

**Acceptance Criteria:**

- [x] Queries complete through the external posting list pipeline.
- [x] Cache hits and misses return correct posting list data.
- [x] Top-k search results pass correctness checks.
- [x] All three cache policies can be used during search.

**Milestone:** WP5 completed.

---

### Phase 5 — Workload Generation and Benchmark Framework

**Status:** In Progress — WP6 completed; WP7 core implementation completed, with experiment integration ongoing.

#### WP6 — Workload Generator

- [x] Implement Uniform workload generation.
- [x] Implement Zipf workload generation.
- [x] Support reproducible random seeds.
- [x] Validate generated access distributions.
- [x] Pass 24 workload generator tests.

#### WP7 — Benchmark Runner

- [x] Implement single-configuration benchmark execution.
- [x] Integrate workload generation with cache-aware search.
- [x] Reset workload random state and Redis cache between runs.
- [x] Pass 18 Benchmark Runner tests.
- [x] Implement four-argument CLI interface.
- [x] Create dataset-specific experiment configuration.
- [x] Implement IVF Index build, save, and load operations in the experiment runner.
- [x] Generate and store 10 development posting lists.
- [ ] Calculate Redis cache capacity from posting list payload sizes.
- [ ] Initialize all remaining benchmark components.
- [ ] Execute and validate the complete development benchmark.

**Milestone:** WP6 completed; WP7 core implementation validated, with full integration pending.

---

### Phase 6 — Metrics, Integration, and Pilot Benchmark

**Target Period:** November 20 – November 23, 2026

**Status:** Pending

**Scheduling Note:** This period is a provisional development window and depends on available project time.

#### WP7 — Benchmark Runner Completion

- [ ] Calculate total serialized posting list size.
- [ ] Derive Redis cache capacity from the selected cache ratio.
- [ ] Initialize CacheManager, CacheAwareSearch, WorkloadGenerator, and BenchmarkRunner.
- [ ] Prepare and load development query vectors.
- [ ] Execute a complete development benchmark.
- [ ] Validate consistent experimental conditions across cache policies.

#### WP8 — Metrics and Results

- [ ] Implement Cache Hit Rate measurement.
- [ ] Implement Query Latency measurement.
- [ ] Implement Throughput (QPS) measurement.
- [ ] Implement backing-storage access counting.
- [ ] Export benchmark results to CSV.
- [ ] Validate metric calculations.

#### End-to-End Integration

- [ ] Run the complete pipeline using the development dataset.
- [ ] Verify cache hit/miss behavior.
- [ ] Verify search correctness.
- [ ] Verify capacity enforcement.
- [ ] Verify benchmark output and reproducibility.

**Deliverable:** Complete WP1–WP8 core implementation with a validated Pilot Benchmark.

**Milestone:** Core Implementation Completed and Pilot Benchmark Validated.

---

### Phase 7 — Main Experiments

**Target Period:** November 23 – November 26, 2026, with possible continuation if required.

**Status:** Pending

#### Tasks

- [ ] Prepare the SIFT dataset.
- [ ] Prepare the GIST dataset.
- [ ] Prepare the Deep dataset.
- [ ] Prepare the GloVe dataset.
- [ ] Prepare the Cohere dataset.
- [ ] Build IVF indexes and external posting lists.
- [ ] Execute LRU, LFU, and Random experiments.
- [ ] Evaluate 10%, 20%, 40%, and 80% cache capacities.
- [ ] Execute Uniform and Zipf workloads.
- [ ] Run repeated experiments where required.
- [ ] Verify result completeness and consistency.
- [ ] Save reproducible raw experimental results.

**Deliverables:**

- Main experimental results.
- Structured benchmark datasets.
- Initial performance comparison tables.

**Milestone:** Main Experiments Completed.

**Schedule Risk:** The original November 19 experiment-completion milestone has been moved. Completing all dataset configurations by November 26 is an aggressive target and depends on dataset preparation, runtime, and available development time.

---

### Phase 8 — Experimental Analysis and Final Deliverables

**Target Period:** November 23 – December 2, 2026

**Status:** Pending

**Note:** Analysis and report preparation may overlap with the final experimental runs.

#### Tasks

- [ ] Review experimental results for errors and inconsistencies.
- [ ] Repeat selected experiments to assess stability.
- [ ] Generate performance comparison figures.
- [ ] Analyze LRU, LFU, and Random performance.
- [ ] Analyze the effect of cache capacity.
- [ ] Analyze the effect of workload distribution.
- [ ] Document limitations and threats to validity.
- [ ] Write the Final Report using the official ACM Proceedings Template.
- [ ] Verify the six-page report limit.
- [ ] Prepare the Final Presentation slides.
- [ ] Check all course project requirements.
- [ ] Verify code, results, and documentation in GitHub.

**Deliverables:**

- Completed experimental analysis.
- Final Report draft.
- Presentation slides.
- Reproducible project repository.

**Original Internal Deadline:** November 26, 2026.

**Revised Planning Note:** November 26 remains the preferred internal completion target, but the report and slides may require additional refinement through December 2.

---

### Phase 9 — Final Review and Submission

**Period:** November 27 – December 3, 2026

**Status:** Pending

#### Tasks

- [ ] Review the Final Report for technical and language errors.
- [ ] Verify citations, formatting, and page count.
- [ ] Verify final experimental figures.
- [ ] Rehearse the Project Presentation.
- [ ] Fix critical issues only.
- [ ] Confirm the GitHub repository contains the required files.
- [ ] Submit the Final Report by December 3.
- [ ] Complete the Project Presentation on December 3.

**Final Deadline:** December 3, 2026.

---

## 3. Current Progress Summary

**As of November 13, 2026**

| Work Package | Status |
|---|---|
| WP1 — Dataset Loader | Completed |
| WP2 — FAISS IVF Index | Completed |
| WP3 — Posting List Storage | Completed |
| WP4 — Redis Cache Manager | Completed — 16 Policy Tests Passed |
| WP5 — Cache-Aware Search | Completed — 17 Search Tests Passed |
| WP6 — Workload Generator | Completed — 22 Tests Passed |
| WP7 — Benchmark Runner | Not Started |
| WP8 — Metrics and Results | Not Started |

**Current Test Status:** WP4 passed 16 policy and integration tests; WP5 passed 17 search correctness tests; WP6 passed 22 workload generation tests (9 Uniform and 13 Zipf). Earlier infrastructure tests were also completed.

---

## 4. Project Completion Checklist

### Implementation

- [x] Dataset loading and validation.
- [x] FAISS IVF index construction and cluster selection.
- [x] Disk-based posting list storage and retrieval.
- [x] Redis GET/PUT and payload serialization.
- [x] Byte-based capacity management.
- [x] WATCH and transactional metadata updates.
- [x] Manual cache eviction.
- [x] LRU, LFU, and Random eviction policies.
- [x] Automatic cache eviction integration.
- [x] End-to-end vector search and Top-k results.
- [x] Uniform and Zipf workload generation.
- [ ] Automated benchmark execution.
- [ ] Metrics collection and structured results.

### Evaluation

- [ ] Five approved dataset families.
- [ ] At least two meaningful baselines or alternative approaches.
- [ ] Four cache capacities.
- [ ] Two workload distributions.
- [ ] Four performance metrics.
- [ ] Reproducible experimental results.
- [ ] Performance comparison figures.

### Final Submission

- [ ] Official ACM Proceedings Template.
- [ ] Six-page Final Report limit.
- [ ] Complete technical analysis and references.
- [ ] Final Presentation slides.
- [ ] GitHub repository verified.
- [ ] Final review completed.
- [ ] Official submission completed by December 3.

---

## 5. Immediate Next Steps

**November 13, 2026 — Completed**

- [x] Complete WP4 — Cache Replacement Policies and Integration.
- [x] Complete WP5 — Cache-Aware IVF Vector Search.
- [x] Complete WP6 — Uniform and Zipf Workload Generator.
- [x] Validate workload distributions and random seed reproducibility.

**Next Development Session**

**Primary Goal:** Begin WP7 — Benchmark Runner.

**Secondary Goal:** Integrate workload generation with cache-aware search.