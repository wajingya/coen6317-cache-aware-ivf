# COEN 6317 — Cache-Aware IVF Search Project Timeline

**Project:** Evaluating Cache Replacement Strategies for Vector Search  
**Team:** CacheCraft  
**Repository:** `coen6317-cache-aware-ivf`  
**Project Start Date:** October 30, 2026  
**Timeline Updated:** November 14, 2026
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

**Status:** Completed — November 14, 2026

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
- [x] Calculate Redis cache capacity from posting list payload sizes.
- [x] Initialize all remaining benchmark components.
- [x] Execute and validate the complete development benchmark.

**Milestone:** WP6 and WP7 completed; development benchmark integration validated.

---

### Phase 6 — Metrics, Integration, and Pilot Benchmark

**Actual Completion Date:** November 14, 2026

**Status:** Completed — November 14, 2026

#### WP7 — Benchmark Runner Completion

- [x] Calculate total serialized posting list size.
- [x] Derive Redis cache capacity from the selected cache ratio.
- [x] Initialize CacheManager, CacheAwareSearch, WorkloadGenerator, and BenchmarkRunner.
- [x] Prepare and load development query vectors.
- [x] Execute a complete development benchmark.
- [x] Validate consistent experimental conditions across cache policies.

#### WP8 — Metrics and Results

- [x] Implement Cache Hit Rate measurement.
- [x] Implement Query Latency measurement.
- [x] Implement Throughput (QPS) measurement.
- [x] Implement backing-storage access counting.
- [x] Export benchmark results to dataset-specific CSV files.
- [x] Validate metric calculations.
- [x] Implement reusable policy comparison plotting.


#### End-to-End Integration

- [x] Run the complete pipeline using the development dataset.
- [x] Verify cache hit/miss behavior.
- [x] Verify search correctness.
- [x] Verify capacity enforcement.
- [x] Verify deterministic workload generation and reproducible cache metrics in the development benchmark.
- [x] Implement dataset-specific CSV result export.
- [x] Complete all 24 development benchmark configurations.
- [x] Generate eight development performance comparison plots.

**Deliverable:** Complete WP1–WP8 core implementation with a validated Pilot Benchmark.

**Milestone:** Core Implementation Completed and Pilot Benchmark Validated.

---


### Phase 7 — Main Experiments

**Status:** Pending

#### Workstream A — Official Dataset Preparation

- [ ] **A1 — Download Five Official Datasets:** Download SIFT, GIST, Deep, GloVe, and Cohere from approved dataset sources; verify file formats, vector dimensions, and data integrity.
- [ ] **A2 — Prepare Dataset Input Files:** Convert raw vector files to NumPy `.npy` format when necessary; prepare base and query vectors, select reasonable subsets if needed, and document the selection method.
- [ ] **A3 — Configure Five Official Datasets:** Add dataset-specific parameters and file paths to `experiments/dataset_configs.py`, including `nlist`, `nprobe`, `k`, `num_accesses`, random seed, index paths, posting list directories, CSV paths, and plot directories.
- [ ] **A4 — Validate Dataset Readiness:** Run an initial benchmark for each dataset; verify vector loading, IVF index construction, posting list generation, and successful query execution.

#### Workstream B — Benchmark Validation & Experimental Execution

- [ ] **B1 — Benchmark Runtime Profiling:** Measure the execution time of a representative official dataset configuration to estimate the total benchmark runtime.
- [ ] **B2 — Experimental Fairness Verification:** Ensure that all cache replacement policies use the same dataset subsets, query sequences, IVF parameters, and cache capacity definitions.
- [ ] **B3 — Search Correctness Verification:** Validate cache-aware search results against the corresponding FAISS IVF reference implementation using selected queries from the official datasets.
- [ ] **B4 — Recall@k Evaluation:** Implement an independent `experiments/evaluate_recall.py` script to compare IVF search results against exact nearest-neighbor ground truth and calculate Recall@k for the five official datasets.
- [ ] **B5 — SIFT Benchmark:** Execute all 24 experimental configurations for the SIFT dataset.
- [ ] **B6 — GIST Benchmark:** Execute all 24 experimental configurations for the GIST dataset.
- [ ] **B7 — Deep Benchmark:** Execute all 24 experimental configurations for the Deep dataset.
- [ ] **B8 — GloVe Benchmark:** Execute all 24 experimental configurations for the GloVe dataset.
- [ ] **B9 — Cohere Benchmark:** Execute all 24 experimental configurations for the Cohere dataset.
- [ ] **B10 — Experimental Results Verification:** Verify the completeness of all 120 configurations, check for missing or invalid metric values, and distinguish intentional repeated runs from duplicate records.


---

### Phase 8 — Experimental Analysis and Final Deliverables

#### Workstream C — Statistical Analysis

- [ ] **C1 — Selected Repeated Benchmark Runs:** After completing the 120 initial benchmark configurations, select representative configurations from the five official datasets and repeat each selected configuration five times in total. Preserve independent run records and reset the cache state between runs.
- [ ] **C2 — Descriptive Statistical Analysis:** Calculate the mean, standard deviation, and sample size for selected repeated configurations. Distinguish single-run measurements from repeated-run statistics.
- [ ] **C3 — 95% Confidence Interval Analysis:** Calculate 95% confidence intervals using independent run-level measurements from selected repeated configurations. Do not report confidence intervals for configurations without sufficient repeated runs.
- [ ] **C4 — Final Performance Visualization:** Generate performance comparison figures for all five official datasets, covering Cache Hit Rate, Average Query Latency, Throughput (QPS), and Storage Accesses under Uniform and Zipf workloads. Include confidence interval plots for selected repeated configurations where appropriate.
- [ ] **C5 — Cache Replacement Policy Comparison:** Compare LRU, LFU, and Random Replacement across datasets, cache capacities, and workload distributions. Identify meaningful performance differences and trade-offs.
- [ ] **C6 — Cache Capacity and Workload Analysis:** Analyze how cache ratios (10%, 20%, 40%, and 80%) and workload distributions (Uniform and Zipf) affect performance. Explain significant trends and unexpected observations.
- [ ] **C7 — Limitations and Threats to Validity:** Discuss limitations related to dataset subset selection, hardware resources, experimental methodology, measurement variability, and generalizability.

#### Workstream D — System Documentation & Reproducibility

- [ ] **D1 — System Architecture Figure:** Create an original architecture figure illustrating FAISS IVF indexing, Redis caching, disk-based posting lists, query processing, and data flow between system components.
- [ ] **D2 — Implementation-Level Figure:** Create an original implementation figure showing the major Python modules and their interactions, including DatasetLoader, IVFIndex, PostingListStorage, CacheManager, CacheAwareSearch, WorkloadGenerator, BenchmarkRunner, and experiment scripts.
- [ ] **D3 — Experiment Reproduction Guide:** Update `README.md` with installation instructions, dependencies, Redis setup, dataset preparation, configuration parameters, benchmark execution commands, and performance plotting instructions.
- [ ] **D4 — GitHub Repository Verification:** Verify that the repository contains the required source code, dependency files, documentation, configuration examples, and scripts for reproducing the major experiments.

#### Workstream E — Final Report

- [ ] **E1 — Problem Statement and Motivation:** Explain the memory-constrained vector search problem, research motivation, and project objectives.
- [ ] **E2 — Related Work:** Review and cite relevant work on IVF-based vector search, caching, replacement policies, and memory hierarchies.
- [ ] **E3 — System Design and Implementation:** Describe the proposed architecture, cache-aware search workflow, replacement policies, system components, and implementation decisions.
- [ ] **E4 — Experimental Methodology:** Document datasets, hardware environment, experimental variables, baselines, workload distributions, performance metrics, Recall@k methodology, and reproducibility controls.
- [ ] **E5 — Experimental Results and Discussion:** Present quantitative results, policy comparisons, performance trade-offs, unexpected behavior, and supporting figures or tables.
- [ ] **E6 — Lessons Learned and Limitations:** Discuss strengths, limitations, threats to validity, and 2–4 project-specific technical lessons supported by evidence.
- [ ] **E7 — Conclusion and Contribution Table:** Summarize the main findings and document each team member's contributions.
- [ ] **E8 — ACM Formatting and Report Review:** Use the official ACM Proceedings Template; verify technical accuracy, references, figures, language quality, and the six-page limit excluding references.

---

### Phase 9 — Final Review and Submission

**Status:** Pending

**Final Deadline:** December 3, 2026

#### Workstream F — Presentation and Submission

- [ ] **F1 — Final Presentation Preparation:** Prepare a presentation of no more than eight slides, covering the problem, proposed solution, implementation, experimental evaluation, and key findings.
- [ ] **F2 — Presentation Rehearsal:** Rehearse the presentation, verify technical explanations, and ensure the presentation fits within the expected 10-minute duration.
- [ ] **F3 — Final Report Verification:** Review the final report for technical correctness, citations, ACM formatting, original figures, and page limits.
- [ ] **F4 — Final Repository and Deliverables Check:** Verify the GitHub repository, README, reproducibility instructions, presentation slides, and final report files.
- [ ] **F5 — Final Report Submission:** Submit the Final Report by December 3, 2026.
- [ ] **F6 — Final Project Presentation:** Deliver the project presentation on December 3, 2026.

---

## 3. Current Progress Summary

**As of November 14, 2026**

| Work Package | Status |
|---|---|
| WP1 — Dataset Loader | Completed |
| WP2 — FAISS IVF Index | Completed |
| WP3 — Posting List Storage | Completed |
| WP4 — Redis Cache Manager | Completed — 16 Policy Tests Passed |
| WP5 — Cache-Aware Search | Completed — 17 Search Tests Passed |
| WP6 — Workload Generator | Completed — 24 Tests Passed |
| WP7 — Benchmark Runner | Completed — 18 Unit Tests Passed |
| WP8 — Metrics and Results | Completed — Dev Pilot and Visualization Validated |

**Current Test Status:** WP4 passed 16 policy and integration tests; WP5 passed 17 search correctness tests; WP6 passed 24 workload generation tests. Earlier infrastructure tests were also completed.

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
- [x] Automated benchmark execution.
- [x] Metrics collection and structured results.


### Evaluation

- [x] Implement three cache replacement policies for comparison.
- [x] Validate four cache capacities on the development dataset.
- [x] Validate Uniform and Zipf workloads on the development dataset.
- [x] Implement four performance metrics.
- [x] Generate development performance comparison figures.
- [ ] Complete full experimental evaluation on five approved dataset families.
- [ ] Validate Recall@k for approximate nearest-neighbor search.
- [ ] Verify reproducibility and consistency of official experimental results.
- [ ] Generate and analyze final performance comparison figures.

### Final Submission

- [ ] Official ACM Proceedings Template.
- [ ] Six-page Final Report limit.
- [ ] Complete technical analysis and references.
- [ ] Final Presentation slides.
- [ ] GitHub repository verified.
- [ ] Final review completed.
- [ ] Official submission completed by December 3.

---

### Remaining Work — Daily Target Schedule

**Planning Status:** Proposed target dates. Actual completion depends on dataset preparation, benchmark runtime, and experimental results.

| Target Date | Workstream | Tasks | Target Deliverable |
|---|---|---|---|
| November 18, 2026 — Afternoon | A — Official Dataset Preparation | A1–A4 | Five official datasets prepared, configured, and validated |
| November 18, 2026 — Afternoon | B — Benchmark Validation & Experimental Execution | B1–B10 | Recall@k evaluation and 120 benchmark configurations completed |
| November 19, 2026 — Morning | C — Statistical Analysis | C1–C7 | Selected repeated runs, statistical summaries, performance figures, and initial findings |
| November 20, 2026 | D — System Documentation & Reproducibility | D1–D4 | Architecture figures, reproduction guide, and repository verification |
| November 21–24, 2026 | Contingency Buffer | As needed | Resolve benchmark delays, incomplete results, or other outstanding issues |
| November 25, 2026 — Afternoon | E — Final Report | E1–E3 | Problem statement, related work, system design, and implementation sections |
| November 26, 2026 | E — Final Report | E4–E6 | Experimental methodology, results, discussion, and lessons learned |
| November 27, 2026 | E — Final Report | E7–E8 | Complete ACM-format report draft and formatting review |
| November 27, 2026 | F — Presentation & Submission | F1–F4 | Presentation slides, rehearsal, and final deliverables check |
| December 3, 2026 | F — Presentation & Submission | F5–F6 | Final report submission and project presentation |

**Contingency Note:** November 18–19 are aggressive experimental milestones. If official dataset processing or benchmark execution exceeds the available time, use the November 21–24 contingency window before reducing the required experimental scope.

**Final Deadline:** December 3, 2026.

## 5. Immediate Next Steps

**Next Milestone:** Complete Workstreams A and B by November 18, 2026 (afternoon).

**Following Milestones:**
- November 19 (morning): Complete Workstream C.
- November 20: Complete Workstream D.
- November 25–27: Complete Workstream E and prepare the final presentation.
- December 3: Submit the final report and deliver the project presentation.

**Note:** Refer to the Daily Target Schedule and individual workstream checklists for task-level progress tracking.