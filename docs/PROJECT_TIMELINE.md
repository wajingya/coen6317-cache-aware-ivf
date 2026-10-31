# COEN 6317 — Cache-Aware IVF Search Project Timeline

**Project:** Evaluating Cache Replacement Strategies for Vector Search  
**Team:** CacheCraft  
**Project Repository:** `coen6317-cache-aware-ivf`  
**Project Start Date:** October 30, 2026  
**Internal Completion Deadline:** November 26, 2026  
**Final Report Deadline:** December 3, 2026  
**Project Presentation:** December 3, 2026

---

## 1. Project Objectives

Develop and evaluate a cache-aware IVF vector search prototype under limited memory capacity.

The project will compare three cache replacement policies (LRU, LFU, and Random Replacement) under different cache capacities and query workload distributions.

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

## 2. Development Timeline

### Week 1: October 30 – November 5

**Milestone: Project Initialization and Architecture Validation**


**Tasks:**

- [x] Create the local project workspace.
- [x] Initialize the Git repository.
- [x] Establish the project directory structure.
- [x] Create the project timeline and README.
- [x] Configure the Python virtual environment.
- [x] Install and verify FAISS, NumPy, and redis-py.
- [x] Configure and test the Redis server.
- [x] Build a minimal FAISS IVF index.
- [x] Investigate FAISS posting list extraction and disk-based storage.
- [x] Verify that Python can retrieve an externally stored posting list.
- [x] Create the GitHub repository and push the initial project structure.


**Deliverables:**

- Initialized GitHub repository.
- Working Python development environment.
- Verified FAISS and Redis connectivity.
- Initial architecture feasibility test.

**Acceptance Criteria:**

- [ ] Required dependencies can be imported successfully.
- [ ] Redis responds to a basic read/write test.
- [ ] FAISS can construct and query a minimal IVF index.
- [ ] A posting list can be accessed outside the standard FAISS search path.

---

### Week 2: November 6 – November 12

**Milestone: Core Prototype Implementation**

**Tasks:**

- [ ] Implement disk-based posting list storage and retrieval.
- [ ] Implement the Python Cache Manager.
- [ ] Integrate Redis GET/SET operations.
- [ ] Implement cache hit and cache miss handling.
- [ ] Configure Redis LRU eviction.
- [ ] Configure Redis LFU eviction.
- [ ] Configure Redis Random eviction.
- [ ] Implement distance computation and Top-k result selection.
- [ ] Integrate IVF cluster selection with external posting list retrieval.
- [ ] Validate search results against a reference implementation.
- [ ] Write functional tests for the main components.

**Deliverables:**

- Functional cache-aware IVF vector search prototype.
- Three configurable cache replacement policies.
- Initial correctness tests.

**Acceptance Criteria:**

- [ ] Queries can complete through the external posting list access pipeline.
- [ ] Cache hits and misses produce correct retrieval behavior.
- [ ] All three eviction policies can be configured and tested.
- [ ] Top-k search results pass the defined correctness checks.

**Internal Deadline: November 12 — Core Prototype Completed.**

---

### Week 3: November 13 – November 19

**Milestone: Workload Generation and Main Experiments**

**Tasks:**

- [ ] Implement Uniform workload generation.
- [ ] Implement Zipf workload generation.
- [ ] Validate the resulting cluster access distributions.
- [ ] Implement Cache Hit Rate measurement.
- [ ] Implement Query Latency measurement.
- [ ] Implement Throughput (QPS) measurement.
- [ ] Implement backing-storage read counting.
- [ ] Prepare the five approved dataset families.
- [ ] Create automated experiment configurations.
- [ ] Compare LRU, LFU, and Random Replacement.
- [ ] Evaluate 10%, 20%, 40%, and 80% cache capacities.
- [ ] Run Uniform and Zipf experiments.
- [ ] Save raw experimental results.

**Deliverables:**

- Automated workload generation and evaluation pipeline.
- Experimental results across the planned dataset families.
- Initial performance comparison tables.

**Acceptance Criteria:**

- [ ] All four metrics are recorded correctly.
- [ ] Experiment configurations are reproducible.
- [ ] The intended workload distributions are validated.
- [ ] The main experimental matrix has been executed.
- [ ] Results are stored in a structured format.

**Internal Deadline: November 19 — Main Experiments Completed.**

---

### Week 4: November 20 – November 26

**Milestone: Experimental Analysis and Final Deliverables**

**Tasks:**

- [ ] Review experimental results for errors and inconsistencies.
- [ ] Repeat selected experiments to assess stability.
- [ ] Generate performance comparison figures.
- [ ] Analyze differences among LRU, LFU, and Random Replacement.
- [ ] Analyze the effect of cache capacity.
- [ ] Analyze the effect of workload distribution.
- [ ] Document experimental limitations and threats to validity.
- [ ] Write the Final Report using the official ACM Proceedings Template.
- [ ] Verify the six-page report limit.
- [ ] Prepare the Final Presentation slides.
- [ ] Check all course project requirements.
- [ ] Verify code, results, and documentation in GitHub.

**Deliverables:**

- Completed experimental analysis.
- Final Report draft.
- Final Presentation slides.
- Reproducible project repository.

**Acceptance Criteria:**

- [ ] All required experimental comparisons are documented.
- [ ] Figures and tables are supported by recorded results.
- [ ] Final Report satisfies the ACM formatting and page requirements.
- [ ] Slides explain the system architecture, methodology, and results.
- [ ] No major implementation or experiment tasks remain.

**Internal Deadline: November 26 — Project Completed.**

---

### Week 5: November 27 – December 3

**Milestone: Final Review, Submission, and Exam Preparation**

**Tasks:**

- [ ] Review the Final Report for technical and language errors.
- [ ] Verify citations, formatting, and page count.
- [ ] Verify final experimental figures.
- [ ] Rehearse the Project Presentation.
- [ ] Fix critical issues only.
- [ ] Confirm the GitHub repository contains the required files.
- [ ] Submit the Final Report by December 3.
- [ ] Complete the Project Presentation on December 3.
- [ ] Reserve remaining time for exam preparation.

**Deliverables:**

- Submitted Final Report.
- Completed Project Presentation.
- Final project repository.

**Important:** No new major features or large-scale experiments should be scheduled during this week.

---

## 3. Project Completion Checklist

### Implementation

- [ ] FAISS IVF index construction and cluster selection.
- [ ] Disk-based posting list storage and retrieval.
- [ ] Redis-based Cache Manager.
- [ ] LRU, LFU, and Random eviction policies.
- [ ] End-to-end vector search and Top-k results.
- [ ] Uniform and Zipf workload generation.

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
- [ ] All deliverables ready by November 26.
- [ ] Official submission completed by December 3.