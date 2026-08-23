# Vision Feature Lab — Master Checklist

## Phase 0 — Research & project definition

**Goal: decide what we're actually investigating before writing ML code.**

- [x] **0.1** Create GitHub repository `vision-feature-lab`
- [x] **0.2** Create and review `AGENTS.md`
- [x] **0.3** Research DINOv3 and select initial backbone: **ViT-B/16**
- [x] **0.4** Research candidate datasets
- [x] **0.5** Decide dataset roles:
  - [x] NABirds → primary discovery
  - [x] Birdsnap → cross-dataset validation
  - [x] CUB-200-2011 → semantic/annotation evaluation
  - [x] iNaturalist → future expansion
- [x] **0.6** Create `docs/decisions/0002-discovery-dataset.md`
- [x] **0.7** Define Experiment 001 research hypothesis
- [x] **0.8** Define what counts as a successful discovered feature

**Output:** We know *what we're studying and why*.

---

# Phase 1 — Repository foundation

**Goal: create a real ML engineering project, not a notebook.**

- [x] **1.1** Create Python package structure
- [x] **1.2** Configure `pyproject.toml`
- [x] **1.3** Configure Python version/environment
- [x] **1.4** Set up `pytest`
- [x] **1.5** Add basic logging
- [x] **1.6** Add configuration system
- [x] **1.7** Add `.gitignore`
- [ ] **1.8** Add minimal CI/testing workflow
- [x] **1.9** Write first smoke test
- [x] **1.10** Verify clean install + tests

**Output:**

```text
git clone
    ↓
install
    ↓
pytest
    ↓
PASS
```

**Milestone:** First proper engineering milestone.

---

# Phase 2 — Dataset pipeline

**Goal: reliably get NABirds into our pipeline.**

- [x] **2.1** Implement NABirds dataset adapter
- [x] **2.2** Implement metadata parsing
- [x] **2.3** Implement image validation
- [x] **2.4** Implement dataset statistics
- [x] **2.5** Implement deterministic train/validation handling
- [x] **2.6** Add duplicate/leakage checks where practical
- [x] **2.7** Record dataset provenance/license information
- [x] **2.8** Add dataset tests
- [x] **2.9** Run dataset validation
- [x] **2.10** Save dataset-reconnaissance report

**Output:**

```text
NABirds
   ↓
validated dataset
   ↓
known statistics
   ↓
reproducible split
```

---

# Phase 3 — DINOv3 representation reconnaissance

**Goal: understand what DINOv3 actually gives us before choosing what the SAE learns.**

**Important research stage.**

- [ ] **3.1** Implement DINOv3 model loader
- [ ] **3.2** Download/load exact DINOv3-B/16 weights
- [ ] **3.3** Run one image through DINOv3
- [ ] **3.4** Inspect CLS representation
- [ ] **3.5** Inspect patch representations
- [ ] **3.6** Inspect register/storage tokens
- [ ] **3.7** Inspect candidate intermediate layers
- [ ] **3.8** Measure representation shapes/statistics
- [ ] **3.9** Compare candidate representations
- [ ] **3.10** Decide representation for Experiment 001
- [ ] **3.11** Create representation decision record

**Output:**

```text
DINOv3
  │
  ├── CLS
  ├── register tokens
  ├── patch tokens
  ├── layer X
  └── layer Y
         ↓
   selected representation
```

**Note:** We **do not decide this beforehand**.

---

# Phase 4 — Activation extraction

**Goal: create a clean, reusable activation dataset.**

- [ ] **4.1** Implement activation extraction pipeline
- [ ] **4.2** Implement batching
- [ ] **4.3** Implement GPU support
- [ ] **4.4** Implement checkpoint/resume
- [ ] **4.5** Implement activation validation
- [ ] **4.6** Implement activation storage
- [ ] **4.7** Record extraction metadata
- [ ] **4.8** Add extraction metrics/logging
- [ ] **4.9** Run small smoke extraction
- [ ] **4.10** Run development-scale extraction
- [ ] **4.11** Verify saved activations can be reloaded

**Output:**

```text
NABirds images
      ↓
DINOv3
      ↓
activation dataset
```

**Milestone:** At this point we've created a genuinely useful research artifact.

---

# Phase 5 — Sparse Autoencoder

**Goal: train our first actual feature-discovery model.**

- [ ] **5.1** Define SAE architecture
- [ ] **5.2** Implement encoder
- [ ] **5.3** Implement decoder
- [ ] **5.4** Implement sparsity mechanism
- [ ] **5.5** Implement reconstruction loss
- [ ] **5.6** Implement SAE metrics
- [ ] **5.7** Write SAE unit tests
- [ ] **5.8** Run tiny synthetic-data experiment
- [ ] **5.9** Train on small real activation set
- [ ] **5.10** Inspect reconstruction quality
- [ ] **5.11** Inspect sparsity
- [ ] **5.12** Measure dead features
- [ ] **5.13** Tune SAE configuration
- [ ] **5.14** Train Experiment 001 SAE

**Output:**

```text
DINOv3 activation
       ↓
      SAE
       ↓
sparse feature vector
```

---

# Phase 6 — Feature Atlas

**Goal: discover and visualize what the SAE learned.**

**This is where the project starts getting really fun.**

- [ ] **6.1** Compute activation for every SAE feature
- [ ] **6.2** Rank images by feature activation
- [ ] **6.3** Retrieve top-k images
- [ ] **6.4** Retrieve low-activation images
- [ ] **6.5** Generate feature contact sheets
- [ ] **6.6** Generate feature activation statistics
- [ ] **6.7** Generate feature metadata records
- [ ] **6.8** Identify candidate interpretable features
- [ ] **6.9** Record feature hypotheses
- [ ] **6.10** Document uninterpretable/failure features

**Output:**

```text
Feature 137
┌────┬────┬────┬────┐
│    │    │    │    │
├────┼────┼────┼────┤
│    │    │    │    │
└────┴────┴────┴────┘

Hypothesis:
"possibly eye/head related"
```

**Important:** Not "eye feature" yet.

---

# Phase 7 — Scientific evaluation

**Goal: prove we're seeing something real rather than cherry-picked pictures.**

## Held-out NABirds

- [ ] **7.1** Evaluate discovered features on held-out images
- [ ] **7.2** Measure feature selectivity
- [ ] **7.3** Compare discovery vs held-out activation behavior
- [ ] **7.4** Quantify feature consistency

## CUB

- [ ] **7.5** Load CUB evaluation annotations
- [ ] **7.6** Map relevant annotations to candidate feature hypotheses
- [ ] **7.7** Evaluate semantic association
- [ ] **7.8** Evaluate spatial/part association where possible
- [ ] **7.9** Report uncertainty

## Birdsnap

- [ ] **7.10** Load Birdsnap evaluation data
- [ ] **7.11** Evaluate discovered features cross-dataset
- [ ] **7.12** Compare feature behavior between NABirds and Birdsnap
- [ ] **7.13** Document features that fail to generalize

**Output:**

Now we can say something stronger than:

> "Look at these cool pictures."

We can say:

> "This feature discovered without semantic supervision behaves consistently on held-out data and shows measurable association with an independently annotated visual property."

---

# Phase 8 — Intervention

**Goal: test whether discovered features actually matter.**

- [ ] **8.1** Define intervention location
- [ ] **8.2** Define intervention magnitude
- [ ] **8.3** Implement SAE-feature intervention
- [ ] **8.4** Implement representation reconstruction
- [ ] **8.5** Define downstream evaluation
- [ ] **8.6** Implement random/matched controls
- [ ] **8.7** Run pilot intervention
- [ ] **8.8** Run repeated interventions
- [ ] **8.9** Calculate effect sizes
- [ ] **8.10** Calculate uncertainty
- [ ] **8.11** Compare learned features vs random controls
- [ ] **8.12** Document successful and failed interventions

**Output:**

```text
learned feature intervention
          vs
matched random intervention
          ↓
     measurable effect
```

**Milestone:** This is where we can potentially make our strongest claims.

---

# Phase 9 — Experiment tracking & observability

**Goal: make the whole thing reproducible and professional.**

**Note:** This technically happens incrementally throughout the project, but we can treat the final integration as a milestone.

- [ ] **9.1** Select experiment tracker
- [ ] **9.2** Track configuration
- [ ] **9.3** Track Git commit
- [ ] **9.4** Track dataset/version
- [ ] **9.5** Track model/weights
- [ ] **9.6** Track training metrics
- [ ] **9.7** Track evaluation metrics
- [ ] **9.8** Track artifacts
- [ ] **9.9** Track hardware/environment
- [ ] **9.10** Verify experiment reproducibility

---

# Phase 10 — Kaggle research notebook

**Goal: turn the engineering project into a compelling public experiment.**

- [ ] **10.1** Create Kaggle notebook
- [ ] **10.2** Pull/install GitHub repository
- [ ] **10.3** Load exact experiment configuration
- [ ] **10.4** Detect 2×T4 environment
- [ ] **10.5** Run/reproduce experiment
- [ ] **10.6** Show training curves
- [ ] **10.7** Show reconstruction/sparsity metrics
- [ ] **10.8** Show feature grids
- [ ] **10.9** Show semantic evaluation
- [ ] **10.10** Show cross-dataset evaluation
- [ ] **10.11** Show intervention experiment
- [ ] **10.12** Show random-control comparison
- [ ] **10.13** Show failure cases
- [ ] **10.14** Explain limitations
- [ ] **10.15** Link Kaggle → GitHub

**Target:** The notebook should feel like:

> **a research paper that happens to be executable**

—not a giant Python script.

---

# Phase 11 — GitHub presentation

**Goal: make the repository itself prove that you engineered the experiment.**

- [ ] **11.1** Write project README
- [ ] **11.2** Add architecture diagram
- [ ] **11.3** Add research question
- [ ] **11.4** Add methodology
- [ ] **11.5** Add dataset documentation
- [ ] **11.6** Add experiment results
- [ ] **11.7** Add important figures
- [ ] **11.8** Add reproducibility instructions
- [ ] **11.9** Add Kaggle link
- [ ] **11.10** Add limitations
- [ ] **11.11** Add citations
- [ ] **11.12** Clean repository and release Experiment 001

---

# Phase 12 — Portfolio / LinkedIn

**Goal: communicate the work without making it look like "I ran an AI API."**

- [ ] **12.1** Select strongest training graph
- [ ] **12.2** Select strongest feature atlas figure
- [ ] **12.3** Select strongest quantitative evaluation
- [ ] **12.4** Select intervention result
- [ ] **12.5** Include random-control comparison
- [ ] **12.6** Write technical explanation
- [ ] **12.7** Write LinkedIn post
- [ ] **12.8** Link GitHub
- [ ] **12.9** Link Kaggle
- [ ] **12.10** Clearly state what you implemented vs what was pretrained
