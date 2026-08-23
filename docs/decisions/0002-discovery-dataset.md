# Decision Record 0002: Discovery Dataset Selection and Multi-Dataset Evaluation Protocol

- **Status:** Accepted
- **Date:** 2026-08-22
- **Milestone:** Milestone 0 (Dataset Reconnaissance & Selection)
- **Scope:** Experiment 001 Dataset Architecture

---

## 1. Context & Research Problem

In Vision Feature Lab, we investigate whether human-interpretable visual features can be discovered inside pretrained vision foundation models (baseline: frozen **DINOv3 ViT-B/16**) using a Sparse Autoencoder (SAE) trained on internal representations without semantic supervision.

To establish a scientifically sound pipeline distinguishing feature discovery, interpretability, generalization, and causal intervention (per `AGENTS.md`), we evaluated four candidate datasets during Milestone 0 reconnaissance:
1. **NABirds** (Cornell Lab of Ornithology / Visipedia)
2. **Birdsnap** (Columbia University / Berg et al.)
3. **CUB-200-2011** (Caltech-UCSD Birds)
4. **iNaturalist 2021** (FGVC8 / iNaturalist)

---

## 2. Decision: Locked Dataset Roles

For **Experiment 001**, the dataset roles are locked as follows:

| Role | Dataset | Scale | Key Function in Pipeline |
| :--- | :--- | :--- | :--- |
| **Primary Discovery** | **NABirds** (train split) | 23,929 images | Unsupervised SAE feature discovery on frozen internal DINOv3 representations. |
| **Held-Out Validation** | **NABirds** (test split) | 24,633 images | Within-distribution generalization and feature activation consistency testing. |
| **Cross-Dataset Validation** | **Birdsnap** | ~49.8K images (500 species) | Cross-distribution transfer testing on independent bird imagery. |
| **Semantic / Part Evaluation** | **CUB-200-2011** | 11,788 images (200 species) | Quantitative attribute grounding using 312 binary attributes and 15 part locations. |
| **Future Scale / Domain Expansion** | **iNaturalist 2021** (Aves subset) | ~74.3K images (`train_mini`) | Out-of-domain / in-the-wild scale generalization in subsequent experiments. |

---

## 3. Experimental Architecture Flow

```text
                 NABirds
              ~48.6K images
                    │
                    ▼
              DINOv3 ViT-B/16
                    │
                    ▼
          representation selection
                    │
                    ▼
                   SAE
                    │
                    ▼
            FEATURE DISCOVERY
                    │
          ┌─────────┼─────────┐
          │         │         │
          ▼         ▼         ▼
       NABirds   Birdsnap     CUB
       held-out  transfer   annotations
          │         │         │
          └─────────┼─────────┘
                    ▼
             FEATURE EVALUATION
                    │
                    ▼
              INTERVENTION
                    │
                    ▼
             RANDOM CONTROL
```

---

## 4. Detailed Rationale & Candidate Analysis

### 4.1 Why NABirds Won as the Primary Discovery Dataset
1. **Balanced Canonical Splits:** NABirds provides a canonical ~50/50 partition (23,929 train / 24,633 test; 49.3% vs 50.7%). This provides substantial sample volume (~44 test images per class) for rigorous statistical validation on data completely held out during SAE training.
2. **Dense Auxiliary Grounding Annotations:** Bounding boxes covering 100% of images and 11 anatomical part keypoint annotations (beak, crown, eye, nape, wings, tail, etc.) allow automated programmatic verification of spatial feature selectivity.
3. **Structured Taxonomy:** 555 visual categories covering 400 species with explicit hierarchical distinctions for sex, age (juvenile/adult), and plumage morphs.
4. **Curated Image Quality:** High-resolution photographs curated by citizen scientists and ornithologists via the Macaulay Library.
5. **Manageable Footprint:** Archive size of ~5.6 GB (uncompressed ~6.2 GB), enabling fast local iteration and GPU execution.
6. **Pretraining Overlap Status:** *Unknown* (institutional Macaulay Library collection, distinct from generic web scrape dumps).

### 4.2 Birdsnap's Role: Cross-Dataset Validation / Transfer
- **Role:** Evaluating whether discovered SAE features generalize across different photographic distributions.
- **Strengths:** 500 species with uniform target distribution (~100 images/species) and 17 part keypoint annotations.
- **Limitations:**
  - Standard test split is unbalanced and small (only 2,443 images; 4.9%), making it unsuitable as a primary held-out validation split.
  - Original release suffered from link rot because it distributed Flickr URLs.
  - Pretraining overlap is *plausible* due to Flickr origins.

### 4.3 CUB-200-2011: Semantic Evaluation & Pretraining-Overlap Caveat
- **Role:** Quantitative evaluation of discovered features against human-annotated semantic concepts (312 binary visual attributes, 15 part locations, bounding boxes).
- **Critical Caveat & Limitation (Pretraining Overlap):**
  - Potential pretraining overlap: **Documented**.
  - *Evidence:* DINOv3's supplementary material explicitly lists CUB among retrieval-curated benchmark data used during foundation pretraining.
  - *Implication:* CUB must not be used as the primary discovery dataset or as an unbiased test of out-of-pretraining generalization. However, its dense attribute labels remain valuable as an auxiliary evaluation tool for testing whether discovered features correlate with human-defined anatomical attributes.

### 4.4 iNaturalist 2021: Future Scale / Domain Expansion
- **Role:** Future scale and real-world domain expansion.
- **Explicit Constraint:** **Experiment 001 must not use iNaturalist 2021 as its primary discovery dataset.** iNaturalist may be introduced as a subsequent scale/domain-generalization experiment.
- **Rationale:** Full iNaturalist 2021 (2.7M images, ~224 GB) is too unwieldy for initial discovery, and wild citizen-science observations lack bounding box and part keypoint annotations necessary for fine-grained spatial selectivity validation.

---

## 5. Pretraining Overlap Taxonomy & Rigorous Evidence Standard

To maintain scientific defensibility, we avoid subjective ratings (e.g. "Medium/High leakage") and instead classify pretraining overlap into evidence-based categories:

| Dataset | Potential Overlap Classification | Documented Evidence | Scientific Implication |
| :--- | :--- | :--- | :--- |
| **CUB-200-2011** | **Documented** | DINOv3 supplementary material explicitly lists CUB among retrieval-curated data in pretraining. | Cannot serve as primary discovery or unbiased generalization benchmark; restricted to post-hoc attribute grounding. |
| **Birdsnap** | **Plausible** | Scraped from Flickr in 2014; Flickr CC imagery is widely present in web pretraining corpora (YFCC100M, LAION). | Plausible representation exposure; suitable for transfer testing with documented caveat. |
| **NABirds** | **Unknown** | Institutional collection from Cornell Lab Macaulay Library; not a standard open web scrape dump. | Primary discovery baseline; cleanest institutional provenance among candidate bird sets. |
| **iNaturalist 2021** | **Plausible** | Citizen science platform widely scraped in open web crawls and foundation benchmarks. | Reserved for future domain expansion experiments. |

---

## 6. Strict Architectural Constraint: Label & Annotation Isolation

> [!IMPORTANT]
> **NABirds and Birdsnap part/keypoint annotations, bounding boxes, and class labels must remain strictly outside the SAE training path and may only be used for evaluation, spatial validation, or post-hoc analysis.**

The Sparse Autoencoder must be trained strictly on unlabeled internal representations extracted from the frozen DINOv3 backbone. Labels, bounding boxes, and part annotations are restricted to downstream evaluation to measure:
1. Spatial selectivity (e.g., does a hypothesized "beak feature" activate inside beak bounding boxes/keypoints?).
2. Taxonomic coherence (e.g., do features align with plumage morphs or specific clades?).
3. Causal intervention effects versus matched random controls.
