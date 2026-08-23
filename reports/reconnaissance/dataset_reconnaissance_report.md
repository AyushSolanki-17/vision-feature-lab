# Dataset Reconnaissance Report: Candidate Discovery Datasets

**Project:** Vision Feature Lab — Discovering and Intervening on Learned Visual Features
**Milestone:** Milestone 0 (Dataset Reconnaissance)
**Objective:** Scientifically evaluate candidate vision datasets to support primary discovery dataset selection without premature ML implementation.

---

## 1. Executive Summary & Candidate Overview

To discover sparse, human-interpretable visual features inside a frozen **DINOv3 ViT-B/16** foundation model using a Sparse Autoencoder (SAE), candidate datasets must be evaluated on five critical criteria:
1. **Visual attribute richness:** Subtle, structured morphological variations (beaks, plumage, eye rings, wings, textures).
2. **Controlled domain & scale:** Bounded dataset size allowing fast local iteration (~1k–5k dev subset up to ~48k images) and deterministic evaluation.
3. **Auxiliary Grounding Evidence:** Availability of bounding boxes, part locations, or taxonomy hierarchies for hypothesis verification and spatial selectivity tests.
4. **Split integrity & reproducibility:** Canonical, reproducible train/test partitions.
5. **Pretraining Overlap Evidence:** Structured classification of prior exposure risk during foundation model web pretraining (Documented / Plausible / Unknown).

## 2. Comparative Metrics Matrix

| Metric / Dimension | NABirds | Birdsnap | iNaturalist 2021 (Aves Mini) |
| :--- | :--- | :--- | :--- |
| **Official Title** | NABirds: North American Birds | Birdsnap: Large-scale Fine-grained Visual Categorization of Birds | iNaturalist 2021 Challenge (Aves Candidate Subset) |
| **Total Images** | 48,562 | 49,829 | 74,300 |
| **Number of Classes / Species** | 555 (400 species) | 500 species | 1486 bird species |
| **Images per Class (Mean ± Std)** | 87.0 ± 0.0 | 100.0 ± 0.0 | 50.0 ± 0.0 |
| **Images per Class (Min / Med / Max)** | 87 / 87 / 87 | 100 / 100 / 100 | 50 / 50 / 50 |
| **Canonical Splits (Train / Test %)** | 49.3% / 50.7% | 95.1% / 4.9% (unbalanced) | 83.3% / 16.7% (train_mini/val) |
| **Bounding Box Annotations** | ✅ Yes (100% of images) | ✅ Yes (100% of images) | ❌ No (whole image only) |
| **Part / Keypoint Annotations** | ✅ Yes (11 keypoint types) | ✅ Yes (17 keypoint types) | ❌ No |
| **Hierarchical Taxonomy** | ✅ Yes (Species + Subcategories) | ❌ No (Flat 500 species) | ✅ Yes (Full 7-level Linnaean) |
| **Download Archive Size** | ~5.6 GB | ~4.5 GB | ~6.1 GB (Aves mini) |
| **Uncompressed Storage** | ~6.2 GB | ~5.1 GB | ~7.2 GB (Aves mini) |
| **Primary License** | Non-Commercial Academic Research | Flickr Creative Commons Mix / Academic Use | Per-Image Creative Commons |
| **Potential Pretraining Overlap** | Unknown | Plausible | Plausible |

## 3. In-Depth Candidate Profiles

### 3.1 NABirds (North American Birds) — Primary Discovery
- **Origin & Provenance:** Developed by Cornell Lab of Ornithology and Caltech/Visipedia (BMVC 2015). Sourced from high-quality Macaulay Library avian photographic collections.
- **Structure:** 48,562 images across 555 visual categories covering 400 species. Includes explicit distinctions for sex, age (juvenile/adult), and plumage morphs organized into a tree hierarchy (`hierarchy.txt`).
- **Pretraining Overlap:** **Unknown** (no documented DINOv3 pretraining retrieval inclusion; distinct institutional archive).
- **Key Strengths:**
  - Dense auxiliary annotations: Bounding boxes for all images and 11 anatomical part keypoint annotations.
  - Balanced 50/50 canonical train/test split (23,929 train / 24,633 test), ideal for holding out large test splits during hypothesis verification.
  - Moderate archive size (~5.6 GB) that readily supports local development and GPU cluster execution.
- **Limitations:** Geographic bias restricted to North American avifauna; non-commercial academic license terms.

### 3.2 Birdsnap — Cross-Dataset Validation / Transfer
- **Origin & Provenance:** Berg et al. (Columbia University / CVPR 2014). Sourced from Flickr.
- **Structure:** 500 species with ~100 images per species (49,829 total candidate URLs).
- **Pretraining Overlap:** **Plausible** (Flickr CC images are standard in foundation model web scrapes, though specific DINOv3 exposure is unproven).
- **Key Strengths:** Detailed 17 part keypoint annotations; uniform species distribution.
- **Critical Limitations:** Severe link rot in original URLs; unbalanced/small standard test split (2,443 images; 4.9%).

### 3.3 iNaturalist 2021 (Aves Candidate Subset) — Future Scale Expansion
- **Origin & Provenance:** FGVC8 / iNaturalist (CVPR 2021). Citizen science observations.
- **Proposed Bounded Subset:** Filtering taxonomic class `Aves` within `train_mini.json` (~1,486 species × 50 images = 74,300 images) and `val.json` (~1,486 species × 10 images = 14,860 images).
- **Pretraining Overlap:** **Plausible** (iNaturalist observations are heavily crawled in open web datasets).
- **Key Strengths:** Global geographic/taxonomic coverage; in-the-wild environmental diversity; 7-rank taxonomy.
- **Critical Limitations:** No part keypoints or bounding boxes; full dataset is 224GB.

## 4. Multi-Dataset Evaluation Protocol Decision (Exp 001)

Per Decision Record [0002-discovery-dataset.md](file:///Users/ayushsolanki/Desktop/Projects/ml-exp/vision-feature-lab/docs/decisions/0002-discovery-dataset.md), dataset roles are locked:
- **Primary Discovery:** NABirds (train split, 23,929 images)
- **Held-Out Validation:** NABirds (test split, 24,633 images)
- **Cross-Dataset Validation:** Birdsnap (~49.8K images, 500 species)
- **Semantic / Part Evaluation:** CUB-200-2011 (11.8K images, 312 binary attributes; Note: Documented pretraining overlap)
- **Future Scale Expansion:** iNaturalist 2021 (Aves subset)

### Critical Isolation Rule
> **NABirds and Birdsnap part/keypoint annotations, bounding boxes, and class labels must remain strictly outside the SAE training path and may only be used for evaluation, spatial validation, or analysis.**