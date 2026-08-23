# Vision Feature Lab — Discovering and Intervening on Learned Visual Features

[![CI](https://github.com/anomalyco/vision-feature-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/anomalyco/vision-feature-lab/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Can sparse autoencoders recover human-interpretable visual features from DINOv3 without semantic supervision, and do those features generalize?

Not a classification demo. An **experimental ML engineering** project: frozen `DINOv3 ViT-B/16` → internal representation → Sparse Autoencoder (SAE) → feature discovery → quantitative validation → cross-dataset generalization → controlled intervention vs random controls.

**Primary discovery dataset (locked, Exp 001):** NABirds (23,929 train / 24,633 test, 555 categories, 48,562 images). See [docs/decisions/0002-discovery-dataset.md](docs/decisions/0002-discovery-dataset.md).

---

## Table of Contents

1. [Research Question](#research-question)
2. [Status & Progress](#status--progress)
3. [Dataset Roles (Locked)](#dataset-roles-locked)
4. [Architecture](#architecture)
5. [Project Structure](#project-structure)
6. [Quickstart (Local)](#quickstart-local)
7. [Configuration](#configuration)
8. [Phase 3 — Representation Reconnaissance (Kaggle-only)](#phase-3--representation-reconnaissance-kaggle-only)
9. [Code Quality](#code-quality)
10. [Reproducibility](#reproducibility)
11. [Limitations](#limitations)
12. [Roadmap](#roadmap)
13. [Citations](#citations)

---

## Research Question

Primary:

> Can sparse autoencoders recover human-interpretable visual features from DINOv3's internal representations without semantic supervision, and do those features generalize beyond the data used to discover them?

Secondary: which representation (CLS / patch / register / intermediate layer) is best for discovery, how sparse while retaining reconstruction, visual vs quantitative vs causal (intervention) evidence, and failure modes.

Hypothesis is **not** assumed — negative results are first-class (AGENTS.md §3.6).

---

## Status & Progress

| Phase | Milestone | Status | Key Artifact |
|---|---|---|---|
| 0 | Research & dataset selection | ✅ Done | `docs/decisions/0002-discovery-dataset.md` |
| 1 | Repository foundation | ✅ Done | `pyproject.toml`, `src/`, `pytest` green, `ci.yml` minimal |
| 2 | Dataset pipeline | ✅ Done | Adapters + reconnaissance (`src/vision_feature_lab/data/`) |
| 3 | DINOv3 representation recon | ✅ Code done — **execution Kaggle-only** | `src/vision_feature_lab/models/`, `docs/decisions/0003-representation-selection.md`, `configs/representation/experiment_001.yaml` |
| 4 | Activation extraction | ⏳ Next | `NABirds → DINOv3 → shards` |
| 5 | SAE | ⏳ Planned | Encoder/decoder + sparsity |
| 6+ | Atlas / Eval / Intervention / Kaggle notebook | ⏳ Planned | See `TASKS.md` |

**Detailed checklist:** [TASKS.md](TASKS.md)

Code is intentionally **small and divided** (avg ~250 LOC/file, max 536 LOC) — not monolithic dumps. `ruff` enforces style; CI is minimal (single Python 3.11 job, no model download).

---

## Dataset Roles (Locked)

Per [0002](docs/decisions/0002-discovery-dataset.md) and AGENTS.md §9:

```text
                 NABirds 48.6K
                      │
                      ▼
                DINOv3 ViT-B/16 (frozen)
                      │
                      ▼
             representation selection
                 (patch_tokens, layer 11)
                      │
                      ▼
                     SAE
                      │
              ┌───────┼───────┐
              ▼       ▼       ▼
           NABirds  Birdsnap  CUB
           held-out transfer  attributes
              └───────┼───────┘
                      ▼
               FEATURE EVALUATION
                      ▼
                 INTERVENTION vs RANDOM CONTROL
```

| Role | Dataset | Scale | Notes |
|---|---|---|---|
| Primary discovery | **NABirds** train | 23,929 | SAE training (no labels) |
| Held-out validation | **NABirds** test | 24,633 | Within-distribution |
| Cross-dataset | **Birdsnap** | ~49.8K, 500 spp | Transfer test |
| Semantic / part | **CUB-200-2011** | 11.8K, 312 attrs | Post-hoc grounding; **documented pretraining overlap** |
| Future scale | **iNaturalist 2021** `train_mini` Aves | ~74.3K | Exp 001 **must not** use as discovery |

> **Isolation rule:** Part/keypoint, bbox, class labels stay **outside** SAE training path — evaluation only.

---

## Architecture

```text
vision-feature-lab/
├── src/vision_feature_lab/
│   ├── data/
│   │   ├── adapters/       # NABirds, Birdsnap, iNat2021 — unified ImageRecord
│   │   └── reconnaissance/ # analyzer, statistics, image_inspector, reporting
│   ├── models/             # Kaggle-only DINOv3 loader, representations, reporting
│   │   ├── loader.py       # _is_kaggle() guard, no local download
│   │   ├── representations.py # CLS/patch/register/layers, stats, comparison
│   │   └── runner.py       # representation-recon CLI (skips locally)
│   └── utils/              # io, logging, seeds
├── configs/
│   ├── reconnaissance/     # nabirds.yaml, birdsnap.yaml, etc.
│   └── representation/     # experiment_001.yaml (locked patch_tokens)
├── docs/decisions/         # 0002, 0003
├── tests/                  # test_reconnaissance.py (2 lightweight tests)
└── kaggle/                 # (future) notebook — GitHub is source of truth
```

Design principles: frozen backbone (AGENTS.md §5.1), explicit `RepresentationConfig` (never hard-code layer), deterministic ranking, Google-style docstrings, `ruff` clean.

---

## Quickstart (Local)

No model download on local/CI by policy. Dataset reconnaissance works with **curated fallback** (no download needed).

```bash
git clone https://github.com/anomalyco/vision-feature-lab.git
cd vision-feature-lab
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1. Lint + tests (no download)
ruff check src/ tests/
ruff format --check src/ tests/
pytest -q  # 2 passed

# 2. Dataset reconnaissance — comparative (local, no download)
dataset-recon --dataset compare --output-dir reports/reconnaissance --inspect-images 0
cat reports/reconnaissance/dataset_reconnaissance_report.md
cat reports/reconnaissance/dataset_comparison.csv

# Or single dataset with local files:
dataset-recon --dataset nabirds --data-dir /path/to/nabirds --output-dir reports/reconnaissance

# 3. Representation reconnaissance — intentionally skips locally
representation-recon --output-dir reports/representation
# → INFO Skipping representation reconnaissance: not on Kaggle (expected locally)
```

See [docs/guides/phase_3_kaggle_guide.md](docs/guides/phase_3_kaggle_guide.md) for Kaggle execution.

---

## Configuration

- `configs/reconnaissance/*.yaml` — dataset recon params
- `configs/representation/experiment_001.yaml` — **locked** for Exp 001:

```yaml
model: { name: DINOv3 ViT-B/16, variant: vitb16, weights: facebook/dinov3-vitb16, frozen: true, load_mode: kaggle_only }
representation: { type: patch_tokens, layer: 11, token_selection: all_patches, normalization: none, input_resolution: 224, patch_size: 16, embed_dim: 768 }
```

Use `load_yaml` / `RepresentationConfig` — never hard-code layer in training code.

---

## Phase 3 — Representation Reconnaissance (Kaggle-only)

**Goal:** Decide which DINOv3 representation the SAE will learn **before** training (AGENTS.md §5.3). Not assumed to be CLS.

Candidates profiled: CLS (`1×768`), patch tokens (`196×768` @224/16), register tokens (`4×768`), intermediate layers (`3,7,11`), all tokens (`201×768`).

**Locked decision for Exp 001 — [0003](docs/decisions/0003-representation-selection.md):** `patch_tokens` final layer (`layer 11`), `768`-dim per patch, `all_patches`, `none` normalization. Rationale: dense spatial structure → ~4.7M tokens from NABirds-train, enables spatial validation vs part keypoints.

**Kaggle guide:** [docs/guides/phase_3_kaggle_guide.md](docs/guides/phase_3_kaggle_guide.md) — step-by-step notebook, what to observe (shapes, mean≈0, std≈1, no NaN/Inf), artifacts (`representation_profiles.json`, `representation_comparison.csv`, `representation_selection.json`, `dinov3_load_info.json`, `representation_reconnaissance_report.md`), and how to analyze.

Local/CI `representation-recon` exits `0` with skip message — no 300 MB–1 GB download.

---

## Code Quality

- **Ruff** minimal: `py310`, `line 100`, `select [E,F,I]`, `ignore E501` — `ci.yml` runs `ruff check` + `ruff format --check`. `ruff check --fix` / `ruff format` used locally.
- **Google-style docstrings** on every module/class/function (`Args/Returns/Raises/Attributes/Example`).
- **Divided logic:** 18 `src` files, avg 250 LOC (max 536 LOC `representations.py`), single-purpose (e.g., `statistics.py` only `DistributionSummary`, `image_inspector.py` only header parsing).
- **Minimal deps:** `pyyaml`, `numpy`; `torch`/`transformers` lazy-imported only on Kaggle.
- **Tests:** 2 lightweight (`test_reconnaissance.py`), no heavy model tests.

---

## Reproducibility

Every serious run must record: `run_id`, `git commit`, `model weights` (`facebook/dinov3-vitb16`), `dataset version/split`, `representation` (`patch_tokens` layer 11), `seed (42)`, `config`, `artifact paths`, `environment`.

CI keeps local cheap: no network, no GPU. Kaggle adds hardware provenance (`cuda`, `2×T4`) to `dinov3_load_info.json`.

---

## Limitations

- Real DINOv3 forward not yet executed locally — shapes are per spec (196 patches) until Kaggle run.
- CUB has **documented** pretraining overlap — evaluation only, not discovery.
- Birdsnap link rot; NABirds geographically limited (North America).

---

## Roadmap

Next: Phase 4 activation extraction → Phase 5 SAE (encoder/decoder, sparsity, metrics) → Phase 6 atlas → Phase 7 eval (held-out/CUB/Birdsnap) → Phase 8 intervention vs random controls → Phase 9 tracking → Phase 10 Kaggle notebook → Phase 11 README polish. See [TASKS.md](TASKS.md) phases 4–12.

---

## Citations

- Van Horn et al., NABirds (BMVC 2015); Berg et al., Birdsnap (CVPR 2014); Wah et al., CUB-200-2011; Van Horn et al., iNat2021 (CVPR 2021); Oquab et al., DINOv2; Akbari et al., DINOv3.
