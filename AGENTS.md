# [AGENTS.md](http://AGENTS.md)

# Vision Feature Lab

**Repository:** `vision-feature-lab`

**Project title:** Vision Feature Lab — Discovering and Intervening on Learned Visual Features

---

# 0. Project Status

The project is currently in the **feature-extraction and representation-reconnaissance phase** following completion of **Milestone 0: Dataset Reconnaissance**.

Dataset selection is **locked for Experiment 001** (per Decision Record [`docs/decisions/0002-discovery-dataset.md`](docs/decisions/0002-discovery-dataset.md)):

- **Primary discovery dataset:** **NABirds** (train split: 23,929 images; total: 48,562 images)
- **Held-out validation:** **NABirds** (test split: 24,633 images)
- **Cross-dataset generalization:** **Birdsnap** (~49.8K images, 500 species)
- **Semantic / part evaluation:** **CUB-200-2011** (11.8K images, 312 binary attributes, 15 parts)
- **Future scale / domain expansion:** **iNaturalist 2021** (Aves candidate subset: ~74.3K images `train_mini`)
- Vision foundation model: **DINOv3 ViT-B/16**
- Feature-discovery method: **Sparse Autoencoder (SAE)**
- Compute target: **Kaggle 2× NVIDIA T4**
- Development environment: local development plus coding agents
- Public engineering artifact: GitHub
- Public compute/research artifact: Kaggle
- Primary objective: reproducible feature discovery and evaluation
- Secondary objective: controlled representation intervention

### Critical Dataset Constraints for Experiment 001:
1. **Experiment 001 must not use iNaturalist 2021 as its primary discovery dataset. iNaturalist may be introduced as a subsequent scale/domain-generalization experiment.**
2. **NABirds and Birdsnap part/keypoint annotations must remain outside the SAE training path and may only be used for evaluation, spatial validation, or analysis.**


---

# 1. Mission

Vision Feature Lab is a research-oriented machine-learning engineering project investigating whether human-interpretable visual features can be discovered inside a modern pretrained vision foundation model without providing semantic labels to the feature-learning system.

The initial investigation uses a frozen DINOv3 ViT-B/16 backbone and a Sparse Autoencoder trained on selected internal DINOv3 representations.

The project will investigate the following progression:

```text
DISCOVER
    ↓
INTERPRET
    ↓
VALIDATE
    ↓
GENERALIZE
    ↓
INTERVENE
    ↓
COMPARE AGAINST CONTROLS

```

The project is not merely a visualization exercise.

The intended result is a reproducible machine-learning research pipeline that demonstrates:

1. pretrained-model inspection,
2. internal activation extraction,
3. sparse representation learning,
4. feature discovery,
5. feature visualization,
6. quantitative feature evaluation,
7. cross-dataset generalization,
8. controlled feature intervention,
9. statistical comparison against controls,
10. reproducible experiment tracking.

The project should demonstrate genuine ML experimentation and engineering rather than API usage, prompt engineering, or a one-off Kaggle notebook.

---

# 2. Core Research Question

The primary research question is:

> Can sparse autoencoders recover human-interpretable visual features from DINOv3's internal representations without semantic supervision, and do those features generalize beyond the data used to discover them?

Secondary questions:

1. Which DINOv3 representations contain the most useful structure for sparse feature discovery?
2. How sparse can the learned representation become while retaining useful reconstruction quality?
3. Do individual SAE features correspond to visually coherent concepts?
4. Can human hypotheses about discovered features be quantitatively evaluated?
5. Do discovered features generalize to held-out images?
6. Do discovered features generalize across related datasets?
7. Do interventions on discovered features produce predictable changes in a downstream representation or task?
8. Are intervention effects stronger than matched random controls?
9. What types of features remain uninterpretable?
10. What failure modes arise from the SAE, dataset, model representation, or intervention methodology?

The project must not assume that interpretable features will necessarily emerge.

A negative result is valid.

---

# 3. Research Philosophy

## 3.1 Research before implementation

Do not implement an experimental component until its purpose, inputs, outputs, and evaluation criteria are understood.

If an implementation choice could materially affect the scientific interpretation of the experiment, surface the choice before coding.

Do not silently choose between materially different methodologies.

---

## 3.2 Reproducibility over cleverness

Every reported result should be traceable to:

- source code,
- configuration,
- model identifier,
- model weights/version,
- dataset identifier,
- dataset version or subset definition,
- random seed,
- environment information,
- source-control revision,
- experiment identifier,
- generated artifacts.

A result that cannot be reproduced or explained is not considered a finished result.

---

## 3.3 Evidence over narrative

Do not claim that a feature represents a concept merely because several visually interesting examples look similar.

Feature interpretation should use multiple forms of evidence where practical:

- top activating examples,
- bottom/non-activating examples,
- held-out examples,
- activation statistics,
- consistency across samples,
- independent semantic annotations,
- quantitative selectivity,
- cross-dataset evaluation,
- intervention results where appropriate.

Visualizations are evidence, not proof by themselves.

---

## 3.4 Discovery and evaluation must remain separate

The system must distinguish:

### Discovery

Finding features using DINOv3 activations.

### Interpretation

Forming a hypothesis about what a discovered feature represents.

### Validation

Testing that hypothesis on held-out data.

### Generalization

Testing the feature on an independent dataset or distribution.

### Intervention

Manipulating the feature and measuring an effect.

These stages must not be conflated.

---

## 3.5 Controls are mandatory for causal claims

An intervention result must not be described as causal merely because modifying an internal representation changes an output.

Where an intervention experiment is performed, establish appropriate controls.

Possible controls include:

- random directions,
- matched-magnitude random perturbations,
- unrelated SAE features,
- baseline/no-intervention samples,
- feature-matched controls.

The control methodology must be documented before interpreting the result.

---

## 3.6 Negative results are first-class results

Do not delete, hide, or rewrite failed experiments merely because they make the project look less polished.

Record meaningful:

- failed experiments,
- unstable training,
- dead features,
- ineffective interventions,
- unexpected behavior,
- unsupported hypotheses,
- dataset problems,
- representation problems.

A documented failed experiment is preferable to an undocumented successful-looking result.

---

## 3.7 No cherry-picking without disclosure

Feature examples must not be selected solely because they make a compelling figure.

Prefer:

1. deterministic ranking,
2. automated selection,
3. fixed top-k rules,
4. predefined evaluation criteria.

If manual curation is used for presentation, explicitly label it as manual curation.

The underlying quantitative analysis must remain reproducible.

---

# 4. AI-Assisted Development Policy

AI coding agents may be used extensively.

However:

- generated code must be reviewed,
- important algorithms must be understood by the project owner,
- agents must not invent scientific claims,
- agents must not fabricate benchmark results,
- agents must not report tests as passing unless they were actually run,
- agents must not claim an experiment completed when it did not,
- agents must not introduce dependencies without justification,
- agents must not conceal uncertainty,
- agents must not silently change research methodology.

The purpose of AI coding agents is to increase development velocity.

They do not replace research judgment.

---

# 5. Model

## 5.1 Initial model

The initial model is:

**DINOv3 ViT-B/16**

The vision backbone is frozen during the initial SAE experiments.

Do not fine-tune the DINOv3 backbone in the first experiment.

The exact pretrained weight identifier must be stored in experiment metadata.

---

## 5.2 Model selection rationale

DINOv3 ViT-B/16 is intentionally selected as the first model because:

- it is a modern vision foundation model,
- it is small enough for practical experimentation,
- it provides rich visual representations,
- it provides patch-level representations,
- it provides CLS/global representations,
- it provides register/storage-token representations,
- it is feasible to run repeatedly on Kaggle 2×T4.

The project should not immediately use the largest available DINOv3 model.

The goal is to understand the representation and run many controlled experiments rather than spend the entire compute budget on one large model.

---

## 5.3 Representation selection

Do not assume in advance that the final CLS representation is the correct representation for SAE training.

The initial reconnaissance experiment should investigate candidate representations including:

- CLS token,
- patch tokens,
- register/storage tokens,
- intermediate transformer-block representations,
- final transformer-block representations.

The exact representation must be selected through a documented experiment.

The selected representation must be stored in configuration.

Example:

```text
model:
  name: DINOv3 ViT-B/16
  weights: <exact-weight-identifier>

representation:
  type: patch_tokens
  layer: <selected-layer>
  normalization: <documented-choice>

```

Do not hard-code a layer throughout the codebase.

---

# 6. Dataset Strategy

The project deliberately uses **dataset roles** rather than assuming one dataset must perform every function.

The locked dataset strategy for **Experiment 001** is:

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

This structure is intentional:
A dataset used to discover features should not automatically be treated as independent evidence that those features are meaningful.

---

# 7. Discovery Datasets

The primary discovery dataset for **Experiment 001** is **locked**:

**Primary Discovery Dataset: NABirds** (per Decision Record [`docs/decisions/0002-discovery-dataset.md`](docs/decisions/0002-discovery-dataset.md))

---

## 7.1 NABirds (Primary Discovery Dataset)

NABirds won as the primary discovery dataset following Milestone 0 reconnaissance.

### Core Rationale:
1. **Balanced Canonical Partition:** 50/50 canonical train/test split (23,929 train / 24,633 test; 49.3% vs 50.7%) provides large, uncompromised sample volume for held-out validation without data leakage.
2. **Dense Auxiliary Grounding Annotations:** 100% bounding box coverage and 11 anatomical part keypoint annotations (beak, crown, eye, nape, wings, tail, etc.) allow automated programmatic verification of spatial feature selectivity.
3. **Structured Hierarchy:** 555 visual categories covering 400 species with explicit hierarchical distinctions for sex, age (juvenile/adult), and plumage morphs.
4. **Curated Provenance:** High-resolution photographs from the Cornell Lab of Ornithology Macaulay Library.
5. **Manageable Footprint:** Archive size ~5.6 GB (uncompressed ~6.2 GB).
6. **Pretraining Overlap Status:** **Unknown** (institutional Macaulay Library collection, distinct from generic open web scrape dumps).

### Constraints:
- Do not use species labels as SAE training supervision.
- **NABirds part/keypoint annotations, bounding boxes, and class labels must remain outside the SAE training path and may only be used for evaluation, spatial validation, or analysis.**

---

## 7.2 Birdsnap (Cross-Dataset Validation / Transfer)

Birdsnap is locked for **cross-dataset generalization and transfer testing**.

It contains approximately 49,829 images covering 500 North American bird species (~100 images/species) with 17 part keypoint annotations.

### Research Role & Caveats:
- **Role:** Evaluating whether SAE features discovered on NABirds transfer to an independently collected bird distribution.
- **Pretraining Overlap:** **Plausible** (scraped from Flickr in 2014; Flickr CC imagery is standard in web pretraining corpora like YFCC100M/LAION).
- **Known Limitations:** Severe link rot in original URLs; standard test split is unbalanced and small (2,443 images; only 4.9%), making it unsuitable as the primary discovery dataset.
- **Isolation Rule:** Part annotations and species labels must remain outside the SAE training path.

---

## 7.3 iNaturalist 2021 (Future Scale & Domain Expansion)

iNaturalist 2021 is designated as a **future scale-up and domain-generalization dataset**.

### Constraints:
- **Experiment 001 must not use iNaturalist 2021 as its primary discovery dataset.** iNaturalist may be introduced as a subsequent scale/domain-generalization experiment.
- If selected in future experiments, use a documented, reproducible candidate subset (e.g. `Aves` class in `train_mini`: ~1,486 species × 50 images = 74,300 images).
- **Pretraining Overlap:** **Plausible** (widely scraped in open web crawls).

---

# 8. Semantic Evaluation Dataset

## 8.1 CUB-200-2011 (Semantic & Part Evaluation)

CUB-200-2011 is locked as the **semantic and part evaluation dataset**.

Its value lies in its dense annotations:
- 200 bird species,
- 312 binary visual attributes (e.g. wing color, bill shape, breast pattern),
- 15 part location keypoints,
- Bounding boxes.

These annotations provide external evaluation signals to quantitatively test hypotheses about discovered SAE features without manual inspection.

---

## 8.2 Pretraining Overlap Taxonomy & Rigorous Evidence Standard

Do not use subjective ratings (such as "Medium" or "High" leakage) in documentation. Instead, classify potential pretraining overlap into evidence-based categories:

| Dataset | Potential Overlap Classification | Documented Evidence | Scientific Implication |
| :--- | :--- | :--- | :--- |
| **CUB-200-2011** | **Documented** | DINOv3 supplementary material explicitly lists CUB among retrieval-curated data used in pretraining. | Cannot serve as primary discovery or unbiased generalization benchmark; restricted to post-hoc attribute grounding. |
| **Birdsnap** | **Plausible** | Scraped from Flickr in 2014; Flickr CC imagery is widely present in web pretraining corpora (YFCC100M, LAION). | Plausible representation exposure; suitable for transfer testing with documented caveat. |
| **NABirds** | **Unknown** | Institutional collection from Cornell Lab Macaulay Library; not a standard open web scrape dump. | Primary discovery baseline; cleanest institutional provenance among candidate bird sets. |
| **iNaturalist 2021** | **Plausible** | Citizen science platform widely scraped in open web crawls and foundation benchmarks. | Reserved for future domain expansion experiments. |

---

# 9. Dataset Roles (Locked for Experiment 001)

Every experiment must explicitly classify datasets into one or more roles:

### Discovery
**NABirds (train split, 23,929 images)** — Used to generate DINOv3 activations and train the SAE unsupervised.

### Validation / Within-Distribution Generalization
**NABirds (test split, 24,633 images)** — Canonical held-out split to test feature activation consistency.

### Cross-Dataset Generalization
**Birdsnap (500 species, ~49.8K images)** — Independent dataset used to test whether feature hypotheses transfer.

### Semantic Evaluation & Grounding
**CUB-200-2011 (11.8K images)** — Contains external attribute/part annotations used only to evaluate discovered features.

### Scale / Domain Generalization (Future Work)
**iNaturalist 2021 (Aves candidate subset)** — Real-world wild observations reserved for subsequent scale experiments.


---

# 10. No Semantic Leakage

This is a core research rule.

For unsupervised SAE feature discovery:

Semantic labels must not be provided to the SAE.

This includes:

- species labels,
- class labels,
- attributes,
- part annotations,
- bounding boxes,
- human-generated concept labels,
- generated semantic descriptions.

**NABirds and Birdsnap part/keypoint annotations must remain outside the SAE training path and may only be used for evaluation, spatial validation, or analysis.**

The intended training path is:

```text
image
  ↓
DINOv3
  ↓
internal activation
  ↓
SAE

```

Metadata remains outside that path:

```text
image
  ├────→ DINOv3 → activation → SAE
  │
  └────→ metadata → evaluation only

```

If a future experiment intentionally introduces semantic supervision, it must be a separate experiment with a clearly documented change in methodology.

---

# 11. Dataset Reconnaissance

Before selecting the primary discovery dataset, perform a lightweight reconnaissance experiment.

For each candidate dataset, record:

- number of available images,
- number of classes/species,
- image resolution distribution,
- corrupted/unreadable images,
- duplicate rate where practical,
- class imbalance,
- metadata completeness,
- annotation availability,
- download reliability,
- licensing/usage restrictions,
- likely overlap with model pretraining data,
- storage requirements,
- estimated activation-extraction cost,
- suitability for cross-dataset evaluation.

The reconnaissance should not train the SAE.

Its purpose is to make an informed dataset decision.

The dataset decision must be recorded in:

```text
docs/decisions/

```

Example:

```text
docs/decisions/
0001-model-selection.md
0002-discovery-dataset.md
0003-representation-selection.md

```

---

# 12. Dataset Splitting

Dataset splitting must happen **before feature discovery** for experiments that claim held-out generalization.

The split must be reproducible.

Record:

- split strategy,
- seed,
- proportions,
- grouping strategy,
- duplicate handling.

Where multiple images depict the same underlying subject or near-identical capture, investigate whether random image-level splitting could produce leakage.

Prefer subject/group-aware splitting when metadata supports it.

Do not create the held-out set after inspecting feature activations.

---

# 13. Dataset Preprocessing

Preprocessing must be explicit.

Record:

- image resize,
- crop strategy,
- normalization,
- color handling,
- corrupted-image handling,
- augmentation policy.

For initial feature extraction, avoid unnecessary augmentation.

The purpose of the initial experiment is to understand the pretrained representation, not to create a new supervised training regime.

If augmentations are later used, treat them as an experimental variable.

---

# 14. Data Quality

Before serious activation extraction:

- validate image readability,
- validate expected metadata,
- detect invalid samples,
- check duplicates where practical,
- inspect class distribution,
- inspect image dimensions,
- record dataset statistics,
- verify train/validation/test separation.

Data validation must produce machine-readable metrics where practical.

---

# 15. Dataset Licensing and Provenance

For every dataset, record:

- official source,
- dataset version,
- license/usage terms,
- download instructions,
- preprocessing performed,
- subset-selection method,
- checksum or version identifier where practical.

Do not commit datasets to Git.

Do not redistribute dataset images unless the dataset terms explicitly permit it.

The repository should contain metadata and instructions sufficient for a user to obtain the dataset through its official source.

---

# 16. Experimental Pipeline

The intended pipeline is:

```text
Dataset reconnaissance
        ↓
Dataset decision
        ↓
Data validation
        ↓
Reproducible split
        ↓
Image preprocessing
        ↓
Frozen DINOv3
        ↓
Internal activation extraction
        ↓
Activation validation
        ↓
Representation reconnaissance
        ↓
SAE training
        ↓
Training diagnostics
        ↓
Feature activation analysis
        ↓
Feature ranking
        ↓
Feature visualization
        ↓
Feature interpretation
        ↓
Held-out validation
        ↓
Cross-dataset evaluation
        ↓
Feature intervention
        ↓
Random / matched control
        ↓
Statistical analysis
        ↓
Reports and artifacts

```

Every stage must have a clear input/output contract.

---

# 17. Sparse Autoencoder

The SAE is a central research component.

Conceptually:

```text
DINOv3 activation
       ↓
    encoder
       ↓
sparse latent features
       ↓
    decoder
       ↓
reconstructed activation

```

The implementation must expose:

- input dimension,
- latent dimension,
- encoder,
- decoder,
- latent activations,
- reconstruction,
- sparsity behavior,
- feature activation statistics.

The SAE must be independently testable.

Do not build a generalized SAE framework before the first experiment demonstrates the need for one.

---

# 18. SAE Training

Initial training should use a simple, transparent objective.

The exact loss formulation is a research decision and must be documented.

Potential components may include:

- reconstruction loss,
- sparsity penalty,
- optional normalization constraints.

Do not introduce complex regularization without a reason.

Initial experiments should establish a baseline before tuning aggressively.

---

# 19. SAE Metrics

At minimum track:

- total loss,
- reconstruction loss,
- sparsity penalty,
- average L0/L1 activity as appropriate,
- explained variance or equivalent reconstruction metric,
- dead-feature count,
- dead-feature proportion,
- validation reconstruction loss,
- training throughput,
- memory usage where useful.

Do not optimize a metric solely because it improves numerically.

A low reconstruction loss does not automatically imply interpretable features.

---

# 20. Feature Discovery

For every SAE feature:

1. compute activations across the relevant discovery set,
2. rank samples by activation,
3. retrieve top-k samples,
4. optionally retrieve bottom-k samples,
5. visualize them,
6. calculate activation statistics,
7. generate a feature record,
8. evaluate the feature on held-out data.

Feature ranking must be programmatic.

Example feature record:

```text
feature_id:
activation_mean:
activation_std:
activation_frequency:
top_k:
bottom_k:
dataset:
split:
model:
representation:
sae_checkpoint:
hypothesis:
evaluation_metrics:

```

---

# 21. Feature Interpretation

Feature naming must reflect evidence.

Do not immediately label a feature:

> "stripe detector"

Instead use:

> "Feature 137 — hypothesized stripe-related"

until evidence supports the interpretation.

Possible evidence:

- visual coherence,
- held-out consistency,
- semantic annotation correlation,
- selectivity,
- cross-dataset consistency,
- intervention behavior.

A feature may represent:

- a semantic object,
- a visual texture,
- a shape,
- a color,
- a local part,
- a pose,
- a background,
- a photographic artifact,
- multiple correlated concepts,
- or something currently uninterpretable.

Do not force every feature into a human-readable category.

---

# 22. Feature Evaluation

Separate feature evaluation into three levels.

## Level 1 — Visual coherence

Do the top activating images appear related?

## Level 2 — Quantitative semantic association

Does activation correlate with an independent annotation or predefined visual concept?

## Level 3 — Intervention

Does modifying the feature produce a measurable downstream effect?

A feature may succeed at Level 1 without succeeding at Levels 2 or 3.

Do not collapse these claims.

---

# 23. Cross-Dataset Generalization

Where practical, features discovered using one dataset should be evaluated on another dataset.

Example:

```text
NABirds
   ↓
DINOv3
   ↓
SAE
   ↓
Feature 271
   ↓
hypothesis: "beak-related"
   ↓
CUB / Birdsnap
   ↓
held-out evaluation

```

This is a major part of the project's scientific value.

If a feature appears interpretable only on the dataset used to discover it, document that limitation.

Do not call it a general visual feature without evidence.

---

# 24. Intervention Methodology

Interventions are a high-risk component.

Before implementing interventions, document:

- exact intervention location,
- original activation,
- SAE feature vector,
- transformation from SAE feature to model representation,
- intervention magnitude,
- intervention direction,
- downstream quantity being measured,
- control condition,
- number of trials,
- success criterion.

Do not use arbitrary "set feature to maximum" interventions as the only experiment.

Prefer controlled intervention magnitudes.

For example:

```text
0.25×
0.50×
1.00×
2.00×

```

relative to a documented baseline or normalized feature scale.

The actual magnitudes must be selected after inspecting the activation distribution.

---

# 25. Downstream Evaluation

DINOv3 is primarily a vision representation model.

Therefore, do not invent a fake classification output solely to make the intervention visually appealing.

The intervention must be evaluated through a legitimate downstream quantity.

Potential approaches include:

- representation-space change,
- linear probe behavior,
- retrieval behavior,
- similarity to concept-labelled examples,
- semantic probe output,
- another justified downstream task.

The exact downstream evaluation must be chosen and documented before making causal claims.

---

# 26. Random Controls

For intervention experiments, compare learned-feature interventions against appropriate random controls.

Potential controls:

- random directions with matched norm,
- random SAE features,
- unrelated features,
- shuffled feature assignments.

The control must be comparable in magnitude and experimental conditions.

Do not compare a large learned intervention against a tiny random perturbation.

---

# 27. Statistical Evaluation

For repeated experiments, report uncertainty.

Potential methods:

- confidence intervals,
- bootstrap intervals,
- paired comparisons,
- effect sizes,
- permutation/randomization tests.

The statistical method must match the experiment.

Do not use statistical tests merely for presentation.

---

# 28. Experiment Tracking

Use an experiment-tracking system when it materially improves reproducibility.

Candidates include:

- MLflow,
- Weights &amp; Biases,
- another justified experiment tracker.

Do not use multiple systems without a concrete reason.

The chosen system must answer:

> What did we run, with which configuration, on which data, using which code, and what happened?

Track:

```text
run_id
experiment_id
git_commit
model
model_weights
dataset
dataset_version
dataset_split
representation
layer
seed
sae_configuration
training_configuration
metrics
artifact_paths
environment

```

The exact tracker is not yet locked.

It should be selected after the repository foundation exists and actual requirements are understood.

---

# 29. Observability

Long-running pipeline stages should emit structured logs.

Track where appropriate:

## Data

- images discovered,
- images accepted,
- images rejected,
- corrupted images,
- duplicate count,
- class distribution.

## Activation extraction

- samples processed,
- failed samples,
- tensor shape,
- NaN count,
- Inf count,
- mean,
- standard deviation,
- throughput,
- elapsed time,
- GPU memory.

## SAE

- training step,
- loss,
- reconstruction loss,
- sparsity,
- dead features,
- validation metrics,
- throughput.

## Feature discovery

- number of features analyzed,
- activation distribution,
- top-k generation status,
- artifact generation status.

## Intervention

- number of trials,
- failures,
- intervention magnitude,
- effect size,
- control effect,
- success rate.

Logs must not contain:

- API keys,
- credentials,
- unnecessary personal information,
- private data.

---

# 30. Configuration

Experimental parameters must not be scattered throughout Python source files.

Use explicit configuration.

Configuration should eventually cover:

```text
model:
  name:
  weights:

dataset:
  name:
  version:
  role:
  split:

representation:
  type:
  layer:
  token_selection:
  normalization:

sae:
  input_dim:
  latent_dim:
  sparsity:
  loss:

training:
  seed:
  batch_size:
  learning_rate:
  steps:
  checkpoint_interval:

evaluation:
  top_k:
  held_out_split:
  semantic_metrics:

intervention:
  magnitudes:
  control_type:
  trials:

tracking:
  enabled:
  project:
  run_name:

artifacts:
  output_directory:

```

Exact configuration format may be YAML, TOML, or another justified format.

---

# 31. Reproducibility

Every serious experiment must record:

- random seed,
- Python version,
- PyTorch version,
- CUDA version,
- relevant package versions,
- model identifier,
- model weights,
- dataset identifier,
- dataset version,
- dataset subset definition,
- configuration,
- source-control commit,
- experiment identifier.

Do not claim complete determinism when framework or GPU behavior prevents it.

Document known nondeterministic operations.

---

# 32. Repository Architecture

The repository should separate:

- reusable code,
- experiment orchestration,
- configuration,
- tests,
- documentation,
- generated artifacts.

Initial target:

```text
vision-feature-lab/
│
├── AGENTS.md
├── README.md
├── LICENSE
├── pyproject.toml
├── .gitignore
├── .python-version
│
├── src/
│   └── vision_feature_lab/
│       ├── __init__.py
│       │
│       ├── data/
│       ├── models/
│       ├── activations/
│       ├── sae/
│       ├── features/
│       ├── intervention/
│       ├── experiments/
│       └── utils/
│
├── scripts/
│
├── configs/
│   ├── development/
│   ├── experiments/
│   └── kaggle/
│
├── tests/
│   ├── unit/
│   └── integration/
│
├── docs/
│   ├── methodology.md
│   ├── experiment_protocol.md
│   ├── architecture.md
│   ├── findings.md
│   └── decisions/
│
├── reports/
│   └── figures/
│
└── kaggle/

```

This structure is provisional.

Do not create every file or directory immediately.

Build incrementally.

---

# 33. Kaggle Architecture

Kaggle is a compute and research-demonstration environment.

GitHub remains the source of truth.

The Kaggle notebook should:

- obtain the project from GitHub,
- install the package,
- select a documented experiment configuration,
- detect available hardware,
- execute the experiment,
- visualize metrics,
- visualize discovered features,
- present evaluation results,
- present intervention results,
- document limitations,
- link to GitHub.

The Kaggle notebook must not contain the core implementation of:

- SAE,
- activation extraction,
- feature ranking,
- feature evaluation,
- intervention logic,
- experiment metrics.

Those belong in the Python package.

---

# 34. Kaggle Notebook Philosophy

The Kaggle notebook should be a **research report that happens to execute on GPU**.

It should contain:

1. Research question
2. Why this matters
3. Model
4. Dataset roles
5. Experimental design
6. Representation extraction
7. SAE architecture
8. Training diagnostics
9. Feature discovery
10. Feature visualizations
11. Semantic evaluation
12. Cross-dataset evaluation
13. Intervention
14. Random control
15. Statistical results
16. Failure cases
17. Limitations
18. Conclusions
19. Reproducibility information

It should not simply be:

```text
pip install
git clone
python train.py
print(result)

```

The implementation remains in GitHub, but the Kaggle notebook must explain and demonstrate the experiment comprehensively.

---

# 35. GitHub / Kaggle Relationship

GitHub is the canonical source of:

- code,
- configuration,
- tests,
- experiment definitions,
- methodology,
- documentation.

Kaggle is the public demonstration of:

- GPU execution,
- experiment narrative,
- metrics,
- visualizations,
- research results.

Preferred flow:

```text
GitHub
   ↓
install package
   ↓
load configuration
   ↓
run experiment
   ↓
generate artifacts
   ↓
visualize results

```

The Kaggle notebook should identify the Git commit or project version from which it was executed.

---

# 36. Testing

Tests are required for important deterministic logic.

At minimum test:

- configuration validation,
- dataset split integrity,
- tensor shapes,
- DINOv3 feature extraction interfaces,
- SAE forward pass,
- reconstruction dimensions,
- loss calculation,
- sparsity calculation,
- feature ranking,
- deterministic ranking,
- feature serialization,
- intervention transformations.

Integration tests should cover critical pipeline boundaries.

Do not attempt to unit-test the correctness of DINOv3 itself.

Tests should run locally without GPUs where practical.

GPU tests may be separated.

---

# 37. Data Leakage Tests

The pipeline must include tests or validation checks for:

- train/validation overlap,
- duplicate image paths,
- duplicate identifiers,
- accidental label propagation,
- semantic metadata entering the SAE pipeline,
- evaluation samples appearing in discovery artifacts.

If a semantic label is passed into a function involved in SAE training, the design should make that difficult or impossible.

---

# 38. Artifact Management

Generated artifacts may include:

- activation shards,
- SAE checkpoints,
- feature tables,
- experiment logs,
- contact sheets,
- plots,
- evaluation results,
- intervention results.

Large artifacts must not be committed directly to Git.

Use an appropriate artifact store, Kaggle output, release asset, or external storage.

Small representative figures may be committed under:

```text
reports/figures/

```

when useful for project documentation.

---

# 39. Research Decision Records

Material methodological decisions should be recorded under:

```text
docs/decisions/

```

Each decision should contain:

```text
Context
Options considered
Decision
Rationale
Consequences

```

Initial likely decisions:

```text
0001-model-selection.md
0002-discovery-dataset.md
0003-representation-selection.md
0004-sae-objective.md
0005-evaluation-protocol.md
0006-intervention-protocol.md

```

Do not create decision records for trivial implementation details.

---

# 40. Experiment Records

Each meaningful experiment should record:

```text
Experiment ID:
Date:
Git commit:
Model:
Model weights:
Dataset:
Dataset role:
Dataset version:
Dataset split:
Representation:
Layer:
Token selection:
SAE configuration:
Seed:
Training configuration:
Metrics:
Artifacts:
Results:
Interpretation:
Failure modes:
Limitations:
Next step:

```

The exact storage mechanism may evolve.

Experimental provenance must not be lost.

---

# 41. Research Integrity

The project must distinguish:

### Observed

Directly measured from an experiment.

### Inferred

A conclusion supported by observations but not directly measured.

### Hypothesized

A proposed explanation requiring further testing.

### Illustrative

An example included for communication rather than statistical evidence.

Never present a hypothesis as an observation.

---

# 42. Feature Naming

Feature names should initially be generated as identifiers:

```text
feature_000137
feature_000412
feature_001024

```

Human descriptions are hypotheses.

Example:

```text
feature_000137
hypothesis: stripe-like texture
confidence: preliminary

```

Do not encode a human interpretation into the feature's canonical identifier.

---

# 43. Visualization Standards

Planned figures include:

1. Dataset statistics
2. DINOv3 representation diagnostics
3. SAE training curves
4. Reconstruction diagnostics
5. Sparsity diagnostics
6. Dead-feature analysis
7. Feature activation distributions
8. Top-activating image grids
9. Held-out feature evaluation
10. Cross-dataset evaluation
11. Intervention effects
12. Random-control comparison

Every figure should have:

- meaningful title,
- labeled axes,
- units where applicable,
- reproducible generation code,
- experiment identifier or provenance where useful.

Do not manually edit results.

---

# 44. Development Workflow

For every non-trivial task:

1. inspect repository state,
2. read relevant documentation,
3. identify affected components,
4. state the implementation plan,
5. implement the smallest correct change,
6. run targeted tests,
7. run broader validation where appropriate,
8. inspect the diff,
9. update documentation/configuration when behavior changes,
10. report actual results.

Do not perform unrelated refactors during experimental work.

---

# 45. Agent Workflow

Coding agents must treat this document as the primary project instruction.

Before modifying code:

- read [AGENTS.md](http://AGENTS.md),
- inspect repository state,
- inspect relevant files,
- inspect tests,
- inspect configuration,
- understand current experiment state.

Agents must not assume that an empty repository means the entire architecture should be generated immediately.

Build incrementally.

When uncertain about a scientific or architectural decision:

**stop and ask.**

Do not silently choose.

---

# 46. Agent Boundaries

## Always

- preserve reproducibility,
- use explicit configuration,
- add tests for important logic,
- verify changes,
- report actual command output,
- distinguish measured results from estimates,
- document material decisions,
- keep generated artifacts out of source directories,
- use seeds where appropriate,
- inspect existing code before editing it.

## Ask first

Ask before:

- changing the DINOv3 model,
- changing the primary discovery dataset,
- changing dataset roles,
- changing the research question,
- changing the definition of feature success,
- introducing a major dependency,
- introducing an experiment-tracking platform,
- changing the intervention methodology,
- changing split methodology,
- deleting experimental evidence,
- changing semantic leakage boundaries,
- changing the primary evaluation methodology,
- introducing substantial infrastructure.

## Never

- fabricate results,
- fabricate metrics,
- fabricate test output,
- claim an experiment ran when it did not,
- claim a feature represents a concept without evidence,
- hide failed experiments solely for presentation,
- commit datasets,
- commit model weights,
- commit secrets,
- commit API keys,
- hard-code personal filesystem paths,
- silently change experiment configuration,
- silently replace the baseline model,
- copy core implementation into the Kaggle notebook,
- add dependencies solely because they sound production-grade,
- optimize presentation at the expense of scientific validity.

---

# 47. Dependency Philosophy

Keep the dependency footprint intentionally small.

Every significant dependency must answer:

> What problem does this dependency solve that the existing stack cannot reasonably solve?

Prefer established libraries for:

- tensor computation,
- DINOv3 loading,
- dataset handling,
- experiment tracking,
- configuration,
- testing,
- visualization.

Do not add infrastructure platforms simply to make the project appear production-grade.

Production quality means:

- reproducible,
- testable,
- observable,
- maintainable,
- documented,
- appropriately instrumented.

It does not mean using the largest possible toolchain.

---

# 48. Local Development

The project must support development without Kaggle.

Local development should support:

- unit tests,
- configuration validation,
- small smoke tests,
- SAE correctness tests,
- feature-ranking tests,
- visualization tests where practical.

GPU-heavy experiments may run on Kaggle.

Code must not assume Kaggle-specific paths.

Environment-specific behavior belongs in configuration.

---

# 49. Kaggle Development

Kaggle-specific configuration belongs under:

```text
configs/kaggle/

```

The notebook must not assume:

- exactly two GPUs,
- specific mount paths,
- cached model paths,
- hidden datasets,
- specific package versions.

Detect and report available hardware.

The experiment should fail clearly if required dependencies or hardware are unavailable.

---

# 50. Git Hygiene

Commits should be small enough to explain.

Preferred examples:

```text
feat: add DINOv3 backbone loader
feat: add dataset reconnaissance utilities
feat: add activation extraction pipeline
test: add activation shape validation
feat: implement sparse autoencoder
test: add SAE reconstruction tests
exp: compare DINOv3 representations
exp: evaluate discovery dataset candidates
feat: add feature activation ranking
feat: add feature contact sheets
exp: evaluate cross-dataset feature transfer
feat: add intervention controls
docs: record representation selection

```

Avoid:

```text
stuff
changes
final
final2
fixed
ai generated

```

Do not rewrite history merely to make the project appear cleaner.

The commit history is part of the research record.

---

# 51. README Strategy

Do not write the final polished README before meaningful results exist.

The README should evolve:

```text
project skeleton
      ↓
research specification
      ↓
validated pipeline
      ↓
initial results
      ↓
final findings

```

The final README must never claim results that are not supported by experiment artifacts.

The README should eventually contain:

- motivation,
- research question,
- methodology,
- architecture,
- dataset strategy,
- key findings,
- figures,
- evaluation,
- limitations,
- reproducibility,
- setup,
- GitHub structure,
- Kaggle notebook,
- citations.

---

# 52. What This Project Is Not

This is not:

- an image classification demo,
- an API integration project,
- a generic fine-tuning tutorial,
- a Kaggle-only notebook,
- a leaderboard optimization project,
- a collection of AI-generated scripts,
- a claim that every neural feature is interpretable,
- a claim that every discovered feature corresponds to a single human concept.

It is:

> an experimental investigation into learned visual representations, sparse feature discovery, feature generalization, and controlled representation intervention.

---

# 53. Initial Technology Direction

Initial direction:

- Python
- PyTorch
- DINOv3 ViT-B/16
- Sparse Autoencoder implemented in-project
- pytest
- explicit experiment configuration
- structured logging
- one justified experiment-tracking system
- matplotlib and/or another justified visualization library

Exact package versions must be established and reproducibly specified once the environment is created.

Do not assume a dependency is necessary before demonstrating the need.

---

# 54. Initial Milestones

## Milestone 0 — Research specification

- finalize research question,
- finalize DINOv3 baseline,
- perform dataset reconnaissance,
- choose discovery dataset,
- define evaluation dataset role,
- define candidate DINOv3 representations,
- define SAE objective,
- define evaluation methodology,
- define intervention methodology.

## Milestone 1 — Repository foundation

- Python package,
- project configuration,
- pytest,
- logging,
- reproducibility utilities,
- minimal CI if useful.

## Milestone 2 — Dataset reconnaissance

- inspect candidate datasets,
- validate downloads,
- collect dataset statistics,
- compare dataset properties,
- document licensing/provenance,
- select discovery dataset.

## Milestone 3 — DINOv3 representation pipeline

- load DINOv3,
- inspect model outputs,
- implement hooks/accessors,
- compare candidate representations,
- validate tensor shapes,
- measure extraction performance.

## Milestone 4 — Activation pipeline

- extract activations,
- validate activations,
- store activation shards,
- record provenance,
- create smoke tests.

## Milestone 5 — SAE

- implement SAE,
- implement loss,
- implement sparsity metrics,
- implement training loop,
- checkpoint,
- track metrics,
- test implementation.

## Milestone 6 — Feature Lab

- rank feature activations,
- retrieve images,
- create contact sheets,
- compute feature statistics,
- generate feature artifacts.

## Milestone 7 — Feature Evaluation

- held-out evaluation,
- semantic evaluation,
- cross-dataset evaluation,
- failure analysis.

## Milestone 8 — Intervention

- implement controlled interventions,
- define controls,
- run repeated trials,
- calculate effect sizes,
- quantify uncertainty.

## Milestone 9 — Research Showcase

- final figures,
- Kaggle notebook,
- README,
- methodology documentation,
- findings,
- limitations,
- reproducibility instructions.

---

# 55. Initial Success Criteria

The first milestone is **not**:

> "Find a cool feature."

The first milestone is:

> A small end-to-end experiment runs reproducibly from dataset loading through DINOv3 activation extraction and SAE training.

Minimum success:

- DINOv3 loads correctly,
- candidate representations can be inspected,
- dataset loads correctly,
- dataset validation works,
- activations are extracted,
- activations pass validation,
- SAE trains,
- reconstruction behaves sensibly,
- sparsity is measurable,
- top activating images can be retrieved,
- results are reproducible with the same configuration and seed.

Only after this works should we optimize for interesting features.

---

# 56. Stretch Success Criteria

A strong final result would demonstrate:

- visually coherent learned features,
- quantitative feature selectivity,
- held-out generalization,
- cross-dataset generalization,
- multiple independently discovered interpretable features,
- controlled feature interventions,
- intervention effects stronger than matched controls,
- uncertainty estimates,
- documented failure cases,
- reproducible experiment tracking,
- a complete Kaggle research notebook,
- a maintainable GitHub repository.

A causal or mechanistic claim should only be made if the evidence supports it.

---

# 57. Definition of Done

A coding task is not complete merely because code was written.

A task is complete when:

1. implementation is correct,
2. relevant tests pass,
3. code has been inspected,
4. configuration is explicit,
5. relevant metrics are emitted,
6. artifacts are reproducible where applicable,
7. documentation is updated when behavior or methodology changes,
8. no unsupported scientific claim was introduced.

For experiments, additionally:

9. experiment identifier exists,
10. configuration and provenance are recorded,
11. results are distinguishable from expectations,
12. failures and limitations are recorded.

---

# 58. Current Research Decisions

The following are working decisions:

### Locked

- repository: `vision-feature-lab`
- project: Vision Feature Lab
- initial vision model: DINOv3 ViT-B/16
- backbone frozen initially
- feature-learning method: Sparse Autoencoder
- target compute: Kaggle 2×T4
- GitHub: source of truth
- Kaggle: public GPU/research showcase
- semantic labels: prohibited from unsupervised SAE training

### Not yet locked

- discovery dataset:
  - NABirds
  - Birdsnap
  - curated iNaturalist subset
- exact DINOv3 representation
- exact transformer layer
- CLS vs patch vs register/storage token strategy
- SAE latent width
- SAE sparsity coefficient
- SAE training duration
- experiment tracker
- intervention target
- downstream intervention metric
- final evaluation protocol

These decisions must be resolved through documented experiments or research decisions.

---

# 59. Immediate Next Action

Do not implement the complete project.

First:

1. finalize this [AGENTS.md](http://AGENTS.md),
2. initialize the minimal Python repository,
3. create the test environment,
4. create the dataset-reconnaissance tooling,
5. inspect NABirds, Birdsnap, and the candidate iNaturalist subset,
6. document the dataset decision,
7. inspect DINOv3 representations,
8. document the representation decision,
9. only then begin SAE implementation.

The project should grow from evidence and decisions rather than from a pre-generated architecture.

---

# 60. Final Principle

The standard for this project is:

> **Build only what we can explain. Measure what we claim. Record what we tried. Keep what failed. Reproduce what worked.**

The goal is not to make the repository look sophisticated.

The goal is to make the research and engineering genuinely sophisticated.