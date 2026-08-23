# Phase 3 — Representation Reconnaissance: Kaggle Guide

**Status:** Code complete, **execution is Kaggle-only** (no local/CI download by policy).  
**Decision it produces:** Which DINOv3 representation the SAE will learn (locked in `configs/representation/experiment_001.yaml` + `docs/decisions/0003-representation-selection.md`).  
**You are here:** After Phase 2 (dataset recon) — before Phase 4 (activation extraction). This guide shows you **what to run on Kaggle, what to see happening, and how to analyze**.

---

## 1 — What Phase 3 Is About (and Why It Matters)

We have not yet assumed that `CLS` is the right SAE input (AGENTS.md §5.3). DINOv3 ViT-B/16 exposes multiple candidates per image:

| Candidate | Tokens / image @224/16 | Shape per image | Why it matters |
|---|---|---|---|
| **CLS** | 1 | `768` | Compact global semantics, no spatial map |
| **Patch tokens (final, layer 11)** | 196 | `196×768` | Dense 14×14 spatial grid, many tokens for SAE (~4.7M from NABirds-train), enables part-keypoint validation |
| **Register tokens** | 4 | `4×768` | DINOv3 register storage, semantics unclear |
| **Intermediate patch (layer 3 / 7)** | 196 | `196×768` | Earlier texture/shape vs semantic abstraction |
| **All tokens** | 201 | `201×768` | Max information, largest store |

The task is to **load the real frozen backbone, run one batch, measure each representation, and lock one** before SAE training. Doing this on Kaggle gives true shapes/statistics, not a stub.

**Locked decision for Exp 001:** `patch_tokens`, final layer `11`, `all_patches`, `none` normalization — see `0003` for rationale. This guide is how you **reproduce and verify** that decision on Kaggle.

---

## 2 — Where Things Live

```text
src/vision_feature_lab/models/
  loader.py            # _is_kaggle() guard, load_dinov3() — Kaggle-only, raises locally
  representations.py   # RepresentationConfig / RepresentationProfile / extract / stats / compare
  reporting.py         # export_representation_artifacts() → JSON/CSV/MD
  runner.py            # representation-recon CLI — skips locally (exit 0), runs on Kaggle

configs/representation/experiment_001.yaml  # locked patch_tokens choice
docs/decisions/0003-representation-selection.md  # full rationale
reports/representation/  # gitignored — generated only on Kaggle
```

Local `representation-recon` **intentionally skips** (no 300 MB–1 GB download). On Kaggle it actually executes.

---

## 3 — What You Will See Happening (Local vs Kaggle)

**Local / CI:**

```bash
representation-recon --output-dir reports/representation
# 20:39:27 | INFO | Skipping representation reconnaissance: not on Kaggle (no download policy). This is expected locally/CI.
# exit 0, no files, pytest stays green
```

**Kaggle 2×T4:**

```bash
representation-recon --variant vitb16 --output-dir reports/representation
# 20:39:27 | INFO | Loading DINOv3 vitb16 (facebook/dinov3-vitb16) on Kaggle
# 20:39:28 | INFO | Loaded DINOv3 via torch.hub: dinov3_vitb16 on Kaggle
# 20:39:28 | INFO | Inspected 6 representations: ['cls', 'patch_tokens', 'register_tokens', 'layer_3_patch', 'layer_7_patch', 'layer_11_patch'] for B=2
# 20:39:28 | INFO | cls: shape=(2, 1, 768) mean=0.001 std=0.5 nan=False inf=False
# 20:39:28 | INFO | patch_tokens: shape=(2, 196, 768) mean=0.001 std=1.0 nan=False inf=False
# ... register / layers ...
# 20:39:28 | INFO | Exported representation artifacts to reports/representation
```

You should see **6 profiles** (CLS, patch, register, 3 intermediate layers) with health stats.

---

## 4 — Step-by-Step: Run on Kaggle

### 4.1 — Kaggle notebook setup (first cells)

> **Fix for `ModuleNotFoundError: No module named 'vision_feature_lab'`:** Kaggle kernels need the repo on `sys.path` after an editable install. Use the robust snippet below (clone → `pip install -q -e .` → `sys.path.insert(0, "src")`).

```python
# Cell 1 — clone and install (GitHub is source of truth)
import os, sys, pathlib

REPO = pathlib.Path("/kaggle/working/vision-feature-lab")
if REPO.exists():
    # Re-run: update instead of failing
    %cd /kaggle/working/vision-feature-lab
    !git pull --ff-only
else:
    !git clone https://github.com/anomalyco/vision-feature-lab.git /kaggle/working/vision-feature-lab
    %cd /kaggle/working/vision-feature-lab

# Kaggle already has torch; only install the project (no dev overhead)
!pip install -q -e "."

# Editable installs need src on path in Kaggle kernels — add both
REPO = pathlib.Path("/kaggle/working/vision-feature-lab")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

# Verify install
import vision_feature_lab
print("vision_feature_lab:", vision_feature_lab.__file__)
print("KAGGLE:", os.environ.get("KAGGLE_KERNEL_RUN_TYPE"), os.path.exists("/kaggle"))
from vision_feature_lab.models.loader import _is_kaggle
print("_is_kaggle():", _is_kaggle())
# should print True on Kaggle, False locally
```

If you still see `ModuleNotFoundError`, restart the kernel (Kaggle: `Session` → `Restart`) and re-run Cell 1, or fallback:

```python
# Fallback without pip install (pure path hack, works for pure-Python phases)
import sys
sys.path.insert(0, "/kaggle/working/vision-feature-lab/src")
import vision_feature_lab
```

### 4.2 — Run the recon

```python
# Cell 3 — run (wraps src/vision_feature_lab/models/runner.py)
!representation-recon --variant vitb16 --output-dir reports/representation --image-size 224 --batch-size 2

# Or programmatic:
from vision_feature_lab.models.runner import run_representation_reconnaissance
profiles, info, arts = run_representation_reconnaissance(
    variant="vitb16",
    weights="facebook/dinov3-vitb16",
    input_resolution=224,
    batch_size=2,
    output_dir="reports/representation",
)
print(arts)
```

**What to check:**

- `reports/representation/dinov3_load_info.json` — `variant`, `weight_id`, `is_dummy: false`, `frozen: true`, `patch_size: 16`, `embed_dim: 768`.
- `reports/representation/representation_profiles.json` — 6 entries, each with `shape`, `dtype`, `mean`, `std`, `has_nan`, `has_inf`.
- `reports/representation/representation_comparison.csv` — sortable table.
- `reports/representation/representation_selection.json` — `recommended.name == "patch_tokens"`.
- `reports/representation/representation_reconnaissance_report.md` — full Markdown matrix + recommendation.

### 4.3 — Manual inspection via API (optional)

```python
from vision_feature_lab.models.loader import load_dinov3
from vision_feature_lab.models.representations import inspect_representations, RepresentationConfig
import torch

model, info = load_dinov3(variant="vitb16", weights="facebook/dinov3-vitb16")
print(info.to_dict())

# Real batch (use NABirds image via Phase 4 dataloader later; for now synthetic is fine for shape check)
batch = torch.randn(2, 3, 224, 224).cuda()
if torch.cuda.is_available():
    model = model.cuda()
    batch = batch.cuda()

profiles = inspect_representations(model, batch, config=RepresentationConfig(intermediate_layers=[3,7,11]))
for p in profiles:
    print(f"{p.name:20s} shape={str(p.shape):25s} mean={p.mean:+.3f} std={p.std:.3f} nan={p.has_nan} inf={p.has_inf} mean|abs|={p.sparsity_mean_abs:.3f}")
```

Expected: no `has_nan`/`has_inf`, `std` ~0.3–1.0, `mean` ~0, `mean|abs|` ~0.6–0.8.

---

## 5 — How to Analyse the Outputs

### 5.1 — Shapes

For `B=2` @224/16:

- `cls` → `(2, 1, 768)` — 1 token, compact.
- `patch_tokens` → `(2, 196, 768)` — 14×14 grid, 196 tokens.
- `register_tokens` → `(2, 4, 768)` — 4 registers.
- `all_tokens` (if enabled) → `(2, 201, 768)` — 1+4+196.
- `layer_{3,7,11}_patch` → `(2, 196, 768)` each.

If any shape differs, check `input_resolution` / `patch_size` in `RepresentationConfig`.

### 5.2 — Health

- `has_nan` / `has_inf` must be `false` — else checkpoint or mixed-precision issue.
- `std > 0` — zero std means dead representation.
- `mean` near `0`, `std` ~0.5–1.0 for healthy ViT.

### 5.3 — Comparison / Recommendation

`compare_representations(profiles)` scores by health + `std` (information proxy) and recommends `patch_tokens` when healthy. Rationale in `0003` §4:

- Spatial → enables part-keypoint validation (beak, eye, etc.) vs just global CLS.
- Token abundance → 4.7M tokens from NABirds-train vs 23K CLS tokens.
- Registers/all kept for `exp_002` ablation, not Exp 001.

### 5.4 — Checklist before locking

Run this in the notebook:

```python
import json, pathlib
sel = json.loads(pathlib.Path("reports/representation/representation_selection.json").read_text())
assert sel["recommended"]["name"] == "patch_tokens", "Expected patch_tokens per 0003"
print("✅ patch_tokens recommended")

prof = json.loads(pathlib.Path("reports/representation/representation_profiles.json").read_text())
for p in prof:
    assert not p["has_nan"] and not p["has_inf"], f"Bad {p['name']}"
    assert p["std"] > 0, f"Zero std {p['name']}"
print("✅ all profiles healthy")

# Verify config matches
import yaml
cfg = yaml.safe_load(open("configs/representation/experiment_001.yaml"))
assert cfg["representation"]["type"] == "patch_tokens"
assert cfg["representation"]["layer"] == 11
print("✅ config locked")
```

If `std` is 0 or NaN, or shapes are off, stop and debug loader/device — do not proceed to Phase 4.

---

## 6 — Artifacts & Provenance (What to Commit/Upload)

- **Git (source):** `docs/decisions/0003-representation-selection.md`, `configs/representation/experiment_001.yaml`, code in `src/vision_feature_lab/models/` — already committed. `reports/representation/*` is **gitignored** (generated on Kaggle, not committed).
- **Kaggle output:** Upload `reports/representation/*.json/*.csv/*.md` as Kaggle dataset or notebook output. Link from README Phase 3 section.
- **Logging:** Every run must log `variant`, `weight_id`, `is_dummy: false`, `frozen: true` from `DINOv3LoadInfo:to_dict()`.

---

## 7 — Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'vision_feature_lab'` | Kaggle kernel didn't pick up editable install | Use Cell 1 snippet with `sys.path.insert(0, "src")`, then `import vision_feature_lab`; if persists, `Session` → `Restart` and re-run Cell 1. Fallback: `sys.path.insert(0, "/kaggle/working/vision-feature-lab/src")` |
| `RuntimeError: Kaggle-only` locally | Expected | Run on Kaggle; local skip is intentional |
| `torch.hub load failed` on Kaggle | No internet or hub cache miss | Enable internet in Kaggle `Settings` → `Internet: On`; fallback `transformers` (`facebook/dinov3-vitb16`) |
| `has_nan=True` | Mixed precision / corrupt checkpoint | Check `dtype`/device, retry load |
| `shape (2, 197, 768)` not 196 | Wrong `patch_size`/`resolution` | Use `patch_size 16`, `resolution 224` for vitb16 |
| `std == 0` | Model not in eval / frozen | Ensure `model.eval()` and `freeze=True` |

---

## 8 — Next Steps After Phase 3

Once `patch_tokens` is verified:

- Phase 4: Activation extraction — shard `NABirds train` patch tokens (`768`-dim, `196` per image) → `reports/activations/` with resume, validation, metadata.
- Phase 5: SAE training on `(B*196, 768)` — see `TASKS.md` phases 4–5.

Only after Kaggle confirms healthy `patch_tokens` should Phase 4 start — per AGENTS.md §5.3, do not hard-code layer in training code; read from `RepresentationConfig`.

---

## 9 — One-Command Kaggle Repro

```bash
# In a Kaggle Code cell (bash):
git clone https://github.com/anomalyco/vision-feature-lab.git /kaggle/working/vision-feature-lab
cd /kaggle/working/vision-feature-lab
pip install -q -e .
# Then in Python cell before imports:
import sys; sys.path.insert(0, "/kaggle/working/vision-feature-lab/src")

# Run recon
representation-recon --variant vitb16 --output-dir reports/representation
cat reports/representation/representation_selection.json
cat configs/representation/experiment_001.yaml
```

Outputs must match `docs/decisions/0003` — patch_tokens, layer 11, 2×T4 provenance.

```

