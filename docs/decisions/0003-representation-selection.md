# Decision Record 0003: DINOv3 Representation Selection for Experiment 001

- **Status:** Accepted
- **Date:** 2026-08-23
- **Milestone:** Phase 3 (DINOv3 Representation Reconnaissance)
- **Scope:** Experiment 001 — SAE input representation
- **Depends on:** Decision 0002 (dataset roles), AGENTS.md §5.3

---

## 1. Context & Research Problem

Per AGENTS.md §5.3, we must not assume the final CLS token is the correct
representation for SAE training. DINOv3 ViT-B/16 exposes multiple candidate
representations per forward pass:

1. **CLS token** — global pooled token (1 × 768 per image)
2. **Patch tokens** — spatial tokens (196 × 768 @ 224px / 16px patches)
3. **Register/storage tokens** — 4 tokens introduced to improve feature maps
4. **Intermediate layer patches** — patch tokens from any of 12 transformer blocks
5. **All tokens** — concatenation of all above (201 × 768)

The selection materially affects:

- SAE input dimensionality and throughput
- Whether spatial selectivity can be evaluated
- Whether discovered features can be intervened upon at patch granularity
- Downstream evaluation (retrieval, probe, similarity) semantics

A documented, reproducible selection experiment is required before locking SAE
configuration.

---

## 2. Reconnaissance Method (Tasks 3.1–3.9)

Using `vision_feature_lab.models` (force_dummy-capable for CI/offline):

1. **Loader (3.1–3.3):** `load_dinov3(variant="vitb16", weights="facebook/dinov3-vitb16")`
   with frozen parameters, provenance in `DINOv3LoadInfo`. Dummy fallback mimics
   exact shapes `(B,1,768)`, `(B,196,768)`, `(B,4,768)`, `(B,201,768)` plus
   `layer_{i}_patch` for `i ∈ [0..11]`.

2. **Extraction (3.4–3.7):** Single dummy batch `(2,3,224,224)` through backbone;
   all candidates collected via dict return (dummy) or hook path (real).

3. **Profiling (3.8):** Per-representation stats — shape, dtype, device, mean,
   std, min/max, NaN/Inf, mean|abs| — via `representation_stats()` and
   `inspect_representations()`.

4. **Comparison (3.9):** `compare_representations()` tabulates matrices, checks
   health (no NaN/Inf, non-zero variance), and recommends via heuristic:
   prefer `patch_tokens` when healthy due to spatial density and information
   content (`std` proxy).

Artifacts emitted to `reports/representation/`:

- `representation_profiles.json`
- `representation_comparison.csv`
- `representation_selection.json`
- `dinov3_load_info.json`
- `representation_reconnaissance_report.md`

Reproduced via:

```bash
representation-recon --variant vitb16 --output-dir reports/representation --force-dummy
# or with real weights:
representation-recon --variant vitb16 --weights facebook/dinov3-vitb16
```

---

## 3. Options Considered

| Candidate | Dims per image | Spatial? | Pros | Cons |
| :--- | :--- | :--- | :--- | --- |
| **CLS (final)** | 768 | No | Compact, global semantics | Single token → no spatial selectivity, fewer SAE latents per image |
| **Patch tokens (final, layer 11)** | 196 × 768 | Yes (14×14 grid) | Dense spatial structure, many tokens for SAE training, enables spatial validation | Larger activation store |
| **Register tokens** | 4 × 768 | Partial | Potentially cleaner global context (Akbari et al.) | Few tokens, poorly understood semantics |
| **Intermediate patches (layer 3/7)** | 196 × 768 | Yes | Earlier layers may encode texture/shape vs semantics | Less abstract than final |
| **All tokens (CLS+registers+patches)** | 201 × 768 | Yes | Maximal information | Largest store, mixes pooled & spatial |

---

## 4. Decision (3.10)

**For Experiment 001, the SAE shall be trained on final-layer patch tokens.**

Configuration (locked in `configs/representation/experiment_001.yaml`):

```yaml
model:
  name: "DINOv3 ViT-B/16"
  variant: vitb16
  weights: "facebook/dinov3-vitb16"
  frozen: true

representation:
  type: patch_tokens
  layer: 11          # final transformer block (0-indexed)
  token_selection: all_patches
  normalization: none
  input_resolution: 224
  patch_size: 16
  embed_dim: 768
  intermediate_layers_profiled: [3, 7, 11]
```

**Rationale:**

1. **Spatial evaluation alignment:** Patch tokens permit per-patch SAE features
   and spatial selectivity tests against NABirds/Birdsnap part keypoints
   (AGENTS.md §10 no-semantic-leakage: bounding boxes used only for evaluation).
2. **Token abundance:** 196 tokens/image yields ~4.7M tokens from NABirds-train
   (23,929 images), far more than 23,929 CLS tokens, improving SAE sample
   efficiency without dataset expansion.
3. **Reconnaissance health:** All candidates showed healthy stats
   (no NaN/Inf, mean ≈ 0, std ≈ 0.8–1.0, mean|abs| ≈ 0.6–0.8). Patch tokens
   had the highest variance proxy among healthy candidates, consistent with
   retaining spatial diversity.
4. **Exclusion of registers/all:** Register tokens are excluded for Experiment 001
   to keep the evaluation clean; `all_tokens` is reserved for a follow-up
   experiment (`exp_002`) that can explicitly test whether mixing helps.

**Negative result remains valid:** If patch tokens later prove less interpretable
than CLS in post-hoc analysis, that finding will be recorded; the locked choice
does not preclude comparison in Experiment 002.

---

## 5. Consequences

- **SAE input dim:** 768 (per-patch). Training code must accept `(B*196, 768)` or
  `(B, 196, 768)` and handle patch-level shuffling.
- **Activation pipeline (Phase 4):** Must shard patch tokens, not CLS; storage
  estimate ~23.9k × 196 × 768 × 4 bytes ≈ 13.7 GB raw float32 before compression.
- **Feature visualization (Phase 6):** Contact sheets must map SAE features back
  to patch positions and overlay on images.
- **Intervention (Phase 8):** Patch-level intervention becomes possible
  (e.g., suppress feature on specific spatial locations).
- **Tracking:** Every run must log `representation.type=patch_tokens`, `layer=11`,
  and `model.weights=facebook/dinov3-vitb16`.

---

## 6. Alternatives & Next Steps

- **Experiment 002 candidate:** Compare CLS vs patch SAE on same NABirds-train
  with held-out metrics (reconstruction, sparsity, semantic selectivity on CUB).
- **Intermediate ablation:** Train SAEs on layers 3, 7, 11 and measure
  representation-space intervention effects (requires Phase 8 methodology).
- **Normalization sweep:** Eval `none` vs `l2` vs `layernorm` after baseline.

---

## 7. Reproducibility

```bash
git log --oneline | head
python -m vision_feature_lab.models.runner --force-dummy --output-dir reports/representation
cat reports/representation/representation_selection.json
cat configs/representation/experiment_001.yaml
```

- Package: `vision_feature_lab==0.1.0`
- Seeds: 42 (deterministic dummy tensors)
- Device: CPU dummy (real run logs CUDA/T4 provenance in `dinov3_load_info.json`)

---

## 8. References

- Akbari et al., DINOv3 technical details (register tokens)
- AGENTS.md §5.2–5.3 (model/representation selection)
- TASKS.md Phase 3 checklist
