# Release metadata — ReMind v0.5 MRI quality control engine

- **Git commit:** `4f4306f` (full: see `git log -1 v0.5.0`)
- **Git tag:** `v0.5.0`
- **Release date:** 2026-11-09
- **Scope:** `app.py`, `Dockerfile`, `mri_quality.py` (new), `tests/test_mri_quality.py` (new),
  `tests/fixtures/non_mri_color_bug_image.png` (new) only. Pre-existing uncommitted changes in
  `chatbot.py`/`paciente.py` (unrelated XSS-escaping hardening) were deliberately left
  uncommitted and out of scope for this release, same as the v0.4 release.

## QC engine version and thresholds (calibrated, not invented)

`mri_quality.py`, module-level constants, calibrated against 80 sampled OASIS-1 training
images, 80 sampled Kaggle external-validation images, and the real production bug image
(a color anime upload accepted in production before this engine existed):

| Constant | Value | Basis |
|---|---|---|
| `MIN_DIMENSION_PX` | 64 px | real calibration images were 176x176/176x208 |
| `MIN_BLUR_VARIANCE` | 15.0 | real floor observed across both sets was 245 |
| `GRAYSCALE_DELTA_INCOMPATIBLE` | 5.0 | real MRI sets: 0.0 exactly (all samples); bug image: 25.96 |
| `OASIS1_ZERO_FRAC_RANGE` | (0.35, 0.70) | observed 0.459-0.563 combined across both real sets, +margin |
| `MAX_UPLOAD_BYTES` | 20 MB | real samples are KB-scale; generous bound, far below Streamlit's 200MB default |
| `MAX_IMAGE_PIXELS_CAP` | 16 megapixels | real samples ~0.03-0.04 MP; bounds decoded-array memory, checked pre-decode |

## Model checkpoints (unchanged — not touched by this release)

| Version | Path | SHA256 | Size |
|---|---|---|---|
| D (ReMind v0.3) | `runs/D/model.pt` | `7de95acf88241c44685e65b0df6d0824bc3121a6dc5540771943f8b18a9dad45` | 44,784,715 bytes |
| E5-C (ReMind v0.4, primary) | `runs/E5C/model.pt` | `3503ed9bb556a951191b8028e0f4a68bfa308e9ca993059d21f3aedd64c3b71f` | 44,784,715 bytes |

Identical to the v0.4 release's recorded hashes — confirmed via `sha256sum` before and after
this release. Preprocessing (`training/bg_debias.py`, `training/train.py`) also unchanged;
`mri_quality.py` imports `BackgroundCombined` from it rather than reimplementing any of its
logic.

## Dependency versions (unchanged from v0.4)

- Base image: `python:3.11-slim`
- `torch==2.6.0`, `torchvision==0.21.0`, `torchaudio==2.6.0`, `torchmetrics==1.6.0`
- `pillow==11.0.0`, `scikit-learn==1.5.2`, `numpy` (unpinned), `opencv-python-headless` (unpinned)
- `streamlit` (unpinned)

## Docker images

- **Pre-release production image** (rollback target): `sha256:7a7e89f9ac80...`,
  tagged `remind_analysis-remind-app:rollback-pre-v0.5` before cutover.
- **New production image**: `sha256:634e43c34f34...`, built from commit `4f4306f`, deployed to
  the `remind_analysis` container on port 8501.

## Test results

- 20/20 unit tests (`tests/test_mri_quality.py`) passed, run against the actual production
  dependency stack (torch 2.6.0, Python 3.11, inside the built image) — 15 original QC/
  compatibility cases plus 5 new upload-safety cases (oversized file, decompression-bomb
  dimensions, boundary cases, real-image dimensions).
- Docker build: clean, no errors.
- 6/6 production smoke tests (see release report message for details): real MRI end-to-end,
  color anime image blocked locally, Pixtral-unavailable blocks inference, D/E5-C model
  switch, Grad-CAM rendering, QC panel display.
