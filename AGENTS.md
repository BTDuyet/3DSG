# AGENTS.md — 3DGS-Semantic Execution Guide

## Project Goal
Build `3dgs-semantic`: an end-to-end **Semantic 3D Scene Reconstruction and Spatial Reasoning** system from a static indoor RGB video using `COLMAP` (default), `gsplat`, `SAM 2`, `SigLIP`, Object-Centric 2D→3D Weighted Voting, ArUco Metric Scale Calibration, `FastAPI`, and `Viser`.

## Environment Split (MANDATORY)
- **Windows (local dev):** Code authoring, CPU unit tests (`pytest` with no GPU), `src/core/`, `src/pipeline/spatial_reasoning.py`, `src/api/app.py`, `src/viewer/viser_app.py`.
- **Google Colab (Linux, T4 16GB / L4):** Heavy GPU stages (`COLMAP`, `gsplat`, `SAM 2`, `SigLIP`, `Depth Anything V2`) executed via CLI scripts and `notebooks/colab_pipeline.ipynb`. Artifacts in `outputs/<scene>/` are synced via Google Drive or downloaded as a zip archive to Windows for demo/API/Viewer.
- Keep heavy GPU imports lazy/guarded inside GPU stage functions so Windows CPU environments can import `src.core`, `src.api`, `src.viewer`, and `spatial_reasoning` cleanly.

## Hard Architectural Rules
1. **3-tier separation:** Keep the offline GPU pipeline (`src/pipeline/`) strictly decoupled from API (`src/api/`) and UI (`src/viewer/`). Artifacts on disk (`cameras.json`, `scene.ply`, `masks_2d/`, `semantic_ids.npy`, `embeddings.npy`, `objects.json`, `scale_info.json`, `metrics.json`) form the contract between tiers.
2. **Object-Centric Semantic Lifting (VRAM-safe):** DO NOT store 512-d / 768-d CLIP/SigLIP vectors per Gaussian. Store `int32` `object_id` per Gaussian (`semantic_ids.npy`, 0 = background) and one L2-normalized embedding per object (`embeddings.npy`, shape `(N_objects, D)`, `float32`).
3. **Pipeline stage contract:** Every pipeline stage MUST:
   - Read settings from YAML via Pydantic config (`src/core/config.py`).
   - Support `--skip-if-exists` (idempotent).
   - Log wall-clock time + peak CUDA VRAM (`src/core/logging_utils.py`).
   - Write artifacts atomically (`src/core/io_utils.py`).
4. **Pose estimator interface:** All pose estimators MUST implement `BasePoseEstimator` (`src/pipeline/pose_base.py`) and output unified OpenCV camera-to-world (`c2w`, 4×4, +X right, +Y down, +Z forward) in `cameras.json`. Default is `COLMAP`; `MASt3R` is an optional plugin for Ablation.
5. **Scale calibration priority:** Prefer **ArUco marker** (`DICT_4X4_50`), fallback to **Depth Anything V2 Metric**.
6. **UI/API purity:** `src/api/app.py` and `src/viewer/viser_app.py` MUST only call functions from `spatial_reasoning.py` / `src/core/`, with NO heavy ML logic inside UI/API files.
7. **Typing & testability:** Keep all functions typed, clean, and unit-testable with CPU mocks (`pytest` must run without GPU for `tests/test_schemas.py`, `tests/test_semantic_lifting.py`, `tests/test_spatial_reasoning.py`, and `tests/test_api.py`).

## Execution Order (Do NOT skip ahead)
- **Phase 0:** Scaffold directory tree, `AGENTS.md`, `pyproject.toml`, `configs/*.yaml`, `notebooks/colab_pipeline.ipynb` (skeleton), `src/core/*`, `tests/test_schemas.py`.
- **Phase 1:** M1 (`video_ingest.py`) + M2 (`pose_base.py`, `pose_colmap.py`) + tests.
- **Phase 2:** M3 (`gsplat_trainer.py`) exporting `scene.ply` + val PSNR/SSIM/LPIPS.
- **Phase 3:** M4 (`semantic_2d.py`: SAM 2 + SigLIP) + M5 (`semantic_lifting.py`: weighted voting + depth check + KNN smoothing) + synthetic unit tests.
- **Phase 4:** M6 (`scale_calibration.py` + `spatial_reasoning.py` + `scripts/generate_aruco.py`) + distance unit test.
- **Phase 5:** M7 (`src/api/app.py` FastAPI + `src/viewer/viser_app.py` Viser) + API tests.
- **Phase 6:** Complete `notebooks/colab_pipeline.ipynb`, `scripts/evaluate.py` (benchmark + ablation), `Dockerfile`, `README.md`.

## Reference Specification
- `3DGS_Semantic_Architecture_Spec.docx` (v1.0 — 22/12/2026)
