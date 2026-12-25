"""Pydantic YAML configuration loader for 3DGS-Semantic."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class IngestConfig(BaseModel):
    """M1 — Video ingestion and keyframe selection settings."""

    model_config = ConfigDict(extra="forbid")

    target_fps: float = Field(default=2.0, gt=0.0)
    max_frames: int = Field(default=160, ge=1)
    max_long_edge: int = Field(default=1280, ge=128)
    blur_window_size: int = Field(default=3, ge=1)


class PoseConfig(BaseModel):
    """M2 — Camera pose estimation settings."""

    model_config = ConfigDict(extra="forbid")

    estimator: Literal["colmap", "mast3r"] = "colmap"
    matcher: Literal["sequential", "exhaustive"] = "sequential"
    camera_model: Literal["SIMPLE_RADIAL", "OPENCV", "PINHOLE"] = "SIMPLE_RADIAL"
    min_registered_ratio: float = Field(default=0.70, ge=0.0, le=1.0)


class GsplatConfig(BaseModel):
    """M3 — 3D Gaussian Splatting training settings."""

    model_config = ConfigDict(extra="forbid")

    steps: int = Field(default=10000, ge=1)
    sh_degree: int = Field(default=2, ge=0, le=3)
    eval_every_n: int = Field(default=8, ge=1)
    max_gaussians: int = Field(default=600000, ge=1000)
    save_ply: bool = True


class Semantic2DConfig(BaseModel):
    """M4 — 2D segmentation/tracking (SAM 2) and vision-language encoder (SigLIP)."""

    model_config = ConfigDict(extra="forbid")

    sam2_variant: str = "sam2.1_hiera_small"
    encoder: str = "siglip-base-patch16-224"
    keyframe_prompt_interval: int = Field(default=20, ge=1)
    min_mask_area_ratio: float = Field(default=0.002, gt=0.0, lt=1.0)
    min_track_frames: int = Field(default=3, ge=1)
    crops_per_object: int = Field(default=4, ge=1)


class LiftingConfig(BaseModel):
    """M5 — Object-centric 2D->3D weighted voting settings."""

    model_config = ConfigDict(extra="forbid")

    depth_check: bool = True
    depth_tolerance: float = Field(default=0.08, gt=0.0)
    min_vote_ratio: float = Field(default=0.40, gt=0.0, le=1.0)
    knn_smooth_k: int = Field(default=16, ge=0)
    min_gaussians_per_object: int = Field(default=150, ge=1)


class ScaleConfig(BaseModel):
    """M6a — Metric scale calibration settings."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["aruco", "metric_depth", "manual"] = "aruco"
    aruco_dict: str = "DICT_4X4_50"
    aruco_marker_id: int = Field(default=0, ge=0)
    marker_size_m: float = Field(default=0.10, gt=0.0)


class ReasoningConfig(BaseModel):
    """M6b — Open-vocabulary querying and spatial measurement settings."""

    model_config = ConfigDict(extra="forbid")

    default_top_k: int = Field(default=3, ge=1, le=50)
    score_threshold: float = Field(default=0.22, ge=-1.0, le=1.0)
    distance_mode: Literal["center_to_center", "surface_to_surface"] = "surface_to_surface"


class PipelineConfig(BaseModel):
    """Top-level configuration matching configs/*.yaml."""

    model_config = ConfigDict(extra="forbid")

    scene_name: str = Field(min_length=1)
    device: str = "cuda"
    seed: int = 42
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    pose: PoseConfig = Field(default_factory=PoseConfig)
    gsplat: GsplatConfig = Field(default_factory=GsplatConfig)
    semantic_2d: Semantic2DConfig = Field(default_factory=Semantic2DConfig)
    lifting: LiftingConfig = Field(default_factory=LiftingConfig)
    scale: ScaleConfig = Field(default_factory=ScaleConfig)
    reasoning: ReasoningConfig = Field(default_factory=ReasoningConfig)


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a YAML pipeline config file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(raw).__name__}")
    return PipelineConfig.model_validate(raw)
