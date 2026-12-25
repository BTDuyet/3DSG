"""Pydantic v2 data contracts shared across pipeline, spatial reasoning, API, and viewer."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FrameMeta(BaseModel):
    """Metadata for a single extracted keyframe from M1 (video_ingest)."""

    model_config = ConfigDict(extra="ignore")

    index: int = Field(ge=0)
    source_frame_idx: int = Field(ge=0)
    file_name: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    laplacian_var: float = Field(ge=0.0)
    timestamp_s: float = Field(ge=0.0)


class FramesMetadata(BaseModel):
    """Manifest written to outputs/<scene>/frames_meta.json by M1."""

    model_config = ConfigDict(extra="ignore")

    scene_name: str
    video_path: str
    source_fps: float = Field(gt=0.0)
    total_video_frames: int = Field(ge=0)
    num_selected_frames: int = Field(ge=0)
    max_long_edge: int = Field(gt=0)
    frames: list[FrameMeta] = Field(default_factory=list)


class CameraFrame(BaseModel):
    """Single camera intrinsics + OpenCV camera-to-world (c2w) 4x4 pose.

    Coordinate convention: +X right, +Y down, +Z forward.
    """

    model_config = ConfigDict(extra="ignore")

    id: int = Field(ge=0)
    file_name: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fx: float = Field(gt=0.0)
    fy: float = Field(gt=0.0)
    cx: float
    cy: float
    c2w: list[list[float]]
    distortion: list[float] = Field(default_factory=list)

    @field_validator("c2w")
    @classmethod
    def validate_c2w_shape(cls, value: list[list[float]]) -> list[list[float]]:
        if len(value) != 4 or any(len(row) != 4 for row in value):
            raise ValueError("c2w must be a 4x4 matrix")
        return value


class CamerasDataset(BaseModel):
    """Normalized camera poses artifact written to outputs/<scene>/cameras.json by M2."""

    model_config = ConfigDict(extra="ignore")

    scene_name: str
    camera_model: str = "SIMPLE_RADIAL"
    source_estimator: str = "colmap"
    total_input_frames: int = Field(ge=0)
    registered_ratio: float = Field(ge=0.0, le=1.0)
    frames: list[CameraFrame] = Field(default_factory=list)


class ScaleInfo(BaseModel):
    """Metric scale calibration artifact written to outputs/<scene>/scale_info.json by M6a."""

    model_config = ConfigDict(extra="ignore")

    method: Literal["aruco", "metric_depth", "manual"]
    scale_factor: float = Field(gt=0.0, description="Meters per scene unit")
    unit: Literal["meter"] = "meter"
    num_observations: int = Field(ge=0, default=0)
    std_error_ratio: float = Field(ge=0.0, default=0.0)


class Object3D(BaseModel):
    """Object-centric 3D semantic summary stored inside outputs/<scene>/objects.json."""

    model_config = ConfigDict(extra="ignore")

    object_id: int = Field(gt=0, description="Positive integer object ID (0 is reserved for background)")
    num_gaussians: int = Field(gt=0)
    embedding_index: int = Field(ge=0)
    centroid_scene: list[float] = Field(min_length=3, max_length=3)
    centroid_m: list[float] = Field(min_length=3, max_length=3)
    bbox_min_m: list[float] = Field(min_length=3, max_length=3)
    bbox_max_m: list[float] = Field(min_length=3, max_length=3)
    dimensions_cm: list[float] = Field(min_length=3, max_length=3)
    top_views: list[str] = Field(default_factory=list)
    label: str | None = None

    @field_validator("dimensions_cm")
    @classmethod
    def validate_non_negative_dims(cls, value: list[float]) -> list[float]:
        if any(d < 0.0 for d in value):
            raise ValueError("dimensions_cm entries must be non-negative")
        return value


class ObjectsManifest(BaseModel):
    """Manifest written to outputs/<scene>/objects.json by M5/M6."""

    model_config = ConfigDict(extra="ignore")

    scene_name: str
    num_gaussians: int = Field(ge=0)
    scale_factor: float = Field(gt=0.0, default=1.0)
    objects: list[Object3D] = Field(default_factory=list)


class StageMetrics(BaseModel):
    """Execution telemetry for a single pipeline stage."""

    model_config = ConfigDict(extra="ignore")

    stage: str
    duration_s: float = Field(ge=0.0)
    peak_vram_gb: float = Field(ge=0.0, default=0.0)
    status: Literal["ok", "skipped", "failed"] = "ok"
    extra: dict[str, Any] = Field(default_factory=dict)


class MetricsManifest(BaseModel):
    """Evaluation and profiling metrics written to outputs/<scene>/metrics.json."""

    model_config = ConfigDict(extra="ignore")

    scene_name: str
    stages: list[StageMetrics] = Field(default_factory=list)
    psnr: float | None = None
    ssim: float | None = None
    lpips: float | None = None
    miou: float | None = None
    acc_at_1: float | None = None
    acc_at_3: float | None = None
    distance_mae_cm: float | None = None
    relative_error_pct: float | None = None
    render_fps: float | None = None
    ply_size_mb: float | None = None


class QueryRequest(BaseModel):
    """Open-vocabulary query payload for /scenes/{id}/query."""

    text: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=50)
    score_threshold: float = Field(default=0.22, ge=-1.0, le=1.0)


class QueryHit(BaseModel):
    """Single matched 3D object returned by open-vocabulary search."""

    object_id: int = Field(gt=0)
    score: float
    centroid_m: list[float] = Field(min_length=3, max_length=3)
    dimensions_cm: list[float] = Field(min_length=3, max_length=3)
    num_gaussians: int = Field(gt=0)
    top_views: list[str] = Field(default_factory=list)


class QueryResponse(BaseModel):
    """Response payload for open-vocabulary query."""

    scene_name: str
    query: str
    hits: list[QueryHit] = Field(default_factory=list)


class MeasureRequest(BaseModel):
    """Distance measurement payload for /scenes/{id}/measure."""

    obj_a: int = Field(gt=0)
    obj_b: int = Field(gt=0)
    mode: Literal["center_to_center", "surface_to_surface"] = "surface_to_surface"


class MeasureResponse(BaseModel):
    """Distance measurement result in centimeters and meters."""

    scene_name: str
    obj_a: int = Field(gt=0)
    obj_b: int = Field(gt=0)
    mode: Literal["center_to_center", "surface_to_surface"]
    distance_m: float = Field(ge=0.0)
    distance_cm: float = Field(ge=0.0)
    point_a_m: list[float] = Field(min_length=3, max_length=3)
    point_b_m: list[float] = Field(min_length=3, max_length=3)
