"""Core configuration, schemas, logging, and atomic I/O utilities."""

from src.core.config import PipelineConfig, load_config
from src.core.io_utils import (
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_npy,
    load_json,
    load_npy,
    update_metrics_fields,
    upsert_stage_metrics,
)
from src.core.logging_utils import get_logger, get_peak_vram_gb, stage_timer
from src.core.schemas import (
    CameraFrame,
    CamerasDataset,
    FrameMeta,
    FramesMetadata,
    MeasureRequest,
    MeasureResponse,
    MetricsManifest,
    Object3D,
    ObjectsManifest,
    QueryHit,
    QueryRequest,
    QueryResponse,
    ScaleInfo,
    StageMetrics,
)

__all__ = [
    "PipelineConfig",
    "load_config",
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_npy",
    "load_json",
    "load_npy",
    "update_metrics_fields",
    "upsert_stage_metrics",
    "get_logger",
    "get_peak_vram_gb",
    "stage_timer",
    "CameraFrame",
    "CamerasDataset",
    "FrameMeta",
    "FramesMetadata",
    "Object3D",
    "ObjectsManifest",
    "ScaleInfo",
    "StageMetrics",
    "MetricsManifest",
    "QueryRequest",
    "QueryHit",
    "QueryResponse",
    "MeasureRequest",
    "MeasureResponse",
]
