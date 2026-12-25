"""M7a — FastAPI backend exposing 3DGS-Semantic spatial reasoning endpoints.

Strictly decoupled from the offline GPU pipeline: delegates all scene loading,
open-vocabulary querying, and metric distance computation to
`src.pipeline.spatial_reasoning.SpatialReasoningEngine`.

Usage:
    uvicorn src.api.app:app --host 127.0.0.1 --port 8000
    python -m src.api.app --outputs-root outputs --port 8000
"""

from __future__ import annotations

import argparse
import os
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.core.io_utils import load_json
from src.core.schemas import (
    MeasureRequest,
    MeasureResponse,
    MetricsManifest,
    ObjectsManifest,
    QueryRequest,
    QueryResponse,
    ScaleInfo,
)
from src.pipeline.spatial_reasoning import SpatialReasoningEngine, TextEncoderFn

REQUIRED_SCENE_ARTIFACTS = (
    "scene.ply",
    "semantic_ids.npy",
    "embeddings.npy",
    "objects.json",
)
_SAFE_SCENE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

TextEncoderFactory = Callable[[str], TextEncoderFn]


class SceneSummary(BaseModel):
    """Lightweight metadata entry returned by `GET /scenes`."""

    scene_id: str
    scene_name: str
    num_gaussians: int
    num_objects: int
    scale_factor: float
    scale_method: str | None = None


class HealthResponse(BaseModel):
    """Status payload returned by `GET /health`."""

    status: str
    outputs_root: str
    scenes_count: int
    device: str


def _validate_scene_id(scene_id: str) -> str:
    """Reject empty, hidden, or path-traversal scene identifiers."""
    if not scene_id or not _SAFE_SCENE_ID_RE.match(scene_id) or ".." in scene_id:
        raise HTTPException(status_code=400, detail=f"Invalid scene_id: {scene_id!r}")
    return scene_id


def _is_valid_scene_dir(scene_dir: Path) -> bool:
    return scene_dir.is_dir() and all(
        (scene_dir / name).is_file() for name in REQUIRED_SCENE_ARTIFACTS
    )


class SceneRegistry:
    """Thread-safe lazy cache of `SpatialReasoningEngine` instances."""

    def __init__(
        self,
        outputs_root: str | Path = Path("outputs"),
        *,
        device: str = "cpu",
        text_encoder_factory: TextEncoderFactory | None = None,
    ) -> None:
        self.outputs_root = Path(outputs_root).resolve()
        self.device = device
        self._text_encoder_factory = text_encoder_factory
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[int, SpatialReasoningEngine]] = {}

    def resolve_scene_dir(self, scene_id: str) -> Path:
        clean_id = _validate_scene_id(scene_id)
        candidate = (self.outputs_root / clean_id).resolve()
        if candidate.parent != self.outputs_root:
            raise HTTPException(status_code=400, detail=f"Invalid scene_id: {scene_id!r}")
        if not candidate.is_dir():
            raise HTTPException(status_code=404, detail=f"Scene '{clean_id}' not found.")
        return candidate

    def list_scenes(self) -> list[SceneSummary]:
        if not self.outputs_root.is_dir():
            return []
        summaries: list[SceneSummary] = []
        for entry in sorted(self.outputs_root.iterdir(), key=lambda p: p.name):
            if not _SAFE_SCENE_ID_RE.match(entry.name) or not _is_valid_scene_dir(entry):
                continue
            try:
                manifest = ObjectsManifest.model_validate(load_json(entry / "objects.json"))
                scale_method: str | None = None
                scale_path = entry / "scale_info.json"
                if scale_path.is_file():
                    scale_info = ScaleInfo.model_validate(load_json(scale_path))
                    scale_method = scale_info.method
                summaries.append(
                    SceneSummary(
                        scene_id=entry.name,
                        scene_name=manifest.scene_name,
                        num_gaussians=manifest.num_gaussians,
                        num_objects=len(manifest.objects),
                        scale_factor=manifest.scale_factor,
                        scale_method=scale_method,
                    )
                )
            except Exception:
                # Skip corrupted/half-written scene folders gracefully
                continue
        return summaries

    def get_engine(self, scene_id: str) -> SpatialReasoningEngine:
        scene_dir = self.resolve_scene_dir(scene_id)
        if not _is_valid_scene_dir(scene_dir):
            missing = [
                name for name in REQUIRED_SCENE_ARTIFACTS if not (scene_dir / name).is_file()
            ]
            raise HTTPException(
                status_code=404,
                detail=f"Scene '{scene_id}' is missing required artifacts: {missing}",
            )

        objects_mtime_ns = (scene_dir / "objects.json").stat().st_mtime_ns
        with self._lock:
            cached = self._cache.get(scene_id)
            if cached is not None and cached[0] == objects_mtime_ns:
                return cached[1]
            encoder = (
                self._text_encoder_factory(scene_id)
                if self._text_encoder_factory is not None
                else None
            )
            engine = SpatialReasoningEngine(
                scene_dir,
                text_encoder=encoder,
                device=self.device,
            )
            self._cache[scene_id] = (objects_mtime_ns, engine)
            return engine

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()


def _parse_cors_origins(raw: str | None) -> list[str]:
    if not raw:
        return ["*"]
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return items or ["*"]


def create_app(
    outputs_root: str | Path = Path("outputs"),
    *,
    text_encoder_factory: TextEncoderFactory | None = None,
    device: str = "cpu",
    cors_origins: list[str] | None = None,
) -> FastAPI:
    """Create a configured FastAPI application for 3DGS-Semantic spatial reasoning."""
    resolved_origins = cors_origins if cors_origins is not None else ["*"]
    registry = SceneRegistry(
        outputs_root=outputs_root,
        device=device,
        text_encoder_factory=text_encoder_factory,
    )

    api = FastAPI(
        title="3DGS-Semantic Spatial Reasoning API",
        version="0.1.0",
        description=(
            "Lightweight REST API serving open-vocabulary 3D object queries and metric "
            "distance measurements from pre-computed 3DGS-Semantic scene artifacts."
        ),
    )
    api.state.registry = registry

    api.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_origins,
        allow_credentials="*" not in resolved_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @api.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            outputs_root=str(registry.outputs_root),
            scenes_count=len(registry.list_scenes()),
            device=registry.device,
        )

    @api.get("/scenes", response_model=list[SceneSummary])
    def list_scenes() -> list[SceneSummary]:
        return registry.list_scenes()

    @api.get("/scenes/{scene_id}/objects", response_model=ObjectsManifest)
    def get_scene_objects(scene_id: str) -> ObjectsManifest:
        engine = registry.get_engine(scene_id)
        return engine.manifest

    @api.get("/scenes/{scene_id}/scale", response_model=ScaleInfo)
    def get_scene_scale(scene_id: str) -> ScaleInfo:
        engine = registry.get_engine(scene_id)
        return engine.scale_info

    @api.get("/scenes/{scene_id}/metrics", response_model=MetricsManifest)
    def get_scene_metrics(scene_id: str) -> MetricsManifest:
        scene_dir = registry.resolve_scene_dir(scene_id)
        metrics_path = scene_dir / "metrics.json"
        if not metrics_path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"metrics.json not found for scene '{scene_id}'.",
            )
        return MetricsManifest.model_validate(load_json(metrics_path))

    @api.post("/scenes/{scene_id}/query", response_model=QueryResponse)
    def query_scene(scene_id: str, payload: QueryRequest) -> QueryResponse:
        engine = registry.get_engine(scene_id)
        try:
            return engine.query(
                payload.text,
                top_k=payload.top_k,
                score_threshold=payload.score_threshold,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (ImportError, RuntimeError) as exc:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Text query encoder unavailable on this host ({exc}). "
                    "Install VLM dependencies (`open-clip-torch`/`transformers`/`torch`) "
                    "or run with an injected encoder."
                ),
            ) from exc

    @api.post("/scenes/{scene_id}/measure", response_model=MeasureResponse)
    def measure_objects(scene_id: str, payload: MeasureRequest) -> MeasureResponse:
        engine = registry.get_engine(scene_id)
        try:
            return engine.measure_distance(
                payload.obj_a,
                payload.obj_b,
                mode=payload.mode,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc).strip("'\"")) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return api


app = create_app(
    outputs_root=os.environ.get("SEMANTIC_3DGS_OUTPUTS_ROOT", "outputs"),
    device=os.environ.get("SEMANTIC_3DGS_DEVICE", "cpu"),
    cors_origins=_parse_cors_origins(os.environ.get("SEMANTIC_3DGS_CORS_ORIGINS")),
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the 3DGS-Semantic FastAPI server.")
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=Path("outputs"),
        help="Root directory containing <scene>/ artifact folders.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host.")
    parser.add_argument("--port", type=int, default=8000, help="Bind port.")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device passed to SpatialReasoningEngine text encoder ('cpu' or 'cuda').",
    )
    parser.add_argument(
        "--cors-origins",
        type=str,
        default="*",
        help="Comma-separated allowed CORS origins (default '*').",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable Uvicorn auto-reload for development.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    import uvicorn

    if args.reload:
        os.environ["SEMANTIC_3DGS_OUTPUTS_ROOT"] = str(args.outputs_root)
        os.environ["SEMANTIC_3DGS_DEVICE"] = args.device
        os.environ["SEMANTIC_3DGS_CORS_ORIGINS"] = args.cors_origins
        uvicorn.run("src.api.app:app", host=args.host, port=args.port, reload=True)
    else:
        server_app: Any = create_app(
            outputs_root=args.outputs_root,
            device=args.device,
            cors_origins=_parse_cors_origins(args.cors_origins),
        )
        uvicorn.run(server_app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
