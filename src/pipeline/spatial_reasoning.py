"""M6b — Spatial Reasoning Engine (CPU-fast, shared by FastAPI & Viser).

Loads portable scene artifacts from `outputs/<scene>/`:
  - `scene.ply`
  - `semantic_ids.npy` (`int32`, per-Gaussian object IDs)
  - `embeddings.npy` (`float32`, L2-normalized object embeddings)
  - `objects.json` (`ObjectsManifest`)
  - `scale_info.json` (`ScaleInfo`, optional fallback to `objects.json.scale_factor`)

Provides open-vocabulary cosine-similarity search, robust 3D AABB geometry, and
metric distance measurements (`center_to_center` and `surface_to_surface` via `cKDTree`).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

from src.core.io_utils import load_json, load_npy
from src.core.ply_utils import GaussianSplatData, load_gaussian_ply
from src.core.schemas import (
    MeasureResponse,
    Object3D,
    ObjectsManifest,
    QueryHit,
    QueryResponse,
    ScaleInfo,
)

TextEncoderFn = Callable[[str], np.ndarray]


def _percentile_filter_points(
    points: np.ndarray,
    low_pct: float = 2.0,
    high_pct: float = 98.0,
) -> np.ndarray:
    """Keep points lying inside the per-axis `[low_pct, high_pct]` percentile box."""
    if points.shape[0] < 10:
        return points
    lo = np.percentile(points, low_pct, axis=0)
    hi = np.percentile(points, high_pct, axis=0)
    inside = np.all((points >= lo) & (points <= hi), axis=1)
    filtered = points[inside]
    return filtered if filtered.shape[0] > 0 else points


class SpatialReasoningEngine:
    """CPU-friendly semantic search & metric spatial measurement engine for one scene."""

    def __init__(
        self,
        scene_dir: str | Path,
        *,
        text_encoder: TextEncoderFn | None = None,
        device: str = "cpu",
    ) -> None:
        self.scene_dir = Path(scene_dir)
        if not self.scene_dir.is_dir():
            raise FileNotFoundError(f"Scene directory not found: {self.scene_dir}")

        objects_path = self.scene_dir / "objects.json"
        sem_ids_path = self.scene_dir / "semantic_ids.npy"
        embeddings_path = self.scene_dir / "embeddings.npy"
        ply_path = self.scene_dir / "scene.ply"
        scale_path = self.scene_dir / "scale_info.json"
        crops_meta_path = self.scene_dir / "object_crops_meta.json"

        for required in (objects_path, sem_ids_path, embeddings_path, ply_path):
            if not required.is_file():
                raise FileNotFoundError(f"Missing scene artifact: {required}")

        self.manifest: ObjectsManifest = ObjectsManifest.model_validate(load_json(objects_path))
        self.scene_name: str = self.manifest.scene_name
        self.semantic_ids: np.ndarray = load_npy(sem_ids_path).astype(np.int32)
        self.embeddings: np.ndarray = load_npy(embeddings_path).astype(np.float32)
        self.splats: GaussianSplatData = load_gaussian_ply(ply_path)

        if scale_path.is_file():
            self.scale_info: ScaleInfo = ScaleInfo.model_validate(load_json(scale_path))
            self.scale_factor: float = self.scale_info.scale_factor
        else:
            self.scale_factor = float(self.manifest.scale_factor)
            self.scale_info = ScaleInfo(
                method="manual",
                scale_factor=self.scale_factor,
                unit="meter",
                num_observations=0,
                std_error_ratio=0.0,
            )

        self.encoder_name = "siglip-base-patch16-224"
        if crops_meta_path.is_file():
            meta = load_json(crops_meta_path)
            self.encoder_name = str(meta.get("encoder", self.encoder_name))

        self._objects_by_id: dict[int, Object3D] = {
            obj.object_id: obj for obj in self.manifest.objects
        }
        self._text_encoder = text_encoder
        self._device = device
        self._norm_embeddings = self._normalize_rows(self.embeddings)

    @staticmethod
    def _normalize_rows(arr: np.ndarray) -> np.ndarray:
        if arr.size == 0 or arr.ndim != 2:
            return arr.astype(np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        safe = np.where(norms > 1e-12, norms, 1.0)
        return (arr / safe).astype(np.float32)

    def _encode_text(self, text: str) -> np.ndarray:
        if self._text_encoder is not None:
            return np.asarray(self._text_encoder(text), dtype=np.float32)
        from src.pipeline.semantic_2d import encode_text_query

        return encode_text_query(text, self.encoder_name, device=self._device)

    def list_objects(self) -> list[Object3D]:
        """Return all valid 3D objects in this scene."""
        return list(self.manifest.objects)

    def get_object(self, object_id: int) -> Object3D:
        """Fetch metadata for one `object_id`, raising `KeyError` if absent."""
        if object_id not in self._objects_by_id:
            raise KeyError(
                f"Object ID {object_id} not found in scene '{self.scene_name}'. "
                f"Available IDs: {sorted(self._objects_by_id.keys())}"
            )
        return self._objects_by_id[object_id]

    def get_object_gaussian_mask(self, object_id: int) -> np.ndarray:
        """Return a boolean mask over all Gaussians belonging to `object_id`."""
        return self.semantic_ids == int(object_id)

    def query_by_embedding(
        self,
        query_embedding: np.ndarray,
        *,
        query_text: str = "",
        top_k: int = 3,
        score_threshold: float = 0.22,
    ) -> QueryResponse:
        """Rank valid 3D objects by cosine similarity against `query_embedding`."""
        vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12 or self._norm_embeddings.size == 0 or not self.manifest.objects:
            return QueryResponse(scene_name=self.scene_name, query=query_text, hits=[])
        q_norm = vec / norm

        if self._norm_embeddings.shape[1] != q_norm.shape[0]:
            raise ValueError(
                f"Query embedding dim ({q_norm.shape[0]}) does not match scene "
                f"embeddings dim ({self._norm_embeddings.shape[1]})."
            )

        scores = self._norm_embeddings @ q_norm  # (N_emb,)
        ranked: list[tuple[float, Object3D]] = []
        for obj in self.manifest.objects:
            if 0 <= obj.embedding_index < scores.shape[0]:
                score = float(scores[obj.embedding_index])
                if score >= score_threshold:
                    ranked.append((score, obj))

        ranked.sort(key=lambda item: item[0], reverse=True)
        hits = [
            QueryHit(
                object_id=obj.object_id,
                score=round(score, 4),
                centroid_m=[round(v * self.scale_factor, 6) for v in obj.centroid_scene],
                dimensions_cm=obj.dimensions_cm,
                num_gaussians=obj.num_gaussians,
                top_views=obj.top_views,
            )
            for score, obj in ranked[:top_k]
        ]
        return QueryResponse(scene_name=self.scene_name, query=query_text, hits=hits)

    def query(
        self,
        text: str,
        *,
        top_k: int = 3,
        score_threshold: float = 0.22,
    ) -> QueryResponse:
        """Open-vocabulary text query returning top-K matching 3D objects."""
        q_vec = self._encode_text(text)
        return self.query_by_embedding(
            q_vec, query_text=text, top_k=top_k, score_threshold=score_threshold
        )

    def measure_distance(
        self,
        obj_a: int,
        obj_b: int,
        mode: Literal["center_to_center", "surface_to_surface"] = "surface_to_surface",
    ) -> MeasureResponse:
        """Measure metric distance (m and cm) between two 3D objects."""
        meta_a = self.get_object(obj_a)
        meta_b = self.get_object(obj_b)

        if obj_a == obj_b:
            center_m = [round(v * self.scale_factor, 6) for v in meta_a.centroid_scene]
            return MeasureResponse(
                scene_name=self.scene_name,
                obj_a=obj_a,
                obj_b=obj_b,
                mode=mode,
                distance_m=0.0,
                distance_cm=0.0,
                point_a_m=center_m,
                point_b_m=center_m,
            )

        if mode == "center_to_center":
            ca = np.asarray(meta_a.centroid_scene, dtype=np.float64) * self.scale_factor
            cb = np.asarray(meta_b.centroid_scene, dtype=np.float64) * self.scale_factor
            dist_m = float(np.linalg.norm(cb - ca))
            pt_a_m = ca
            pt_b_m = cb
        elif mode == "surface_to_surface":
            pts_a = self.splats.xyz[self.semantic_ids == obj_a].astype(np.float64)
            pts_b = self.splats.xyz[self.semantic_ids == obj_b].astype(np.float64)
            if pts_a.shape[0] == 0 or pts_b.shape[0] == 0:
                raise ValueError(f"Objects {obj_a} or {obj_b} have no associated Gaussians.")
            pts_a = _percentile_filter_points(pts_a, 2.0, 98.0)
            pts_b = _percentile_filter_points(pts_b, 2.0, 98.0)

            tree_b = cKDTree(pts_b)
            dists, nn_b_idx = tree_b.query(pts_a, k=1)
            best_a_idx = int(np.argmin(dists))
            best_b_idx = int(nn_b_idx[best_a_idx])
            pt_a_m = pts_a[best_a_idx] * self.scale_factor
            pt_b_m = pts_b[best_b_idx] * self.scale_factor
            dist_m = float(dists[best_a_idx] * self.scale_factor)
        else:
            raise ValueError(f"Unsupported distance mode: {mode}")

        return MeasureResponse(
            scene_name=self.scene_name,
            obj_a=obj_a,
            obj_b=obj_b,
            mode=mode,
            distance_m=round(dist_m, 6),
            distance_cm=round(dist_m * 100.0, 3),
            point_a_m=[round(float(v), 6) for v in pt_a_m],
            point_b_m=[round(float(v), 6) for v in pt_b_m],
        )


def load_scene_engine(
    scene_name: str,
    outputs_root: str | Path = Path("outputs"),
    *,
    text_encoder: TextEncoderFn | None = None,
    device: str = "cpu",
) -> SpatialReasoningEngine:
    """Load a `SpatialReasoningEngine` from `outputs_root/<scene_name>`."""
    return SpatialReasoningEngine(
        Path(outputs_root) / scene_name,
        text_encoder=text_encoder,
        device=device,
    )
