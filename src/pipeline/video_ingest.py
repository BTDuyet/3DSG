"""M1 — Video Ingestion & Keyframe Selection.

Extracts uniformly spaced, sharp keyframes from a static indoor RGB video using
sliding-window Laplacian variance filtering, resizes the longest edge to
`max_long_edge`, and writes frames + `frames_meta.json` atomically.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.core.config import IngestConfig, load_config
from src.core.io_utils import atomic_write_bytes, atomic_write_json, load_json, upsert_stage_metrics
from src.core.logging_utils import get_logger, stage_timer
from src.core.schemas import FrameMeta, FramesMetadata, StageMetrics

logger = get_logger(__name__)


class InsufficientFramesError(ValueError):
    """Raised when a video yields fewer sharp keyframes than required."""


def compute_laplacian_variance(frame_bgr: np.ndarray) -> float:
    """Measure image sharpness using the variance of the grayscale Laplacian."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def resize_long_edge(frame_bgr: np.ndarray, max_long_edge: int) -> np.ndarray:
    """Resize image preserving aspect ratio so its longest edge <= max_long_edge."""
    height, width = frame_bgr.shape[:2]
    long_edge = max(height, width)
    if long_edge <= max_long_edge:
        return frame_bgr
    scale = max_long_edge / float(long_edge)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _atomic_write_jpeg(path: Path, frame_bgr: np.ndarray, quality: int = 95) -> Path:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"Failed to JPEG-encode frame for {path}")
    return atomic_write_bytes(path, buf.tobytes())


def _build_window_candidates(
    total_frames: int,
    source_fps: float,
    cfg: IngestConfig,
) -> list[list[int]]:
    """Partition video timeline into temporal windows and choose candidate indices."""
    duration_s = total_frames / source_fps
    target_windows = int(round(duration_s * cfg.target_fps))
    num_windows = max(1, min(cfg.max_frames, total_frames, target_windows))

    edges = np.linspace(0, total_frames, num_windows + 1, dtype=int)
    windows: list[list[int]] = []
    for i in range(num_windows):
        start = int(edges[i])
        end = int(edges[i + 1])
        if end <= start:
            continue
        span = end - start
        k = min(span, cfg.blur_window_size)
        if k == 1:
            idxs = [start + span // 2]
        else:
            idxs = np.linspace(start, end - 1, k, dtype=int).tolist()
        # Deduplicate while preserving order
        windows.append(list(dict.fromkeys(idxs)))
    return windows


def _existing_metadata_valid(out_dir: Path) -> bool:
    meta_path = out_dir / "frames_meta.json"
    frames_dir = out_dir / "frames"
    if not meta_path.is_file() or not frames_dir.is_dir():
        return False
    try:
        meta = FramesMetadata.model_validate(load_json(meta_path))
    except Exception:
        return False
    if meta.num_selected_frames == 0 or len(meta.frames) != meta.num_selected_frames:
        return False
    return all((frames_dir / f.file_name).is_file() for f in meta.frames)


def extract_keyframes(
    video_path: str | Path,
    out_dir: str | Path,
    scene_name: str,
    cfg: IngestConfig,
    *,
    skip_if_exists: bool = False,
    min_sharp_frames: int = 30,
    min_laplacian_var: float = 0.0,
    blur_percentile: float | None = None,
    jpeg_quality: int = 95,
) -> FramesMetadata:
    """Run M1 video ingestion and write keyframes + frames_meta.json atomically.

    Args:
        video_path: Path to input video (.mp4 / .mov / etc.).
        out_dir: Scene output directory (e.g., ``outputs/<scene_name>``).
        scene_name: Logical scene identifier stored in metadata.
        cfg: Validated ``IngestConfig`` from YAML.
        skip_if_exists: Skip processing if valid outputs already exist.
        min_sharp_frames: Minimum required sharp keyframes (default 30 per spec).
        min_laplacian_var: Absolute minimum Laplacian variance threshold.
        blur_percentile: Optional percentile (0-100) to drop the blurriest winners.
        jpeg_quality: JPEG encoding quality (1-100).

    Raises:
        FileNotFoundError: If ``video_path`` does not exist.
        ValueError: If video cannot be opened, FPS <= 0, or blur_percentile invalid.
        InsufficientFramesError: If fewer than ``min_sharp_frames`` pass sharpness checks.
    """
    out_path = Path(out_dir)
    metrics_path = out_path / "metrics.json"
    meta_path = out_path / "frames_meta.json"
    frames_dir = out_path / "frames"

    if blur_percentile is not None and not (0.0 <= blur_percentile < 100.0):
        raise ValueError(f"blur_percentile must be in [0, 100), got {blur_percentile}")

    if skip_if_exists and _existing_metadata_valid(out_path):
        logger.info("[M1:video_ingest] Outputs already exist at %s — skipping", out_path)
        upsert_stage_metrics(
            metrics_path,
            scene_name,
            StageMetrics(stage="M1_video_ingest", duration_s=0.0, peak_vram_gb=0.0, status="skipped"),
        )
        return FramesMetadata.model_validate(load_json(meta_path))

    vid_path = Path(video_path)
    if not vid_path.is_file():
        raise FileNotFoundError(f"Video file not found: {vid_path}")

    with stage_timer("M1_video_ingest", logger=logger) as timer:
        cap = cv2.VideoCapture(str(vid_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {vid_path}")

        try:
            source_fps = float(cap.get(cv2.CAP_PROP_FPS))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not np.isfinite(source_fps) or source_fps <= 0.0:
                raise ValueError(f"Invalid video FPS ({source_fps}) for {vid_path}")

            if total_frames <= 0:
                # Fallback count when container header omits frame count
                counted = 0
                while cap.grab():
                    counted += 1
                total_frames = counted
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            if total_frames == 0:
                raise InsufficientFramesError(
                    f"Video {vid_path} contains 0 readable frames."
                )

            windows = _build_window_candidates(total_frames, source_fps, cfg)
            idx_to_window: dict[int, int] = {}
            for w_idx, idxs in enumerate(windows):
                for frame_idx in idxs:
                    idx_to_window[frame_idx] = w_idx

            needed_indices = sorted(idx_to_window.keys())
            needed_set = set(needed_indices)
            max_needed = needed_indices[-1]

            # Best candidate per window: (laplacian_var, source_frame_idx, resized_bgr)
            best_per_window: dict[int, tuple[float, int, np.ndarray]] = {}

            current_idx = 0
            while current_idx <= max_needed:
                ok = cap.grab()
                if not ok:
                    break
                if current_idx in needed_set:
                    ret, frame = cap.retrieve()
                    if ret and frame is not None and frame.size > 0:
                        resized = resize_long_edge(frame, cfg.max_long_edge)
                        sharpness = compute_laplacian_variance(resized)
                        w_idx = idx_to_window[current_idx]
                        prev = best_per_window.get(w_idx)
                        if prev is None or sharpness > prev[0]:
                            best_per_window[w_idx] = (sharpness, current_idx, resized)
                current_idx += 1
        finally:
            cap.release()

        winners = [best_per_window[w] for w in sorted(best_per_window.keys())]

        if min_laplacian_var > 0.0:
            winners = [item for item in winners if item[0] >= min_laplacian_var]

        if blur_percentile is not None and winners:
            vars_arr = np.array([item[0] for item in winners], dtype=np.float64)
            cutoff = float(np.percentile(vars_arr, blur_percentile))
            winners = [item for item in winners if item[0] >= cutoff]

        if len(winners) < min_sharp_frames:
            raise InsufficientFramesError(
                f"Only {len(winners)} sharp keyframes extracted from {vid_path} "
                f"(minimum required: {min_sharp_frames}). "
                "Please record a slower, steadier video with AE/AF locked and better lighting."
            )

        # Clean stale frame files from any prior run before saving the new set
        frames_dir.mkdir(parents=True, exist_ok=True)
        for stale in frames_dir.glob("frame_*.jpg"):
            stale.unlink()

        frames_meta: list[FrameMeta] = []
        for out_idx, (sharpness, src_idx, img_bgr) in enumerate(winners):
            file_name = f"frame_{out_idx + 1:04d}.jpg"
            _atomic_write_jpeg(frames_dir / file_name, img_bgr, quality=jpeg_quality)
            h, w = img_bgr.shape[:2]
            frames_meta.append(
                FrameMeta(
                    index=out_idx,
                    source_frame_idx=src_idx,
                    file_name=file_name,
                    width=w,
                    height=h,
                    laplacian_var=round(sharpness, 4),
                    timestamp_s=round(src_idx / source_fps, 4),
                )
            )

        metadata = FramesMetadata(
            scene_name=scene_name,
            video_path=str(vid_path),
            source_fps=round(source_fps, 4),
            total_video_frames=total_frames,
            num_selected_frames=len(frames_meta),
            max_long_edge=cfg.max_long_edge,
            frames=frames_meta,
        )
        atomic_write_json(meta_path, metadata)
        logger.info(
            "[M1:video_ingest] Saved %d keyframes (%dx%d max edge) to %s",
            len(frames_meta),
            cfg.max_long_edge,
            cfg.max_long_edge,
            frames_dir,
        )

    upsert_stage_metrics(metrics_path, scene_name, timer.to_metrics("M1_video_ingest"))
    return metadata


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="M1: Extract sharp keyframes from a static RGB video."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--video", type=Path, required=True, help="Path to input .mp4/.mov video")
    parser.add_argument("--scene", type=str, default=None, help="Override scene_name from config")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output scene directory (default: outputs/<scene_name>)",
    )
    parser.add_argument("--skip-if-exists", action="store_true")
    parser.add_argument("--min-sharp-frames", type=int, default=30)
    parser.add_argument("--min-laplacian-var", type=float, default=0.0)
    parser.add_argument("--blur-percentile", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config)
    scene_name = args.scene or cfg.scene_name
    out_dir = args.output_dir or (Path("outputs") / scene_name)
    extract_keyframes(
        video_path=args.video,
        out_dir=out_dir,
        scene_name=scene_name,
        cfg=cfg.ingest,
        skip_if_exists=args.skip_if_exists,
        min_sharp_frames=args.min_sharp_frames,
        min_laplacian_var=args.min_laplacian_var,
        blur_percentile=args.blur_percentile,
    )


if __name__ == "__main__":
    main()
