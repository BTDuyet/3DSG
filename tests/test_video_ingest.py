"""CPU-only unit tests for M1 (video_ingest.py)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core.config import IngestConfig
from src.core.io_utils import load_json
from src.core.schemas import FramesMetadata, MetricsManifest
from src.pipeline.video_ingest import (
    InsufficientFramesError,
    compute_laplacian_variance,
    extract_keyframes,
    resize_long_edge,
)


def _make_sharp_frame(width: int, height: int, seed: int) -> np.ndarray:
    """Create a high-frequency checkerboard image with a unique shift per frame."""
    yy, xx = np.mgrid[0:height, 0:width]
    pattern = (((xx + seed * 3) // 8 + (yy + seed * 2) // 8) % 2) * 255
    img = np.stack([pattern, pattern, pattern], axis=-1).astype(np.uint8)
    # Add a small colored rectangle moving with seed to simulate camera motion
    x0 = (seed * 7) % max(1, width - 30)
    y0 = (seed * 5) % max(1, height - 30)
    cv2.rectangle(img, (x0, y0), (x0 + 24, y0 + 24), (0, 200, 255), -1)
    return img


def _write_synthetic_video(
    video_path: Path,
    *,
    num_frames: int = 90,
    fps: float = 30.0,
    width: int = 320,
    height: int = 180,
    all_blurry: bool = False,
) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    assert writer.isOpened(), "Failed to create synthetic video writer"
    try:
        for idx in range(num_frames):
            # Make frame #2, #3 in every 7-frame block sharp; others solid gray (blurry)
            if all_blurry or (idx % 7) not in (2, 3, 4):
                frame = np.full((height, width, 3), 120, dtype=np.uint8)
            else:
                frame = _make_sharp_frame(width, height, idx)
            writer.write(frame)
    finally:
        writer.release()
    return video_path


def test_resize_long_edge_preserves_aspect_and_no_upscale() -> None:
    small = np.zeros((180, 320, 3), dtype=np.uint8)
    assert resize_long_edge(small, 1280).shape == (180, 320, 3)

    large = np.zeros((1080, 1920, 3), dtype=np.uint8)
    resized = resize_long_edge(large, 960)
    assert resized.shape == (540, 960, 3)


def test_extract_keyframes_picks_sharp_frames_and_skips(tmp_path: Path) -> None:
    video_path = _write_synthetic_video(
        tmp_path / "synthetic.mp4",
        num_frames=90,
        fps=30.0,
        width=640,
        height=360,
    )
    out_dir = tmp_path / "outputs" / "demo"
    cfg = IngestConfig(target_fps=4.0, max_frames=20, max_long_edge=320, blur_window_size=7)

    meta = extract_keyframes(
        video_path=video_path,
        out_dir=out_dir,
        scene_name="demo",
        cfg=cfg,
        min_sharp_frames=5,
    )
    assert isinstance(meta, FramesMetadata)
    assert meta.num_selected_frames >= 5
    assert meta.num_selected_frames == len(meta.frames)
    assert all(max(f.width, f.height) == 320 for f in meta.frames)
    assert all(f.width == 320 and f.height == 180 for f in meta.frames)
    # Sharp frame inside each window should have significantly higher Laplacian var than 0
    assert all(f.laplacian_var > 50.0 for f in meta.frames)
    assert (out_dir / "frames" / "frame_0001.jpg").is_file()
    assert (out_dir / "frames_meta.json").is_file()
    assert list(out_dir.rglob("*.tmp")) == []

    # Verify skip_if_exists marks stage as skipped without failing
    meta_skipped = extract_keyframes(
        video_path=tmp_path / "missing_ignored.mp4",
        out_dir=out_dir,
        scene_name="demo",
        cfg=cfg,
        skip_if_exists=True,
        min_sharp_frames=5,
    )
    assert meta_skipped.num_selected_frames == meta.num_selected_frames
    metrics = MetricsManifest.model_validate(load_json(out_dir / "metrics.json"))
    m1 = next(s for s in metrics.stages if s.stage == "M1_video_ingest")
    assert m1.status == "skipped"


def test_extract_keyframes_raises_for_too_few_sharp_frames(tmp_path: Path) -> None:
    video_path = _write_synthetic_video(
        tmp_path / "short_blurry.mp4",
        num_frames=30,
        fps=30.0,
        all_blurry=True,
    )
    cfg = IngestConfig(target_fps=5.0, max_frames=20, max_long_edge=320, blur_window_size=3)

    with pytest.raises(InsufficientFramesError, match="slower"):
        extract_keyframes(
            video_path=video_path,
            out_dir=tmp_path / "out_blurry",
            scene_name="blurry",
            cfg=cfg,
            min_sharp_frames=30,
        )

    with pytest.raises(InsufficientFramesError):
        extract_keyframes(
            video_path=video_path,
            out_dir=tmp_path / "out_thresh",
            scene_name="thresh",
            cfg=cfg,
            min_sharp_frames=3,
            min_laplacian_var=10.0,
        )


def test_extract_keyframes_missing_video_and_bad_percentile(tmp_path: Path) -> None:
    cfg = IngestConfig(target_fps=2.0, max_frames=10, max_long_edge=320, blur_window_size=3)
    with pytest.raises(FileNotFoundError):
        extract_keyframes(tmp_path / "nope.mp4", tmp_path / "out", "x", cfg)

    with pytest.raises(ValueError, match="blur_percentile"):
        extract_keyframes(
            tmp_path / "nope.mp4", tmp_path / "out", "x", cfg, blur_percentile=100.0
        )


def test_compute_laplacian_variance_orders_sharp_above_blur() -> None:
    sharp = _make_sharp_frame(200, 200, seed=1)
    blurry = cv2.GaussianBlur(sharp, (21, 21), sigmaX=7.0)
    assert compute_laplacian_variance(sharp) > compute_laplacian_variance(blurry) * 10.0
