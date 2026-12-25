"""Structured logging, wall-clock timing, and safe peak CUDA VRAM monitoring."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from src.core.schemas import StageMetrics


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a consistently formatted logger without duplicate handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def _reset_cuda_peak_memory() -> None:
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def get_peak_vram_gb() -> float:
    """Return peak CUDA allocated memory in GiB, or 0.0 when running on CPU / without torch."""
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024**3))
    except Exception:
        pass
    return 0.0


@dataclass
class _TimerState:
    duration_s: float = 0.0
    peak_vram_gb: float = 0.0
    status: str = "ok"

    def to_metrics(self, stage: str) -> StageMetrics:
        return StageMetrics(
            stage=stage,
            duration_s=round(self.duration_s, 4),
            peak_vram_gb=round(self.peak_vram_gb, 4),
            status=self.status,  # type: ignore[arg-type]
        )


@contextmanager
def stage_timer(
    stage_name: str,
    logger: logging.Logger | None = None,
) -> Iterator[_TimerState]:
    """Measure wall-clock time and peak CUDA VRAM for a pipeline stage."""
    log = logger or get_logger("3dgs_semantic")
    _reset_cuda_peak_memory()
    state = _TimerState()
    t0 = time.perf_counter()
    log.info("[%s] Starting stage", stage_name)
    try:
        yield state
    except Exception:
        state.status = "failed"
        state.duration_s = time.perf_counter() - t0
        state.peak_vram_gb = get_peak_vram_gb()
        log.exception(
            "[%s] Failed after %.2fs (peak VRAM: %.3f GB)",
            stage_name,
            state.duration_s,
            state.peak_vram_gb,
        )
        raise
    else:
        state.duration_s = time.perf_counter() - t0
        state.peak_vram_gb = get_peak_vram_gb()
        log.info(
            "[%s] Completed in %.2fs (peak VRAM: %.3f GB)",
            stage_name,
            state.duration_s,
            state.peak_vram_gb,
        )
