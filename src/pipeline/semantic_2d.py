"""M4 — 2D Semantic Segmentation, Tracking (SAM 2) & Vision-Language Encoding (SigLIP/OpenCLIP).

Produces per-frame `uint16` label maps (`outputs/<scene>/masks_2d/mask_XXXX.png`,
`0 = background`), object-level L2-normalized embeddings (`embeddings.npy`, shape
`(N_objects, D)`, `float32`), and `object_crops_meta.json` linking each `object_id`
to its `embedding_index`, top views, and camera frame->mask mapping.

All heavy GPU/ML imports (`torch`, `sam2`, `transformers`, `open_clip`) are lazy so
Windows CPU environments can import and test pure helpers without CUDA.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.core.config import Semantic2DConfig, load_config
from src.core.io_utils import (
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_npy,
    load_json,
    upsert_stage_metrics,
)
from src.core.logging_utils import get_logger, stage_timer
from src.core.schemas import CamerasDataset, StageMetrics
from src.pipeline.gsplat_trainer import resolve_images_dir

logger = get_logger(__name__)

# Known HuggingFace model IDs for shorthand config names
ENCODER_ALIASES: dict[str, str] = {
    "siglip-base-patch16-224": "google/siglip-base-patch16-224",
    "siglip-so400m-patch14-384": "google/siglip-so400m-patch14-384",
    "siglip-base-patch16-384": "google/siglip-base-patch16-384",
}

SAM2_CONFIG_MAP: dict[str, tuple[str, str]] = {
    "sam2.1_hiera_tiny": ("configs/sam2.1/sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt"),
    "sam2.1_hiera_small": ("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
    "sam2.1_hiera_base_plus": (
        "configs/sam2.1/sam2.1_hiera_b+.yaml",
        "sam2.1_hiera_base_plus.pt",
    ),
    "sam2.1_hiera_large": ("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt"),
}


@dataclass(frozen=True)
class Semantic2DResult:
    """Summary returned by `run_semantic_2d`."""

    scene_name: str
    num_frames: int
    num_objects: int
    embedding_dim: int
    masks_dir: Path
    embeddings_path: Path
    meta_path: Path


def save_mask_png(path: str | Path, mask_uint16: np.ndarray) -> Path:
    """Atomically write a lossless 16-bit single-channel label map PNG."""
    arr = np.asarray(mask_uint16, dtype=np.uint16)
    if arr.ndim != 2:
        raise ValueError(f"Mask must be 2D (H, W), got shape {arr.shape}")
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise RuntimeError(f"Failed to PNG-encode mask for {path}")
    return atomic_write_bytes(path, buf.tobytes())


def load_mask_png(path: str | Path) -> np.ndarray:
    """Load a lossless 16-bit single-channel label map PNG."""
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(f"Failed to load mask PNG: {path}")
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr.astype(np.uint16)


def filter_2d_tracks(
    masks_by_frame: list[np.ndarray],
    *,
    min_mask_area_ratio: float = 0.002,
    min_track_frames: int = 3,
) -> tuple[list[np.ndarray], list[int]]:
    """Drop tiny masks (< `min_mask_area_ratio`) and short tracks (< `min_track_frames`).

    Returns `(cleaned_masks, surviving_object_ids)` where IDs remain positive `uint16`.
    """
    if not masks_by_frame:
        return [], []

    cleaned: list[np.ndarray] = []
    frame_counts: dict[int, int] = {}

    for raw in masks_by_frame:
        mask = np.asarray(raw, dtype=np.uint16).copy()
        total_px = float(mask.shape[0] * mask.shape[1])
        min_px = max(1.0, total_px * min_mask_area_ratio)
        ids, counts = np.unique(mask, return_counts=True)
        for obj_id, count in zip(ids.tolist(), counts.tolist()):
            if obj_id == 0:
                continue
            if count < min_px:
                mask[mask == obj_id] = 0
            else:
                frame_counts[obj_id] = frame_counts.get(obj_id, 0) + 1
        cleaned.append(mask)

    valid_ids = sorted(oid for oid, cnt in frame_counts.items() if cnt >= min_track_frames)
    valid_set = set(valid_ids)
    for mask in cleaned:
        present = np.unique(mask)
        for oid in present.tolist():
            if oid != 0 and oid not in valid_set:
                mask[mask == oid] = 0

    return cleaned, valid_ids


def aggregate_l2_embeddings(crop_features: np.ndarray) -> np.ndarray:
    """L2-normalize per-crop embeddings `(K, D)`, average them, and L2-normalize the mean."""
    feats = np.asarray(crop_features, dtype=np.float32)
    if feats.ndim == 1:
        feats = feats[None, :]
    if feats.shape[0] == 0:
        raise ValueError("Cannot aggregate empty crop_features")

    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normalized = feats / safe_norms
    mean_vec = normalized.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_vec))
    if mean_norm <= 1e-12:
        return np.zeros_like(mean_vec, dtype=np.float32)
    return (mean_vec / mean_norm).astype(np.float32)


def _extract_masked_crop(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    pad_ratio: float = 0.05,
    bg_value: int = 255,
) -> Image.Image:
    ys, xs = np.nonzero(binary_mask)
    h, w = binary_mask.shape
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    pad_y = max(2, int(round((y1 - y0) * pad_ratio)))
    pad_x = max(2, int(round((x1 - x0) * pad_ratio)))
    y0 = max(0, y0 - pad_y)
    y1 = min(h, y1 + pad_y)
    x0 = max(0, x0 - pad_x)
    x1 = min(w, x1 + pad_x)

    crop = image_rgb[y0:y1, x0:x1].copy()
    sub_mask = binary_mask[y0:y1, x0:x1]
    crop[~sub_mask] = bg_value
    return Image.fromarray(crop)


def select_top_object_crops(
    images_dir: str | Path,
    frame_names: list[str],
    masks_by_frame: list[np.ndarray],
    object_ids: list[int],
    crops_per_object: int = 4,
    *,
    pad_ratio: float = 0.05,
) -> tuple[dict[int, list[Image.Image]], dict[int, list[str]]]:
    """Select the sharpest/largest unoccluded crops per object across video frames."""
    img_root = Path(images_dir)
    # Rank candidate (area, frame_idx) per object_id
    candidates: dict[int, list[tuple[int, int]]] = {oid: [] for oid in object_ids}
    oid_set = set(object_ids)

    for frame_idx, mask in enumerate(masks_by_frame):
        ids, counts = np.unique(mask, return_counts=True)
        for oid, cnt in zip(ids.tolist(), counts.tolist()):
            if oid in oid_set:
                candidates[oid].append((int(cnt), frame_idx))

    top_frames_per_obj: dict[int, list[int]] = {}
    top_views_by_obj: dict[int, list[str]] = {}
    needed_frames: set[int] = set()
    for oid in object_ids:
        ranked = sorted(candidates[oid], key=lambda item: item[0], reverse=True)
        chosen = [f_idx for _, f_idx in ranked[:crops_per_object]]
        top_frames_per_obj[oid] = chosen
        top_views_by_obj[oid] = [frame_names[f_idx] for f_idx in chosen]
        needed_frames.update(chosen)

    loaded_images: dict[int, np.ndarray] = {}
    for f_idx in sorted(needed_frames):
        with Image.open(img_root / frame_names[f_idx]) as img:
            loaded_images[f_idx] = np.asarray(img.convert("RGB"), dtype=np.uint8)

    crops_by_obj: dict[int, list[Image.Image]] = {}
    for oid in object_ids:
        crops_by_obj[oid] = [
            _extract_masked_crop(
                loaded_images[f_idx],
                masks_by_frame[f_idx] == oid,
                pad_ratio=pad_ratio,
            )
            for f_idx in top_frames_per_obj[oid]
        ]

    return crops_by_obj, top_views_by_obj


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero(a & b))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(a | b))
    return inter / float(max(union, 1))


def _resolve_hf_encoder_name(encoder: str) -> str:
    return ENCODER_ALIASES.get(encoder, encoder)


def _run_sam2_tracking(
    images_dir: Path,
    frame_names: list[str],
    cfg: Semantic2DConfig,
    *,
    device: str,
    checkpoint_dir: Path | None = None,
) -> list[np.ndarray]:
    """Run SAM 2 automatic mask generation + video propagation across keyframes."""
    try:
        import torch
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator  # type: ignore[import-not-found]
        from sam2.build_sam import build_sam2, build_sam2_video_predictor  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "M4 SAM 2 tracking requires `torch` and `sam2` installed on Linux/Colab GPU. "
            "Install SAM 2 (`pip install git+https://github.com/facebookresearch/sam2.git`)."
        ) from exc

    if cfg.sam2_variant not in SAM2_CONFIG_MAP:
        raise ValueError(
            f"Unsupported sam2_variant '{cfg.sam2_variant}'. "
            f"Choose from {sorted(SAM2_CONFIG_MAP.keys())}."
        )
    model_cfg, ckpt_name = SAM2_CONFIG_MAP[cfg.sam2_variant]
    ckpt_path = (checkpoint_dir or Path("checkpoints")) / ckpt_name
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"SAM 2 checkpoint not found: {ckpt_path}. "
            f"Download {ckpt_name} into {ckpt_path.parent} (handled automatically in Colab notebook)."
        )

    dev = torch.device(device if (not device.startswith("cuda") or torch.cuda.is_available()) else "cpu")
    with Image.open(images_dir / frame_names[0]) as img0:
        width, height = img0.size
    num_frames = len(frame_names)
    total_px = float(width * height)
    min_px = max(16.0, total_px * cfg.min_mask_area_ratio)

    # Build label maps (uint16) initialized to 0 = background
    label_maps = [np.zeros((height, width), dtype=np.uint16) for _ in range(num_frames)]

    sam2_img_model = build_sam2(model_cfg, str(ckpt_path), device=dev)
    mask_gen = SAM2AutomaticMaskGenerator(
        sam2_img_model,
        points_per_side=24,
        pred_iou_thresh=0.80,
        stability_score_thresh=0.88,
        min_mask_region_area=int(min_px),
    )

    predictor = build_sam2_video_predictor(model_cfg, str(ckpt_path), device=dev)
    state = predictor.init_state(video_path=str(images_dir))

    next_obj_id = 1
    prompt_indices = list(range(0, num_frames, cfg.keyframe_prompt_interval))
    if not prompt_indices:
        prompt_indices = [0]

    with torch.inference_mode():
        for prompt_idx in prompt_indices:
            with Image.open(images_dir / frame_names[prompt_idx]) as img:
                rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
            anns = mask_gen.generate(rgb)
            # Sort largest-first so big objects receive stable lower IDs
            anns = sorted(anns, key=lambda a: int(a["area"]), reverse=True)

            existing_mask = label_maps[prompt_idx] > 0
            added_any = False
            for ann in anns:
                seg = np.asarray(ann["segmentation"], dtype=bool)
                if seg.sum() < min_px:
                    continue
                if existing_mask.any() and _mask_iou(seg, existing_mask) > 0.30:
                    continue
                # Also skip masks heavily overlapping already-assigned objects
                if np.count_nonzero(seg & existing_mask) / float(seg.sum()) > 0.45:
                    continue
                obj_id = next_obj_id
                next_obj_id += 1
                predictor.add_new_mask(
                    inference_state=state,
                    frame_idx=prompt_idx,
                    obj_id=obj_id,
                    mask=seg,
                )
                label_maps[prompt_idx][seg] = obj_id
                existing_mask |= seg
                added_any = True

            if added_any:
                for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
                    state, start_frame_idx=prompt_idx
                ):
                    cur = label_maps[int(out_frame_idx)]
                    for k_idx, oid in enumerate(out_obj_ids):
                        oid_int = int(oid)
                        if oid_int <= 0:
                            continue
                        seg_bool = (out_mask_logits[k_idx, 0] > 0.0).cpu().numpy()
                        # Do not overwrite already-claimed higher-confidence pixels
                        write_mask = seg_bool & (cur == 0)
                        cur[write_mask] = np.uint16(oid_int)

    del mask_gen, sam2_img_model, predictor, state
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return label_maps


def _encode_crops_with_vlm(
    crops_by_obj: dict[int, list[Image.Image]],
    object_ids: list[int],
    encoder_name: str,
    *,
    device: str,
) -> tuple[np.ndarray, int]:
    """Encode object crops using SigLIP (HuggingFace) or OpenCLIP into `(N_obj, D)` float32."""
    if not object_ids:
        return np.zeros((0, 0), dtype=np.float32), 0

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("VLM encoding requires `torch` installed (run on Google Colab).") from exc

    dev = torch.device(device if (not device.startswith("cuda") or torch.cuda.is_available()) else "cpu")
    is_openclip = encoder_name.lower().startswith(("openclip:", "vit-"))

    rows: list[np.ndarray] = []
    if is_openclip:
        try:
            import open_clip  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Install `open-clip-torch` to use OpenCLIP encoders.") from exc
        model_spec = encoder_name.split(":", 1)[-1]
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_spec, pretrained="openai", device=dev
        )
        model.eval()
        with torch.no_grad():
            for oid in object_ids:
                batch = torch.stack([preprocess(img) for img in crops_by_obj[oid]]).to(dev)
                feats = model.encode_image(batch).float().cpu().numpy()
                rows.append(aggregate_l2_embeddings(feats))
        del model
    else:
        try:
            from transformers import AutoModel, AutoProcessor  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Install `transformers` to use SigLIP encoders.") from exc
        hf_id = _resolve_hf_encoder_name(encoder_name)
        processor = AutoProcessor.from_pretrained(hf_id)
        model = AutoModel.from_pretrained(hf_id).to(dev).eval()
        with torch.no_grad():
            for oid in object_ids:
                inputs = processor(images=crops_by_obj[oid], return_tensors="pt").to(dev)
                feats = model.get_image_features(**inputs).float().cpu().numpy()
                rows.append(aggregate_l2_embeddings(feats))
        del model, processor

    if dev.type == "cuda":
        torch.cuda.empty_cache()

    embeddings = np.stack(rows, axis=0).astype(np.float32)
    return embeddings, int(embeddings.shape[1])


def encode_text_query(text: str, encoder_name: str, *, device: str = "cpu") -> np.ndarray:
    """Encode a natural-language query into an L2-normalized vector matching `embeddings.npy`."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Text query encoding requires `torch` and `transformers`/`open-clip-torch`."
        ) from exc

    dev = torch.device(device if (not device.startswith("cuda") or torch.cuda.is_available()) else "cpu")
    if encoder_name.lower().startswith(("openclip:", "vit-")):
        import open_clip  # type: ignore[import-not-found]

        model_spec = encoder_name.split(":", 1)[-1]
        model, _, _ = open_clip.create_model_and_transforms(
            model_spec, pretrained="openai", device=dev
        )
        tokenizer = open_clip.get_tokenizer(model_spec)
        model.eval()
        with torch.no_grad():
            tokens = tokenizer([text]).to(dev)
            vec = model.encode_text(tokens).float().cpu().numpy()[0]
    else:
        from transformers import AutoModel, AutoProcessor  # type: ignore[import-not-found]

        hf_id = _resolve_hf_encoder_name(encoder_name)
        processor = AutoProcessor.from_pretrained(hf_id)
        model = AutoModel.from_pretrained(hf_id).to(dev).eval()
        with torch.no_grad():
            inputs = processor(text=[text], padding="max_length", return_tensors="pt").to(dev)
            vec = model.get_text_features(**inputs).float().cpu().numpy()[0]

    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 1e-12 else vec.astype(np.float32)


def run_semantic_2d(
    out_dir: str | Path,
    scene_name: str,
    cfg: Semantic2DConfig,
    *,
    frames_dir: str | Path | None = None,
    device: str = "cuda",
    checkpoint_dir: str | Path | None = None,
    skip_if_exists: bool = False,
) -> Semantic2DResult:
    """Run M4 2D tracking (SAM 2) + object embedding extraction (SigLIP/OpenCLIP)."""
    out_path = Path(out_dir)
    masks_dir = out_path / "masks_2d"
    embeddings_path = out_path / "embeddings.npy"
    meta_path = out_path / "object_crops_meta.json"
    cameras_path = out_path / "cameras.json"
    metrics_path = out_path / "metrics.json"

    if (
        skip_if_exists
        and embeddings_path.is_file()
        and meta_path.is_file()
        and masks_dir.is_dir()
    ):
        logger.info("[M4:semantic_2d] Outputs already exist at %s — skipping", out_path)
        meta = load_json(meta_path)
        upsert_stage_metrics(
            metrics_path,
            scene_name,
            StageMetrics(stage="M4_semantic_2d", duration_s=0.0, peak_vram_gb=0.0, status="skipped"),
        )
        return Semantic2DResult(
            scene_name=scene_name,
            num_frames=len(meta.get("frame_to_mask", {})),
            num_objects=len(meta.get("objects", [])),
            embedding_dim=int(meta.get("embedding_dim", 0)),
            masks_dir=masks_dir,
            embeddings_path=embeddings_path,
            meta_path=meta_path,
        )

    if not cameras_path.is_file():
        raise FileNotFoundError(f"cameras.json not found: {cameras_path}")
    images_dir = resolve_images_dir(out_path, frames_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    cameras = CamerasDataset.model_validate(load_json(cameras_path))
    if not cameras.frames:
        raise ValueError(f"cameras.json contains 0 camera frames: {cameras_path}")
    frame_names = [cam.file_name for cam in cameras.frames]

    with stage_timer("M4_semantic_2d", logger=logger) as timer:
        raw_masks = _run_sam2_tracking(
            images_dir=images_dir,
            frame_names=frame_names,
            cfg=cfg,
            device=device,
            checkpoint_dir=Path(checkpoint_dir) if checkpoint_dir else None,
        )
        cleaned_masks, valid_object_ids = filter_2d_tracks(
            raw_masks,
            min_mask_area_ratio=cfg.min_mask_area_ratio,
            min_track_frames=cfg.min_track_frames,
        )

        # Write masks atomically
        masks_dir.mkdir(parents=True, exist_ok=True)
        for stale in masks_dir.glob("mask_*.png"):
            stale.unlink()
        frame_to_mask: dict[str, str] = {}
        for idx, (fname, mask) in enumerate(zip(frame_names, cleaned_masks)):
            mask_name = f"mask_{idx + 1:04d}.png"
            save_mask_png(masks_dir / mask_name, mask)
            frame_to_mask[fname] = mask_name

        crops_by_obj, top_views_by_obj = select_top_object_crops(
            images_dir=images_dir,
            frame_names=frame_names,
            masks_by_frame=cleaned_masks,
            object_ids=valid_object_ids,
            crops_per_object=cfg.crops_per_object,
        )
        embeddings, emb_dim = _encode_crops_with_vlm(
            crops_by_obj=crops_by_obj,
            object_ids=valid_object_ids,
            encoder_name=cfg.encoder,
            device=device,
        )
        atomic_write_npy(embeddings_path, embeddings)

        meta_payload: dict[str, Any] = {
            "scene_name": scene_name,
            "sam2_variant": cfg.sam2_variant,
            "encoder": cfg.encoder,
            "embedding_dim": emb_dim,
            "frame_to_mask": frame_to_mask,
            "objects": [
                {
                    "object_id": int(oid),
                    "embedding_index": int(emb_idx),
                    "top_views": top_views_by_obj.get(oid, []),
                }
                for emb_idx, oid in enumerate(valid_object_ids)
            ],
        }
        atomic_write_json(meta_path, meta_payload)

    stage_metrics = timer.to_metrics("M4_semantic_2d")
    stage_metrics.extra = {
        "num_frames": len(frame_names),
        "num_objects": len(valid_object_ids),
        "embedding_dim": emb_dim,
        "sam2_variant": cfg.sam2_variant,
        "encoder": cfg.encoder,
    }
    upsert_stage_metrics(metrics_path, scene_name, stage_metrics)

    logger.info(
        "[M4:semantic_2d] Saved %d masks & %d object embeddings (D=%d) to %s",
        len(frame_names),
        len(valid_object_ids),
        emb_dim,
        out_path,
    )
    return Semantic2DResult(
        scene_name=scene_name,
        num_frames=len(frame_names),
        num_objects=len(valid_object_ids),
        embedding_dim=emb_dim,
        masks_dir=masks_dir,
        embeddings_path=embeddings_path,
        meta_path=meta_path,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="M4: Track 2D object masks (SAM 2) and extract SigLIP/OpenCLIP embeddings."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--scene", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--frames-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--skip-if-exists", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config)
    scene_name = args.scene or cfg.scene_name
    out_dir = args.output_dir or (Path("outputs") / scene_name)
    run_semantic_2d(
        out_dir=out_dir,
        scene_name=scene_name,
        cfg=cfg.semantic_2d,
        frames_dir=args.frames_dir,
        device=args.device or cfg.device,
        checkpoint_dir=args.checkpoint_dir,
        skip_if_exists=args.skip_if_exists,
    )


if __name__ == "__main__":
    main()
