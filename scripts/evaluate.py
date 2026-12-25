"""Benchmark & Ablation Study evaluator for 3DGS-Semantic (Phase 6).

Computes and aggregates metrics matching Section 7 of `3DGS_Semantic_Architecture_Spec.docx`:
  - Reconstruction quality: PSNR, SSIM, LPIPS (read from `metrics.json`)
  - Semantic 3D quality: mIoU (%), Localization Acc@1 / Acc@3 (%)
  - Metric spatial accuracy: Distance MAE (cm), Relative Error (%)
  - System efficiency: Total reconstruct time (min), Peak VRAM (GB), Render FPS, PLY size (MB)

Usage:
    # Evaluate one scene (and optionally update metrics.json)
    python scripts/evaluate.py --scene-dir outputs/desk_demo_01 \
        --gt-distances data/benchmark/gt_distances.json \
        --gt-queries data/benchmark/gt_queries.json \
        --update-metrics --report-out outputs/desk_demo_01/eval_report.json

    # Build an Ablation comparison Markdown/CSV table across multiple runs
    python scripts/evaluate.py \
        --ablation no_depth=outputs/desk_no_depth full_lifting=outputs/desk_full \
        --ablation-out outputs/ablation_lifting.md
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core.io_utils import (  # noqa: E402
    atomic_write_bytes,
    atomic_write_json,
    load_json,
    load_npy,
    update_metrics_fields,
)
from src.core.logging_utils import get_logger  # noqa: E402
from src.core.schemas import MetricsManifest, ObjectsManifest  # noqa: E402
from src.pipeline.spatial_reasoning import SpatialReasoningEngine, TextEncoderFn  # noqa: E402

logger = get_logger(__name__)


def compute_binary_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute binary Intersection-over-Union in `[0, 1]`."""
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Mask shape mismatch: pred {pred.shape} vs gt {gt.shape}")
    union = int(np.count_nonzero(pred | gt))
    if union == 0:
        return 1.0
    inter = int(np.count_nonzero(pred & gt))
    return float(inter / union)


def evaluate_system_metrics(scene_dir: str | Path) -> dict[str, Any]:
    """Read artifact sizes and timing/VRAM/image-quality metrics from `scene_dir`."""
    root = Path(scene_dir)
    ply_path = root / "scene.ply"
    ply_size_mb = (
        round(ply_path.stat().st_size / (1024.0 * 1024.0), 3) if ply_path.is_file() else None
    )

    metrics_path = root / "metrics.json"
    metrics: MetricsManifest | None = None
    if metrics_path.is_file():
        metrics = MetricsManifest.model_validate(load_json(metrics_path))

    objects_path = root / "objects.json"
    num_gaussians: int | None = None
    num_objects: int | None = None
    scene_name = root.name
    if objects_path.is_file():
        manifest = ObjectsManifest.model_validate(load_json(objects_path))
        scene_name = manifest.scene_name
        num_gaussians = manifest.num_gaussians
        num_objects = len(manifest.objects)

    total_duration_s = 0.0
    peak_vram_gb = 0.0
    if metrics is not None:
        scene_name = metrics.scene_name or scene_name
        total_duration_s = sum(s.duration_s for s in metrics.stages)
        peak_vram_gb = max((s.peak_vram_gb for s in metrics.stages), default=0.0)
        if ply_size_mb is None:
            ply_size_mb = metrics.ply_size_mb

    return {
        "scene_name": scene_name,
        "scene_dir": str(root),
        "num_gaussians": num_gaussians,
        "num_objects": num_objects,
        "ply_size_mb": ply_size_mb,
        "total_duration_s": round(total_duration_s, 3),
        "total_duration_min": round(total_duration_s / 60.0, 3),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "psnr": metrics.psnr if metrics else None,
        "ssim": metrics.ssim if metrics else None,
        "lpips": metrics.lpips if metrics else None,
        "render_fps": metrics.render_fps if metrics else None,
        "miou": metrics.miou if metrics else None,
        "acc_at_1": metrics.acc_at_1 if metrics else None,
        "acc_at_3": metrics.acc_at_3 if metrics else None,
        "distance_mae_cm": metrics.distance_mae_cm if metrics else None,
        "relative_error_pct": metrics.relative_error_pct if metrics else None,
    }


def evaluate_distance_measurements(
    engine: SpatialReasoningEngine,
    gt_pairs: list[dict[str, Any]],
    *,
    default_mode: str = "surface_to_surface",
) -> dict[str, Any]:
    """Compare predicted metric distances against tape-measure ground truth pairs.

    Each item in `gt_pairs` must have keys:
      `{"obj_a": int, "obj_b": int, "distance_cm": float, "mode": optional str}`.
    """
    if not gt_pairs:
        return {"distance_mae_cm": None, "relative_error_pct": None, "num_pairs": 0, "pairs": []}

    abs_errors: list[float] = []
    rel_errors: list[float] = []
    details: list[dict[str, Any]] = []

    for entry in gt_pairs:
        obj_a = int(entry["obj_a"])
        obj_b = int(entry["obj_b"])
        gt_cm = float(entry["distance_cm"])
        mode = str(entry.get("mode", default_mode))
        pred = engine.measure_distance(obj_a, obj_b, mode=mode)  # type: ignore[arg-type]
        abs_err = abs(pred.distance_cm - gt_cm)
        rel_err = (abs_err / gt_cm * 100.0) if gt_cm > 1e-6 else 0.0
        abs_errors.append(abs_err)
        rel_errors.append(rel_err)
        details.append(
            {
                "obj_a": obj_a,
                "obj_b": obj_b,
                "mode": mode,
                "gt_cm": round(gt_cm, 3),
                "pred_cm": round(pred.distance_cm, 3),
                "abs_err_cm": round(abs_err, 3),
                "rel_err_pct": round(rel_err, 3),
            }
        )

    return {
        "distance_mae_cm": round(float(np.mean(abs_errors)), 3),
        "relative_error_pct": round(float(np.mean(rel_errors)), 3),
        "num_pairs": len(details),
        "pairs": details,
    }


def evaluate_semantic_queries(
    engine: SpatialReasoningEngine,
    gt_queries: list[dict[str, Any]],
    *,
    score_threshold: float = -1.0,
) -> dict[str, Any]:
    """Compute localization Acc@1, Acc@3, and optional 3D Gaussian mIoU.

    Each item in `gt_queries` accepts:
      - `query` (str): natural-language prompt
      - `gt_object_id` (int) or `gt_object_ids` (list[int]): expected matching object(s)
      - optional `gt_mask_npy` (str): path to boolean/int `(N_gaussians,)` GT mask for 3D IoU
    """
    if not gt_queries:
        return {
            "acc_at_1": None,
            "acc_at_3": None,
            "miou": None,
            "num_queries": 0,
            "queries": [],
        }

    hit_1 = 0
    hit_3 = 0
    ious: list[float] = []
    details: list[dict[str, Any]] = []

    for entry in gt_queries:
        text = str(entry["query"])
        if "gt_object_ids" in entry:
            expected = {int(x) for x in entry["gt_object_ids"]}
        else:
            expected = {int(entry["gt_object_id"])}

        res = engine.query(text, top_k=3, score_threshold=score_threshold)
        ranked_ids = [h.object_id for h in res.hits]
        ok_1 = bool(ranked_ids) and ranked_ids[0] in expected
        ok_3 = any(oid in expected for oid in ranked_ids[:3])
        hit_1 += int(ok_1)
        hit_3 += int(ok_3)

        row: dict[str, Any] = {
            "query": text,
            "expected_ids": sorted(expected),
            "pred_top3": ranked_ids[:3],
            "top1_score": res.hits[0].score if res.hits else None,
            "acc_at_1": ok_1,
            "acc_at_3": ok_3,
        }

        if entry.get("gt_mask_npy"):
            gt_mask = load_npy(entry["gt_mask_npy"]).astype(bool)
            if ranked_ids:
                pred_mask = engine.get_object_gaussian_mask(ranked_ids[0])
            else:
                pred_mask = np.zeros_like(gt_mask, dtype=bool)
            iou = compute_binary_iou(pred_mask, gt_mask)
            ious.append(iou)
            row["iou_3d"] = round(iou, 4)

        details.append(row)

    total = len(gt_queries)
    return {
        "acc_at_1": round(hit_1 / total * 100.0, 2),
        "acc_at_3": round(hit_3 / total * 100.0, 2),
        "miou": round(float(np.mean(ious)) * 100.0, 2) if ious else None,
        "num_queries": total,
        "queries": details,
    }


def _load_binary_mask_png(path: str | Path) -> np.ndarray:
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(f"Mask file not found: {path}")
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr > 0


def evaluate_2d_mask_miou(mask_pairs: list[dict[str, str]]) -> dict[str, Any]:
    """Compute mean IoU (%) over pairs of `{"pred": png_path, "gt": png_path}` masks."""
    if not mask_pairs:
        return {"miou": None, "num_pairs": 0}
    ious = [
        compute_binary_iou(_load_binary_mask_png(p["pred"]), _load_binary_mask_png(p["gt"]))
        for p in mask_pairs
    ]
    return {"miou": round(float(np.mean(ious)) * 100.0, 2), "num_pairs": len(ious)}


def evaluate_scene(
    scene_dir: str | Path,
    *,
    gt_distances: list[dict[str, Any]] | None = None,
    gt_queries: list[dict[str, Any]] | None = None,
    gt_masks: list[dict[str, str]] | None = None,
    text_encoder: TextEncoderFn | None = None,
    device: str = "cpu",
    update_metrics: bool = False,
) -> dict[str, Any]:
    """Run all requested evaluations for a single scene directory."""
    root = Path(scene_dir)
    report: dict[str, Any] = evaluate_system_metrics(root)
    fields_to_update: dict[str, float | None] = {}
    if report["ply_size_mb"] is not None:
        fields_to_update["ply_size_mb"] = float(report["ply_size_mb"])

    need_engine = bool(gt_distances or gt_queries)
    engine: SpatialReasoningEngine | None = None
    if need_engine:
        engine = SpatialReasoningEngine(root, text_encoder=text_encoder, device=device)

    if gt_distances is not None and engine is not None:
        dist_res = evaluate_distance_measurements(engine, gt_distances)
        report["distance_eval"] = dist_res
        report["distance_mae_cm"] = dist_res["distance_mae_cm"]
        report["relative_error_pct"] = dist_res["relative_error_pct"]
        if dist_res["distance_mae_cm"] is not None:
            fields_to_update["distance_mae_cm"] = float(dist_res["distance_mae_cm"])
        if dist_res["relative_error_pct"] is not None:
            fields_to_update["relative_error_pct"] = float(dist_res["relative_error_pct"])

    if gt_queries is not None and engine is not None:
        q_res = evaluate_semantic_queries(engine, gt_queries)
        report["query_eval"] = q_res
        report["acc_at_1"] = q_res["acc_at_1"]
        report["acc_at_3"] = q_res["acc_at_3"]
        if q_res["acc_at_1"] is not None:
            fields_to_update["acc_at_1"] = float(q_res["acc_at_1"])
        if q_res["acc_at_3"] is not None:
            fields_to_update["acc_at_3"] = float(q_res["acc_at_3"])
        if q_res["miou"] is not None:
            report["miou"] = q_res["miou"]
            fields_to_update["miou"] = float(q_res["miou"])

    if gt_masks is not None:
        mask_res = evaluate_2d_mask_miou(gt_masks)
        report["mask_2d_eval"] = mask_res
        if mask_res["miou"] is not None:
            report["miou"] = mask_res["miou"]
            fields_to_update["miou"] = float(mask_res["miou"])

    if update_metrics and fields_to_update:
        update_metrics_fields(root / "metrics.json", report["scene_name"], **fields_to_update)
        logger.info("Updated %s with %s", root / "metrics.json", sorted(fields_to_update.keys()))

    return report


_ABLA_COLUMNS: tuple[tuple[str, str], ...] = (
    ("label", "Variant"),
    ("psnr", "PSNR (dB)"),
    ("ssim", "SSIM"),
    ("lpips", "LPIPS"),
    ("miou", "mIoU (%)"),
    ("acc_at_1", "Acc@1 (%)"),
    ("acc_at_3", "Acc@3 (%)"),
    ("distance_mae_cm", "Dist MAE (cm)"),
    ("relative_error_pct", "Rel Err (%)"),
    ("total_duration_min", "Time (min)"),
    ("peak_vram_gb", "VRAM (GB)"),
    ("ply_size_mb", "PLY (MB)"),
    ("render_fps", "FPS"),
)


def _fmt_cell(val: Any) -> str:
    if val is None:
        return "-"
    if isinstance(val, float):
        return f"{val:.3f}".rstrip("0").rstrip(".") if val != 0 else "0"
    return str(val)


def compare_ablation_runs(runs: list[tuple[str, str | Path]]) -> list[dict[str, Any]]:
    """Aggregate metrics across multiple variant directories for Ablation Study tables."""
    rows: list[dict[str, Any]] = []
    for label, run_dir in runs:
        row = evaluate_system_metrics(run_dir)
        row["label"] = label
        rows.append(row)
    return rows


def format_ablation_markdown(rows: list[dict[str, Any]]) -> str:
    """Format ablation comparison rows as a GitHub-flavored Markdown table."""
    header = "| " + " | ".join(title for _, title in _ABLA_COLUMNS) + " |"
    sep = "| " + " | ".join("---" for _ in _ABLA_COLUMNS) + " |"
    body = [
        "| " + " | ".join(_fmt_cell(row.get(key)) for key, _ in _ABLA_COLUMNS) + " |"
        for row in rows
    ]
    return "\n".join([header, sep, *body])


def write_ablation_csv(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    """Atomically write ablation comparison rows to CSV."""
    import io

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([key for key, _ in _ABLA_COLUMNS])
    for row in rows:
        writer.writerow(["" if row.get(key) is None else row.get(key) for key, _ in _ABLA_COLUMNS])
    return atomic_write_bytes(path, buf.getvalue().encode("utf-8"))


def format_scene_report_markdown(report: dict[str, Any]) -> str:
    """Render a compact Markdown summary table for one evaluated scene."""
    row = dict(report)
    row["label"] = report.get("scene_name", "-")
    return format_ablation_markdown([row])


def _parse_ablation_arg(items: list[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected LABEL=PATH for --ablation entry, got {item!r}")
        label, path_str = item.split("=", 1)
        parsed.append((label.strip(), Path(path_str.strip())))
    return parsed


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate 3DGS-Semantic scenes and generate Ablation Study tables."
    )
    parser.add_argument("--scene-dir", type=Path, default=None, help="Path to outputs/<scene>.")
    parser.add_argument("--scene", type=str, default=None, help="Scene name under --outputs-root.")
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--gt-distances", type=Path, default=None, help="GT distances JSON list.")
    parser.add_argument("--gt-queries", type=Path, default=None, help="GT text queries JSON list.")
    parser.add_argument("--gt-masks", type=Path, default=None, help="GT 2D mask PNG pairs JSON.")
    parser.add_argument("--device", type=str, default="cpu", help="Device for text encoder.")
    parser.add_argument(
        "--update-metrics",
        action="store_true",
        help="Write newly computed metrics back into <scene_dir>/metrics.json.",
    )
    parser.add_argument("--report-out", type=Path, default=None, help="Save JSON report to path.")
    parser.add_argument(
        "--ablation",
        nargs="+",
        default=None,
        help="One or more LABEL=PATH entries to build an ablation comparison table.",
    )
    parser.add_argument(
        "--ablation-out",
        type=Path,
        default=None,
        help="Optional output path for ablation Markdown table (also writes .csv alongside).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    if args.ablation:
        runs = _parse_ablation_arg(args.ablation)
        rows = compare_ablation_runs(runs)
        table = format_ablation_markdown(rows)
        print(table)
        if args.ablation_out is not None:
            atomic_write_bytes(args.ablation_out, (table + "\n").encode("utf-8"))
            csv_path = args.ablation_out.with_suffix(".csv")
            write_ablation_csv(csv_path, rows)
            logger.info("Saved ablation tables to %s and %s", args.ablation_out, csv_path)
        return

    scene_dir = args.scene_dir or (args.outputs_root / args.scene if args.scene else None)
    if scene_dir is None:
        raise SystemExit("Provide --scene-dir, --scene, or --ablation LABEL=PATH ...")

    gt_distances = load_json(args.gt_distances) if args.gt_distances else None
    gt_queries = load_json(args.gt_queries) if args.gt_queries else None
    gt_masks = load_json(args.gt_masks) if args.gt_masks else None

    report = evaluate_scene(
        scene_dir,
        gt_distances=gt_distances,
        gt_queries=gt_queries,
        gt_masks=gt_masks,
        device=args.device,
        update_metrics=args.update_metrics,
    )
    print(format_scene_report_markdown(report))
    if args.report_out is not None:
        atomic_write_json(args.report_out, report)
        logger.info("Saved evaluation report to %s", args.report_out)


if __name__ == "__main__":
    main()
