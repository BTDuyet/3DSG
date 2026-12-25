"""Generate printable ArUco markers (A4 sheet or raw PNG) for metric scale calibration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np

from src.core.io_utils import atomic_write_bytes
from src.pipeline.scale_calibration import get_aruco_dictionary

# A4 dimensions in mm (portrait)
A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0


def generate_aruco_marker_image(
    marker_id: int = 0,
    dict_name: str = "DICT_4X4_50",
    size_px: int = 800,
) -> np.ndarray:
    """Render a crisp single-channel ArUco marker image (`uint8`)."""
    aruco_dict = get_aruco_dictionary(dict_name)
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(aruco_dict, marker_id, size_px)
    return cv2.aruco.drawMarker(aruco_dict, marker_id, size_px)


def build_printable_a4_sheet(
    marker_id: int = 0,
    dict_name: str = "DICT_4X4_50",
    marker_size_cm: float = 10.0,
    dpi: int = 300,
) -> np.ndarray:
    """Compose a white A4 printable sheet with an exact-scale ArUco marker and labels."""
    px_per_mm = dpi / 25.4
    canvas_w = int(round(A4_WIDTH_MM * px_per_mm))
    canvas_h = int(round(A4_HEIGHT_MM * px_per_mm))
    marker_px = int(round(marker_size_cm * 10.0 * px_per_mm))
    if marker_px >= min(canvas_w, canvas_h) - 100:
        raise ValueError(f"marker_size_cm={marker_size_cm} is too large for an A4 sheet.")

    sheet = np.full((canvas_h, canvas_w), 255, dtype=np.uint8)
    marker = generate_aruco_marker_image(marker_id, dict_name, marker_px)

    x0 = (canvas_w - marker_px) // 2
    y0 = (canvas_h - marker_px) // 2
    sheet[y0 : y0 + marker_px, x0 : x0 + marker_px] = marker

    # Light outer cut/quiet-zone border
    pad = int(round(10.0 * px_per_mm))
    cv2.rectangle(
        sheet,
        (x0 - pad, y0 - pad),
        (x0 + marker_px + pad, y0 + marker_px + pad),
        180,
        thickness=2,
    )

    # Labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    title = f"3DGS-Semantic Scale Marker | {dict_name} | ID={marker_id} | Side={marker_size_cm:.1f} cm"
    hint = "Print at 100% scale (no Fit-to-Page). Verify black square side with a ruler."
    cv2.putText(sheet, title, (120, y0 - pad - 80), font, 1.4, 0, 3, cv2.LINE_AA)
    cv2.putText(sheet, hint, (120, y0 + marker_px + pad + 110), font, 1.1, 40, 2, cv2.LINE_AA)
    return sheet


def save_aruco_png(
    output_path: str | Path,
    *,
    marker_id: int = 0,
    dict_name: str = "DICT_4X4_50",
    marker_size_cm: float = 10.0,
    dpi: int = 300,
    raw_only: bool = False,
) -> Path:
    """Generate and atomically save either a printable A4 sheet or a raw marker PNG."""
    if raw_only:
        marker_px = max(200, int(round(marker_size_cm * 10.0 * (dpi / 25.4))))
        img = generate_aruco_marker_image(marker_id, dict_name, marker_px)
    else:
        img = build_printable_a4_sheet(marker_id, dict_name, marker_size_cm, dpi)

    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"Failed to PNG-encode ArUco marker for {output_path}")
    return atomic_write_bytes(output_path, buf.tobytes())


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a printable ArUco marker PNG.")
    parser.add_argument("--output", type=Path, default=Path("data/samples/aruco_id0_10cm.png"))
    parser.add_argument("--dict", dest="dict_name", type=str, default="DICT_4X4_50")
    parser.add_argument("--id", dest="marker_id", type=int, default=0)
    parser.add_argument("--size-cm", type=float, default=10.0)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--raw-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    out = save_aruco_png(
        args.output,
        marker_id=args.marker_id,
        dict_name=args.dict_name,
        marker_size_cm=args.size_cm,
        dpi=args.dpi,
        raw_only=args.raw_only,
    )
    print(f"Saved ArUco marker to {out}")


if __name__ == "__main__":
    main()
