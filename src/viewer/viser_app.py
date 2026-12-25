"""M7b — Viser interactive 3D web viewer for 3DGS-Semantic scenes.

Pure-CPU buffer, covariance, bounding-box, and measurement helpers live at module
scope with NO `viser` or GPU imports so they can be unit-tested headlessly in pytest.
`run_viewer(...)` lazily imports `viser` and connects directly to
`src.pipeline.spatial_reasoning.SpatialReasoningEngine`.

Usage:
    python -m src.viewer.viser_app --scene desk_demo_01 --outputs-root outputs --port 8080
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.core.ply_utils import GaussianSplatData
from src.core.schemas import MeasureResponse, Object3D
from src.pipeline.spatial_reasoning import SpatialReasoningEngine

DisplayMode = Literal["highlight", "isolate", "hide", "reset"]
RenderMode = Literal["auto", "splat", "point_cloud"]
ResolvedRenderMode = Literal["splat", "point_cloud"]

_DEFAULT_HIGHLIGHT_COLOR = (1.0, 0.35, 0.1)


@dataclass
class SceneRenderBuffers:
    """CPU-computed display arrays ready to upload to Viser."""

    centers_m: np.ndarray  # (M, 3) float32
    colors_rgb: np.ndarray  # (M, 3) float32 in [0, 1]
    opacities: np.ndarray  # (M,) float32 in [0, 1]
    visible_indices: np.ndarray  # (M,) int64 into original splats
    covariances_m: np.ndarray | None = None  # (M, 3, 3) float32


@dataclass
class _SessionState:
    mode: DisplayMode = "reset"
    render_mode: ResolvedRenderMode = "splat"
    selected_object_ids: list[int] = field(default_factory=list)
    bg_opacity: float = 0.20
    show_bbox: bool = True
    last_measurement: MeasureResponse | None = None


def quaternions_and_scales_to_covariances(
    rotation_wxyz: np.ndarray,
    log_scale: np.ndarray,
    scale_factor: float = 1.0,
) -> np.ndarray:
    """Convert `[w, x, y, z]` quaternions and log-scales to 3x3 covariance matrices.

    Computes `Sigma = R @ diag(s^2) @ R^T` where `s = exp(clip(log_scale)) * scale_factor`.
    """
    q = np.asarray(rotation_wxyz, dtype=np.float32)
    s_log = np.asarray(log_scale, dtype=np.float32)
    n = q.shape[0]
    if n == 0:
        return np.zeros((0, 3, 3), dtype=np.float32)
    if s_log.shape != (n, 3) or q.shape != (n, 4):
        raise ValueError(
            f"Expected rotation ({n}, 4) and log_scale ({n}, 3), got {q.shape} and {s_log.shape}"
        )

    norms = np.linalg.norm(q, axis=1, keepdims=True)
    safe_q = np.where(
        norms > 1e-12,
        q / np.where(norms > 1e-12, norms, 1.0),
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    w, x, y, z = safe_q[:, 0], safe_q[:, 1], safe_q[:, 2], safe_q[:, 3]

    rot = np.empty((n, 3, 3), dtype=np.float32)
    rot[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    rot[:, 0, 1] = 2.0 * (x * y - w * z)
    rot[:, 0, 2] = 2.0 * (x * z + w * y)
    rot[:, 1, 0] = 2.0 * (x * y + w * z)
    rot[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    rot[:, 1, 2] = 2.0 * (y * z - w * x)
    rot[:, 2, 0] = 2.0 * (x * z - w * y)
    rot[:, 2, 1] = 2.0 * (y * z + w * x)
    rot[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)

    scales = np.exp(np.clip(s_log, -12.0, 2.0)) * float(scale_factor)
    scaled_rot = rot * scales[:, None, :]
    cov = scaled_rot @ scaled_rot.swapaxes(-1, -2)
    # Enforce exact numerical symmetry
    cov = 0.5 * (cov + cov.swapaxes(-1, -2))
    return np.ascontiguousarray(cov, dtype=np.float32)


def build_scene_render_buffers(
    splats: GaussianSplatData,
    semantic_ids: np.ndarray,
    *,
    mode: DisplayMode = "reset",
    selected_object_ids: Sequence[int] = (),
    bg_opacity: float = 0.20,
    highlight_color: tuple[float, float, float] = _DEFAULT_HIGHLIGHT_COLOR,
    highlight_blend: float = 0.65,
    scale_factor: float = 1.0,
    max_points: int | None = None,
    seed: int = 42,
    include_covariances: bool = False,
    precomputed_covariances_m: np.ndarray | None = None,
) -> SceneRenderBuffers:
    """Compute metric centers, RGB colors, opacities, and visible indices for Viser."""
    n = splats.num_gaussians
    sem = np.asarray(semantic_ids, dtype=np.int32).reshape(-1)
    if sem.shape[0] != n:
        raise ValueError(f"semantic_ids length ({sem.shape[0]}) != num_gaussians ({n})")

    bg_alpha = float(np.clip(bg_opacity, 0.0, 1.0))
    blend = float(np.clip(highlight_blend, 0.0, 1.0))
    selected_list = [int(oid) for oid in selected_object_ids if int(oid) > 0]
    selected_mask = np.isin(sem, selected_list) if selected_list else np.zeros(n, dtype=bool)

    if mode == "reset":
        visible_mask = np.ones(n, dtype=bool)
    elif mode == "highlight":
        visible_mask = np.ones(n, dtype=bool)
    elif mode == "isolate":
        visible_mask = selected_mask
    elif mode == "hide":
        visible_mask = ~selected_mask
    else:
        raise ValueError(f"Unsupported display mode: {mode}")

    visible_indices = np.flatnonzero(visible_mask).astype(np.int64)
    if max_points is not None and max_points > 0 and visible_indices.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(visible_indices.shape[0], size=max_points, replace=False)
        chosen.sort()
        visible_indices = visible_indices[chosen]

    centers_m = np.ascontiguousarray(splats.xyz[visible_indices] * float(scale_factor), np.float32)
    colors_rgb = np.ascontiguousarray(splats.colors_rgb[visible_indices], np.float32)
    opacities = np.ascontiguousarray(splats.activated_opacity[visible_indices], np.float32)

    if mode == "highlight" and visible_indices.shape[0] > 0:
        vis_sel = selected_mask[visible_indices]
        if np.any(vis_sel):
            tint = np.asarray(highlight_color, dtype=np.float32).reshape(1, 3)
            colors_rgb[vis_sel] = np.clip(
                (1.0 - blend) * colors_rgb[vis_sel] + blend * tint, 0.0, 1.0
            )
            opacities[vis_sel] = 1.0
        if np.any(~vis_sel):
            opacities[~vis_sel] = opacities[~vis_sel] * bg_alpha

    covariances_m: np.ndarray | None = None
    if include_covariances:
        if precomputed_covariances_m is not None:
            covariances_m = np.ascontiguousarray(
                precomputed_covariances_m[visible_indices], dtype=np.float32
            )
        else:
            covariances_m = quaternions_and_scales_to_covariances(
                splats.rotation[visible_indices],
                splats.scale[visible_indices],
                scale_factor=scale_factor,
            )

    return SceneRenderBuffers(
        centers_m=centers_m,
        colors_rgb=colors_rgb,
        opacities=opacities,
        visible_indices=visible_indices,
        covariances_m=covariances_m,
    )


def build_bbox_line_segments(
    bbox_min_m: Sequence[float],
    bbox_max_m: Sequence[float],
) -> np.ndarray:
    """Return 12 wireframe AABB edge segments of shape `(12, 2, 3)` float32."""
    lo = np.asarray(bbox_min_m, dtype=np.float32).reshape(3)
    hi = np.asarray(bbox_max_m, dtype=np.float32).reshape(3)
    corners = np.array(
        [
            [lo[0], lo[1], lo[2]],
            [hi[0], lo[1], lo[2]],
            [hi[0], hi[1], lo[2]],
            [lo[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]],
            [hi[0], lo[1], hi[2]],
            [hi[0], hi[1], hi[2]],
            [lo[0], hi[1], hi[2]],
        ],
        dtype=np.float32,
    )
    edges = (
        (0, 1), (1, 2), (2, 3), (3, 0),  # bottom face
        (4, 5), (5, 6), (6, 7), (7, 4),  # top face
        (0, 4), (1, 5), (2, 6), (3, 7),  # vertical edges
    )
    return np.ascontiguousarray(
        np.stack([[corners[a], corners[b]] for a, b in edges], axis=0),
        dtype=np.float32,
    )


def format_distance_label(distance_cm: float) -> str:
    """Format a metric distance in centimeters for 3D viewer labels."""
    return f"{distance_cm:.1f} cm"


def compute_measurement_segment(
    measure: MeasureResponse,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return `(segment_1x2x3_m, midpoint_3_m, label_text)` for a distance measurement."""
    pt_a = np.asarray(measure.point_a_m, dtype=np.float32).reshape(3)
    pt_b = np.asarray(measure.point_b_m, dtype=np.float32).reshape(3)
    segment = np.ascontiguousarray(np.stack([[pt_a, pt_b]], axis=0), dtype=np.float32)
    midpoint = np.ascontiguousarray(0.5 * (pt_a + pt_b), dtype=np.float32)
    return segment, midpoint, format_distance_label(measure.distance_cm)


def format_object_option(obj: Object3D) -> str:
    """Human-readable dropdown label for an `Object3D`."""
    if obj.label:
        return f"ID {obj.object_id}: {obj.label} ({obj.num_gaussians} pts)"
    return f"ID {obj.object_id} ({obj.num_gaussians} pts)"


def resolve_render_mode(requested: RenderMode, scene_api: Any) -> ResolvedRenderMode:
    """Resolve `auto` to `splat` if the installed Viser supports `add_gaussian_splats`."""
    if requested == "splat":
        if not hasattr(scene_api, "add_gaussian_splats"):
            raise RuntimeError("Installed viser version does not expose add_gaussian_splats.")
        return "splat"
    if requested == "point_cloud":
        return "point_cloud"
    return "splat" if hasattr(scene_api, "add_gaussian_splats") else "point_cloud"


def _dim_point_cloud_colors(
    colors_rgb: np.ndarray,
    opacities: np.ndarray,
    *,
    is_highlight: bool,
    selected_mask: np.ndarray,
    bg_opacity: float,
) -> np.ndarray:
    """Viser point clouds lack per-point alpha, so mirror opacity dimming in RGB."""
    if not is_highlight or colors_rgb.shape[0] == 0:
        return colors_rgb
    out = colors_rgb.copy()
    unselected = ~selected_mask
    if np.any(unselected):
        factor = 0.08 + 0.92 * float(np.clip(bg_opacity, 0.0, 1.0))
        out[unselected] = np.clip(out[unselected] * factor, 0.0, 1.0)
    return out


def run_viewer(
    scene_name: str,
    outputs_root: str | Path = Path("outputs"),
    *,
    host: str = "0.0.0.0",
    port: int = 8080,
    device: str = "cpu",
    render_mode: RenderMode = "auto",
    max_points: int | None = None,
) -> None:
    """Launch the interactive Viser 3D web viewer for one scene."""
    import viser

    engine = SpatialReasoningEngine(
        Path(outputs_root) / scene_name,
        device=device,
    )
    objects = engine.list_objects()
    objects_by_id = {obj.object_id: obj for obj in objects}
    option_to_id = {format_object_option(obj): obj.object_id for obj in objects}
    option_labels = list(option_to_id.keys())

    server = viser.ViserServer(host=host, port=port)
    # Match OpenCV camera convention (+X right, +Y down, +Z forward)
    server.scene.set_up_direction("-y")

    state = _SessionState(render_mode=resolve_render_mode(render_mode, server.scene))
    cov_cache: list[np.ndarray | None] = [None]
    scene_handle: list[Any] = [None]
    bbox_handle: list[Any] = [None]
    measure_handles: list[Any] = []

    def _get_covariances() -> np.ndarray:
        if cov_cache[0] is None:
            cov_cache[0] = quaternions_and_scales_to_covariances(
                engine.splats.rotation,
                engine.splats.scale,
                scale_factor=engine.scale_factor,
            )
        return cov_cache[0]

    def _clear_node(handle_ref: list[Any]) -> None:
        if handle_ref[0] is not None:
            handle_ref[0].remove()
            handle_ref[0] = None

    def _clear_measurement() -> None:
        for h in measure_handles:
            h.remove()
        measure_handles.clear()
        state.last_measurement = None

    def _update_bboxes() -> None:
        _clear_node(bbox_handle)
        if not state.show_bbox or not state.selected_object_ids:
            return
        segs = [
            build_bbox_line_segments(objects_by_id[oid].bbox_min_m, objects_by_id[oid].bbox_max_m)
            for oid in state.selected_object_ids
            if oid in objects_by_id
        ]
        if not segs:
            return
        all_segs = np.concatenate(segs, axis=0)
        bbox_handle[0] = server.scene.add_line_segments(
            "/scene/bboxes",
            points=all_segs,
            colors=(255, 110, 40),
            thickness=0.008,
            thickness_units="world",
        )

    def _redraw_scene() -> None:
        use_splats = state.render_mode == "splat"
        buffers = build_scene_render_buffers(
            engine.splats,
            engine.semantic_ids,
            mode=state.mode,
            selected_object_ids=state.selected_object_ids,
            bg_opacity=state.bg_opacity,
            scale_factor=engine.scale_factor,
            max_points=max_points,
            include_covariances=use_splats,
            precomputed_covariances_m=_get_covariances() if use_splats else None,
        )

        _clear_node(scene_handle)
        if buffers.centers_m.shape[0] > 0:
            if use_splats and buffers.covariances_m is not None:
                scene_handle[0] = server.scene.add_gaussian_splats(
                    "/scene/content",
                    centers=buffers.centers_m,
                    covariances=buffers.covariances_m,
                    rgbs=buffers.colors_rgb,
                    opacities=buffers.opacities[:, None],
                )
            else:
                vis_sel = np.isin(
                    engine.semantic_ids[buffers.visible_indices], state.selected_object_ids
                )
                pt_colors = _dim_point_cloud_colors(
                    buffers.colors_rgb,
                    buffers.opacities,
                    is_highlight=(state.mode == "highlight" and bool(state.selected_object_ids)),
                    selected_mask=vis_sel,
                    bg_opacity=state.bg_opacity,
                )
                scene_handle[0] = server.scene.add_point_cloud(
                    "/scene/content",
                    points=buffers.centers_m,
                    colors=pt_colors,
                    point_size=max(0.005, 0.012 * engine.scale_factor),
                    precision="float16",
                )

        _update_bboxes()
        info_md.content = (
            f"**Scene:** `{engine.scene_name}`  \n"
            f"**Gaussians:** {buffers.centers_m.shape[0]:,} / {engine.splats.num_gaussians:,}  \n"
            f"**Objects:** {len(objects)}  \n"
            f"**Scale:** `{engine.scale_info.method}` ({engine.scale_factor:.4f} m/unit)  \n"
            f"**Render:** `{state.render_mode}` | **Mode:** `{state.mode}`"
        )

    def _render_measurement(measure: MeasureResponse) -> None:
        _clear_measurement()
        segment, midpoint, label = compute_measurement_segment(measure)
        endpoints = segment[0]  # (2, 3)
        measure_handles.append(
            server.scene.add_line_segments(
                "/scene/measure/line",
                points=segment,
                colors=(0, 220, 140),
                thickness=0.012,
                thickness_units="world",
            )
        )
        measure_handles.append(
            server.scene.add_point_cloud(
                "/scene/measure/endpoints",
                points=endpoints,
                colors=(0, 255, 160),
                point_size=0.035,
                point_shape="circle",
            )
        )
        measure_handles.append(
            server.scene.add_label(
                "/scene/measure/label",
                text=f"{label} ({measure.mode})",
                position=midpoint,
                anchor="bottom-center",
            )
        )
        state.last_measurement = measure

    # -- GUI Layout ---------------------------------------------------------
    with server.gui.add_folder("Scene Info", expand_by_default=True):
        info_md = server.gui.add_markdown("")
        render_dd = server.gui.add_dropdown(
            "Render Mode",
            options=["splat", "point_cloud"],
            initial_value=state.render_mode,
        )

    with server.gui.add_folder("Query", expand_by_default=True):
        query_text = server.gui.add_text("Text Query", initial_value="")
        top_k_num = server.gui.add_number("Top K", initial_value=3, min=1, max=20, step=1)
        threshold_slider = server.gui.add_slider(
            "Score Threshold",
            min=-0.10,
            max=1.00,
            step=0.02,
            initial_value=0.22,
        )
        search_btn = server.gui.add_button("Search")
        query_status = server.gui.add_markdown("_Nhập từ khóa (vd: `chair`) rồi bấm Search._")

    with server.gui.add_folder("Display", expand_by_default=True):
        btn_highlight = server.gui.add_button("Highlight")
        btn_isolate = server.gui.add_button("Isolate")
        btn_hide = server.gui.add_button("Hide")
        btn_reset = server.gui.add_button("Reset")
        bg_opacity_slider = server.gui.add_slider(
            "Background Opacity",
            min=0.0,
            max=1.0,
            step=0.05,
            initial_value=state.bg_opacity,
        )
        bbox_cb = server.gui.add_checkbox("Show 3D BBox", initial_value=state.show_bbox)

    with server.gui.add_folder("Measure Distance", expand_by_default=True):
        if option_labels:
            obj_a_dd = server.gui.add_dropdown(
                "Object A", options=option_labels, initial_value=option_labels[0]
            )
            default_b = option_labels[1] if len(option_labels) > 1 else option_labels[0]
            obj_b_dd = server.gui.add_dropdown(
                "Object B", options=option_labels, initial_value=default_b
            )
        else:
            obj_a_dd = server.gui.add_dropdown("Object A", options=["(none)"], disabled=True)
            obj_b_dd = server.gui.add_dropdown("Object B", options=["(none)"], disabled=True)
        dist_mode_dd = server.gui.add_dropdown(
            "Distance Mode",
            options=["surface_to_surface", "center_to_center"],
            initial_value="surface_to_surface",
        )
        measure_btn = server.gui.add_button("Measure", disabled=not option_labels)
        clear_measure_btn = server.gui.add_button("Clear Measurement")
        measure_status = server.gui.add_markdown("_Chọn 2 vật thể để đo khoảng cách thực (cm)._")

    # -- Event Callbacks ----------------------------------------------------
    @render_dd.on_update
    def _on_render_mode(_: Any) -> None:
        state.render_mode = resolve_render_mode(render_dd.value, server.scene)
        _redraw_scene()

    @search_btn.on_click
    def _on_search(_: Any) -> None:
        text = query_text.value.strip()
        if not text:
            query_status.content = "_Vui lòng nhập nội dung truy vấn._"
            return
        try:
            res = engine.query(
                text,
                top_k=int(top_k_num.value),
                score_threshold=float(threshold_slider.value),
            )
        except (ImportError, RuntimeError) as exc:
            query_status.content = (
                f"**Encoder không khả dụng trên máy này:** `{exc}`  \n"
                "Cài `open-clip-torch` / `transformers` + `torch` hoặc chạy trên Colab."
            )
            return
        except Exception as exc:
            query_status.content = f"**Lỗi truy vấn:** `{exc}`"
            return

        state.selected_object_ids = [hit.object_id for hit in res.hits]
        if res.hits:
            lines = [f"**Khớp {len(res.hits)} vật thể cho `{text}`:**"]
            for hit in res.hits:
                dims = ", ".join(f"{d:.1f}" for d in hit.dimensions_cm)
                lines.append(
                    f"- ID `{hit.object_id}` — score `{hit.score:.3f}` | {dims} cm "
                    f"({hit.num_gaussians} pts)"
                )
            query_status.content = "\n".join(lines)
            if state.mode == "reset":
                state.mode = "highlight"
        else:
            query_status.content = f"_Không có vật thể khớp `{text}` ở ngưỡng hiện tại._"
        _redraw_scene()

    def _set_mode(new_mode: DisplayMode) -> None:
        state.mode = new_mode
        if new_mode == "reset":
            state.selected_object_ids = []
            _clear_measurement()
            measure_status.content = "_Đã đặt lại hiển thị._"
        elif not state.selected_object_ids:
            query_status.content = "_Chưa có vật thể nào được chọn (hãy bấm Search trước)._"
        _redraw_scene()

    @btn_highlight.on_click
    def _on_highlight(_: Any) -> None:
        _set_mode("highlight")

    @btn_isolate.on_click
    def _on_isolate(_: Any) -> None:
        _set_mode("isolate")

    @btn_hide.on_click
    def _on_hide(_: Any) -> None:
        _set_mode("hide")

    @btn_reset.on_click
    def _on_reset(_: Any) -> None:
        _set_mode("reset")

    @bg_opacity_slider.on_update
    def _on_bg_opacity(_: Any) -> None:
        state.bg_opacity = float(bg_opacity_slider.value)
        if state.mode == "highlight":
            _redraw_scene()

    @bbox_cb.on_update
    def _on_bbox_toggle(_: Any) -> None:
        state.show_bbox = bool(bbox_cb.value)
        _update_bboxes()

    @measure_btn.on_click
    def _on_measure(_: Any) -> None:
        if not option_labels:
            return
        oid_a = option_to_id[obj_a_dd.value]
        oid_b = option_to_id[obj_b_dd.value]
        mode_val = dist_mode_dd.value
        try:
            res = engine.measure_distance(oid_a, oid_b, mode=mode_val)
        except Exception as exc:
            measure_status.content = f"**Lỗi đo khoảng cách:** `{exc}`"
            return
        _render_measurement(res)
        measure_status.content = (
            f"**Khoảng cách (ID {oid_a} ↔ ID {oid_b}):** **`{format_distance_label(res.distance_cm)}`**  \n"
            f"({res.distance_m:.4f} m, mode `{res.mode}`)"
        )

    @clear_measure_btn.on_click
    def _on_clear_measure(_: Any) -> None:
        _clear_measurement()
        measure_status.content = "_Đã xóa đường đo 3D._"

    # Initial upload
    _redraw_scene()
    print(f"[Viser] Serving scene '{engine.scene_name}' at http://localhost:{port} (mode={state.render_mode})")

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[Viser] Shutting down viewer.")
    finally:
        if hasattr(server, "stop"):
            server.stop()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the 3DGS-Semantic Viser 3D web viewer.")
    parser.add_argument("--scene", type=str, required=True, help="Scene folder name under outputs_root.")
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=Path("outputs"),
        help="Root directory containing <scene>/ artifact folders.",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind host.")
    parser.add_argument("--port", type=int, default=8080, help="HTTP/WebSocket port (default 8080).")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for open-vocabulary text encoder ('cpu' or 'cuda').",
    )
    parser.add_argument(
        "--render-mode",
        choices=["auto", "splat", "point_cloud"],
        default="auto",
        help="Rendering mode ('auto' prefers Gaussian splats, fallback to point cloud).",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=None,
        help="Optional deterministic cap on rendered Gaussians/points to keep >= 30 FPS.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    run_viewer(
        scene_name=args.scene,
        outputs_root=args.outputs_root,
        host=args.host,
        port=args.port,
        device=args.device,
        render_mode=args.render_mode,
        max_points=args.max_points,
    )


if __name__ == "__main__":
    main()
