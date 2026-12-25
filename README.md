# 3DGS-Semantic

**Hệ thống Tái tạo Cảnh 3D Có Ngữ Nghĩa và Suy luận Không gian từ Video** sử dụng **3D Gaussian Splatting (`gsplat`)** & **Vision Foundation Models (`SAM 2`, `SigLIP`, `Depth Anything V2`)**, phục vụ truy vấn ngôn ngữ tự nhiên (Open-Vocabulary 3D Search) và đo khoảng cách thực (metric cm) qua **`FastAPI` + `Viser`**.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![3DGS](https://img.shields.io/badge/3DGS-gsplat-orange)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Viser](https://img.shields.io/badge/Viewer-Viser-673ab7)
![License MIT](https://img.shields.io/badge/license-MIT-green)

---

## 1. Kiến trúc 3 tầng (Decoupled Architecture)

Hệ thống tách bạch rõ **pipeline GPU offline** (chạy trên Google Colab T4/L4 hoặc Linux CUDA) và **tầng suy luận + giao diện nhẹ** (chạy mượt trên Windows CPU local):

```mermaid
flowchart LR
    V["Video RGB tĩnh"] --> M1["M1: video_ingest.py<br/>(Laplacian sharp keyframes)"]
    M1 --> M2["M2: pose_colmap.py<br/>(BasePoseEstimator -> OpenCV c2w)"]
    M2 --> M3["M3: gsplat_trainer.py<br/>(3DGS -> scene.ply + PSNR/SSIM/LPIPS)"]
    M2 --> M4["M4: semantic_2d.py<br/>(SAM 2 + SigLIP/OpenCLIP)"]
    M3 --> M5["M5: semantic_lifting.py<br/>(Weighted Voting + Depth Check + KNN + DBSCAN)"]
    M4 --> M5
    M5 --> M6a["M6a: scale_calibration.py<br/>(ArUco priority -> Depth Anything V2 fallback)"]
    M6a --> ART[("outputs/&lt;scene&gt;/<br/>Portable Artifacts")]
    ART --> M6b["M6b: spatial_reasoning.py<br/>(CPU Engine)"]
    M6b --> API["M7a: FastAPI<br/>(:8000)"]
    M6b --> UI["M7b: Viser 3D Viewer<br/>(:8080, ≥ 30 FPS)"]
```

### Quyết định kiến trúc cốt lõi
- **Object-Centric Semantic Lifting (tối ưu VRAM):** KHÔNG lưu vector CLIP/SigLIP 512d/768d trên từng Gaussian. Mỗi Gaussian chỉ lưu `int32 object_id` (`semantic_ids.npy`, `0 = background`); mỗi vật thể lưu duy nhất 1 vector L2-normalized (`embeddings.npy`, shape `(N_objects, D)`).
- **Pose Estimator mở rộng được:** `BasePoseEstimator` (`src/pipeline/pose_base.py`) chuẩn hóa đầu ra về OpenCV `c2w` 4×4 (`+X right, +Y down, +Z forward`) trong `cameras.json`. Mặc định `COLMAP`, sẵn sàng cắm `MASt3R` cho thí nghiệm Ablation.
- **Scale Calibration 2 tầng:** Ưu tiên **ArUco marker** (`DICT_4X4_50`, DLT triangulation đa góc nhìn), tự động fallback sang **Depth Anything V2 Metric** khi không phát hiện đủ marker.
- **Contract giữa các stage:** Đọc YAML qua Pydantic (`src/core/config.py`), hỗ trợ `--skip-if-exists`, log wall-clock time + peak CUDA VRAM vào `metrics.json`, ghi file atomic (`src/core/io_utils.py`).

---

## 2. Cấu trúc thư mục

```text
3dgs-semantic/
├── AGENTS.md                        # Quy tắc kiến trúc & phân tách Colab/Windows
├── pyproject.toml                   # Dependency groups: base / viewer / dev / gpu / colab
├── Dockerfile                       # Image CPU nhẹ phục vụ FastAPI + Viser
├── configs/
│   ├── default.yaml                 # T4/L4 12–16 GB VRAM (1280px, 10k steps)
│   ├── low_vram.yaml                # 6–8 GB VRAM (960px, 7k steps)
│   ├── eval_lerf.yaml               # Benchmark LERF-OVS (OPENCV, 30k steps)
│   └── ablation_mast3r.yaml         # Ablation 3: MASt3R thay COLMAP
├── notebooks/
│   └── colab_pipeline.ipynb         # Chạy trọn gói M1 -> M6a trên Google Colab
├── scripts/
│   ├── run_pipeline.py              # Orchestrator CLI (mỗi stage 1 subprocess để xả VRAM)
│   ├── run_ablation_pose.py         # Ablation 3: COLMAP vs MASt3R (shared M1 + Sim(3) ATE)
│   ├── generate_aruco.py            # Sinh marker ArUco DICT_4X4_50 chuẩn in A4 300 DPI
│   └── evaluate.py                  # Đánh giá metrics + bảng Ablation Study (MD/CSV)
├── src/
│   ├── core/                        # schemas.py, config.py, io_utils.py, logging_utils.py, ply_utils.py
│   ├── pipeline/                    # video_ingest, pose_base, pose_colmap, pose_mast3r, gsplat_trainer,
│   │                                # semantic_2d, semantic_lifting, scale_calibration, spatial_reasoning
│   ├── api/app.py                   # FastAPI REST API (M7a)
│   └── viewer/viser_app.py          # Viser Interactive 3D Web Viewer (M7b)
└── tests/                           # Bộ unit test 100% CPU (không cần GPU/CUDA)
```

---

## 3. Contract dữ liệu trong `outputs/<scene>/`

| File | Định dạng | Vai trò |
|---|---|---|
| `frames_meta.json` | JSON (`FramesMetadata`) | Danh sách keyframe nét đã trích xuất từ video (M1) |
| `cameras.json` | JSON (`CamerasDataset`) | Intrinsics & OpenCV `c2w` 4×4 extrinsics (M2) |
| `scene.ply` | Binary 3DGS PLY | Tâm, SH DC/rest, opacity, scale, rotation của các hạt Gaussian (M3) |
| `masks_2d/mask_XXXX.png` | PNG `uint16` | Map nhãn instance 2D theo từng frame, `0 = background` (M4) |
| `embeddings.npy` | NumPy `float32 (N_obj, D)` | Vector đặc trưng L2-normalized cho từng vật thể (M4) |
| `semantic_ids.npy` | NumPy `int32 (N_gauss,)` | Nhãn `object_id` trên từng Gaussian (M5) |
| `objects.json` | JSON (`ObjectsManifest`) | Tâm 3D, AABB (mét), kích thước (cm), số Gaussian, `top_views` (M5/M6a) |
| `scale_info.json` | JSON (`ScaleInfo`) | Phương pháp (`aruco`/`metric_depth`/`manual`), `scale_factor` (m/unit) (M6a) |
| `metrics.json` | JSON (`MetricsManifest`) | Thời gian, Peak VRAM, PSNR, SSIM, LPIPS, mIoU, Acc@1/3, Dist MAE, FPS |

---

## 4. Hướng dẫn cài đặt & Chạy nhanh

### A. Máy local Windows (Dev / Unit test / Demo API & Viewer — không cần GPU)
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -e ".[viewer,dev]"

# Chạy toàn bộ unit test CPU
.\.venv\Scripts\pytest.exe

# Sinh marker ArUco 10 cm (A4 300 DPI) để đặt vào cảnh khi quay video
.\.venv\Scripts\python.exe scripts/generate_aruco.py --id 0 --size-cm 10 --output data/samples/aruco_0.png
```

### B. Train GPU trên Google Colab (M1 → M6a)
1. Mở [notebooks/colab_pipeline.ipynb](notebooks/colab_pipeline.ipynb) trên Google Colab (chọn runtime **T4 GPU** hoặc **L4**).
2. Điền `SCENE_NAME`, `CONFIG_PATH`, `VIDEO_PATH` (hoặc upload video trực tiếp).
3. Chạy các cell tuần tự → tải file `<scene>_artifacts.zip` về và giải nén vào `outputs/<scene>/` trên máy local.

Hoặc chạy trực tiếp bằng CLI trên Linux CUDA:
```bash
pip install -e ".[colab]"
python scripts/run_pipeline.py \
    --config configs/default.yaml \
    --video data/raw/desk_demo_01.mp4 \
    --scene desk_demo_01 \
    --render-depths \
    --skip-if-exists
```

### C. Mở FastAPI Backend & Viser 3D Viewer trên máy local
```powershell
# Terminal 1 — FastAPI (Swagger UI: http://127.0.0.1:8000/docs)
.\.venv\Scripts\python.exe -m src.api.app --outputs-root outputs --port 8000

# Terminal 2 — Viser Interactive 3D Viewer (Browser: http://localhost:8080)
.\.venv\Scripts\python.exe -m src.viewer.viser_app --scene desk_demo_01 --outputs-root outputs --port 8080 --render-mode auto
```

**Endpoints chính của FastAPI:**
- `GET /health` — kiểm tra trạng thái server & số scene sẵn sàng.
- `GET /scenes` — liệt kê các scene hợp lệ trong `outputs/`.
- `GET /scenes/{scene_id}/objects` — metadata `ObjectsManifest`.
- `GET /scenes/{scene_id}/scale` — thông tin hiệu chỉnh `ScaleInfo`.
- `GET /scenes/{scene_id}/metrics` — chỉ số `MetricsManifest`.
- `POST /scenes/{scene_id}/query` — `{ "text": "chair", "top_k": 3, "score_threshold": 0.22 }`.
- `POST /scenes/{scene_id}/measure` — `{ "obj_a": 1, "obj_b": 2, "mode": "surface_to_surface" }`.

**Tính năng Viser Web UI:** Render Gaussian Splat / Point Cloud (tùy chọn `--max-points` và chuyển đổi trực tiếp để giữ ≥ 30 FPS), tìm kiếm text query, 4 chế độ `Highlight` / `Isolate` / `Hide` / `Reset`, thanh trượt ngưỡng cosine & độ trong suốt nền, bật/tắt 3D AABB, chọn 2 vật thể vẽ đoạn thẳng nối 3D + nhãn khoảng cách cm.

### D. Chạy bằng Docker (CPU Serving)
```bash
docker build -t 3dgs-semantic:cpu .

# Chạy FastAPI (port 8000)
docker run --rm -p 8000:8000 -v "$(pwd)/outputs:/app/outputs:ro" 3dgs-semantic:cpu

# Chạy Viser Viewer (port 8080)
docker run --rm -p 8080:8080 -v "$(pwd)/outputs:/app/outputs:ro" 3dgs-semantic:cpu \
    python -m src.viewer.viser_app --scene desk_demo_01 --outputs-root /app/outputs --host 0.0.0.0 --port 8080
```

---

## 5. Đánh giá Benchmark & Ablation Study

```bash
# Đánh giá 1 scene với ground truth tự đo (thước dây) & text queries
python scripts/evaluate.py \
    --scene-dir outputs/desk_demo_01 \
    --gt-distances data/benchmark/gt_distances.json \
    --gt-queries data/benchmark/gt_queries.json \
    --update-metrics \
    --report-out outputs/desk_demo_01/eval_report.json

# So sánh Ablation Study (xuất cả Markdown và CSV)
python scripts/evaluate.py \
    --ablation no_depth=outputs/desk_no_depth with_depth=outputs/desk_with_depth full_lifting=outputs/desk_demo_01 \
    --ablation-out outputs/ablation_lifting.md
```

**Định dạng mẫu file Ground Truth:**
```json
// gt_distances.json
[{"obj_a": 1, "obj_b": 2, "distance_cm": 74.0, "mode": "surface_to_surface"}]

// gt_queries.json
[{"query": "wooden chair", "gt_object_id": 1}]
```

### Bảng kết quả mẫu (điền số thật sau khi chạy trên Colab)

| Variant | PSNR (dB) | SSIM | LPIPS | mIoU (%) | Acc@1 (%) | Acc@3 (%) | Dist MAE (cm) | Rel Err (%) | Time (min) | VRAM (GB) | PLY (MB) | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `desk_demo_01` (Baseline) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `lerf_ramen` (LERF-OVS) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

**3 thí nghiệm Ablation khuyến nghị:**
1. **Semantic Lifting:** So sánh M5 `--no-depth-check --no-knn-smooth --no-dbscan` vs đầy đủ (`depth_check + KNN + DBSCAN`).
2. **Metric Scale Calibration:** So sánh M6a `--method aruco` vs `--method metric_depth` trên 10 phép đo thước dây thật.
3. **Pose Estimator (`COLMAP` vs `MASt3R` — controlled shared M1 + Sim(3) Umeyama ATE):**
   ```bash
   # Trên Colab/Linux CUDA sau khi clone naver/mast3r (+ dust3r):
   # Chạy M1 duy nhất 1 lần -> nhánh COLMAP & MASt3R dùng chung keyframes -> M3 -> xuất bảng MD/CSV/JSON:
   PYTHONPATH=/content/mast3r:/content/mast3r/dust3r \
   python scripts/run_ablation_pose.py \
       --video data/raw/desk_demo_01.mp4 \
       --scene desk_demo_01 \
       --device cuda \
       --skip-if-exists

   # Hoặc so sánh lại 2 thư mục đã chạy xong (chạy mượt trên Windows CPU):
   python scripts/run_ablation_pose.py \
       --compare-only \
       --colmap-dir outputs/desk_demo_01_colmap \
       --mast3r-dir outputs/desk_demo_01_mast3r \
       --out-dir outputs/ablation_pose_desk_demo_01
   ```

---

## 6. Kiểm thử (CPU-only)

Toàn bộ unit tests trong `tests/` chạy trên CPU Windows mà không cần GPU/CUDA:
- `test_schemas.py`: YAML configs, Pydantic schemas, atomic I/O, stage timer.
- `test_video_ingest.py`: trích xuất keyframe nét bằng Laplacian variance.
- `test_pose_colmap.py`: parser nhị phân COLMAP, chuẩn OpenCV `c2w`, `points3D_sparse.ply`.
- `test_pose_mast3r.py`: plugin `MASt3R` (Ablation 3), orthonormalization `c2w`, rescale intrinsics, subsample point cloud, routing `run_pipeline.py`.
- `test_ablation_pose.py`: Ablation 3 side-by-side (`run_ablation_pose.py`), Sim(3) Umeyama alignment, ATE/rotation error, shared frames, MD/CSV/JSON reports.
- `test_gsplat_trainer.py`: round-trip SH/PLY 3DGS, PSNR/SSIM NumPy, orchestration.
- `test_semantic_lifting.py`: PNG `uint16`, lọc track, weighted voting, depth check, KNN smoothing, DBSCAN.
- `test_spatial_reasoning.py`: ArUco generate/detect, DLT triangulation, metric depth fallback, truy vấn & đo khoảng cách.
- `test_api.py`: FastAPI endpoints, path-traversal guard, lỗi `404`/`422`/`503`, pure-CPU Viser buffers/covariances/bbox.
- `test_evaluate_and_runner.py`: pipeline orchestrator CLI, IoU/mIoU/Acc@K/MAE/Ablation CSV & MD, validation notebook `colab_pipeline.ipynb`.

---

## 7. License
MIT License.
