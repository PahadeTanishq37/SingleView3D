# SingleView3D

Single-view 3D human body reconstruction using a single **Intel RealSense D455f** RGB-D camera on CPU-only hardware.

## Reconstruction Scope & Constraints

- **Single Sensor & Single Viewpoint**: Uses one Intel RealSense D455f camera capturing one simultaneous RGB + Depth frame pair. No multi-view camera movement or subject rotation is assumed.
- **CPU-Only Execution**: Designed for systems with Intel integrated graphics (no CUDA/NVIDIA GPU required).
- **Prior-Assisted Reconstruction**: The RGB-D sensor observes only camera-facing surfaces. Occluded and back-facing body geometry is inferred via the parametric **SMPL-X** body prior. The output mesh is a model-fitted reconstruction, **not** a fully measured physical 3D scan.

## Project Structure

```text
SingleView3D/
├── config/          # YAML configuration (camera, preprocessing, segmentation, pose, smplx, CPU, logging, outputs)
├── data/            # Raw captures, processed segmentation/pose outputs, and exported SMPL-X meshes
├── models/          # Local model weights & SMPL-X assets (excluded from git)
├── src/singleview3d/
│   ├── camera/          # RealSense D455f acquisition, frames, calibration
│   ├── preprocessing/   # Depth masking, clipping, human segmentation, session storage
│   ├── detection/       # Primary human subject detection from masks
│   ├── pose/            # 33-landmark 2D/3D pose estimation & RealSense depth back-projection
│   ├── reconstruction/  # SMPL-X model loader, mesh export, landmark mapping, 2D pose fitter
│   ├── optimization/    # Depth-guided mesh optimization (Phase 6)
│   ├── visualization/   # CPU solid & wireframe rendering and interactive 3D viewer
│   ├── anthropometry/   # Anthropometric measurement estimation (Phase 7)
│   └── utils/           # Configuration loader and logging utilities
├── scripts/         # Diagnostic and CLI entrypoints
├── tests/           # Unit and integration tests
├── docs/            # Design notes and phase documentation
└── logs/            # Rotating runtime logs
```

## Development Phases

1. **Phase 1 — Project Foundation**: Environment inspection, layout, validated YAML configuration, logging, diagnostics.
2. **Phase 2 — Camera Acquisition & Preprocessing**: RealSense D455f RGB-D capture, live depth scale/intrinsics, alignment, session storage.
3. **Phase 3 — Human Detection & Segmentation**: CPU human segmentation, primary subject isolation, RGB & `uint16` depth masking.
4. **Phase 4 — Pose Estimation & 3D Landmark Extraction**: 33-landmark MediaPipe Pose Landmarker (Full), RealSense depth back-projection.
5. **Phase 5 — SMPL-X Integration & Initial Body Mesh**: Official `smplx` CPU integration, OBJ/PLY export, MediaPipe-to-SMPL-X mapping, 2D landmark pose fitting, and CPU solid/wireframe visualization.
6. **Phase 6 — Depth-Guided SMPL-X Optimization** *(Current)*: Clean human point cloud extraction, backface + Z-buffer visibility filtering, staged PyTorch CPU optimization (global -> pose -> shape) with 2D landmark, depth, silhouette, and prior losses.
7. **Phase 7 — Anthropometric Measurements**.

## CPU Installation

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For PyTorch CPU-only wheel installation if starting fresh:
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## SMPL-X Model Registration & Placement

SMPL-X weights require accepting the **SMPL-X Non-Commercial Scientific Research License** at `https://smpl-x.is.tue.mpg.de/`. Download the official archive manually and place `SMPLX_NEUTRAL.npz`, `SMPLX_MALE.npz`, and `SMPLX_FEMALE.npz` under `models/smplx/` (see [models/README.md](models/README.md)).

## Running the Pipeline

```powershell
# 1. Verify environment & D455f camera
python scripts\check_environment.py
python scripts\check_camera.py

# 2. Capture, segment, and estimate pose
python scripts\capture_rgbd.py
python scripts\segment_human.py --input data\raw\session_TIMESTAMP
python scripts\estimate_pose.py --input data\raw\session_TIMESTAMP

# 3. Generate SMPL-X neutral mesh (and optionally fit to 2D landmarks)
python scripts\generate_smplx.py --input data\raw\session_TIMESTAMP --gender neutral --fit

# 4. Run Phase 6 depth-guided SMPL-X optimization
python scripts\optimize_depth.py --input data\raw\session_TIMESTAMP --show

# 5. Run unit tests
pytest -v
```

### SMPL-X Outputs (`data/outputs/session_TIMESTAMP/smplx/`)
- `smplx_neutral.obj`, `smplx_neutral.ply` — Neutral SMPL-X mesh (SMPL-X native `+Y` up frame).
- `smplx_joints.json` — Extracted SMPL-X 3D joint positions.
- `smplx_parameters.json` — Body parameters (`betas`, `global_orient`, `body_pose`, `transl`, `expression`).
- `smplx_neutral_views.png` — Front/side solid and wireframe render.
- `fitted_mesh.obj` — 2D-fitted mesh in RealSense camera coordinates (`+X` right, `+Y` down, `+Z` forward), exported when `--fit` is enabled.
- `smplx_fitted_views.png` — Upright front/side solid and wireframe render (display-corrected for camera `Y`-down).
- `smplx_fitted_landmark_overlay.png` — 2D reprojection overlay comparing MediaPipe landmarks (green) vs. projected SMPL-X joints (red).
- `smplx_fitting_metrics.json` — Initial/final pixel reprojection errors and per-joint validity.

### Coordinate System Conventions
- **SMPL-X Model Frame**: `+X` left, `+Y` up, `+Z` forward (used by `smplx_neutral.obj` / `.ply`).
- **RealSense Camera Frame**: `+X` right, `+Y` down, `+Z` forward (used by `fitted_mesh.obj` and `pose_landmarks_3d.json`).
- **OpenCV Image Frame**: `u` right (`0..W-1`), `v` down (`0..H-1`), top-left origin.
- **Matplotlib 3D Visualization**: Displays `(X, Z_depth, Y_up)`. Camera-frame meshes pass `y_down=True` (`Y_up = -Y_cam`) for upright display without altering exported mesh geometry.

### Known Limitations (Phase 5 & 6)
- RealSense observes only camera-facing surfaces; hidden rear-facing vertices are excluded from depth loss and inferred solely via the SMPL-X parametric body prior.
- Depth-guided optimization uses differentiable `grid_sample` against the cleaned RealSense depth map and Euclidean distance transform of the segmentation mask.
- Monocular single-view fitting cannot directly observe body thickness along the camera viewing axis for occluded surfaces.
