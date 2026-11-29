# Model Assets Directory

This directory stores local model weights and parametric body model files required across SingleView3D phases. All model files are excluded from version control via `.gitignore`.

## 1. Human Segmentation Model (Phase 3)

- **Model**: MediaPipe Selfie Segmenter (`selfie_segmenter.tflite`)
- **License**: Apache License 2.0 (Google MediaPipe)
- **Official Source**:
  `https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite`
- **Target Path**: `models/segmentation/selfie_segmenter.tflite`

## 2. Pose Landmarker Model (Phase 4)

- **Model**: MediaPipe Pose Landmarker — Full (`pose_landmarker_full.task`)
- **License**: Apache License 2.0 (Google MediaPipe)
- **Official Source**:
  `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task`
- **Target Path**: `models/pose/pose_landmarker_full.task`

## 3. SMPL-X Parametric Body Model (Phase 5+)

SMPL-X model files are **not** included in this repository and must **never** be downloaded automatically or obtained from unofficial mirrors.

### License & Limitations
- **License**: **SMPL-X Non-Commercial Scientific Research License** (Max Planck Institute for Intelligent Systems).
- **Restrictions**: Permitted solely for non-commercial scientific research; commercial use, redistribution, or repackaging of model weights is prohibited.

### Manual Registration & Download
1. Register an account and accept the SMPL-X license at the official portal:
   `https://smpl-x.is.tue.mpg.de/`
2. Download the official **SMPL-X v1.1** (`models_smplx_v1_1.zip`) archive.
3. Extract the `.npz` (or `.pkl`) model files into `models/smplx/` so the directory matches:

```text
models/smplx/
├── SMPLX_NEUTRAL.npz
├── SMPLX_MALE.npz
└── SMPLX_FEMALE.npz
```
