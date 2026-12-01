"""Configuration loader and validator for SingleView3D."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
VALID_COLORMAPS = frozenset({"turbo", "jet", "viridis", "plasma", "inferno"})
VALID_POSE_VARIANTS = frozenset({"lite", "full", "heavy"})
VALID_SMPLX_GENDERS = frozenset({"neutral", "male", "female"})
VALID_SMPLX_EXTS = frozenset({"npz", "pkl"})


class ConfigError(ValueError):
    """Raised when configuration loading or validation fails."""


@dataclass(frozen=True)
class CameraConfig:
    """Intel RealSense D455f camera stream configuration."""

    model: str
    rgb_width: int
    rgb_height: int
    depth_width: int
    depth_height: int
    fps: int
    depth_scale: float
    frame_timeout_ms: int = 5000
    warmup_frames: int = 15
    align_to_color: bool = True


@dataclass(frozen=True)
class PreprocessingConfig:
    """RGB-D depth preprocessing and visualization settings."""

    min_depth_m: float = 0.3
    max_depth_m: float = 4.0
    clip_depth: bool = True
    colormap: str = "turbo"


@dataclass(frozen=True)
class SegmentationConfig:
    """Human segmentation and detection quality settings."""

    model_name: str = "mediapipe_selfie_segmenter"
    model_path: str = "models/segmentation/selfie_segmenter.tflite"
    probability_threshold: float = 0.5
    min_subject_area_px: int = 5000
    min_valid_depth_coverage: float = 0.5
    background_color: tuple[int, int, int] = (0, 0, 0)
    boundary_margin_px: int = 5


@dataclass(frozen=True)
class PoseConfig:
    """MediaPipe Pose Landmarker and 3D depth back-projection settings."""

    model_variant: str = "full"
    model_path: str = "models/pose/pose_landmarker_full.task"
    num_poses: int = 1
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    min_visibility_confidence: float = 0.5
    depth_sample_radius_px: int = 4
    min_valid_depth_samples: int = 5
    max_depth_dispersion_m: float = 0.15
    boundary_margin_px: int = 5


@dataclass(frozen=True)
class SMPLXConfig:
    """SMPL-X parametric body model and 2D pose fitting settings."""

    model_dir: str = "models/smplx"
    gender: str = "neutral"
    ext: str = "npz"
    num_betas: int = 10
    num_expression_coeffs: int = 10
    fitting_iterations: int = 100
    learning_rate: float = 0.05
    pose_reg_weight: float = 0.01


@dataclass(frozen=True)
class OptimizationWeightsConfig:
    """Loss weights for depth-guided SMPL-X optimization."""

    landmark_2d: float = 1.0
    depth: float = 50.0
    silhouette: float = 0.5
    pose_prior: float = 0.05
    shape_prior: float = 0.5
    plausibility: float = 0.1


@dataclass(frozen=True)
class OptimizationConfig:
    """Staged CPU depth-guided optimization settings."""

    stage1_iterations: int = 40
    stage2_iterations: int = 60
    stage3_iterations: int = 40
    stage1_lr: float = 0.02
    stage2_lr: float = 0.01
    stage3_lr: float = 0.005
    visibility_refresh_steps: int = 10
    occlusion_tolerance_m: float = 0.05
    max_depth_correspondence_m: float = 0.35
    landmark_depth_margin_m: float = 0.50
    mad_outlier_k: float = 3.5
    early_stop_patience: int = 15
    early_stop_min_delta: float = 0.0001
    silhouette_hole_dilation_px: int = 12
    weights: OptimizationWeightsConfig = OptimizationWeightsConfig()


@dataclass(frozen=True)
class SurfaceDeformationWeightsConfig:
    """Loss weights for Phase 6.3 Part B non-rigid surface deformation."""

    depth: float = 25.0
    point_cloud: float = 15.0
    silhouette: float = 2.5
    laplacian: float = 120.0
    edge_length: float = 80.0
    displacement: float = 1.0
    anatomical: float = 2.0


@dataclass(frozen=True)
class SurfaceDeformationConfig:
    """Phase 6.3 Part B staged non-rigid deformation settings."""

    stage_a_iterations: int = 45
    stage_b_iterations: int = 60
    stage_c_iterations: int = 25
    stage_a_lr: float = 0.004
    stage_b_lr: float = 0.002
    stage_c_lr: float = 0.001
    corr_refresh_steps: int = 10
    max_point_corr_m: float = 0.20
    max_displacement_m: float = 0.18
    face_anchor_weight: float = 25.0
    hidden_anchor_weight: float = 8.0
    weights: SurfaceDeformationWeightsConfig = SurfaceDeformationWeightsConfig()


@dataclass(frozen=True)
class CPUConfig:
    """CPU execution settings."""

    device: str
    num_threads: int
    allow_gpu_fallback: bool


@dataclass(frozen=True)
class ModelPathsConfig:
    """Local directories for model weights and parametric assets."""

    smplx_model_dir: str
    segmentation_model_dir: str
    pose_model_dir: str


@dataclass(frozen=True)
class LoggingConfig:
    """Logging configuration for terminal and file output."""

    level: str
    log_dir: str
    log_filename: str
    console_output: bool
    file_output: bool
    max_bytes: int
    backup_count: int


@dataclass(frozen=True)
class OutputConfig:
    """Data and output directory paths."""

    raw_dir: str
    processed_dir: str
    samples_dir: str
    outputs_dir: str
    capture_prefix: str = "session_"


@dataclass(frozen=True)
class AppConfig:
    """Top-level validated application configuration."""

    camera: CameraConfig
    preprocessing: PreprocessingConfig
    segmentation: SegmentationConfig
    pose: PoseConfig
    smplx: SMPLXConfig
    optimization: OptimizationConfig
    optimization_refined: OptimizationConfig
    surface_deformation: SurfaceDeformationConfig
    cpu: CPUConfig
    models: ModelPathsConfig
    logging: LoggingConfig
    outputs: OutputConfig


def get_project_root() -> Path:
    """Return the root directory of the SingleView3D project."""
    return Path(__file__).resolve().parents[3]


def _require_section(data: dict[str, Any], key: str) -> dict[str, Any]:
    section = data.get(key)
    if not isinstance(section, dict):
        raise ConfigError(f"Missing or invalid configuration section: '{key}'")
    return section


def _require_non_empty_str(section: dict[str, Any], key: str, section_name: str) -> str:
    value = section.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"'{section_name}.{key}' must be a non-empty string")
    return value.strip()


def _require_int(
    section: dict[str, Any],
    key: str,
    section_name: str,
    minimum: int = 1,
) -> int:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(
            f"'{section_name}.{key}' must be an integer >= {minimum}, got {value!r}"
        )
    return value


def _require_positive_float(
    section: dict[str, Any],
    key: str,
    section_name: str,
) -> float:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ConfigError(
            f"'{section_name}.{key}' must be a positive number, got {value!r}"
        )
    return float(value)


def _require_unit_float(
    section: dict[str, Any],
    key: str,
    section_name: str,
    allow_one: bool = True,
) -> float:
    value = section.get(key)
    upper_ok = value <= 1.0 if allow_one else value < 1.0
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or value <= 0.0
        or not upper_ok
    ):
        bound = "(0, 1]" if allow_one else "(0, 1)"
        raise ConfigError(
            f"'{section_name}.{key}' must be in {bound}, got {value!r}"
        )
    return float(value)


def _require_bool(section: dict[str, Any], key: str, section_name: str) -> bool:
    value = section.get(key)
    if not isinstance(value, bool):
        raise ConfigError(
            f"'{section_name}.{key}' must be a boolean, got {value!r}"
        )
    return value


def _require_rgb_color(
    section: dict[str, Any], key: str, section_name: str
) -> tuple[int, int, int]:
    value = section.get(key)
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ConfigError(
            f"'{section_name}.{key}' must be a 3-element RGB list, got {value!r}"
        )
    channels: list[int] = []
    for ch in value:
        if isinstance(ch, bool) or not isinstance(ch, int) or ch < 0 or ch > 255:
            raise ConfigError(
                f"'{section_name}.{key}' channel values must be ints in [0, 255], got {value!r}"
            )
        channels.append(ch)
    return (channels[0], channels[1], channels[2])


def _parse_optimization_section(
    raw_data: dict[str, Any], section_name: str
) -> OptimizationConfig:
    opt_raw = _require_section(raw_data, section_name)
    w_raw = _require_section(opt_raw, "weights")
    opt_weights = OptimizationWeightsConfig(
        landmark_2d=_require_positive_float(w_raw, "landmark_2d", f"{section_name}.weights"),
        depth=_require_positive_float(w_raw, "depth", f"{section_name}.weights"),
        silhouette=_require_positive_float(w_raw, "silhouette", f"{section_name}.weights"),
        pose_prior=_require_positive_float(w_raw, "pose_prior", f"{section_name}.weights"),
        shape_prior=_require_positive_float(w_raw, "shape_prior", f"{section_name}.weights"),
        plausibility=_require_positive_float(w_raw, "plausibility", f"{section_name}.weights"),
    )
    return OptimizationConfig(
        stage1_iterations=_require_int(opt_raw, "stage1_iterations", section_name, minimum=1),
        stage2_iterations=_require_int(opt_raw, "stage2_iterations", section_name, minimum=1),
        stage3_iterations=_require_int(opt_raw, "stage3_iterations", section_name, minimum=1),
        stage1_lr=_require_positive_float(opt_raw, "stage1_lr", section_name),
        stage2_lr=_require_positive_float(opt_raw, "stage2_lr", section_name),
        stage3_lr=_require_positive_float(opt_raw, "stage3_lr", section_name),
        visibility_refresh_steps=_require_int(opt_raw, "visibility_refresh_steps", section_name, minimum=1),
        occlusion_tolerance_m=_require_positive_float(opt_raw, "occlusion_tolerance_m", section_name),
        max_depth_correspondence_m=_require_positive_float(opt_raw, "max_depth_correspondence_m", section_name),
        landmark_depth_margin_m=_require_positive_float(opt_raw, "landmark_depth_margin_m", section_name),
        mad_outlier_k=_require_positive_float(opt_raw, "mad_outlier_k", section_name),
        early_stop_patience=_require_int(opt_raw, "early_stop_patience", section_name, minimum=1),
        early_stop_min_delta=_require_positive_float(opt_raw, "early_stop_min_delta", section_name),
        silhouette_hole_dilation_px=_require_int(
            opt_raw, "silhouette_hole_dilation_px", section_name, minimum=0
        )
        if "silhouette_hole_dilation_px" in opt_raw
        else 12,
        weights=opt_weights,
    )


def validate_config(raw_data: Any) -> AppConfig:
    """Validate raw parsed YAML data and return an AppConfig instance."""
    if not isinstance(raw_data, dict):
        raise ConfigError("Configuration root must be a YAML mapping")

    cam_raw = _require_section(raw_data, "camera")
    camera = CameraConfig(
        model=_require_non_empty_str(cam_raw, "model", "camera"),
        rgb_width=_require_int(cam_raw, "rgb_width", "camera", minimum=1),
        rgb_height=_require_int(cam_raw, "rgb_height", "camera", minimum=1),
        depth_width=_require_int(cam_raw, "depth_width", "camera", minimum=1),
        depth_height=_require_int(cam_raw, "depth_height", "camera", minimum=1),
        fps=_require_int(cam_raw, "fps", "camera", minimum=1),
        depth_scale=_require_positive_float(cam_raw, "depth_scale", "camera"),
        frame_timeout_ms=_require_int(
            cam_raw, "frame_timeout_ms", "camera", minimum=100
        )
        if "frame_timeout_ms" in cam_raw
        else 5000,
        warmup_frames=_require_int(cam_raw, "warmup_frames", "camera", minimum=0)
        if "warmup_frames" in cam_raw
        else 15,
        align_to_color=_require_bool(cam_raw, "align_to_color", "camera")
        if "align_to_color" in cam_raw
        else True,
    )

    prep_raw = _require_section(raw_data, "preprocessing")
    min_depth_m = _require_positive_float(prep_raw, "min_depth_m", "preprocessing")
    max_depth_m = _require_positive_float(prep_raw, "max_depth_m", "preprocessing")
    if min_depth_m >= max_depth_m:
        raise ConfigError(
            "'preprocessing.min_depth_m' must be strictly less than 'preprocessing.max_depth_m'"
        )
    colormap = _require_non_empty_str(prep_raw, "colormap", "preprocessing").lower()
    if colormap not in VALID_COLORMAPS:
        raise ConfigError(
            f"'preprocessing.colormap' must be one of {sorted(VALID_COLORMAPS)}, got {colormap!r}"
        )
    preprocessing = PreprocessingConfig(
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        clip_depth=_require_bool(prep_raw, "clip_depth", "preprocessing"),
        colormap=colormap,
    )

    seg_raw = _require_section(raw_data, "segmentation")
    segmentation = SegmentationConfig(
        model_name=_require_non_empty_str(seg_raw, "model_name", "segmentation"),
        model_path=_require_non_empty_str(seg_raw, "model_path", "segmentation"),
        probability_threshold=_require_unit_float(
            seg_raw, "probability_threshold", "segmentation", allow_one=False
        ),
        min_subject_area_px=_require_int(
            seg_raw, "min_subject_area_px", "segmentation", minimum=1
        ),
        min_valid_depth_coverage=_require_unit_float(
            seg_raw, "min_valid_depth_coverage", "segmentation", allow_one=True
        ),
        background_color=_require_rgb_color(
            seg_raw, "background_color", "segmentation"
        ),
        boundary_margin_px=_require_int(
            seg_raw, "boundary_margin_px", "segmentation", minimum=0
        ),
    )

    pose_raw = _require_section(raw_data, "pose")
    variant = _require_non_empty_str(pose_raw, "model_variant", "pose").lower()
    if variant not in VALID_POSE_VARIANTS:
        raise ConfigError(
            f"'pose.model_variant' must be one of {sorted(VALID_POSE_VARIANTS)}, got {variant!r}"
        )
    pose = PoseConfig(
        model_variant=variant,
        model_path=_require_non_empty_str(pose_raw, "model_path", "pose"),
        num_poses=_require_int(pose_raw, "num_poses", "pose", minimum=1),
        min_detection_confidence=_require_unit_float(
            pose_raw, "min_detection_confidence", "pose", allow_one=True
        ),
        min_presence_confidence=_require_unit_float(
            pose_raw, "min_presence_confidence", "pose", allow_one=True
        ),
        min_tracking_confidence=_require_unit_float(
            pose_raw, "min_tracking_confidence", "pose", allow_one=True
        ),
        min_visibility_confidence=_require_unit_float(
            pose_raw, "min_visibility_confidence", "pose", allow_one=True
        ),
        depth_sample_radius_px=_require_int(
            pose_raw, "depth_sample_radius_px", "pose", minimum=0
        ),
        min_valid_depth_samples=_require_int(
            pose_raw, "min_valid_depth_samples", "pose", minimum=1
        ),
        max_depth_dispersion_m=_require_positive_float(
            pose_raw, "max_depth_dispersion_m", "pose"
        ),
        boundary_margin_px=_require_int(
            pose_raw, "boundary_margin_px", "pose", minimum=0
        ),
    )

    smplx_raw = _require_section(raw_data, "smplx")
    gender = _require_non_empty_str(smplx_raw, "gender", "smplx").lower()
    if gender not in VALID_SMPLX_GENDERS:
        raise ConfigError(
            f"'smplx.gender' must be one of {sorted(VALID_SMPLX_GENDERS)}, got {gender!r}"
        )
    ext = _require_non_empty_str(smplx_raw, "ext", "smplx").lower()
    if ext not in VALID_SMPLX_EXTS:
        raise ConfigError(
            f"'smplx.ext' must be one of {sorted(VALID_SMPLX_EXTS)}, got {ext!r}"
        )
    smplx_cfg = SMPLXConfig(
        model_dir=_require_non_empty_str(smplx_raw, "model_dir", "smplx"),
        gender=gender,
        ext=ext,
        num_betas=_require_int(smplx_raw, "num_betas", "smplx", minimum=1),
        num_expression_coeffs=_require_int(
            smplx_raw, "num_expression_coeffs", "smplx", minimum=1
        ),
        fitting_iterations=_require_int(
            smplx_raw, "fitting_iterations", "smplx", minimum=1
        ),
        learning_rate=_require_positive_float(smplx_raw, "learning_rate", "smplx"),
        pose_reg_weight=_require_positive_float(
            smplx_raw, "pose_reg_weight", "smplx"
        ),
    )

    optimization_cfg = _parse_optimization_section(raw_data, "optimization")
    optimization_refined_cfg = (
        _parse_optimization_section(raw_data, "optimization_refined")
        if "optimization_refined" in raw_data
        else optimization_cfg
    )

    if "surface_deformation" in raw_data:
        sd_raw = _require_section(raw_data, "surface_deformation")
        sd_w_raw = _require_section(sd_raw, "weights")
        sd_weights = SurfaceDeformationWeightsConfig(
            depth=_require_positive_float(sd_w_raw, "depth", "surface_deformation.weights"),
            point_cloud=_require_positive_float(sd_w_raw, "point_cloud", "surface_deformation.weights"),
            silhouette=_require_positive_float(sd_w_raw, "silhouette", "surface_deformation.weights"),
            laplacian=_require_positive_float(sd_w_raw, "laplacian", "surface_deformation.weights"),
            edge_length=_require_positive_float(sd_w_raw, "edge_length", "surface_deformation.weights"),
            displacement=_require_positive_float(sd_w_raw, "displacement", "surface_deformation.weights"),
            anatomical=_require_positive_float(sd_w_raw, "anatomical", "surface_deformation.weights"),
        )
        surface_def_cfg = SurfaceDeformationConfig(
            stage_a_iterations=_require_int(sd_raw, "stage_a_iterations", "surface_deformation", minimum=1),
            stage_b_iterations=_require_int(sd_raw, "stage_b_iterations", "surface_deformation", minimum=1),
            stage_c_iterations=_require_int(sd_raw, "stage_c_iterations", "surface_deformation", minimum=1),
            stage_a_lr=_require_positive_float(sd_raw, "stage_a_lr", "surface_deformation"),
            stage_b_lr=_require_positive_float(sd_raw, "stage_b_lr", "surface_deformation"),
            stage_c_lr=_require_positive_float(sd_raw, "stage_c_lr", "surface_deformation"),
            corr_refresh_steps=_require_int(sd_raw, "corr_refresh_steps", "surface_deformation", minimum=1),
            max_point_corr_m=_require_positive_float(sd_raw, "max_point_corr_m", "surface_deformation"),
            max_displacement_m=_require_positive_float(sd_raw, "max_displacement_m", "surface_deformation"),
            face_anchor_weight=_require_positive_float(sd_raw, "face_anchor_weight", "surface_deformation"),
            hidden_anchor_weight=_require_positive_float(sd_raw, "hidden_anchor_weight", "surface_deformation"),
            weights=sd_weights,
        )
    else:
        surface_def_cfg = SurfaceDeformationConfig()

    cpu_raw = _require_section(raw_data, "cpu")
    device = _require_non_empty_str(cpu_raw, "device", "cpu").lower()
    if device != "cpu":
        raise ConfigError(
            f"'cpu.device' must be 'cpu' for this hardware target, got {device!r}"
        )
    cpu = CPUConfig(
        device=device,
        num_threads=_require_int(cpu_raw, "num_threads", "cpu", minimum=1),
        allow_gpu_fallback=_require_bool(cpu_raw, "allow_gpu_fallback", "cpu"),
    )

    models_raw = _require_section(raw_data, "models")
    models = ModelPathsConfig(
        smplx_model_dir=_require_non_empty_str(models_raw, "smplx_model_dir", "models"),
        segmentation_model_dir=_require_non_empty_str(
            models_raw, "segmentation_model_dir", "models"
        ),
        pose_model_dir=_require_non_empty_str(models_raw, "pose_model_dir", "models"),
    )

    log_raw = _require_section(raw_data, "logging")
    level = _require_non_empty_str(log_raw, "level", "logging").upper()
    if level not in VALID_LOG_LEVELS:
        raise ConfigError(
            f"'logging.level' must be one of {sorted(VALID_LOG_LEVELS)}, got {level!r}"
        )
    logging_cfg = LoggingConfig(
        level=level,
        log_dir=_require_non_empty_str(log_raw, "log_dir", "logging"),
        log_filename=_require_non_empty_str(log_raw, "log_filename", "logging"),
        console_output=_require_bool(log_raw, "console_output", "logging"),
        file_output=_require_bool(log_raw, "file_output", "logging"),
        max_bytes=_require_int(log_raw, "max_bytes", "logging", minimum=1024),
        backup_count=_require_int(log_raw, "backup_count", "logging", minimum=0),
    )

    out_raw = _require_section(raw_data, "outputs")
    outputs = OutputConfig(
        raw_dir=_require_non_empty_str(out_raw, "raw_dir", "outputs"),
        processed_dir=_require_non_empty_str(out_raw, "processed_dir", "outputs"),
        samples_dir=_require_non_empty_str(out_raw, "samples_dir", "outputs"),
        outputs_dir=_require_non_empty_str(out_raw, "outputs_dir", "outputs"),
        capture_prefix=_require_non_empty_str(out_raw, "capture_prefix", "outputs")
        if "capture_prefix" in out_raw
        else "session_",
    )

    return AppConfig(
        camera=camera,
        preprocessing=preprocessing,
        segmentation=segmentation,
        pose=pose,
        smplx=smplx_cfg,
        optimization=optimization_cfg,
        optimization_refined=optimization_refined_cfg,
        surface_deformation=surface_def_cfg,
        cpu=cpu,
        models=models,
        logging=logging_cfg,
        outputs=outputs,
    )


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load and validate configuration from a YAML file.

    Args:
        config_path: Optional path to a YAML configuration file. Defaults to
            `<project_root>/config/settings.yaml`.

    Returns:
        Validated AppConfig dataclass instance.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ConfigError: If YAML parsing or schema validation fails.
    """
    path = (
        Path(config_path)
        if config_path is not None
        else get_project_root() / "config" / "settings.yaml"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as handle:
            raw_data = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML configuration '{path}': {exc}") from exc

    return validate_config(raw_data)
