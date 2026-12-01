"""Unit tests for Phase 6.1 depth optimization refinement and fair evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from singleview3d.camera import CameraIntrinsics
from singleview3d.optimization import (
    HumanPointCloud,
    build_depth_consistent_silhouette,
    build_fixed_evaluation_set,
    compare_anatomical_stability,
    compute_anatomical_metrics,
    evaluate_models_on_fixed_set,
)
from singleview3d.pose import Landmark2D
from singleview3d.reconstruction import SMPLX_JOINT_NAME_TO_INDEX, MeshData
from singleview3d.utils import ConfigError, load_config
from singleview3d.utils.config import validate_config


def test_refined_loss_weights_config_validation() -> None:
    """optimization_refined loads from settings.yaml and rejects invalid weights."""
    cfg = load_config()
    assert cfg.optimization_refined.weights.landmark_2d > cfg.optimization.weights.landmark_2d
    assert cfg.optimization_refined.silhouette_hole_dilation_px >= 0

    import yaml
    from pathlib import Path

    raw = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "config" / "settings.yaml").read_text(
            encoding="utf-8"
        )
    )
    raw["optimization_refined"]["weights"]["landmark_2d"] = -1.0
    with pytest.raises(ConfigError, match="landmark_2d"):
        validate_config(raw)


def test_depth_consistent_silhouette_removes_leakage_keeps_holes() -> None:
    """Confirmed background depth leakage is removed while zero-depth holes near body stay."""
    human_mask = np.zeros((40, 40), dtype=bool)
    depth_raw = np.zeros((40, 40), dtype=np.uint16)
    clean_valid = np.zeros((40, 40), dtype=bool)

    # Body region [10:30, 15:25]
    human_mask[10:30, 15:25] = True
    depth_raw[10:30, 15:25] = 2000
    clean_valid[10:30, 15:25] = True

    # Zero-depth hole on body [18:22, 18:22] -> must be preserved
    depth_raw[18:22, 18:22] = 0
    clean_valid[18:22, 18:22] = False

    # Background floor leakage [25:35, 25:35] with nonzero depth not in clean_valid -> removed
    human_mask[25:35, 25:35] = True
    depth_raw[25:35, 25:35] = 6000

    refined, stats = build_depth_consistent_silhouette(
        human_mask, depth_raw, clean_valid, hole_dilation_px=5
    )
    assert stats["removed_leakage_pixels"] > 0
    assert np.all(refined[18:22, 18:22])  # Body hole preserved
    assert not np.any(refined[28:35, 28:35])  # Leakage removed


def test_fixed_evaluation_set_and_anatomical_stability() -> None:
    """Fixed evaluation set compares models on identical pixels and tracks anatomy."""
    intr = CameraIntrinsics(40, 40, 40.0, 40.0, 20.0, 20.0, "none", [0.0] * 5)
    valid_mask = np.zeros((40, 40), dtype=bool)
    valid_mask[10:30, 10:30] = True
    clean_map = np.where(valid_mask, 2.0, 0.0).astype(np.float32)

    pc = HumanPointCloud(
        points=np.zeros((400, 3), dtype=np.float32),
        colors=np.zeros((400, 3), dtype=np.uint8),
        clean_depth_map=clean_map,
        valid_mask=valid_mask,
        stats={},
    )
    fixed = build_fixed_evaluation_set(pc, max_points=200)
    assert fixed["v_idx"].size == 200

    def _make_mesh(z: float, sh_x: float) -> MeshData:
        verts = np.array(
            [[-0.4, -0.4, z], [0.4, -0.4, z], [0.4, 0.4, z], [-0.4, 0.4, z]],
            dtype=np.float32,
        )
        faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)
        joints = np.zeros((55, 3), dtype=np.float32)
        joints[:, 2] = z
        joints[SMPLX_JOINT_NAME_TO_INDEX["left_shoulder"], 0] = sh_x
        joints[SMPLX_JOINT_NAME_TO_INDEX["right_shoulder"], 0] = -sh_x
        joints[SMPLX_JOINT_NAME_TO_INDEX["left_hip"], 1] = 0.5
        joints[SMPLX_JOINT_NAME_TO_INDEX["right_hip"], 1] = 0.5
        return MeshData(verts, faces, joints, tuple(f"j_{i}" for i in range(55)))

    m_a = _make_mesh(2.2, 0.2)
    m_b = _make_mesh(2.0, 0.25)  # 25% shoulder width change -> flagged

    lms = [Landmark2D(i, f"lm_{i}", 0.5, 0.5, 0.0, 20.0, 20.0, 20, 20, True, 1.0, 1.0) for i in range(33)]
    eval_res = evaluate_models_on_fixed_set(
        {"a": m_a, "b": m_b}, fixed, valid_mask, valid_mask, lms, intr
    )
    assert 0 < eval_res["shared_intersection_pixels"] <= 200
    assert eval_res["models"]["b"]["shared_intersection_depth"]["mae_m"] == 0.0
    assert eval_res["models"]["a"]["shared_intersection_depth"]["mae_m"] == 0.2

    anat_a = compute_anatomical_metrics(m_a)
    anat_b = compute_anatomical_metrics(m_b)
    stab = compare_anatomical_stability(anat_a, anat_b, max_rel_change=0.10)
    assert stab["stable"] is False
    assert "shoulder_width_m" in stab["flagged_segments"]
