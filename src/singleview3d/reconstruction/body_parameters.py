"""Typed SMPL-X parametric body model parameters."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class SMPLXBodyParameters:
    """SMPL-X body parameters stored as NumPy float32 arrays."""

    gender: str
    betas: np.ndarray
    global_orient: np.ndarray
    body_pose: np.ndarray
    transl: np.ndarray
    expression: np.ndarray
    jaw_pose: np.ndarray
    left_hand_pose: np.ndarray
    right_hand_pose: np.ndarray

    def to_dict(self) -> dict[str, object]:
        return {
            "gender": self.gender,
            "betas": self.betas.tolist(),
            "global_orient": self.global_orient.tolist(),
            "body_pose": self.body_pose.tolist(),
            "transl": self.transl.tolist(),
            "expression": self.expression.tolist(),
            "jaw_pose": self.jaw_pose.tolist(),
            "left_hand_pose": self.left_hand_pose.tolist(),
            "right_hand_pose": self.right_hand_pose.tolist(),
        }


def create_neutral_parameters(
    gender: str = "neutral",
    num_betas: int = 10,
    num_expression_coeffs: int = 10,
) -> SMPLXBodyParameters:
    """Create zero-initialized SMPL-X parameters in neutral rest pose."""
    params = SMPLXBodyParameters(
        gender=gender,
        betas=np.zeros((1, num_betas), dtype=np.float32),
        global_orient=np.zeros((1, 3), dtype=np.float32),
        body_pose=np.zeros((1, 63), dtype=np.float32),
        transl=np.zeros((1, 3), dtype=np.float32),
        expression=np.zeros((1, num_expression_coeffs), dtype=np.float32),
        jaw_pose=np.zeros((1, 3), dtype=np.float32),
        left_hand_pose=np.zeros((1, 45), dtype=np.float32),
        right_hand_pose=np.zeros((1, 45), dtype=np.float32),
    )
    validate_body_parameters(params)
    return params


def validate_body_parameters(params: SMPLXBodyParameters) -> None:
    """Validate parameter array shapes and finiteness."""
    expected_shapes: list[tuple[str, np.ndarray, tuple[int, int] | None]] = [
        ("betas", params.betas, None),
        ("global_orient", params.global_orient, (1, 3)),
        ("body_pose", params.body_pose, (1, 63)),
        ("transl", params.transl, (1, 3)),
        ("expression", params.expression, None),
        ("jaw_pose", params.jaw_pose, (1, 3)),
        ("left_hand_pose", params.left_hand_pose, (1, 45)),
        ("right_hand_pose", params.right_hand_pose, (1, 45)),
    ]
    for name, arr, shape in expected_shapes:
        if arr.ndim != 2 or arr.shape[0] != 1:
            raise ValueError(f"'{name}' must have shape (1, N), got {arr.shape}")
        if shape is not None and arr.shape != shape:
            raise ValueError(f"'{name}' must have shape {shape}, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"'{name}' contains NaN or infinite values")


def save_parameters_json(params: SMPLXBodyParameters, output_path: Path) -> Path:
    """Serialize SMPLXBodyParameters to JSON."""
    validate_body_parameters(params)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(params.to_dict(), handle, indent=2)
    return output_path
