"""Typed result container for Phase 6 depth-guided SMPL-X optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from singleview3d.optimization.depth_alignment import HumanPointCloud
from singleview3d.reconstruction import MeshData, SMPLXBodyParameters


@dataclass(frozen=True)
class DepthOptimizationResult:
    """Complete output of staged depth-guided SMPL-X optimization."""

    optimized_params: SMPLXBodyParameters
    optimized_mesh: MeshData
    point_cloud: HumanPointCloud
    metrics: dict[str, Any]
    loss_history: list[dict[str, Any]]
    runtime_sec: float
    predicted_depth_map: np.ndarray
    depth_residual_map: np.ndarray
    predicted_silhouette: np.ndarray
    visible_vertex_mask: np.ndarray
