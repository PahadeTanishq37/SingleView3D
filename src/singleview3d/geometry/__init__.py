"""Phase 8.8: Confidence-aware mesh smoothing, quality metrics, and temporal stabilization."""

from singleview3d.geometry.mesh_quality_88 import (
    compute_mesh_volume_m3,
    evaluate_mesh_quality_88,
)
from singleview3d.geometry.mesh_smoothing_88 import (
    SmoothingCandidateResult,
    build_confidence_smoothing_weights,
    compare_smoothing_methods_88,
)
from singleview3d.geometry.temporal_mesh_stabilizer_88 import (
    StabilizerEvaluation,
    TemporalMeshStabilizer88,
    evaluate_stabilizer_sequences_88,
)

__all__ = [
    "SmoothingCandidateResult",
    "StabilizerEvaluation",
    "TemporalMeshStabilizer88",
    "build_confidence_smoothing_weights",
    "compare_smoothing_methods_88",
    "compute_mesh_volume_m3",
    "evaluate_mesh_quality_88",
    "evaluate_stabilizer_sequences_88",
]
