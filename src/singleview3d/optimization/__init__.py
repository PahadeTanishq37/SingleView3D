"""Depth-guided SMPL-X optimization package (Phase 6)."""

from singleview3d.optimization.depth_alignment import (
    HumanPointCloud,
    build_clean_human_point_cloud,
    save_point_cloud_ply,
)
from singleview3d.optimization.diagnostics import (
    render_depth_residual_map,
    render_mesh_rgb_overlay,
    save_optimization_diagnostics,
)
from singleview3d.optimization.face_refinement import (
    FaceRefinementResult,
    evaluate_face_reprojection,
    refine_head_and_face,
)
from singleview3d.optimization.loss_functions import (
    compute_depth_loss_and_stats,
    compute_landmark_2d_loss,
    compute_plausibility_loss,
    compute_pose_prior_loss,
    compute_shape_prior_loss,
    compute_silhouette_iou,
    compute_silhouette_loss,
)
from singleview3d.optimization.mesh_quality_refinement import (
    MeshQualityRefinementResult,
    audit_mesh_geometry,
    partition_12_anatomical_regions,
    refine_personalized_mesh_quality,
    split_depth_train_heldout,
)
from singleview3d.optimization.optimization_result import DepthOptimizationResult
from singleview3d.optimization.optimizer import (
    DepthGuidedOptimizer,
    save_optimization_json_outputs,
)
from singleview3d.optimization.refinement import (
    build_depth_consistent_silhouette,
    build_fixed_evaluation_set,
    compare_anatomical_stability,
    compute_anatomical_metrics,
    evaluate_models_on_fixed_set,
)
from singleview3d.optimization.shape_refinement import (
    ShapeOptimizationResult,
    optimize_controlled_shape,
    save_shape_comparison_image,
)
from singleview3d.optimization.region_aware_refinement import (
    REGION_REGULARIZATION_WEIGHTS,
    RegionAwareRefinementResult,
    partition_13_anatomical_regions,
    refine_region_aware_mesh,
    split_depth_spatially_blocked,
)
from singleview3d.optimization.surface_deformation import (
    PersonalizedSurfaceDeformer,
    SurfaceDeformationResult,
    build_graph_laplacian,
    compute_mesh_quality_metrics,
    identify_face_protection_mask,
    partition_body_regions,
)
from singleview3d.optimization.visibility import (
    compute_vertex_normals,
    compute_visible_vertex_mask,
    rasterize_mesh_depth_and_silhouette,
)

__all__ = [
    "DepthGuidedOptimizer",
    "DepthOptimizationResult",
    "FaceRefinementResult",
    "HumanPointCloud",
    "MeshQualityRefinementResult",
    "PersonalizedSurfaceDeformer",
    "REGION_REGULARIZATION_WEIGHTS",
    "RegionAwareRefinementResult",
    "ShapeOptimizationResult",
    "SurfaceDeformationResult",
    "audit_mesh_geometry",
    "build_clean_human_point_cloud",
    "build_depth_consistent_silhouette",
    "build_fixed_evaluation_set",
    "build_graph_laplacian",
    "compare_anatomical_stability",
    "compute_anatomical_metrics",
    "compute_depth_loss_and_stats",
    "compute_landmark_2d_loss",
    "compute_mesh_quality_metrics",
    "compute_plausibility_loss",
    "compute_pose_prior_loss",
    "compute_shape_prior_loss",
    "compute_silhouette_iou",
    "compute_silhouette_loss",
    "compute_vertex_normals",
    "compute_visible_vertex_mask",
    "evaluate_face_reprojection",
    "evaluate_models_on_fixed_set",
    "identify_face_protection_mask",
    "optimize_controlled_shape",
    "partition_12_anatomical_regions",
    "partition_13_anatomical_regions",
    "partition_body_regions",
    "rasterize_mesh_depth_and_silhouette",
    "refine_head_and_face",
    "refine_personalized_mesh_quality",
    "refine_region_aware_mesh",
    "render_depth_residual_map",
    "split_depth_spatially_blocked",
    "render_mesh_rgb_overlay",
    "save_optimization_diagnostics",
    "save_optimization_json_outputs",
    "save_point_cloud_ply",
    "save_shape_comparison_image",
    "split_depth_train_heldout",
]
