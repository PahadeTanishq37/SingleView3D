"""3D mesh rendering and interactive visualization package."""

from singleview3d.visualization.mesh_renderer import (
    render_fitted_landmark_overlay,
    render_mesh_views,
)
from singleview3d.visualization.mesh_viewer import view_mesh_interactive
from singleview3d.visualization.point_cloud_builder import (
    INFERRED_NEUTRAL_RGB,
    SUPPORTED_POINT_COUNTS,
    PointCloudGenerationResult,
    ReconstructedPointCloud,
    build_full_body_point_clouds,
    classify_and_color_reconstructed_points,
    export_point_cloud_bundle,
    rasterize_exact_depth_buffer,
    sample_surface_points,
    save_point_cloud_diagnostics,
)

from singleview3d.visualization.point_cloud_viewer import (
    BACKGROUND_COLORS,
    BACKGROUND_ORDER,
    CAMERA_PRESETS,
    DENSITY_PRESETS,
    DISPLAY_MODES,
    ViewerState,
    compute_adaptive_point_size,
    compute_bounding_box_and_camera,
    compute_full_body_framing,
    launch_point_cloud_viewer,
    load_ply_points_and_colors,
    load_session_viewer_layers,
    to_open3d_display_coords,
)

__all__ = [
    "BACKGROUND_COLORS",
    "BACKGROUND_ORDER",
    "CAMERA_PRESETS",
    "DENSITY_PRESETS",
    "DISPLAY_MODES",
    "INFERRED_NEUTRAL_RGB",
    "PointCloudGenerationResult",
    "ReconstructedPointCloud",
    "SUPPORTED_POINT_COUNTS",
    "ViewerState",
    "build_full_body_point_clouds",
    "classify_and_color_reconstructed_points",
    "compute_adaptive_point_size",
    "compute_bounding_box_and_camera",
    "compute_full_body_framing",
    "export_point_cloud_bundle",
    "launch_point_cloud_viewer",
    "load_ply_points_and_colors",
    "load_session_viewer_layers",
    "rasterize_exact_depth_buffer",
    "render_fitted_landmark_overlay",
    "render_mesh_views",
    "sample_surface_points",
    "save_point_cloud_diagnostics",
    "to_open3d_display_coords",
    "view_mesh_interactive",
]
