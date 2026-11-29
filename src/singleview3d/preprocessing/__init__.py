"""RGB-D preprocessing, depth masking, segmentation, and capture storage package."""

from singleview3d.preprocessing.depth import (
    PreprocessedDepth,
    create_depth_visualization,
    preprocess_depth,
)
from singleview3d.preprocessing.segmentation import (
    HumanSegmentation,
    SegmentationResult,
    create_segmentation_diagnostic_panel,
    extract_human_point_cloud,
    save_segmentation_outputs,
)
from singleview3d.preprocessing.storage import build_capture_metadata, save_rgbd_capture

__all__ = [
    "HumanSegmentation",
    "PreprocessedDepth",
    "SegmentationResult",
    "build_capture_metadata",
    "create_depth_visualization",
    "create_segmentation_diagnostic_panel",
    "extract_human_point_cloud",
    "preprocess_depth",
    "save_rgbd_capture",
    "save_segmentation_outputs",
]
