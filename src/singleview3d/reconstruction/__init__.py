"""SMPL-X parametric human body reconstruction package."""

from singleview3d.reconstruction.body_parameters import (
    SMPLXBodyParameters,
    create_neutral_parameters,
    save_parameters_json,
    validate_body_parameters,
)
from singleview3d.reconstruction.exceptions import (
    InvalidMeshError,
    ReconstructionError,
    SMPLXModelNotFoundError,
)
from singleview3d.reconstruction.landmark_mapping import (
    MEDIAPIPE_MIDPOINT_TO_SMPLX_JOINT,
    MEDIAPIPE_TO_SMPLX_JOINT_MAP,
    SMPLX_JOINT_NAME_TO_INDEX,
    UNMATCHED_MEDIAPIPE_LANDMARKS,
    get_mapped_index_pairs,
)
from singleview3d.reconstruction.mesh_data import (
    GeometryMesh,
    MeshData,
    export_mesh_obj,
    export_mesh_ply,
    load_obj_geometry,
    save_joints_json,
    validate_geometry_mesh,
    validate_mesh_data,
)
from singleview3d.reconstruction.model_loader import (
    EXPECTED_SMPLX_FILENAMES,
    check_smplx_availability,
    resolve_smplx_model_file,
)
from singleview3d.reconstruction.pose_fitter import (
    PoseFitter,
    project_joints_to_image,
    save_fitting_metrics_json,
)
from singleview3d.reconstruction.smplx_model import SMPLXModel

__all__ = [
    "EXPECTED_SMPLX_FILENAMES",
    "GeometryMesh",
    "InvalidMeshError",
    "MEDIAPIPE_MIDPOINT_TO_SMPLX_JOINT",
    "MEDIAPIPE_TO_SMPLX_JOINT_MAP",
    "MeshData",
    "PoseFitter",
    "ReconstructionError",
    "SMPLXBodyParameters",
    "SMPLXModel",
    "SMPLXModelNotFoundError",
    "SMPLX_JOINT_NAME_TO_INDEX",
    "UNMATCHED_MEDIAPIPE_LANDMARKS",
    "check_smplx_availability",
    "create_neutral_parameters",
    "export_mesh_obj",
    "export_mesh_ply",
    "get_mapped_index_pairs",
    "load_obj_geometry",
    "project_joints_to_image",
    "resolve_smplx_model_file",
    "save_fitting_metrics_json",
    "save_joints_json",
    "save_parameters_json",
    "validate_body_parameters",
    "validate_geometry_mesh",
    "validate_mesh_data",
]
